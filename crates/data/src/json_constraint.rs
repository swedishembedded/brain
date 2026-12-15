// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements constrained decoding that makes language
// models answer in machine-readable JSON for its clients. If your team needs
// expertise in structured output from served models then you can procure our
// services by sending an email to info@swedishembedded.com.

//! Constrained decoding: a request's answer format (any JSON object, a JSON Schema of a bounded subset, or a framed
//! literal such as a forced tool call) compiled to a byte-level pushdown matcher, and the mask that matcher puts on a
//! tokenizer's vocabulary at each step, so that every answer that ends parses and validates.
//!
//! - [`Grammar::compile`] reads an OpenAI `response_format` (`{"type": "json_object"}` or
//!   `{"type": "json_schema", "json_schema": {"schema": ...}}`). The schema subset: `type` object (with `properties`,
//!   `required`, `additionalProperties: false`), array (`items`, `minItems`, `maxItems`), string (`minLength`,
//!   `maxLength`), number, integer, boolean, null; `enum` and `const` of any JSON values; annotations (`title`,
//!   `description`, `default`, `examples`, `$schema`, `$id`, `$comment`) are ignored. Anything else (`$ref`, `anyOf`,
//!   `oneOf`, `allOf`, `not`, `pattern`, `format`, a type list, ...) is refused by name: the schema comes from a caller,
//!   so it is hostile input, and its size, nesting, alternatives and literal lengths are bounded ([`Bounds`]).
//! - An object's properties are written in the order of their names (a parsed schema keeps no other); an optional one
//!   may be left out. An object without `properties`, and every value of a `json_object` answer, is any JSON (nesting
//!   bounded).
//! - Numbers are bounded in digits ([`MAX_INT_DIGITS`], [`MAX_FRAC_DIGITS`], [`MAX_EXP_DIGITS`]) and whitespace between
//!   tokens in run length ([`MAX_WS_RUN`]), so a model cannot stall in either. A bare answer (a `response_format`
//!   answer that is not framed) opens with its value's first byte and ends with its last: no whitespace before or
//!   after it. A framed or enclosed answer may still put a bounded run between its marker and its value.
//! - [`ConstraintVocab`] is a tokenizer's vocabulary as a byte trie, built once; [`Constraint`] walks it with the
//!   matcher to find the tokens that keep the answer valid. Inside a string, where nearly every token continues, the
//!   vocabulary is instead classified once per string state (stays inside, needing so much room below `maxLength`;
//!   closes the string, followed by these bytes), so such a step is a lookup plus a walk of the closing tokens only.
//!   Special tokens never write text: one is allowed only where the grammar names it ([`Item::Special`]), and the stop
//!   tokens only once the answer is complete.

use std::sync::Arc;

use serde_json::Value;

/// The bounds a caller's schema is held to.
#[derive(Clone, Copy, Debug)]
pub struct Bounds {
    /// Schema nodes (every object, array, property value, ...) over the whole schema.
    pub nodes: usize,
    /// Nesting of schema objects and arrays, and of any-JSON values.
    pub depth: usize,
    /// Properties of one object.
    pub properties: usize,
    /// Values of one `enum`.
    pub enum_values: usize,
    /// Bytes of one property name or one serialized `enum` value.
    pub literal_bytes: usize,
}

/// What [`Grammar::compile`] holds a schema to.
pub const BOUNDS: Bounds = Bounds { nodes: 1024, depth: 16, properties: 128, enum_values: 256, literal_bytes: 256 };

/// Digits of a number's integer part, fraction and exponent: within them every number a model writes is a finite
/// double (at most 10^16 x 10^99), which every JSON reader can hold.
pub const MAX_INT_DIGITS: u8 = 16;
pub const MAX_FRAC_DIGITS: u8 = 16;
pub const MAX_EXP_DIGITS: u8 = 2;
/// Consecutive whitespace bytes allowed between structural tokens.
pub const MAX_WS_RUN: u8 = 8;
/// Frames the matcher's stack may hold: two per level of nesting, and a few for framing.
const MAX_FRAMES: usize = 2 * BOUNDS.depth + 8;

type NodeId = usize;

/// One property of an object node: its key as JSON text (with quotes), its value, and whether it must be written.
#[derive(Clone, Debug)]
struct Prop {
    key: Vec<u8>,
    value: NodeId,
    required: bool,
}

/// One element of a framed answer ([`Node::Seq`]).
#[derive(Clone, Debug)]
pub enum Item {
    /// These bytes, exactly.
    Bytes(Vec<u8>),
    /// This special token, exactly (a tool-call opening tag the vocabulary holds as one token).
    Special(u32),
    /// A value of this schema node.
    Value(NodeId),
    /// Any text, up to and including this special token: a think block the answer follows.
    FreeUntil(u32),
}

#[derive(Clone, Debug)]
enum Node {
    Object(Vec<Prop>),
    Array { items: NodeId, min: usize, max: Option<usize> },
    String { min: usize, max: Option<usize> },
    Number { integer: bool },
    /// One of these JSON texts, exactly (`enum`, `const`, `true`/`false`, `null`).
    Literal(Vec<Vec<u8>>),
    /// Any JSON value nested at most this deep.
    Any(usize),
    /// An object of any JSON values, nested at most this deep.
    AnyObject(usize),
    Seq(Vec<Item>),
}

/// A compiled answer format: what [`Matcher`] holds a generation to.
#[derive(Clone, Debug)]
pub struct Grammar {
    nodes: Vec<Node>,
    root: NodeId,
}

/// The keyword literals an any-JSON value may start ([`Matcher::any_value`]): the first nodes of every grammar.
const TRUE: NodeId = 0;
const FALSE: NodeId = 1;
const NULL: NodeId = 2;

impl Grammar {
    fn empty() -> Grammar {
        Grammar { nodes: vec![Node::Literal(vec![b"true".to_vec()]), Node::Literal(vec![b"false".to_vec()]), Node::Literal(vec![b"null".to_vec()])], root: NULL }
    }

    /// Compile an OpenAI `response_format` object. `Ok(None)` for `{"type": "text"}`, which constrains nothing.
    pub fn compile(response_format: &Value) -> Result<Option<Grammar>, String> {
        let format = response_format.as_object().ok_or("'response_format' must be an object")?;
        let kind = format.get("type").and_then(Value::as_str).ok_or("'response_format.type' must be a string")?;
        match kind {
            "text" => Ok(None),
            "json_object" => {
                let mut g = Grammar::empty();
                g.root = g.push(Node::AnyObject(BOUNDS.depth));
                Ok(Some(g))
            }
            "json_schema" => {
                let spec = format.get("json_schema").and_then(Value::as_object).ok_or("'response_format.json_schema' must be an object")?;
                if let Some(unknown) = spec.keys().find(|k| !matches!(k.as_str(), "name" | "description" | "schema" | "strict")) {
                    return Err(format!("'response_format.json_schema.{unknown}' is not supported"));
                }
                let schema = spec.get("schema").ok_or("'response_format.json_schema.schema' is required")?;
                let mut g = Grammar::empty();
                g.root = g.schema(schema, "schema", 0)?;
                Ok(Some(g))
            }
            other => Err(format!("'response_format.type' {other:?} is not one of text, json_object, json_schema")),
        }
    }

    /// A framed answer: `items` in order (literal bytes, special tokens, and values of `schemas`, each a JSON Schema in
    /// the subset [`Grammar::compile`] reads). What a forced tool call is: its opening tag, its JSON, its closing tag.
    pub fn framed(items: Vec<Frame>) -> Result<Grammar, String> {
        let mut g = Grammar::empty();
        let mut seq = Vec::with_capacity(items.len());
        for item in items {
            seq.push(match item {
                Frame::Bytes(b) => Item::Bytes(b),
                Frame::Special(id) => Item::Special(id),
                Frame::Schema(schema, at) => Item::Value(g.schema(&schema, &at, 0)?),
                Frame::Object(props) => {
                    let mut compiled = Vec::with_capacity(props.len());
                    for (key, schema) in props {
                        let value = g.schema(&schema, &key, 1)?;
                        compiled.push(Prop { key: serde_json::to_vec(&key).map_err(|e| e.to_string())?, value, required: true });
                    }
                    Item::Value(g.push(Node::Object(compiled)))
                }
            });
        }
        g.root = g.push(Node::Seq(seq));
        Ok(g)
    }

    fn push(&mut self, node: Node) -> NodeId {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    fn schema(&mut self, schema: &Value, at: &str, depth: usize) -> Result<NodeId, String> {
        if self.nodes.len() >= BOUNDS.nodes {
            return Err(format!("the schema has more than {} nodes", BOUNDS.nodes));
        }
        if depth > BOUNDS.depth {
            return Err(format!("'{at}' nests deeper than {} levels", BOUNDS.depth));
        }
        let map = match schema {
            Value::Bool(true) => return Ok(self.push(Node::Any(BOUNDS.depth - depth))),
            Value::Object(map) => map,
            _ => return Err(format!("'{at}' must be a schema object")),
        };
        const ANNOTATIONS: [&str; 7] = ["title", "description", "default", "examples", "$schema", "$id", "$comment"];
        const KNOWN: [&str; 11] = ["type", "properties", "required", "additionalProperties", "items", "minItems", "maxItems", "minLength", "maxLength", "enum", "const"];
        if let Some(k) = map.keys().find(|k| !KNOWN.contains(&k.as_str()) && !ANNOTATIONS.contains(&k.as_str())) {
            return Err(format!("'{at}.{k}' is not supported"));
        }
        if let Some(values) = map.get("enum") {
            let values = values.as_array().filter(|a| !a.is_empty()).ok_or_else(|| format!("'{at}.enum' must be a non-empty array"))?;
            if values.len() > BOUNDS.enum_values {
                return Err(format!("'{at}.enum' has more than {} values", BOUNDS.enum_values));
            }
            return self.literal(values.iter(), at);
        }
        if let Some(value) = map.get("const") {
            return self.literal(std::iter::once(value), at);
        }
        let kind = match map.get("type") {
            None => return Ok(self.push(Node::Any(BOUNDS.depth - depth))),
            Some(Value::String(kind)) => kind.as_str(),
            Some(_) => return Err(format!("'{at}.type' must be one type name (a type list is not supported)")),
        };
        let count = |key: &str| -> Result<Option<usize>, String> {
            match map.get(key) {
                None => Ok(None),
                Some(v) => v.as_u64().map(|n| Some(n.min(u32::MAX as u64) as usize)).ok_or_else(|| format!("'{at}.{key}' must be a non-negative integer")),
            }
        };
        let node = match kind {
            "object" => return self.object(map, at, depth),
            "array" => {
                let items = match map.get("items") {
                    Some(items) => self.schema(items, &format!("{at}.items"), depth + 1)?,
                    None => self.push(Node::Any(BOUNDS.depth - depth)),
                };
                let (min, max) = (count("minItems")?.unwrap_or(0), count("maxItems")?);
                if max.is_some_and(|max| max < min) {
                    return Err(format!("'{at}': maxItems is below minItems"));
                }
                Node::Array { items, min, max }
            }
            "string" => {
                let (min, max) = (count("minLength")?.unwrap_or(0), count("maxLength")?);
                if max.is_some_and(|max| max < min) {
                    return Err(format!("'{at}': maxLength is below minLength"));
                }
                Node::String { min, max }
            }
            "number" => Node::Number { integer: false },
            "integer" => Node::Number { integer: true },
            "boolean" => Node::Literal(vec![b"true".to_vec(), b"false".to_vec()]),
            "null" => Node::Literal(vec![b"null".to_vec()]),
            other => return Err(format!("'{at}.type' {other:?} is not a JSON type")),
        };
        self.check_keywords(map, kind, at)?;
        Ok(self.push(node))
    }

    /// Refuse a keyword that does not belong to `kind` (a `maxLength` on a number), rather than ignore it.
    fn check_keywords(&self, map: &serde_json::Map<String, Value>, kind: &str, at: &str) -> Result<(), String> {
        let own: &[&str] = match kind {
            "array" => &["items", "minItems", "maxItems"],
            "string" => &["minLength", "maxLength"],
            _ => &[],
        };
        let structural = ["properties", "required", "additionalProperties", "items", "minItems", "maxItems", "minLength", "maxLength"];
        match map.keys().find(|k| structural.contains(&k.as_str()) && !own.contains(&k.as_str())) {
            Some(k) => Err(format!("'{at}.{k}' does not apply to type {kind}")),
            None => Ok(()),
        }
    }

    fn object(&mut self, map: &serde_json::Map<String, Value>, at: &str, depth: usize) -> Result<NodeId, String> {
        if let Some(k) = map.keys().find(|k| ["items", "minItems", "maxItems", "minLength", "maxLength"].contains(&k.as_str())) {
            return Err(format!("'{at}.{k}' does not apply to type object"));
        }
        match map.get("additionalProperties") {
            None | Some(Value::Bool(false)) => {}
            Some(Value::Bool(true)) if !map.contains_key("properties") => {}
            Some(_) => return Err(format!("'{at}.additionalProperties' must be false (or absent)")),
        }
        let Some(props) = map.get("properties") else {
            if map.contains_key("required") {
                return Err(format!("'{at}.required' needs 'properties'"));
            }
            return Ok(self.push(Node::AnyObject(BOUNDS.depth - depth)));
        };
        let props = props.as_object().ok_or_else(|| format!("'{at}.properties' must be an object"))?;
        if props.len() > BOUNDS.properties {
            return Err(format!("'{at}.properties' has more than {} properties", BOUNDS.properties));
        }
        let required: Vec<&str> = match map.get("required") {
            None => Vec::new(),
            Some(v) => v.as_array().and_then(|a| a.iter().map(Value::as_str).collect::<Option<Vec<_>>>()).ok_or_else(|| format!("'{at}.required' must be an array of property names"))?,
        };
        if let Some(missing) = required.iter().find(|r| !props.contains_key(**r)) {
            return Err(format!("'{at}.required' names {missing:?}, which is not among its properties"));
        }
        let mut compiled = Vec::with_capacity(props.len());
        for (name, schema) in props {
            let key = serde_json::to_vec(name).map_err(|e| e.to_string())?;
            if key.len() > BOUNDS.literal_bytes {
                return Err(format!("'{at}.properties' has a name longer than {} bytes", BOUNDS.literal_bytes));
            }
            let value = self.schema(schema, &format!("{at}.properties.{name}"), depth + 1)?;
            compiled.push(Prop { key, value, required: required.contains(&name.as_str()) });
        }
        Ok(self.push(Node::Object(compiled)))
    }

    fn literal<'v>(&mut self, values: impl Iterator<Item = &'v Value>, at: &str) -> Result<NodeId, String> {
        let mut texts = Vec::new();
        for v in values {
            let text = serde_json::to_vec(v).map_err(|e| e.to_string())?;
            if text.len() > BOUNDS.literal_bytes {
                return Err(format!("'{at}' has a value longer than {} bytes", BOUNDS.literal_bytes));
            }
            if !texts.contains(&text) {
                texts.push(text);
            }
        }
        Ok(self.push(Node::Literal(texts)))
    }
}

/// One element of [`Grammar::framed`]'s answer, before compilation.
#[derive(Clone, Debug)]
pub enum Frame {
    Bytes(Vec<u8>),
    Special(u32),
    /// A value of this schema; the string names it in a refusal.
    Schema(Value, String),
    /// An object with exactly these properties, in this order, each a value of its schema.
    Object(Vec<(String, Value)>),
}

/// Where a string is in an escape or a multi-byte character.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StrAt {
    Plain,
    /// After a backslash.
    Escape,
    /// This many hex digits of a `\u` escape left.
    Hex(u8),
    /// Continuation bytes left of a character, and the range the next one must fall in.
    Utf8 { left: u8, lo: u8, hi: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NumAt {
    Start,
    Minus,
    Zero,
    Int(u8),
    Dot,
    Frac(u8),
    E,
    ESign,
    Exp(u8),
}

/// A set of candidates by index, at most 256.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
struct Set([u64; 4]);

impl Set {
    fn range(from: usize, to: usize) -> Set {
        let mut s = Set::default();
        for i in from..to {
            s.insert(i);
        }
        s
    }
    fn insert(&mut self, i: usize) {
        self.0[i / 64] |= 1 << (i % 64);
    }
    fn contains(&self, i: usize) -> bool {
        self.0[i / 64] & (1 << (i % 64)) != 0
    }
    fn is_empty(&self) -> bool {
        self.0 == [0; 4]
    }
    fn iter(self) -> impl Iterator<Item = usize> {
        (0..256).filter(move |&i| self.contains(i))
    }
}

/// Where an object is: just opened, after a key (`:` next), after a value (`,` or `}` next). `next` is the first
/// property that may still be written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ObjAt {
    Open,
    Colon,
    AfterValue,
    /// After a `,`: a key must follow.
    Comma,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Frm {
    /// A value of the node, about to start.
    Value(NodeId),
    /// Matching one of a literal node's texts: the candidates still possible and the bytes read.
    Literal { node: NodeId, cands: Set, pos: u16 },
    /// Inside a string, after its opening quote; `chars` written so far.
    Str { min: usize, max: Option<usize>, chars: usize, at: StrAt },
    Num { integer: bool, at: NumAt },
    Object { node: NodeId, next: usize, at: ObjAt },
    /// Matching a property key of object `node`: the candidates (property indices) and bytes read.
    Key { node: NodeId, cands: Set, pos: u16 },
    Array { node: NodeId, count: usize, open: bool },
    /// Any JSON object or array nested at most `depth` deep.
    AnyObject { depth: usize, at: ObjAt },
    AnyArray { depth: usize, open: bool },
    /// Any JSON value nested at most `depth` deep, about to start.
    AnyValue { depth: usize },
    /// Element `index` of a framed node is next (a special token there is [`Matcher::special`]).
    Seq { node: NodeId, index: usize },
    /// The bytes of a framed literal: `index` of the node's items, `pos` read.
    SeqBytes { node: NodeId, index: usize, pos: u16 },
}

/// Where a generation is in a [`Grammar`]: the pushdown state after the bytes read so far.
#[derive(Clone, Debug)]
pub struct Matcher {
    grammar: Arc<Grammar>,
    stack: Vec<Frm>,
    /// Structural whitespace bytes in a row.
    ws_run: u8,
    /// A byte was refused: nothing more is accepted.
    dead: bool,
}

/// What a frame did with a byte.
enum Fed {
    /// Took it; these frames replace it (pushed in order, the last on top).
    Took(Vec<Frm>),
    /// Finished before it: the byte goes to the frame below.
    Done,
    No,
}

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\n' | b'\r' | b'\t')
}

impl Matcher {
    pub fn new(grammar: Arc<Grammar>) -> Matcher {
        let root = grammar.root;
        // A framed answer is entered at once, so a special token that opens it is [`Self::special`] before any byte.
        let stack = match grammar.nodes[root] {
            Node::Seq(_) => seq_from(&grammar, root, 0),
            _ => vec![Frm::Value(root)],
        };
        Matcher { grammar, stack, ws_run: 0, dead: false }
    }

    /// Whether the answer may end here: every open frame is a value that is whole as it stands (a number or a literal
    /// that more bytes could still extend, at the top level).
    pub fn complete(&self) -> bool {
        !self.dead && self.stack.iter().all(|f| self.whole(f))
    }

    /// Whether `frame` is whole without another byte.
    fn whole(&self, frame: &Frm) -> bool {
        match *frame {
            Frm::Num { at, .. } => matches!(at, NumAt::Zero | NumAt::Int(_) | NumAt::Frac(_) | NumAt::Exp(_)),
            Frm::Literal { node, cands, pos } => match &self.grammar.nodes[node] {
                Node::Literal(texts) => cands.iter().any(|i| texts[i].len() == pos as usize),
                _ => false,
            },
            _ => false,
        }
    }

    /// The special token that must come next, when one must.
    pub fn special(&self) -> Option<u32> {
        match self.next_item() {
            Some(Item::Special(id)) => Some(*id),
            _ => None,
        }
    }

    /// The special token free text runs until, while the answer is in such text ([`Item::FreeUntil`]): any token
    /// that writes text may come next, or that one.
    pub fn free_until(&self) -> Option<u32> {
        match self.next_item() {
            Some(Item::FreeUntil(id)) => Some(*id),
            _ => None,
        }
    }

    /// The framed element that comes next, when the top of the stack is a frame's.
    fn next_item(&self) -> Option<&Item> {
        match self.stack.last() {
            Some(&Frm::Seq { node, index }) if !self.dead => match &self.grammar.nodes[node] {
                Node::Seq(items) => items.get(index),
                _ => None,
            },
            _ => None,
        }
    }

    /// Take special token `id` ([`Self::special`]): `false`, and the matcher refuses everything after, for any other.
    pub fn take_special(&mut self, id: u32) -> bool {
        match (self.special().or(self.free_until()), self.stack.last()) {
            (Some(want), Some(&Frm::Seq { node, index })) if want == id => {
                self.stack.pop();
                let rest = seq_from(&self.grammar, node, index + 1);
                self.stack.extend(rest);
                self.ws_run = 0;
                true
            }
            _ => {
                self.dead = true;
                false
            }
        }
    }

    /// Read one byte of the answer: `false`, and the matcher refuses everything after, when it cannot follow.
    pub fn step(&mut self, b: u8) -> bool {
        if self.dead {
            return false;
        }
        let mut structural_ws = false;
        loop {
            let Some(top) = self.stack.pop() else {
                self.dead = true;
                return false;
            };
            match self.feed(top, b, &mut structural_ws) {
                Fed::Took(frames) => {
                    if self.stack.len() + frames.len() > MAX_FRAMES {
                        self.dead = true;
                        return false;
                    }
                    self.stack.extend(frames);
                    self.ws_run = if structural_ws { self.ws_run + 1 } else { 0 };
                    return true;
                }
                Fed::Done => continue,
                Fed::No => {
                    self.dead = true;
                    return false;
                }
            }
        }
    }

    /// Read `bytes` in order; `false` at the first that cannot follow.
    pub fn step_all(&mut self, bytes: &[u8]) -> bool {
        bytes.iter().all(|&b| self.step(b))
    }

    /// Structural whitespace, while the run allows it.
    fn ws(&self, b: u8, structural: &mut bool) -> bool {
        if is_ws(b) && self.ws_run < MAX_WS_RUN {
            *structural = true;
            true
        } else {
            false
        }
    }

    fn feed(&mut self, frame: Frm, b: u8, ws: &mut bool) -> Fed {
        let g = self.grammar.clone();
        match frame {
            Frm::Value(node) => {
                // The answer itself starts at its first byte: whitespace before a value is structural only inside a
                // container or after a framed element, never ahead of a bare answer.
                let bare_answer = node == g.root && self.stack.is_empty();
                if !bare_answer && self.ws(b, ws) {
                    return Fed::Took(vec![frame]);
                }
                let started = match &g.nodes[node] {
                    Node::Object(_) => Frm::Object { node, next: 0, at: ObjAt::Open },
                    Node::Array { .. } => Frm::Array { node, count: 0, open: true },
                    Node::String { min, max } => Frm::Str { min: *min, max: *max, chars: 0, at: StrAt::Plain },
                    Node::Number { integer } => Frm::Num { integer: *integer, at: NumAt::Start },
                    Node::Literal(texts) => Frm::Literal { node, cands: Set::range(0, texts.len()), pos: 0 },
                    Node::Any(depth) => return self.any_value(*depth, b),
                    Node::AnyObject(depth) => Frm::AnyObject { depth: *depth, at: ObjAt::Open },
                    Node::Seq(_) => return self.feed(Frm::Seq { node, index: 0 }, b, ws),
                };
                // The opening byte of a container or string is the frame's own; the rest start on their first byte.
                match started {
                    Frm::Object { .. } | Frm::AnyObject { .. } => if b == b'{' { Fed::Took(vec![started]) } else { Fed::No },
                    Frm::Array { .. } => if b == b'[' { Fed::Took(vec![started]) } else { Fed::No },
                    Frm::Str { .. } => if b == b'"' { Fed::Took(vec![started]) } else { Fed::No },
                    other => self.feed(other, b, ws),
                }
            }
            Frm::Literal { node, cands, pos } => {
                let Node::Literal(texts) = &g.nodes[node] else { unreachable!("a literal frame is over a literal node") };
                let p = pos as usize;
                let mut next = Set::default();
                let mut ended = false;
                for i in cands.iter() {
                    match texts[i].get(p) {
                        Some(&c) if c == b => next.insert(i),
                        None => ended = true,
                        _ => {}
                    }
                }
                if !next.is_empty() {
                    Fed::Took(vec![Frm::Literal { node, cands: next, pos: pos + 1 }])
                } else if ended {
                    Fed::Done
                } else {
                    Fed::No
                }
            }
            Frm::Str { min, max, chars, at } => string(min, max, chars, at, b),
            Frm::Num { integer, at } => number(integer, at, b),
            Frm::Object { node, next, at } => {
                let Node::Object(props) = &g.nodes[node] else { unreachable!("an object frame is over an object node") };
                // The properties that may come next: from `next` on, up to and including the first required one.
                let reachable = |from: usize| -> Set {
                    let mut s = Set::default();
                    for (i, p) in props.iter().enumerate().skip(from) {
                        s.insert(i);
                        if p.required {
                            break;
                        }
                    }
                    s
                };
                let may_close = |from: usize| props.iter().skip(from).all(|p| !p.required);
                match at {
                    ObjAt::Open | ObjAt::Comma => {
                        if self.ws(b, ws) {
                            return Fed::Took(vec![frame]);
                        }
                        if at == ObjAt::Open && b == b'}' && may_close(next) {
                            return Fed::Took(vec![]);
                        }
                        let cands = reachable(next);
                        if b == b'"' && !cands.is_empty() {
                            return Fed::Took(vec![Frm::Object { node, next, at: ObjAt::Colon }, Frm::Key { node, cands, pos: 1 }]);
                        }
                        Fed::No
                    }
                    ObjAt::Colon => {
                        if self.ws(b, ws) {
                            return Fed::Took(vec![frame]);
                        }
                        // `next` was set by the key to the property it named.
                        if b == b':' {
                            return Fed::Took(vec![Frm::Object { node, next: next + 1, at: ObjAt::AfterValue }, Frm::Value(props[next].value)]);
                        }
                        Fed::No
                    }
                    ObjAt::AfterValue => {
                        if self.ws(b, ws) {
                            return Fed::Took(vec![frame]);
                        }
                        if b == b'}' && may_close(next) {
                            return Fed::Took(vec![]);
                        }
                        if b == b',' && next < props.len() {
                            return Fed::Took(vec![Frm::Object { node, next, at: ObjAt::Comma }]);
                        }
                        Fed::No
                    }
                }
            }
            Frm::Key { node, cands, pos } => {
                let Node::Object(props) = &g.nodes[node] else { unreachable!("a key frame is over an object node") };
                let p = pos as usize;
                let mut next = Set::default();
                for i in cands.iter() {
                    if props[i].key.get(p) == Some(&b) {
                        next.insert(i);
                    }
                }
                if next.is_empty() {
                    return Fed::No;
                }
                // A key ends at its closing quote; keys are distinct JSON strings, so one candidate is left.
                if let Some(done) = next.iter().find(|&i| props[i].key.len() == p + 1) {
                    // Tell the object which property was named.
                    if let Some(Frm::Object { next: n, .. }) = self.stack.last_mut() {
                        *n = done;
                    }
                    return Fed::Took(vec![]);
                }
                Fed::Took(vec![Frm::Key { node, cands: next, pos: pos + 1 }])
            }
            Frm::Array { node, count, open } => {
                let Node::Array { items, min, max } = g.nodes[node] else { unreachable!("an array frame is over an array node") };
                if self.ws(b, ws) {
                    return Fed::Took(vec![frame]);
                }
                if b == b']' && count >= min {
                    return Fed::Took(vec![]);
                }
                let room = max.is_none_or(|max| count < max);
                if open && room {
                    // The first element starts on this byte.
                    return match self.feed(Frm::Value(items), b, ws) {
                        Fed::Took(mut frames) => {
                            frames.insert(0, Frm::Array { node, count: count + 1, open: false });
                            Fed::Took(frames)
                        }
                        _ => Fed::No,
                    };
                }
                if !open && b == b',' && room {
                    return Fed::Took(vec![Frm::Array { node, count: count + 1, open: false }, Frm::Value(items)]);
                }
                Fed::No
            }
            Frm::AnyObject { depth, at } => match at {
                ObjAt::Open | ObjAt::Comma => {
                    if self.ws(b, ws) {
                        return Fed::Took(vec![frame]);
                    }
                    if at == ObjAt::Open && b == b'}' {
                        return Fed::Took(vec![]);
                    }
                    if b == b'"' {
                        return Fed::Took(vec![Frm::AnyObject { depth, at: ObjAt::Colon }, Frm::Str { min: 0, max: None, chars: 0, at: StrAt::Plain }]);
                    }
                    Fed::No
                }
                ObjAt::Colon => {
                    if self.ws(b, ws) {
                        return Fed::Took(vec![frame]);
                    }
                    if b == b':' {
                        return Fed::Took(vec![Frm::AnyObject { depth, at: ObjAt::AfterValue }, Frm::AnyValue { depth: depth.saturating_sub(1) }]);
                    }
                    Fed::No
                }
                ObjAt::AfterValue => {
                    if self.ws(b, ws) {
                        return Fed::Took(vec![frame]);
                    }
                    match b {
                        b'}' => Fed::Took(vec![]),
                        b',' => Fed::Took(vec![Frm::AnyObject { depth, at: ObjAt::Comma }]),
                        _ => Fed::No,
                    }
                }
            },
            Frm::AnyArray { depth, open } => {
                if self.ws(b, ws) {
                    return Fed::Took(vec![frame]);
                }
                if b == b']' {
                    return Fed::Took(vec![]);
                }
                if open {
                    return match self.any_value(depth.saturating_sub(1), b) {
                        Fed::Took(mut frames) => {
                            frames.insert(0, Frm::AnyArray { depth, open: false });
                            Fed::Took(frames)
                        }
                        _ => Fed::No,
                    };
                }
                if b == b',' {
                    return Fed::Took(vec![Frm::AnyArray { depth, open: false }, Frm::AnyValue { depth: depth.saturating_sub(1) }]);
                }
                Fed::No
            }
            Frm::Seq { node, index } => {
                let Node::Seq(items) = &g.nodes[node] else { unreachable!("a seq frame is over a seq node") };
                match items.get(index) {
                    None => Fed::Done,
                    Some(Item::Bytes(_)) => self.feed(Frm::SeqBytes { node, index, pos: 0 }, b, ws),
                    Some(Item::Special(_)) => Fed::No,
                    // Free text reads every byte; it ends only on its special token ([`Matcher::take_special`]).
                    Some(Item::FreeUntil(_)) => Fed::Took(vec![frame]),
                    Some(Item::Value(v)) => {
                        let v = *v;
                        match self.feed(Frm::Value(v), b, ws) {
                            Fed::Took(mut frames) => {
                                let rest = seq_from(&g, node, index + 1);
                                frames.splice(0..0, rest);
                                Fed::Took(frames)
                            }
                            _ => Fed::No,
                        }
                    }
                }
            }
            Frm::SeqBytes { node, index, pos } => {
                let Node::Seq(items) = &g.nodes[node] else { unreachable!("a seq frame is over a seq node") };
                let Some(Item::Bytes(bytes)) = items.get(index) else { unreachable!("seq bytes are over a bytes item") };
                if bytes.get(pos as usize) != Some(&b) {
                    return Fed::No;
                }
                if pos as usize + 1 == bytes.len() {
                    Fed::Took(seq_from(&g, node, index + 1))
                } else {
                    Fed::Took(vec![Frm::SeqBytes { node, index, pos: pos + 1 }])
                }
            }
            Frm::AnyValue { depth } => {
                if self.ws(b, ws) {
                    return Fed::Took(vec![frame]);
                }
                self.any_value(depth, b)
            }
        }
    }

    /// Start any JSON value nested at most `depth` deep on byte `b`.
    fn any_value(&mut self, depth: usize, b: u8) -> Fed {
        let mut ws = false;
        match b {
            b'{' if depth > 0 => Fed::Took(vec![Frm::AnyObject { depth, at: ObjAt::Open }]),
            b'[' if depth > 0 => Fed::Took(vec![Frm::AnyArray { depth, open: true }]),
            b'"' => Fed::Took(vec![Frm::Str { min: 0, max: None, chars: 0, at: StrAt::Plain }]),
            b't' | b'f' | b'n' => {
                let node = match b {
                    b't' => TRUE,
                    b'f' => FALSE,
                    _ => NULL,
                };
                self.feed(Frm::Literal { node, cands: Set::range(0, 1), pos: 0 }, b, &mut ws)
            }
            b'-' | b'0'..=b'9' => number(false, NumAt::Start, b),
            _ => Fed::No,
        }
    }

}

fn string(min: usize, max: Option<usize>, chars: usize, at: StrAt, b: u8) -> Fed {
    match str_byte(at, b) {
        StrByte::Close if chars >= min => Fed::Took(vec![]),
        StrByte::On { at, counts, guarded } if !guarded || max.is_none_or(|max| chars < max) => Fed::Took(vec![Frm::Str { min, max, chars: chars + usize::from(counts), at }]),
        _ => Fed::No,
    }
}

/// What one byte does inside a string, before the string's length bounds apply.
#[derive(Clone, Copy, Debug)]
enum StrByte {
    /// The closing quote (allowed once the string reaches its `minLength`).
    Close,
    /// The string goes on in state `at`. `counts` when the byte starts a character; `guarded` when it may come only
    /// while the string is below its `maxLength` (it starts a character, or an escape that will).
    On { at: StrAt, counts: bool, guarded: bool },
    No,
}

fn str_byte(at: StrAt, b: u8) -> StrByte {
    let starts = |at| StrByte::On { at, counts: true, guarded: true };
    let then = |at, counts| StrByte::On { at, counts, guarded: false };
    match at {
        StrAt::Plain => match b {
            b'"' => StrByte::Close,
            b'\\' => StrByte::On { at: StrAt::Escape, counts: false, guarded: true },
            0x00..=0x1f => StrByte::No,
            0x20..=0x7f => starts(StrAt::Plain),
            0xc2..=0xdf => starts(StrAt::Utf8 { left: 1, lo: 0x80, hi: 0xbf }),
            0xe0 => starts(StrAt::Utf8 { left: 2, lo: 0xa0, hi: 0xbf }),
            0xed => starts(StrAt::Utf8 { left: 2, lo: 0x80, hi: 0x9f }),
            0xe1..=0xef => starts(StrAt::Utf8 { left: 2, lo: 0x80, hi: 0xbf }),
            0xf0 => starts(StrAt::Utf8 { left: 3, lo: 0x90, hi: 0xbf }),
            0xf4 => starts(StrAt::Utf8 { left: 3, lo: 0x80, hi: 0x8f }),
            0xf1..=0xf3 => starts(StrAt::Utf8 { left: 3, lo: 0x80, hi: 0xbf }),
            _ => StrByte::No,
        },
        StrAt::Utf8 { left, lo, hi } => match (lo..=hi).contains(&b) {
            false => StrByte::No,
            true if left == 1 => then(StrAt::Plain, false),
            true => then(StrAt::Utf8 { left: left - 1, lo: 0x80, hi: 0xbf }, false),
        },
        StrAt::Escape => match b {
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => then(StrAt::Plain, true),
            b'u' => then(StrAt::Hex(4), true),
            _ => StrByte::No,
        },
        // A `\u` escape is one character; a surrogate pair written as two escapes counts as two, as a validator
        // counting UTF-16 units would, which can only make a written string shorter than its bound.
        StrAt::Hex(left) if b.is_ascii_hexdigit() => then(if left == 1 { StrAt::Plain } else { StrAt::Hex(left - 1) }, false),
        StrAt::Hex(_) => StrByte::No,
    }
}

fn number(integer: bool, at: NumAt, b: u8) -> Fed {
    let digit = b.is_ascii_digit();
    let to = |at| Fed::Took(vec![Frm::Num { integer, at }]);
    let ends = matches!(at, NumAt::Zero | NumAt::Int(_) | NumAt::Frac(_) | NumAt::Exp(_));
    let next = match at {
        NumAt::Start if b == b'-' => Some(NumAt::Minus),
        NumAt::Start | NumAt::Minus if b == b'0' => Some(NumAt::Zero),
        NumAt::Start | NumAt::Minus if digit => Some(NumAt::Int(1)),
        NumAt::Int(n) if digit && n < MAX_INT_DIGITS => Some(NumAt::Int(n + 1)),
        NumAt::Zero | NumAt::Int(_) if b == b'.' && !integer => Some(NumAt::Dot),
        NumAt::Dot if digit => Some(NumAt::Frac(1)),
        NumAt::Frac(n) if digit && n < MAX_FRAC_DIGITS => Some(NumAt::Frac(n + 1)),
        NumAt::Zero | NumAt::Int(_) | NumAt::Frac(_) if (b == b'e' || b == b'E') && !integer => Some(NumAt::E),
        NumAt::E if b == b'+' || b == b'-' => Some(NumAt::ESign),
        NumAt::E | NumAt::ESign if digit => Some(NumAt::Exp(1)),
        NumAt::Exp(n) if digit && n < MAX_EXP_DIGITS => Some(NumAt::Exp(n + 1)),
        _ => None,
    };
    match next {
        Some(at) => to(at),
        None if ends => Fed::Done,
        None => Fed::No,
    }
}

impl Grammar {
    /// The grammar ready to match: what [`Matcher::new`] takes.
    pub fn into_shared(self) -> Arc<Grammar> {
        Arc::new(self)
    }

    /// The same answer between `open` and `close`, each literal bytes or a special token: a reply format that wraps its
    /// answer in markers (a typed-message text block). A schema or object frame is refused: only the answer is a value.
    pub fn enclosed(mut self, open: Frame, close: Frame) -> Result<Grammar, String> {
        let marker = |frame: Frame| match frame {
            Frame::Bytes(b) => Ok(Item::Bytes(b)),
            Frame::Special(id) => Ok(Item::Special(id)),
            Frame::Schema(..) | Frame::Object(_) => Err("an answer is enclosed by literal bytes or special tokens only".to_string()),
        };
        let answer = self.root;
        let seq = vec![marker(open)?, Item::Value(answer), marker(close)?];
        self.root = self.push(Node::Seq(seq));
        Ok(self)
    }

    /// The same answer after free text that ends with special token `until`: a reply that thinks first (its prompt
    /// opened a think block, closed by `until`) and then answers in the format.
    pub fn after_free_text(mut self, until: u32) -> Grammar {
        let answer = self.root;
        self.root = self.push(Node::Seq(vec![Item::FreeUntil(until), Item::Value(answer)]));
        self
    }
}

/// The frames that read framed node `node` from element `index` on: none past its end.
fn seq_from(g: &Grammar, node: NodeId, index: usize) -> Vec<Frm> {
    match &g.nodes[node] {
        Node::Seq(items) if index < items.len() => vec![Frm::Seq { node, index }],
        _ => vec![],
    }
}

/// A byte trie whose nodes carry values (token ids, or indices into a table) where an inserted byte string ends.
#[derive(Debug)]
struct Trie {
    /// `children[n]` are `(byte, node)` pairs; node 0 is the root.
    children: Vec<Vec<(u8, u32)>>,
    /// The values whose bytes end at each node.
    ends: Vec<Vec<u32>>,
}

impl Trie {
    fn new() -> Trie {
        Trie { children: vec![Vec::new()], ends: vec![Vec::new()] }
    }

    fn insert(&mut self, bytes: &[u8], value: u32) {
        let mut at = 0usize;
        for &b in bytes {
            at = match self.children[at].iter().find(|(c, _)| *c == b) {
                Some(&(_, n)) => n as usize,
                None => {
                    self.children.push(Vec::new());
                    self.ends.push(Vec::new());
                    let n = self.children.len() - 1;
                    self.children[at].push((b, n as u32));
                    n
                }
            };
        }
        self.ends[at].push(value);
    }

    /// Call `on_end` with every value whose bytes `start` reads in full, depth first. `path[d]` is the matcher after
    /// the first `d` bytes of the current prefix, each reused in place so a walk allocates no matchers once warm.
    fn walk(&self, start: &Matcher, path: &mut Vec<Matcher>, mut on_end: impl FnMut(u32)) {
        self.ends[0].iter().for_each(|&v| on_end(v));
        if path.is_empty() {
            path.push(start.clone());
        } else {
            path[0].clone_from(start);
        }
        let mut walk: Vec<(u32, usize, usize)> = vec![(0, 0, 0)]; // (trie node, depth, next child)
        while let Some(&mut (node, depth, ref mut child)) = walk.last_mut() {
            let kids = &self.children[node as usize];
            if *child >= kids.len() {
                walk.pop();
                continue;
            }
            let (b, next) = kids[*child];
            *child += 1;
            if path.len() <= depth + 1 {
                let m = path[depth].clone();
                path.push(m);
            } else {
                let (head, tail) = path.split_at_mut(depth + 1);
                tail[0].clone_from(&head[depth]);
            }
            if path[depth + 1].step(b) {
                self.ends[next as usize].iter().for_each(|&v| on_end(v));
                walk.push((next, depth + 1, 0));
            }
        }
    }
}

/// The vocabulary sorted by what each token does to a string entered in one [`StrAt`] state, so the mask inside a
/// string is a lookup rather than a walk of the whole trie. Only the tokens that close the string depend on what the
/// grammar expects after it; those are walked, from the matcher with the string closed.
#[derive(Debug)]
struct StringClass {
    /// The tokens whose bytes all stay inside the string, as `(room, token)` ascending by the characters of room
    /// below the string's `maxLength` each needs.
    inside: Vec<(u32, u32)>,
    /// The tokens that close the string: a trie over the bytes after the closing quote, whose values index `closers`.
    after_close: Trie,
    closers: Vec<Closer>,
}

/// A token that closes a string: the characters it writes before the quote and the room it needs for them.
#[derive(Clone, Copy, Debug)]
struct Closer {
    token: u32,
    chars: u32,
    room: u32,
}

impl StringClass {
    fn new(vocab: &ConstraintVocab, start: StrAt) -> StringClass {
        let mut class = StringClass { inside: Vec::new(), after_close: Trie::new(), closers: Vec::new() };
        'tokens: for (token, bytes) in vocab.bytes.iter().enumerate() {
            let Some(bytes) = bytes else { continue };
            let (mut at, mut chars, mut room) = (start, 0u32, 0u32);
            for (i, &b) in bytes.iter().enumerate() {
                match str_byte(at, b) {
                    StrByte::Close => {
                        class.after_close.insert(&bytes[i + 1..], class.closers.len() as u32);
                        class.closers.push(Closer { token: token as u32, chars, room });
                        continue 'tokens;
                    }
                    StrByte::On { at: next, counts, guarded } => {
                        if guarded {
                            room = chars + 1;
                        }
                        chars += u32::from(counts);
                        at = next;
                    }
                    StrByte::No => continue 'tokens,
                }
            }
            class.inside.push((room, token as u32));
        }
        class.inside.sort_unstable();
        class
    }
}

/// A tokenizer's vocabulary as a byte trie, for [`Constraint`]: built once per tokenizer and shared.
pub struct ConstraintVocab {
    trie: Trie,
    /// The bytes each token writes; `None` for one left out of the trie.
    bytes: Vec<Option<Box<[u8]>>>,
    /// The [`StringClass`] of each string state met so far, built on first use (at most one per [`StrAt`] value).
    strings: std::sync::Mutex<Vec<(StrAt, Arc<StringClass>)>>,
}

impl ConstraintVocab {
    /// The trie over every token `bytes_of` gives bytes for; `None` leaves the token out (a special token, which never
    /// writes text, or an id the tokenizer does not use).
    pub fn new(vocab: usize, bytes_of: impl Fn(u32) -> Option<Vec<u8>>) -> ConstraintVocab {
        let mut trie = Trie::new();
        let mut table = Vec::with_capacity(vocab);
        for id in 0..vocab as u32 {
            let Some(bytes) = bytes_of(id).filter(|b| !b.is_empty()) else {
                table.push(None);
                continue;
            };
            trie.insert(&bytes, id);
            table.push(Some(bytes.into_boxed_slice()));
        }
        ConstraintVocab { trie, bytes: table, strings: std::sync::Mutex::new(Vec::new()) }
    }

    /// The bytes token `id` writes; `None` for a token left out (special, or unused).
    pub fn bytes(&self, id: u32) -> Option<&[u8]> {
        self.bytes.get(id as usize).and_then(|b| b.as_deref())
    }

    fn string_class(&self, at: StrAt) -> Arc<StringClass> {
        // A poisoned lock held only finished classes: what it holds is still sound.
        let mut known = self.strings.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((_, class)) = known.iter().find(|(state, _)| *state == at) {
            return class.clone();
        }
        let class = Arc::new(StringClass::new(self, at));
        known.push((at, class.clone()));
        class
    }
}

/// One sequence's answer format applied to its tokens: the mask before each draw, the matcher advanced after.
pub struct Constraint {
    vocab: Arc<ConstraintVocab>,
    matcher: Matcher,
    /// The tokens that end the sequence, allowed exactly when the answer is complete.
    stops: Vec<u32>,
    /// Matchers along a trie walk, reused between steps.
    path: Vec<Matcher>,
    allowed: Vec<bool>,
}

impl Constraint {
    pub fn new(vocab: Arc<ConstraintVocab>, grammar: Arc<Grammar>, stops: Vec<u32>) -> Constraint {
        Constraint { matcher: Matcher::new(grammar), vocab, stops, path: Vec::new(), allowed: Vec::new() }
    }

    /// Whether the answer is whole.
    pub fn complete(&self) -> bool {
        self.matcher.complete()
    }

    /// Mark in `allowed` (one entry per id of a row of `row_len` logits) the tokens that keep the answer valid: the
    /// special token the grammar names next, the stop tokens once the answer is complete, else every token whose bytes
    /// the matcher reads. A matcher that refused a token (which the mask never offers) allows only the stop tokens.
    pub fn allowed(&mut self, row_len: usize) -> &[bool] {
        self.fill(row_len, true)
    }

    /// [`Self::allowed`]; inside a string by its [`StringClass`] when `by_class`, else by walking the whole trie (the
    /// reference the class lookup is tested against).
    fn fill(&mut self, row_len: usize, by_class: bool) -> &[bool] {
        self.allowed.clear();
        self.allowed.resize(row_len, false);
        if self.matcher.complete() || self.matcher.dead {
            for &s in &self.stops {
                allow(&mut self.allowed, s);
            }
            if self.matcher.dead || self.matcher.stack.is_empty() {
                return &self.allowed;
            }
        }
        if let Some(id) = self.matcher.special() {
            allow(&mut self.allowed, id);
            return &self.allowed;
        }
        if let Some(id) = self.matcher.free_until() {
            for token in 0..self.vocab.bytes.len() as u32 {
                if self.vocab.bytes(token).is_some() {
                    allow(&mut self.allowed, token);
                }
            }
            allow(&mut self.allowed, id);
            return &self.allowed;
        }
        match self.matcher.stack.last() {
            Some(&Frm::Str { min, max, chars, at }) if by_class => self.fill_string(min, max, chars, at),
            _ => {
                let allowed = &mut self.allowed;
                self.vocab.trie.walk(&self.matcher, &mut self.path, |id| allow(allowed, id));
            }
        }
        if !self.allowed.iter().any(|&a| a) {
            // No token continues the answer (a vocabulary without the bytes it needs): end it rather than write junk.
            for &s in &self.stops {
                allow(&mut self.allowed, s);
            }
        }
        &self.allowed
    }

    /// The tokens allowed inside a string that has `chars` characters, bounded by `min` and `max`, and is in state
    /// `at`: every token that stays inside and fits, and every token that closes it at a length it allows and whose
    /// bytes after the quote the grammar reads.
    fn fill_string(&mut self, min: usize, max: Option<usize>, chars: usize, at: StrAt) {
        let class = self.vocab.string_class(at);
        let room = max.map(|max| max.saturating_sub(chars));
        let fits = |need: u32| room.is_none_or(|room| need as usize <= room);
        for &(need, token) in &class.inside {
            if !fits(need) {
                break;
            }
            allow(&mut self.allowed, token);
        }
        if class.closers.is_empty() {
            return;
        }
        let mut closed = self.matcher.clone();
        closed.stack.pop();
        closed.ws_run = 0;
        let allowed = &mut self.allowed;
        class.after_close.walk(&closed, &mut self.path, |i| {
            let c = class.closers[i as usize];
            if chars + c.chars as usize >= min && fits(c.room) {
                allow(allowed, c.token);
            }
        });
    }

    /// Advance past `token`, the one drawn: a stop token changes nothing.
    pub fn accept(&mut self, token: u32) {
        if self.stops.contains(&token) {
            return;
        }
        if self.matcher.special().is_some() {
            self.matcher.take_special(token);
            return;
        }
        if let Some(until) = self.matcher.free_until() {
            if token == until {
                self.matcher.take_special(token);
            }
            return;
        }
        let vocab = self.vocab.clone();
        match vocab.bytes(token) {
            Some(bytes) => {
                self.matcher.step_all(bytes);
            }
            None => self.matcher.dead = true,
        }
    }
}

fn allow(allowed: &mut [bool], id: u32) {
    if let Some(slot) = allowed.get_mut(id as usize) {
        *slot = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn grammar(format: Value) -> Arc<Grammar> {
        Grammar::compile(&format).unwrap().unwrap().into_shared()
    }

    fn schema(schema: Value) -> Arc<Grammar> {
        grammar(json!({"type": "json_schema", "json_schema": {"name": "t", "schema": schema}}))
    }

    fn reads(g: &Arc<Grammar>, text: &str) -> bool {
        let mut m = Matcher::new(g.clone());
        m.step_all(text.as_bytes()) && m.complete()
    }

    #[test]
    fn a_schema_reads_exactly_its_instances() {
        let g = schema(json!({
            "type": "object",
            "properties": {
                "name": {"type": "string", "maxLength": 5},
                "age": {"type": "integer"},
                "tags": {"type": "array", "items": {"enum": ["a", "b", 3]}, "maxItems": 2},
                "ok": {"type": "boolean"},
                "nothing": {"type": "null"},
                "score": {"type": "number"}
            },
            "required": ["name", "ok"],
            "additionalProperties": false
        }));
        for good in [
            r#"{"name":"bo","ok":true}"#,
            r#"{ "age": -12, "name": "bö", "nothing": null, "ok": false, "score": 1.5e-3, "tags": ["a", 3] }"#,
            r#"{"name":"","ok":false,"score":0}"#,
            r#"{"name":"a\"b","ok":true}"#,
        ] {
            assert!(reads(&g, good), "{good}");
            serde_json::from_str::<Value>(good).unwrap();
        }
        for bad in [
            r#"{"ok":true}"#,                          // a required property left out
            r#"{"ok":true,"name":"x"}"#,               // out of name order
            r#"{"name":"toolong","ok":true}"#,         // past maxLength
            r#"{"name":"x","age":1.5,"ok":true}"#,     // not an integer
            r#"{"name":"x","tags":["c"],"ok":true}"#,  // not in the enum
            r#"{"name":"x","tags":["a","b","a"],"ok":true}"#, // past maxItems
            r#"{"name":"x","ok":true,"extra":1}"#,     // not a property
            r#"{"name":"x","ok":true"#,                // not closed
            r#"{"name":"x","ok":tru}"#,
            "{\"name\":\"\u{1}\",\"ok\":true}",        // an unescaped control character
        ] {
            assert!(!reads(&g, bad), "{bad}");
        }
    }

    #[test]
    fn a_json_object_answer_is_any_object() {
        let g = grammar(json!({"type": "json_object"}));
        assert!(reads(&g, r#"{"a":[1,{"b":null},"x",true],"c":{}}"#));
        assert!(reads(&g, "{}"));
        for bad in ["[]", "1", r#""s""#, "{\"a\"}", "{,}"] {
            assert!(!reads(&g, bad), "{bad}");
        }
    }

    #[test]
    fn whitespace_and_numbers_are_bounded() {
        let g = grammar(json!({"type": "json_object"}));
        assert!(reads(&g, &format!("{{{}}}", " ".repeat(MAX_WS_RUN as usize))));
        assert!(!reads(&g, &format!("{{{}}}", " ".repeat(MAX_WS_RUN as usize + 1))));
        assert!(reads(&g, &format!("{{\"a\":{ws}[1,{ws}2]{ws}}}", ws = "\n ".repeat(MAX_WS_RUN as usize / 2))), "every gap has its own run");
        for lead in [" {}", "\n{}", "\t{}"] {
            assert!(!reads(&g, lead), "whitespace before the answer: {lead:?}");
        }
        assert!(!reads(&schema(json!({"type": "integer"})), " 1"), "a scalar answer starts at once too");
        assert!(!reads(&g, "{} "), "nothing after the answer");
        let n = schema(json!({"type": "number"}));
        assert!(reads(&n, &"9".repeat(MAX_INT_DIGITS as usize)));
        assert!(!reads(&n, &"9".repeat(MAX_INT_DIGITS as usize + 1)));
        assert!(!reads(&n, "01"));
        assert!(!reads(&n, "1."));
    }

    #[test]
    fn a_hostile_schema_is_refused_by_name() {
        let deep = (0..BOUNDS.depth + 2).fold(json!({"type": "string"}), |inner, _| json!({"type": "array", "items": inner}));
        let wide: serde_json::Map<String, Value> = (0..=BOUNDS.properties).map(|i| (format!("p{i}"), json!({"type": "null"}))).collect();
        for (schema, why) in [
            (json!({"$ref": "https://example.com/s.json"}), "$ref"),
            (json!({"anyOf": [{"type": "string"}]}), "anyOf"),
            (json!({"type": ["string", "null"]}), "type list"),
            (json!({"type": "string", "pattern": "a+"}), "pattern"),
            (json!({"type": "string", "maxItems": 3}), "does not apply"),
            (json!({"type": "object", "properties": {"a": {}}, "required": ["b"]}), "not among"),
            (json!({"type": "object", "properties": {}, "additionalProperties": {"type": "string"}}), "additionalProperties"),
            (json!({"enum": (0..=BOUNDS.enum_values).collect::<Vec<_>>()}), "values"),
            (json!({"const": "x".repeat(BOUNDS.literal_bytes + 1)}), "longer"),
            (deep, "nests deeper"),
            (json!({"type": "object", "properties": wide}), "more than"),
        ] {
            let err = Grammar::compile(&json!({"type": "json_schema", "json_schema": {"name": "t", "schema": schema}})).expect_err(why);
            assert!(err.contains(why), "{why}: {err}");
        }
        assert!(Grammar::compile(&json!({"type": "xml"})).is_err());
        assert_eq!(Grammar::compile(&json!({"type": "text"})).unwrap().map(|_| ()), None);
    }

    /// A toy vocabulary: every printable ASCII byte, a few multi-byte pieces, a special token (250) and a stop (251).
    const SPECIAL: u32 = 250;
    const STOP: u32 = 251;

    fn toy_bytes(id: u32) -> Option<Vec<u8>> {
        const PIECES: [&str; 6] = ["{\"", "\":", "\",\"", "true", "null", "}\n"];
        match id {
            32..=126 => Some(vec![id as u8]),
            200..=205 => Some(PIECES[(id - 200) as usize].as_bytes().to_vec()),
            _ => None,
        }
    }

    fn toy(grammar: Arc<Grammar>) -> Constraint {
        let vocab = Arc::new(ConstraintVocab::new(256, toy_bytes));
        Constraint::new(vocab, grammar, vec![STOP])
    }

    fn allowed_ids(c: &mut Constraint) -> Vec<u32> {
        c.allowed(256).iter().enumerate().filter(|(_, &a)| a).map(|(i, _)| i as u32).collect()
    }

    /// The mask offers exactly the tokens whose bytes keep the answer valid, multi-byte ones included, the stop token
    /// only once it is whole, and a framed answer's special token where the frame names it.
    #[test]
    fn the_mask_offers_exactly_the_tokens_that_keep_the_answer_valid() {
        let mut c = toy(schema(json!({"type": "object", "properties": {"a": {"type": "boolean"}}, "required": ["a"]})));
        let first = allowed_ids(&mut c);
        assert_eq!(first, [b'{' as u32, 200], "the brace, or the brace with the key's quote: never whitespace first");
        for t in [200, b'a' as u32, 201] {
            c.accept(t);
        }
        let after_colon = allowed_ids(&mut c);
        assert!(after_colon.contains(&203) && after_colon.contains(&(b't' as u32)) && !after_colon.contains(&204), "true but not null: {after_colon:?}");
        c.accept(203);
        assert!(!allowed_ids(&mut c).contains(&STOP), "not whole yet");
        c.accept(b'}' as u32);
        assert!(c.complete());
        assert_eq!(allowed_ids(&mut c), [STOP], "only the stop token once whole");

        let mut c = toy(grammar(json!({"type": "json_object"})));
        c.accept(b'{' as u32);
        for _ in 0..MAX_WS_RUN {
            assert!(allowed_ids(&mut c).contains(&(b' ' as u32)), "whitespace inside the run bound");
            c.accept(b' ' as u32);
        }
        let past_run = allowed_ids(&mut c);
        assert!(past_run.contains(&(b'}' as u32)) && past_run.contains(&(b'"' as u32)), "{past_run:?}");
        assert!(!past_run.iter().any(|&t| toy_bytes(t).is_some_and(|b| is_ws(b[0]))), "past the run, no whitespace: {past_run:?}");

        let framed = Grammar::framed(vec![Frame::Special(SPECIAL), Frame::Bytes(b"{\"x\": ".to_vec()), Frame::Schema(json!({"enum": [1, 2]}), "x".into()), Frame::Bytes(b"}".to_vec()), Frame::Special(SPECIAL)]).unwrap().into_shared();
        let mut c = toy(framed);
        assert_eq!(allowed_ids(&mut c), [SPECIAL], "the frame opens with its special token");
        c.accept(SPECIAL);
        for b in b"{\"x\": 2}" {
            assert!(allowed_ids(&mut c).contains(&(*b as u32)), "{}", *b as char);
            c.accept(*b as u32);
        }
        assert_eq!(allowed_ids(&mut c), [SPECIAL], "and closes with it");
        c.accept(SPECIAL);
        assert_eq!(allowed_ids(&mut c), [STOP]);

        // An answer enclosed in markers: the opening special token, the answer, the closing bytes, then the stop.
        let enclosed = schema(json!({"enum": [1, 2]})).as_ref().clone().enclosed(Frame::Special(SPECIAL), Frame::Bytes(b"!".to_vec())).unwrap().into_shared();
        let mut c = toy(enclosed);
        assert_eq!(allowed_ids(&mut c), [SPECIAL], "the answer is entered through its opening marker");
        c.accept(SPECIAL);
        assert!(!allowed_ids(&mut c).contains(&STOP), "an empty answer is not whole");
        c.accept(b'2' as u32);
        assert_eq!(allowed_ids(&mut c), [b'!' as u32], "the closing marker follows the answer");
        c.accept(b'!' as u32);
        assert_eq!(allowed_ids(&mut c), [STOP]);
        assert!(Grammar::compile(&json!({"type": "json_object"})).unwrap().unwrap().enclosed(Frame::Object(vec![]), Frame::Special(SPECIAL)).is_err(), "only markers enclose");

        // Thinking first: any text, then the closing token, then the answer.
        let thinking = Grammar::compile(&json!({"type": "json_object"})).unwrap().unwrap().after_free_text(SPECIAL).into_shared();
        let mut c = toy(thinking);
        let free = allowed_ids(&mut c);
        assert!(free.contains(&(b'x' as u32)) && free.contains(&SPECIAL) && !free.contains(&STOP), "{free:?}");
        c.accept(b'}' as u32);
        assert!(allowed_ids(&mut c).contains(&(b'x' as u32)), "a brace in the thought is text");
        c.accept(SPECIAL);
        assert!(!allowed_ids(&mut c).contains(&(b'x' as u32)), "after it, the answer's grammar");
        for b in b"\n{}" {
            c.accept(*b as u32);
        }
        assert_eq!(allowed_ids(&mut c), [STOP]);
    }

    /// The mask inside a string (looked up by the string's state) offers exactly what a walk of the whole trie offers,
    /// on a vocabulary of pieces that open, escape, close and leave strings mid-token and split multi-byte characters.
    #[test]
    fn the_string_interior_mask_equals_a_walk_of_the_whole_trie() {
        const BYTES: &[u8] = b"\"\\u0a9F ,:}{[]1nt\x01\xc3\xa4\xe2\x82\xac\xf0\x9f\x98\x80\xed\xa0\xff";
        let mut rng = crate::rng::Lcg::new(11);
        let mut pick = |n: usize| ((rng.unit() * n as f32) as usize).min(n - 1);
        let mut pieces: Vec<Vec<u8>> = (0x20u8..0x7f).map(|b| vec![b]).collect();
        pieces.extend(["ä", "€", "😀", "\\\"", "\\u00e4"].map(|s| s.as_bytes().to_vec()));
        for _ in 0..3000 {
            let len = 1 + pick(6);
            pieces.push((0..len).map(|_| BYTES[pick(BYTES.len())]).collect());
        }
        let (special, stop) = (pieces.len() as u32, pieces.len() as u32 + 1);
        let row = pieces.len() + 2;
        let vocab = Arc::new(ConstraintVocab::new(row, |id| pieces.get(id as usize).cloned()));
        let grammars = [
            schema(json!({"type": "object", "properties": {"a": {"type": "string", "minLength": 2, "maxLength": 5}, "b": {"enum": ["x\"y", 1]}, "c": {"type": "array", "items": {"type": "string", "maxLength": 3}, "maxItems": 3}}, "required": ["a", "c"]})),
            grammar(json!({"type": "json_object"})),
            schema(json!({"type": "string", "minLength": 1})),
            Grammar::framed(vec![Frame::Special(special), Frame::Object(vec![("q".into(), json!({"type": "string", "maxLength": 4}))]), Frame::Special(special)]).unwrap().into_shared(),
        ];
        let mut strings_seen = 0;
        for g in grammars {
            for _ in 0..40 {
                let mut c = Constraint::new(vocab.clone(), g.clone(), vec![stop]);
                for _ in 0..60 {
                    strings_seen += usize::from(matches!(c.matcher.stack.last(), Some(Frm::Str { .. })));
                    let walked = c.fill(row, false).to_vec();
                    let looked_up = c.allowed(row).to_vec();
                    assert_eq!(looked_up, walked, "at {:?}", c.matcher.stack);
                    let ids: Vec<u32> = looked_up.iter().enumerate().filter(|(_, &a)| a).map(|(i, _)| i as u32).collect();
                    let next = ids[pick(ids.len())];
                    if next == stop {
                        break;
                    }
                    c.accept(next);
                }
            }
        }
        assert!(strings_seen > 200, "the walks spent {strings_seen} steps inside strings");
    }

    /// The same on Qwen3's 151k-token vocabulary, whose byte-level pieces split characters and carry quotes.
    #[test]
    #[ignore = "needs Qwen/Qwen3-8B's tokenizer in the model store"]
    fn the_string_interior_mask_equals_a_walk_on_a_real_vocabulary() {
        let Some(dir) = brain_testutil::stored_model("Qwen/Qwen3-8B") else { return };
        let tok = crate::qwen_tokenizer::QwenBpe::from_file(dir.join("tokenizer.json").to_str().expect("utf-8 path")).expect("tokenizer");
        let row = crate::tokenizer::Tokenizer::vocab_size(&tok);
        let stop = tok.special_id("<|im_end|>").expect("Qwen3 end of turn");
        let g = schema(json!({"type": "object", "properties": {"k": {"type": "string", "maxLength": 40}, "v": {"type": "array", "items": {"type": "string"}, "maxItems": 3}}, "required": ["k", "v"]}));
        let mut rng = crate::rng::Lcg::new(5);
        for _ in 0..3 {
            let mut c = Constraint::new(tok.constraint_vocab(), g.clone(), vec![stop]);
            for _ in 0..60 {
                let walked = c.fill(row, false).to_vec();
                let looked_up = c.allowed(row).to_vec();
                assert_eq!(looked_up, walked, "at {:?}", c.matcher.stack);
                let ids: Vec<u32> = looked_up.iter().enumerate().filter(|(_, &a)| a).map(|(i, _)| i as u32).collect();
                let next = ids[((rng.unit() * ids.len() as f32) as usize).min(ids.len() - 1)];
                if next == stop {
                    break;
                }
                c.accept(next);
            }
        }
    }

    /// Drawing uniformly among the allowed tokens at every step always ends in an answer that parses and validates,
    /// for a schema whose every part is bounded.
    #[test]
    fn any_walk_the_mask_allows_ends_in_a_valid_answer() {
        let g = schema(json!({
            "type": "object",
            "properties": {"kind": {"enum": ["a", "b"]}, "n": {"type": "integer"}, "s": {"type": "string", "maxLength": 4}, "xs": {"type": "array", "items": {"type": "boolean"}, "maxItems": 3}},
            "required": ["kind", "xs"]
        }));
        let mut rng = crate::rng::Lcg::new(7);
        for _ in 0..200 {
            let mut c = toy(g.clone());
            let mut out = Vec::new();
            for _ in 0..400 {
                let ids = allowed_ids(&mut c);
                let pick = ids[((rng.unit() * ids.len() as f32) as usize).min(ids.len() - 1)];
                if pick == STOP {
                    break;
                }
                out.extend(toy_bytes(pick).unwrap());
                c.accept(pick);
            }
            assert!(c.complete(), "{}", String::from_utf8_lossy(&out));
            let v: Value = serde_json::from_slice(&out).unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&out)));
            assert!(matches!(v["kind"].as_str(), Some("a" | "b")) && v["xs"].as_array().is_some_and(|a| a.len() <= 3), "{v}");
            assert!(v.get("s").is_none_or(|s| s.as_str().is_some_and(|s| s.chars().count() <= 4)), "{v}");
        }
    }
}
