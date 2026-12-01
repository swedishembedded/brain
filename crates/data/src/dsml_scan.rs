// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Reading a DSML reply: the wire form DeepSeek V4.1 writes an assistant turn in.
//!
//! ```text
//! [reasoning</think>]content
//!
//! <｜DSML｜ calls>
//! <｜DSML｜ invoke name="NAME">
//! <｜DSML｜ parameter name="KEY" string="true|false">VALUE</｜DSML｜ parameter>
//! </｜DSML｜ invoke>
//! </｜DSML｜ calls>[<｜end▁of▁sentence｜>]
//! ```
//!
//! The reasoning part is present when the prompt opened the think block (it ends with `<think>`); the calls block
//! starts with a blank line and is the last thing in the reply. A `string="true"` value is the raw string, any other is
//! JSON written as is. The tag names carry a leading space (`｜DSML｜` is one token, ` calls`, ` invoke` and
//! ` parameter` follow it); the V4 spelling without it is not this grammar.
//!
//! The grammar is the one the release's reference parser (`parse_message_from_completion_text` in
//! `encoding/encoding.py`, DeepSeek, MIT) accepts, read step for step: a block is parsed in the order that parser
//! reads it (`>\n` between tags, a call header `\s*name="..">\n`, a parameter
//! ` name=".." string="true|false">..<`, duplicate parameter names refused), and a call's arguments are the JSON object
//! it builds (`{"KEY": VALUE, ...}`, `json.dumps` spacing, a string value escaped, any other copied verbatim).
//!
//! Unlike that parser this reader never fails: what does not read as a clean reply is kept and reported as a
//! [`ScanAnomaly`]. A block that breaks the grammar is visible content and no call in it runs; a generation cut inside
//! a block likewise ([`ScanAnomaly::UnfinishedCallBlock`]; the reference accepts a block cut right after a complete
//! call header or parameter line, which this reader does not); text after the block or after the end-of-sentence
//! token is content ([`ScanAnomaly::TextAfterEnd`]). Calls are reported only once their whole block has closed, so a
//! block is run whole or not at all. Chunking never changes the result.
//!
//! [`DsmlScanner`] is the push parser; [`crate::qwen_chat::ChatScanner`] wraps it under
//! [`crate::qwen_chat::TemplateFlavor::Dsml`], so one scanner type serves every wire form.

use crate::message_scan::{held_back, Piece};
use crate::pyjson;
use crate::qwen_chat::ScanAnomaly;

/// Ends the reply.
pub const END_OF_SENTENCE: &str = "<｜end▁of▁sentence｜>";
/// Ends the reasoning.
pub const THINK_END: &str = "</think>";
/// Opens the calls block (its `>` follows).
pub const CALLS_START: &str = "\n\n<｜DSML｜ calls";
/// Closes the calls block.
pub const CALLS_CLOSE: &str = "</｜DSML｜ calls>";
/// Opens one call (` name="..">` follows).
pub const INVOKE_OPEN: &str = "<｜DSML｜ invoke";
/// Closes one call (its `>` follows).
pub const INVOKE_CLOSE: &str = "</｜DSML｜ invoke";
/// Opens one parameter.
pub const PARAM_OPEN: &str = "<｜DSML｜ parameter";
/// Ends one parameter's value (after the value's `<`; `>` follows).
pub const PARAM_END: &str = "/｜DSML｜ parameter";
/// The separator the grammar writes after every tag.
const SEP: &str = ">\n";

/// One call of a block: the name as written (`ns::name` when namespaced) and the arguments object.
#[derive(Clone, Debug, PartialEq)]
pub struct DsmlCall {
    pub name: String,
    /// `(key, value, the value is a raw string)` in written order.
    pub params: Vec<(String, String, bool)>,
}

impl DsmlCall {
    /// The arguments as the reference parser writes them: `{"k": v, ...}` with `json.dumps` spacing, a string
    /// value escaped, any other copied verbatim (so not necessarily valid JSON: see [`Self::arguments_are_json`]).
    pub fn arguments(&self) -> String {
        let mut out = String::from("{");
        for (i, (key, value, is_string)) in self.params.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            pyjson::write_str(key, &mut out);
            out.push_str(": ");
            if *is_string {
                pyjson::write_str(value, &mut out);
            } else {
                out.push_str(value);
            }
        }
        out.push('}');
        out
    }

    /// Whether every `string="false"` value is JSON, so [`Self::arguments`] is a JSON object.
    pub fn arguments_are_json(&self) -> bool {
        self.params.iter().all(|(_, value, is_string)| *is_string || pyjson::parse_python(value).is_ok())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum BlockAt {
    /// After `calls` or a call's `</｜DSML｜ invoke`: `>\n` then the next call or the block's close.
    Between,
    /// After `<｜DSML｜ invoke`: the call header up to the first parameter or the call's close.
    Header,
    /// After `<｜DSML｜ parameter`: the parameter up to its end tag.
    Param,
    /// After a parameter's end tag: `>\n` then the next parameter or the call's close.
    AfterParam,
}

/// How far a block has been read.
enum BlockStep {
    NeedMore,
    Invalid,
    /// The block closed after this many bytes of its text.
    Done(usize),
}

/// The calls block being read: its text after [`CALLS_START`] and the reading position in it.
#[derive(Debug)]
struct Block {
    at: BlockAt,
    pos: usize,
    /// Where the search for the current state's closing tag resumes: nothing before it starts one.
    searched: usize,
    calls: Vec<DsmlCall>,
    current: Option<DsmlCall>,
}

impl Block {
    fn new() -> Block {
        Block { at: BlockAt::Between, pos: 0, searched: 0, calls: Vec::new(), current: None }
    }

    /// Read `text` (the block so far) as far as it goes.
    fn advance(&mut self, text: &str) -> BlockStep {
        loop {
            match self.at {
                BlockAt::Between | BlockAt::AfterParam => {
                    let rest = &text[self.pos..];
                    let (next, close) = if self.at == BlockAt::Between { (INVOKE_OPEN, CALLS_CLOSE) } else { (PARAM_OPEN, INVOKE_CLOSE) };
                    let open = [SEP, next].concat();
                    let end = [SEP, close].concat();
                    if rest.starts_with(&open) {
                        self.pos += open.len();
                        self.at = if self.at == BlockAt::Between { BlockAt::Header } else { BlockAt::Param };
                        self.searched = self.pos;
                    } else if rest.starts_with(&end) {
                        self.pos += end.len();
                        if self.at == BlockAt::Between {
                            return BlockStep::Done(self.pos);
                        }
                        self.calls.extend(self.current.take());
                        self.at = BlockAt::Between;
                    } else if open.starts_with(rest) || end.starts_with(rest) {
                        return BlockStep::NeedMore;
                    } else {
                        return BlockStep::Invalid;
                    }
                }
                BlockAt::Header => {
                    let Some((found, tag)) = self.find(text, &[PARAM_OPEN, INVOKE_CLOSE]) else { return BlockStep::NeedMore };
                    let Some(name) = call_name(&text[self.pos..found]) else { return BlockStep::Invalid };
                    self.current = Some(DsmlCall { name: name.to_string(), params: Vec::new() });
                    self.pos = found + tag.len();
                    self.searched = self.pos;
                    if tag == PARAM_OPEN {
                        self.at = BlockAt::Param;
                    } else {
                        self.calls.extend(self.current.take());
                        self.at = BlockAt::Between;
                    }
                }
                BlockAt::Param => {
                    let Some((found, tag)) = self.find(text, &[PARAM_END]) else { return BlockStep::NeedMore };
                    let Some((key, value, is_string)) = parameter(&text[self.pos..found]) else { return BlockStep::Invalid };
                    let call = self.current.as_mut().expect("a parameter is read inside a call");
                    if call.params.iter().any(|(k, _, _)| k == key) {
                        return BlockStep::Invalid;
                    }
                    call.params.push((key.to_string(), value.to_string(), is_string));
                    self.pos = found + tag.len();
                    self.at = BlockAt::AfterParam;
                }
            }
        }
    }

    /// The earliest of `tags` in `text` from the reading position, searching only what was not searched before.
    fn find(&mut self, text: &str, tags: &[&'static str]) -> Option<(usize, &'static str)> {
        let mut from = self.searched.max(self.pos);
        while !text.is_char_boundary(from) {
            from -= 1;
        }
        let found = tags.iter().filter_map(|t| text[from..].find(t).map(|at| (from + at, *t))).min_by_key(|(at, _)| *at);
        if found.is_none() {
            // A tag may yet complete over the last bytes; everything before them holds none.
            let longest = tags.iter().map(|t| t.len()).max().unwrap_or(1) - 1;
            self.searched = text.len().saturating_sub(longest).max(self.pos);
        }
        found
    }
}

/// Python's `str.isspace` (the `\s` of a `str` regex).
fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// The name in a call header, `^\s*name="(.*?)">\n$` in Python's reading (`$` also matches before a final newline,
/// which is what an empty parameter list writes: `">\n\n`).
fn call_name(header: &str) -> Option<&str> {
    let body = header.trim_start_matches(is_py_space).strip_prefix("name=\"")?;
    body.strip_suffix("\">\n\n").or_else(|| body.strip_suffix("\">\n"))
}

/// A parameter, `^ name="(.*?)" string="(true|false)">(.*?)<$`: the key (up to the first flag that follows it), the
/// value and whether it is a raw string.
fn parameter(text: &str) -> Option<(&str, &str, bool)> {
    let body = text.strip_prefix(" name=\"")?;
    let flag = |f: &str| body.find(f).map(|at| (at, f.len(), f.contains("true")));
    let (at, len, is_string) = [flag("\" string=\"true\">"), flag("\" string=\"false\">")].into_iter().flatten().min_by_key(|(at, _, _)| *at)?;
    let rest = &body[at + len..];
    let value = rest.strip_suffix('<').or_else(|| rest.strip_suffix("<\n"))?;
    Some((&body[..at], value, is_string))
}

#[derive(Debug)]
enum State {
    Think,
    Content,
    Block(Block),
    /// The block closed: only the end-of-sentence token may follow.
    AfterBlock,
    /// The reply ended (end-of-sentence, or text after the block).
    Ended,
}

/// The push parser for a DSML reply (module doc).
#[derive(Debug)]
pub struct DsmlScanner {
    state: State,
    /// Text not yet resolved.
    pending: String,
    /// Where `pending` starts in the generated text.
    consumed: usize,
    /// The last bytes of the reasoning so far, to find a calls opener split over two pieces.
    reasoning_tail: String,
    saw_end_of_sentence: bool,
    saw_block: bool,
    after_end_noted: bool,
}

impl DsmlScanner {
    /// `thinking_open`: the prompt ended with `<think>`, so the reply starts with reasoning.
    pub fn new(thinking_open: bool) -> DsmlScanner {
        DsmlScanner {
            state: if thinking_open { State::Think } else { State::Content },
            pending: String::new(),
            consumed: 0,
            reasoning_tail: String::new(),
            saw_end_of_sentence: false,
            saw_block: false,
            after_end_noted: false,
        }
    }

    /// Whether the reply's end-of-sentence token was read.
    pub fn saw_end_of_sentence(&self) -> bool {
        self.saw_end_of_sentence
    }

    /// Whether a complete calls block was read (it may hold no call).
    pub fn saw_block(&self) -> bool {
        self.saw_block
    }

    pub fn push(&mut self, delta: &str, out: &mut Vec<Piece>) {
        self.pending.push_str(delta);
        while self.step(out) {}
    }

    /// End of generation: whatever is withheld is resolved, and an unfinished reasoning or block is reported.
    pub fn finish(&mut self, out: &mut Vec<Piece>) {
        match std::mem::replace(&mut self.state, State::Ended) {
            State::Think => {
                let len = self.pending.len();
                self.reasoning(len, out);
                out.push(Piece::Anomaly(ScanAnomaly::EndedInsideThink));
            }
            State::Content | State::Ended => {
                let len = self.pending.len();
                self.content(len, out);
            }
            State::Block(_) => {
                out.push(Piece::Anomaly(ScanAnomaly::UnfinishedCallBlock));
                let text = format!("{CALLS_START}{}", self.take(self.pending.len()));
                out.push(Piece::Content(text));
            }
            State::AfterBlock => {
                if !self.pending.is_empty() {
                    self.note_after_end(out);
                    let len = self.pending.len();
                    self.content(len, out);
                }
            }
        }
    }

    fn take(&mut self, len: usize) -> String {
        self.consumed += len;
        self.pending.drain(..len).collect()
    }

    fn reasoning(&mut self, len: usize, out: &mut Vec<Piece>) {
        if len == 0 {
            return;
        }
        let at = self.consumed;
        let text = self.take(len);
        let probe = format!("{}{text}", self.reasoning_tail);
        if probe.contains(CALLS_START) {
            out.push(Piece::Anomaly(ScanAnomaly::ToolCallInsideThink));
        }
        let mut cut = probe.len().saturating_sub(CALLS_START.len() - 1);
        while !probe.is_char_boundary(cut) {
            cut += 1;
        }
        self.reasoning_tail = probe[cut..].to_string();
        out.push(Piece::Reasoning { text, at });
    }

    fn content(&mut self, len: usize, out: &mut Vec<Piece>) {
        if len > 0 {
            let text = self.take(len);
            out.push(Piece::Content(text));
        }
    }

    fn note_after_end(&mut self, out: &mut Vec<Piece>) {
        if !self.after_end_noted {
            self.after_end_noted = true;
            out.push(Piece::Anomaly(ScanAnomaly::TextAfterEnd));
        }
    }

    /// One resolution step; `false` when `pending` needs more input.
    fn step(&mut self, out: &mut Vec<Piece>) -> bool {
        match &mut self.state {
            State::Think => {
                let end = [THINK_END, END_OF_SENTENCE].iter().filter_map(|m| self.pending.find(m).map(|at| (at, *m))).min_by_key(|(at, _)| *at);
                let Some((at, marker)) = end else {
                    let safe = self.pending.len() - held_back(&self.pending, &[THINK_END, END_OF_SENTENCE]);
                    self.reasoning(safe, out);
                    return false;
                };
                self.reasoning(at, out);
                self.take(marker.len());
                if marker == THINK_END {
                    self.state = State::Content;
                } else {
                    out.push(Piece::Anomaly(ScanAnomaly::EndedInsideThink));
                    self.saw_end_of_sentence = true;
                    self.state = State::Ended;
                }
                true
            }
            State::Content => {
                let end = [CALLS_START, END_OF_SENTENCE].iter().filter_map(|m| self.pending.find(m).map(|at| (at, *m))).min_by_key(|(at, _)| *at);
                let Some((at, marker)) = end else {
                    let safe = self.pending.len() - held_back(&self.pending, &[CALLS_START, END_OF_SENTENCE]);
                    self.content(safe, out);
                    return false;
                };
                self.content(at, out);
                self.take(marker.len());
                if marker == CALLS_START {
                    self.state = State::Block(Block::new());
                } else {
                    self.saw_end_of_sentence = true;
                    self.state = State::Ended;
                }
                true
            }
            State::Block(block) => match block.advance(&self.pending) {
                BlockStep::NeedMore => false,
                BlockStep::Invalid => {
                    // Not a block: its opener is text, and what follows it is read as content again.
                    out.push(Piece::Anomaly(ScanAnomaly::InvalidToolCallHeader));
                    out.push(Piece::Content(CALLS_START.to_string()));
                    self.state = State::Content;
                    true
                }
                BlockStep::Done(len) => {
                    let calls = std::mem::take(&mut block.calls);
                    self.take(len);
                    for call in calls {
                        if !call.arguments_are_json() {
                            out.push(Piece::Anomaly(ScanAnomaly::UnparsedArgumentValue));
                        }
                        out.push(Piece::Call { arguments: call.arguments(), name: call.name });
                    }
                    self.saw_block = true;
                    self.state = State::AfterBlock;
                    true
                }
            },
            State::AfterBlock => {
                if self.pending.starts_with(END_OF_SENTENCE) {
                    self.take(END_OF_SENTENCE.len());
                    self.saw_end_of_sentence = true;
                    self.state = State::Ended;
                    return true;
                }
                if self.pending.is_empty() || END_OF_SENTENCE.starts_with(self.pending.as_str()) {
                    return false;
                }
                self.state = State::Ended;
                true
            }
            State::Ended => {
                if !self.pending.is_empty() {
                    self.note_after_end(out);
                    let len = self.pending.len();
                    self.content(len, out);
                }
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan(text: &str, thinking: bool, chunk: usize) -> (String, String, Vec<(String, String)>, Vec<ScanAnomaly>) {
        let mut scanner = DsmlScanner::new(thinking);
        let mut pieces = Vec::new();
        let mut at = 0;
        while at < text.len() {
            let mut end = (at + chunk).min(text.len());
            while !text.is_char_boundary(end) {
                end += 1;
            }
            scanner.push(&text[at..end], &mut pieces);
            at = end;
        }
        scanner.finish(&mut pieces);
        let (mut content, mut reasoning, mut calls, mut anomalies) = (String::new(), String::new(), Vec::new(), Vec::new());
        for p in pieces {
            match p {
                Piece::Content(t) => content.push_str(&t),
                Piece::Reasoning { text, .. } => reasoning.push_str(&text),
                Piece::Call { name, arguments } => calls.push((name, arguments)),
                Piece::Anomaly(a) if !anomalies.contains(&a) => anomalies.push(a),
                Piece::Anomaly(_) => {}
            }
        }
        (content, reasoning, calls, anomalies)
    }

    const BLOCK: &str = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"query\" string=\"true\">va\"lue</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"limit\" string=\"false\">2</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"ns::none\">\n\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";

    #[test]
    fn a_reply_reads_the_same_however_it_is_chunked() {
        let text = format!(" r </think>summary{BLOCK}<｜end▁of▁sentence｜>");
        let whole = scan(&text, true, text.len());
        assert_eq!(whole.0, "summary");
        assert_eq!(whole.1, " r ");
        assert_eq!(whole.2, vec![("lookup".into(), r#"{"query": "va\"lue", "limit": 2}"#.into()), ("ns::none".into(), "{}".into())]);
        assert!(whole.3.is_empty(), "{:?}", whole.3);
        for chunk in [1, 2, 3, 5, 8, 13] {
            assert_eq!(scan(&text, true, chunk), whole, "chunk {chunk}");
        }
    }

    #[test]
    fn malformed_blocks_stay_visible_and_flagged() {
        let bad = BLOCK.replace("string=\"false\"", "string=\"no\"");
        let r = scan(&format!("x{bad}"), false, 4);
        assert_eq!((r.0, r.2.len(), r.3), (format!("x{bad}"), 0, vec![ScanAnomaly::InvalidToolCallHeader]));
        let cut: String = BLOCK.chars().take(BLOCK.chars().count() - 20).collect();
        let r = scan(&cut, false, 7);
        assert_eq!((r.0, r.2.len(), r.3), (cut, 0, vec![ScanAnomaly::UnfinishedCallBlock]));
        let r = scan(&format!("{BLOCK}tail"), false, 3);
        assert_eq!((r.0.as_str(), r.2.len(), r.3), ("tail", 2, vec![ScanAnomaly::TextAfterEnd]));
        let r = scan("half a thought", true, 2);
        assert_eq!((r.1.as_str(), r.3), ("half a thought", vec![ScanAnomaly::EndedInsideThink]));
        let r = scan(&format!("plan{BLOCK}</think>a"), true, 1);
        assert!(r.3.contains(&ScanAnomaly::ToolCallInsideThink) && r.2.is_empty(), "{:?}", r.3);
        let r = scan(&BLOCK.replace(">2<", ">two<"), false, 6);
        assert_eq!((r.2.len(), r.3), (2, vec![ScanAnomaly::UnparsedArgumentValue]));
    }

    /// A value may hold the block's closing tag: the block ends where the grammar says, not at the first lookalike.
    #[test]
    fn a_closing_tag_inside_a_value_is_value() {
        let text = BLOCK.replace(">va\"lue<", "></｜DSML｜ calls> x<");
        let r = scan(&text, false, 5);
        assert_eq!(r.2[0].1, r#"{"query": "</｜DSML｜ calls> x", "limit": 2}"#);
        assert!(r.3.is_empty());
    }
}
