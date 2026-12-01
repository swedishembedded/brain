// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! JSON as Python's `json` module reads and writes it, with object key order kept.
//!
//! Chat templates and prompt encoders serialize client data (tool schemas, call arguments, a response format) with
//! `json.dumps(x, ensure_ascii=False)`: `", "` between items, `": "` after keys, insertion order, non-ASCII written
//! through. `serde_json::Value` cannot reproduce that: the workspace builds `serde_json` without `preserve_order`, so
//! its maps sort their keys. [`Node`] is an ordered tree instead, and it is read two ways:
//!
//! * [`parse`] keeps every number's lexeme as written (`1.0` stays `1.0`, `1e5` stays `1e5`): the echo of a schema
//!   whose numbers the template never re-reads;
//! * [`parse_python`] is `json.loads`: strict number and string grammar (no leading zeros, no raw control characters
//!   in strings), `NaN`/`Infinity`/`-Infinity` accepted, integers and floats re-spelled as Python prints them
//!   (`1e5` -> `100000.0`, `-0` -> `0`, `2.50` -> `2.5`), and a repeated key keeps its first position with its last
//!   value, as a `dict` built from the pairs does.
//!
//! Both refuse nesting deeper than [`MAX_DEPTH`]: the input is a client's, and the parser recurses.

/// Deepest nesting of arrays and objects either reader accepts.
pub const MAX_DEPTH: usize = 512;

/// An order-preserving JSON tree. A number holds the text it is written as.
#[derive(Clone, Debug, PartialEq)]
pub enum Node {
    Obj(Vec<(String, Node)>),
    Arr(Vec<Node>),
    Str(String),
    Num(String),
    Bool(bool),
    Null,
}

impl Node {
    /// Python's truth value of the value `json.loads` returns: `None`, `False`, zero, `""`, `[]` and `{}` are false.
    pub fn is_truthy(&self) -> bool {
        match self {
            Node::Null => false,
            Node::Bool(b) => *b,
            Node::Num(n) => n.parse::<f64>().ok().is_none_or(|v| v != 0.0),
            Node::Str(s) => !s.is_empty(),
            Node::Arr(items) => !items.is_empty(),
            Node::Obj(fields) => !fields.is_empty(),
        }
    }

    /// The value under `key` when this is an object.
    pub fn get(&self, key: &str) -> Option<&Node> {
        match self {
            Node::Obj(fields) => fields.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// The string, when this is one.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Node::Str(s) => Some(s),
            _ => None,
        }
    }

    /// `d[key] = value` on a Python dict: an existing key keeps its position, a new one goes last. No-op on a
    /// non-object.
    pub fn set(&mut self, key: &str, value: Node) {
        if let Node::Obj(fields) = self {
            match fields.iter_mut().find(|(k, _)| k == key) {
                Some((_, v)) => *v = value,
                None => fields.push((key.to_string(), value)),
            }
        }
    }

    /// `d.pop(key, None)` on a Python dict.
    pub fn remove(&mut self, key: &str) -> Option<Node> {
        match self {
            Node::Obj(fields) => fields.iter().position(|(k, _)| k == key).map(|at| fields.remove(at).1),
            _ => None,
        }
    }
}

/// Re-serialize raw JSON text the way Python's `json.dumps(x, ensure_ascii=False)` prints `x = json.loads(raw)`,
/// number lexemes kept as written ([`parse`]).
pub fn dumps(raw: &str) -> Result<String, String> {
    let node = parse(raw)?;
    Ok(to_string(&node))
}

/// `json.dumps(node, ensure_ascii=False)`.
pub fn to_string(node: &Node) -> String {
    let mut out = String::new();
    write_node(node, &mut out);
    out
}

/// Append `json.dumps(node, ensure_ascii=False)`.
pub fn write_node(n: &Node, out: &mut String) {
    match n {
        Node::Null => out.push_str("null"),
        Node::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Node::Num(s) => out.push_str(s),
        Node::Str(s) => write_str(s, out),
        Node::Arr(items) => {
            out.push('[');
            for (i, it) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_node(it, out);
            }
            out.push(']');
        }
        Node::Obj(fields) => {
            out.push('{');
            for (i, (k, v)) in fields.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_str(k, out);
                out.push_str(": ");
                write_node(v, out);
            }
            out.push('}');
        }
    }
}

/// Append a string as `json.dumps(s, ensure_ascii=False)` writes it: `\`, `"` and the six named control escapes in
/// their short form, every other character below U+0020 as `\u00xx`, everything else (all non-ASCII included)
/// literally.
pub fn write_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// A float as `json.dumps` writes it: Python's shortest `repr` (`1.0`, `2.5`, `1e-05`, `1e+16`), with
/// `NaN` and `Infinity` for the values JSON proper cannot hold.
pub fn py_float_json(f: f64) -> String {
    if f.is_nan() {
        return "NaN".to_string();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }
    let sign = if f.is_sign_negative() { "-" } else { "" };
    if f == 0.0 {
        return format!("{sign}0.0");
    }
    // `{:e}` yields the shortest digits that round-trip, as `d.ddde<exp>`.
    let scientific = format!("{:e}", f.abs());
    let (mantissa, exponent) = scientific.split_once('e').expect("`{:e}` of a finite float has an exponent");
    let exponent: i32 = exponent.parse().expect("`{:e}` writes an integer exponent");
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let body = if (-4..16).contains(&exponent) {
        if exponent >= 0 {
            let whole = exponent as usize + 1;
            let padded = format!("{digits:0<whole$}");
            let (int, frac) = padded.split_at(whole);
            format!("{int}.{}", if frac.is_empty() { "0" } else { frac })
        } else {
            format!("0.{}{digits}", "0".repeat((-exponent - 1) as usize))
        }
    } else {
        let (first, rest) = digits.split_at(1);
        let mantissa = if rest.is_empty() { first.to_string() } else { format!("{first}.{rest}") };
        format!("{mantissa}e{}{:02}", if exponent < 0 { '-' } else { '+' }, exponent.abs())
    };
    format!("{sign}{body}")
}

/// Parse JSON text, number lexemes kept as written. Lenient where the Qwen renderer always was (a raw control
/// character in a string, a leading zero); see [`parse_python`] for `json.loads`.
pub fn parse(raw: &str) -> Result<Node, String> {
    Reader::new(raw, false).document()
}

/// Parse JSON text as Python's `json.loads` does (module doc): the tree prints back as `json.dumps` would.
pub fn parse_python(raw: &str) -> Result<Node, String> {
    Reader::new(raw, true).document()
}

struct Reader {
    c: Vec<char>,
    i: usize,
    python: bool,
}

impl Reader {
    fn new(raw: &str, python: bool) -> Reader {
        Reader { c: raw.chars().collect(), i: 0, python }
    }

    fn document(mut self) -> Result<Node, String> {
        self.skip_ws();
        let v = self.value(0)?;
        self.skip_ws();
        if self.i != self.c.len() {
            return Err(format!("trailing data at char {}", self.i));
        }
        Ok(v)
    }

    fn peek(&self) -> Option<char> {
        self.c.get(self.i).copied()
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(' ' | '\t' | '\n' | '\r')) {
            self.i += 1;
        }
    }

    fn literal(&mut self, word: &str) -> bool {
        let w: Vec<char> = word.chars().collect();
        if self.c[self.i..].starts_with(&w) {
            self.i += w.len();
            true
        } else {
            false
        }
    }

    fn value(&mut self, depth: usize) -> Result<Node, String> {
        self.skip_ws();
        match self.peek() {
            Some('{') | Some('[') if depth >= MAX_DEPTH => Err(format!("nesting deeper than {MAX_DEPTH} at char {}", self.i)),
            Some('{') => self.object(depth + 1),
            Some('[') => self.array(depth + 1),
            Some('"') => Ok(Node::Str(self.string()?)),
            Some('t') if self.literal("true") => Ok(Node::Bool(true)),
            Some('f') if self.literal("false") => Ok(Node::Bool(false)),
            Some('n') if self.literal("null") => Ok(Node::Null),
            Some('N') if self.python && self.literal("NaN") => Ok(Node::Num("NaN".into())),
            Some('I') if self.python && self.literal("Infinity") => Ok(Node::Num("Infinity".into())),
            Some('-') if self.python && self.c[self.i..].starts_with(&['-', 'I']) => {
                self.i += 1;
                if self.literal("Infinity") {
                    Ok(Node::Num("-Infinity".into()))
                } else {
                    Err(format!("invalid literal at char {}", self.i))
                }
            }
            Some(ch) if ch == '-' || ch.is_ascii_digit() => self.number(),
            other => Err(format!("unexpected {other:?} at char {}", self.i)),
        }
    }

    fn object(&mut self, depth: usize) -> Result<Node, String> {
        self.i += 1; // '{'
        let mut fields: Vec<(String, Node)> = Vec::new();
        self.skip_ws();
        if self.peek() == Some('}') {
            self.i += 1;
            return Ok(Node::Obj(fields));
        }
        loop {
            self.skip_ws();
            let key = self.string()?;
            self.skip_ws();
            if self.peek() != Some(':') {
                return Err(format!("expected ':' at char {}", self.i));
            }
            self.i += 1;
            let v = self.value(depth)?;
            match fields.iter_mut().find(|(k, _)| *k == key).filter(|_| self.python) {
                Some((_, old)) => *old = v,
                None => fields.push((key, v)),
            }
            self.skip_ws();
            match self.peek() {
                Some(',') => self.i += 1,
                Some('}') => {
                    self.i += 1;
                    return Ok(Node::Obj(fields));
                }
                other => return Err(format!("expected ',' or '}}' at char {}, got {other:?}", self.i)),
            }
        }
    }

    fn array(&mut self, depth: usize) -> Result<Node, String> {
        self.i += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(']') {
            self.i += 1;
            return Ok(Node::Arr(items));
        }
        loop {
            items.push(self.value(depth)?);
            self.skip_ws();
            match self.peek() {
                Some(',') => self.i += 1,
                Some(']') => {
                    self.i += 1;
                    return Ok(Node::Arr(items));
                }
                other => return Err(format!("expected ',' or ']' at char {}, got {other:?}", self.i)),
            }
        }
    }

    fn string(&mut self) -> Result<String, String> {
        if self.peek() != Some('"') {
            return Err(format!("expected '\"' at char {}", self.i));
        }
        self.i += 1;
        let mut s = String::new();
        loop {
            match self.peek() {
                None => return Err("unterminated string".into()),
                Some('"') => {
                    self.i += 1;
                    return Ok(s);
                }
                Some('\\') => {
                    self.i += 1;
                    match self.peek() {
                        Some('"') => s.push('"'),
                        Some('\\') => s.push('\\'),
                        Some('/') => s.push('/'),
                        Some('b') => s.push('\u{08}'),
                        Some('f') => s.push('\u{0C}'),
                        Some('n') => s.push('\n'),
                        Some('r') => s.push('\r'),
                        Some('t') => s.push('\t'),
                        Some('u') => {
                            let cp = self.hex4()?;
                            if (0xD800..=0xDBFF).contains(&cp) {
                                if self.c.get(self.i + 1) != Some(&'\\') || self.c.get(self.i + 2) != Some(&'u') {
                                    return Err("expected low surrogate".into());
                                }
                                self.i += 2;
                                let lo = self.hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&lo) {
                                    return Err("invalid low surrogate".into());
                                }
                                let cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                s.push(char::from_u32(cp).ok_or("invalid codepoint")?);
                            } else {
                                s.push(char::from_u32(cp).ok_or("invalid codepoint (a lone surrogate)")?);
                            }
                        }
                        other => return Err(format!("bad escape {other:?}")),
                    }
                    self.i += 1;
                }
                Some(ch) if self.python && (ch as u32) < 0x20 => return Err(format!("invalid control character at char {}", self.i)),
                Some(ch) => {
                    s.push(ch);
                    self.i += 1;
                }
            }
        }
    }

    /// Reads the 4 hex digits of a `\uXXXX` escape (leaves `i` on the last digit, matching `string`'s trailing
    /// increment).
    fn hex4(&mut self) -> Result<u32, String> {
        let mut v = 0u32;
        for _ in 0..4 {
            self.i += 1;
            let d = self.peek().and_then(|c| c.to_digit(16)).ok_or("bad \\u escape")?;
            v = v * 16 + d;
        }
        Ok(v)
    }

    fn digits(&mut self) -> usize {
        let from = self.i;
        while matches!(self.peek(), Some(d) if d.is_ascii_digit()) {
            self.i += 1;
        }
        self.i - from
    }

    fn number(&mut self) -> Result<Node, String> {
        let start = self.i;
        let negative = self.peek() == Some('-');
        if negative {
            self.i += 1;
        }
        let int_start = self.i;
        let int_digits = self.digits();
        if self.python && (int_digits == 0 || (int_digits > 1 && self.c[int_start] == '0')) {
            return Err(format!("invalid number at char {start}"));
        }
        let mut float = false;
        if self.peek() == Some('.') {
            let dot = self.i;
            self.i += 1;
            if self.digits() == 0 && self.python {
                // `1.` is not a number to Python: the integer ends before the dot, which is then trailing data.
                self.i = dot;
            } else {
                float = true;
            }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            let e = self.i;
            self.i += 1;
            if matches!(self.peek(), Some('+' | '-')) {
                self.i += 1;
            }
            if self.digits() == 0 && self.python {
                self.i = e;
            } else {
                float = true;
            }
        }
        let lexeme: String = self.c[start..self.i].iter().collect();
        if lexeme.is_empty() || lexeme == "-" {
            return Err(format!("invalid number at char {start}"));
        }
        if !self.python {
            return Ok(Node::Num(lexeme));
        }
        if float {
            let v: f64 = lexeme.parse().map_err(|_| format!("invalid number at char {start}"))?;
            return Ok(Node::Num(py_float_json(v)));
        }
        // A Python int: arbitrary precision, and `-0` is plain `0`.
        let magnitude = &lexeme[usize::from(negative)..];
        Ok(Node::Num(if magnitude == "0" { "0".to_string() } else { lexeme }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loads_dumps(raw: &str) -> String {
        to_string(&parse_python(raw).unwrap_or_else(|e| panic!("{raw}: {e}")))
    }

    /// Expected strings are what CPython 3's `json.dumps(json.loads(raw), ensure_ascii=False)` prints.
    #[test]
    fn python_mode_respells_numbers_as_python_prints_them() {
        assert_eq!(loads_dumps("[2.50, 1e5, 1E-7, -0, -0.0, 12345678901234567890, 0.1, 1e16, 1e400, NaN, -Infinity]"), "[2.5, 100000.0, 1e-07, 0, -0.0, 12345678901234567890, 0.1, 1e+16, Infinity, NaN, -Infinity]");
        assert_eq!(loads_dumps(r#"{"a": 1, "b": 2, "a": 3}"#), r#"{"a": 3, "b": 2}"#);
        assert_eq!(loads_dumps(r#"{"z": "é\u00e9\n", "y": [true, null]}"#), "{\"z\": \"éé\\n\", \"y\": [true, null]}");
    }

    #[test]
    fn python_mode_refuses_what_json_loads_refuses() {
        for bad in ["01", "1.", "1e", "-", "\"a\u{1}b\"", "\"\\ud800\"", "[1,]", "{\"a\" 1}", "tru", "-Inf"] {
            assert!(parse_python(bad).is_err(), "{bad:?} was accepted");
        }
        assert!(parse("01").is_ok(), "the lexeme reader stays lenient");
    }

    #[test]
    fn nesting_is_bounded() {
        let deep = "[".repeat(MAX_DEPTH + 1) + &"]".repeat(MAX_DEPTH + 1);
        assert!(parse(&deep).is_err() && parse_python(&deep).is_err());
        let ok = "[".repeat(MAX_DEPTH) + &"]".repeat(MAX_DEPTH);
        assert!(parse_python(&ok).is_ok());
    }

    #[test]
    fn truthiness_and_dict_edits_follow_python() {
        for (raw, truthy) in [("0", false), ("0.0", false), ("\"\"", false), ("[]", false), ("{}", false), ("null", false), ("false", false), ("1", true), ("\" \"", true), ("[0]", true)] {
            assert_eq!(parse_python(raw).unwrap().is_truthy(), truthy, "{raw}");
        }
        let mut d = parse_python(r#"{"a": 1, "b": 2}"#).unwrap();
        d.set("a", Node::Null);
        d.set("c", Node::Bool(true));
        assert_eq!(d.remove("b"), Some(Node::Num("2".into())));
        assert_eq!(to_string(&d), r#"{"a": null, "c": true}"#);
    }
}
