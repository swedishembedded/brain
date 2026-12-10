// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The function-call markup both reply readers cut: `<tool_call>\n<function=NAME>\n` then `<parameter=KEY>\nVALUE\n
//! </parameter>` blocks then `</function>\n</tool_call>`, with `\r\n` accepted for `\n`. The patterns are the
//! reference's (`encoding_qwen4.py` and `qwen4_detector.py` spell the same two). They hold no nested quantifier and
//! no look-around, so the regex engine matches them in time linear in the text.

use std::sync::LazyLock;

use fancy_regex::{Captures, Regex};

const CALL: &str = r"<tool_call>\r?\n<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n</tool_call>";
const PARAMETER: &str = r"(?:\A|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>";

/// Calls anywhere in a text (`finditer`).
pub(super) static CALLS: LazyLock<Regex> = LazyLock::new(|| compile(&format!("(?s){CALL}")));

/// One call that is the whole text (`fullmatch`).
pub(super) static WHOLE_CALL: LazyLock<Regex> = LazyLock::new(|| compile(&format!(r"(?s)\A{CALL}\z")));

/// The parameters of a call body (`finditer`).
pub(super) static PARAMETERS: LazyLock<Regex> = LazyLock::new(|| compile(&format!("(?s){PARAMETER}")));

fn compile(pattern: &str) -> Regex {
    Regex::new(pattern).unwrap_or_else(|e| panic!("the call markup pattern {pattern:?} is valid: {e}"))
}

/// The text of a named group that took part in the match (every group here does).
pub(super) fn group<'t>(captures: &Captures<'t, str>, name: &str) -> &'t str {
    captures.name(name).map_or("", |m| m.as_str())
}
