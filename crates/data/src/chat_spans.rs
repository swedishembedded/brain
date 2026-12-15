// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training on exactly the parts of a trajectory that should teach the
// model, for its clients. If your team needs expertise in chat fine-tuning data pipelines then you can procure our
// services by sending an email to info@swedishembedded.com.

//! Loss spans: stretches of one supervised message's content that weigh differently in the loss
//! (`messages[].loss_spans` on the wire, [`crate::chat::ChatMessage::loss_spans`] in a sample).
//!
//! A span of weight 0 is context: its tokens stay in the sequence and leave the loss and its denominator, the way a
//! trajectory marks a truncated or compacted part it keeps only for the model to read. Any other weight scales its
//! tokens' share, as a message's `loss_weight` does; the content outside every span, and whatever the template frames
//! the content with, keeps the message's own weight.
//!
//! On the wire the offsets count the Unicode scalar values of the string `content` (a Python `str` index); in a sample
//! they are byte offsets into [`crate::chat::ChatMessage::content`]. Spans are sorted, non-empty and disjoint.
//!
//! Each encoding path finds the content in the text the template renders (rendering it once more with a sentinel in
//! the content's place, and requiring the real content substituted back to reproduce the real rendering byte for byte)
//! and encodes the stretches between span boundaries separately, so no token straddles a boundary. A tokenizer that
//! would merge characters across a boundary therefore splits that merge there: put boundaries where the text breaks
//! anyway (a word, a line) to train on the tokens inference sees.

/// One weighted stretch of a message's content, as byte offsets into it.
#[derive(Clone, Debug, PartialEq)]
pub struct LossSpan {
    /// The first byte of the stretch.
    pub start: usize,
    /// The byte after the stretch.
    pub end: usize,
    /// The weight of the stretch's tokens in the loss; 0 leaves them out of it.
    pub weight: f32,
}

/// A span as a record states it: offsets in characters of the message's string content.
#[derive(Clone, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WireLossSpan {
    start: u64,
    end: u64,
    weight: f32,
}

/// Why a message's spans cannot stand, without the field it names.
fn check(content: &str, spans: &[LossSpan]) -> Result<(), (Option<usize>, String)> {
    let mut previous_end = 0;
    for (k, span) in spans.iter().enumerate() {
        let LossSpan { start, end, weight } = *span;
        if !(weight.is_finite() && weight >= 0.0) {
            return Err((Some(k), format!("weight {weight} is not a finite number of at least 0 (0 makes the stretch context)")));
        }
        if start >= end {
            return Err((Some(k), format!("start {start} is not before end {end}; a span holds at least one character")));
        }
        if end > content.len() || !content.is_char_boundary(start) || !content.is_char_boundary(end) {
            return Err((Some(k), format!("{start}..{end} is not a stretch of the content's {} bytes on character boundaries", content.len())));
        }
        if k > 0 && start < previous_end {
            return Err((Some(k), format!("starts at {start}, before the previous span ends ({previous_end}); spans are sorted and disjoint")));
        }
        previous_end = end;
    }
    Ok(())
}

/// A refusal of a message's spans: the record field it names (`messages[i].loss_spans` or one span of it) and why.
#[derive(Debug)]
pub(crate) struct SpanFault {
    pub(crate) field: String,
    pub(crate) why: String,
}

impl std::fmt::Display for SpanFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.field, self.why)
    }
}

/// The spans a record gives message `at` (`content` its string content, `None` for a list of parts), checked and
/// turned into byte offsets. Refused, naming `messages[at].loss_spans` or the span: on a message that is not
/// supervised, an empty list, offsets past the content or a weight below 0, spans out of order or overlapping, or a
/// content of parts (offsets index a string).
pub(crate) fn from_wire(at: usize, train: bool, content: Option<&str>, spans: &[WireLossSpan]) -> Result<Vec<LossSpan>, SpanFault> {
    let field = format!("messages[{at}].loss_spans");
    let refuse = |field: String, why: String| Err(SpanFault { field, why });
    if !train {
        return refuse(field, "the message is not supervised (\"train\" is false), so it has no loss to weigh".to_string());
    }
    if spans.is_empty() {
        return refuse(field, "the list is empty; omit it when nothing in the message weighs differently".to_string());
    }
    let Some(content) = content else {
        return refuse(field, "the offsets count the characters of a string \"content\", and this content is a list of parts".to_string());
    };
    // Byte offset of every character boundary, the end included: character `i` starts at `bytes[i]`.
    let bytes: Vec<usize> = content.char_indices().map(|(b, _)| b).chain([content.len()]).collect();
    let chars = bytes.len() - 1;
    let mut out = Vec::with_capacity(spans.len());
    for (k, span) in spans.iter().enumerate() {
        let byte = |offset: u64| usize::try_from(offset).ok().and_then(|i| bytes.get(i).copied());
        let (Some(start), Some(end)) = (byte(span.start), byte(span.end)) else {
            return refuse(format!("{field}[{k}]"), format!("{}..{} is past the content's {chars} characters", span.start, span.end));
        };
        out.push(LossSpan { start, end, weight: span.weight });
    }
    if let Err((k, why)) = check(content, &out) {
        return refuse(k.map_or(field.clone(), |k| format!("{field}[{k}]")), why);
    }
    Ok(out)
}

/// `spans` checked against `content` on an encoding path ([`crate::chat::ChatMessage`] is built in code as well as
/// read from a record), naming message `at`.
pub(crate) fn check_message(at: usize, content: &str, spans: &[LossSpan]) -> Result<(), SpanFault> {
    check(content, spans).map_err(|(k, why)| SpanFault { field: format!("messages[{at}].loss_spans{}", k.map(|k| format!("[{k}]")).unwrap_or_default()), why })
}

/// A string found nowhere in `avoid`, to stand in for a content in a probe rendering.
fn sentinel(avoid: &[&str]) -> String {
    (0u64..).map(|salt| format!("\u{F8FF}brain-loss-span-{salt}\u{F8FF}")).find(|s| !avoid.iter().any(|t| t.contains(s.as_str()))).expect("some salt is absent from a finite text")
}

/// Where `content` sits in `real`: `probe(sentinel)` renders the same text with the sentinel in the content's place,
/// which must occur there exactly once, and the content put back must reproduce `real` byte for byte. Message `at`
/// names the refusal; an error of the probe's rendering is passed through.
pub(crate) fn locate<E: From<SpanFault>>(at: usize, content: &str, real: &str, probe: impl FnOnce(&str) -> Result<String, E>) -> Result<usize, E> {
    let sentinel = sentinel(&[real, content]);
    let probed = probe(&sentinel)?;
    let not_verbatim = || E::from(SpanFault { field: format!("messages[{at}].loss_spans"), why: "the template does not place the message's content verbatim (unchanged and exactly once) where it renders the message, so its spans cannot be located; no boundary is guessed".to_string() });
    if probed.matches(sentinel.as_str()).count() != 1 {
        return Err(not_verbatim());
    }
    let offset = probed.find(sentinel.as_str()).ok_or_else(not_verbatim)?;
    if probed.len() - sentinel.len() + content.len() != real.len() || real.get(..offset) != Some(&probed[..offset]) || real.get(offset..offset + content.len()) != Some(content) || real[offset + content.len()..] != probed[offset + sentinel.len()..] {
        return Err(not_verbatim());
    }
    Ok(offset)
}

/// `text` cut at the boundaries of `spans` (byte offsets into the content, which starts at byte `offset` of `text`):
/// each stretch with `Some(weight)` when it is supervised (`weight` outside every span, the span's otherwise) and
/// `None` when a span of weight 0 makes it context. Empty stretches are dropped.
pub(crate) fn pieces<'a>(text: &'a str, offset: usize, spans: &[LossSpan], weight: f32) -> Vec<(&'a str, Option<f32>)> {
    let mut out = Vec::with_capacity(2 * spans.len() + 1);
    let mut from = 0;
    for span in spans {
        let (start, end) = (offset + span.start, offset + span.end);
        out.push((&text[from..start], Some(weight)));
        out.push((&text[start..end], (span.weight > 0.0).then_some(span.weight)));
        from = end;
    }
    out.push((&text[from..], Some(weight)));
    out.retain(|(t, _)| !t.is_empty());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_cut_at_every_span_boundary_and_keep_the_weight_outside_them() {
        let spans = [LossSpan { start: 0, end: 2, weight: 0.0 }, LossSpan { start: 3, end: 5, weight: 0.5 }];
        assert_eq!(pieces("<h>abcdef</h>", 3, &spans, 2.0), [("<h>", Some(2.0)), ("ab", None), ("c", Some(2.0)), ("de", Some(0.5)), ("f</h>", Some(2.0))]);
    }

    #[test]
    fn a_content_the_probe_does_not_reproduce_is_not_located() {
        let real = "<a>x</a>";
        let at = |probe: &dyn Fn(&str) -> String| locate::<SpanFault>(0, "x", real, |s| Ok(probe(s)));
        assert_eq!(at(&|s| format!("<a>{s}</a>")).unwrap(), 3);
        assert!(at(&|s| format!("<a>{s}{s}</a>")).is_err(), "twice");
        assert!(at(&|s| format!("<b>{s}</a>")).is_err(), "a different frame");
        assert!(at(&|_| "<a>x</a>".to_string()).is_err(), "not placed");
    }
}
