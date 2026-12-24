// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for following one request across the services and queues it passes
// through, for its clients. If your team needs expertise in distributed tracing of AI serving then you can procure our
// services by sending an email to info@swedishembedded.com.

//! W3C Trace Context (level 1) for one request: the `traceparent` and `tracestate` a caller sent, and the span this
//! server runs the request under.
//!
//! A [`TraceContext`] is a plain value. The surface that receives a request builds it from the request's headers
//! ([`TraceContext::from_headers`]) and puts it on the request's [`Invocation`](crate::Invocation); everything that
//! handles the request reads it from there, and the surface that answers sends [`TraceContext::traceparent`] back so a
//! caller can join the server's records to its own. Nothing here draws random numbers or reads a clock: ids are
//! passed in, so the type is pure and a test fixes them.
//!
//! The trace id only ever goes into a component's own per-request records, never into a metric label, and the
//! context never decides anything: a malformed or missing one is a new root, and a request is served the same
//! either way.

use std::fmt::Write as _;

/// The longest `tracestate` carried: the spec's limit on a list. A longer one is dropped, the trace itself kept.
pub const MAX_TRACESTATE_BYTES: usize = 512;

/// The trace a request belongs to and the span the receiver runs it under.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceContext {
    trace_id: [u8; 16],
    span_id: [u8; 8],
    parent_span_id: Option<[u8; 8]>,
    flags: u8,
    state: Option<String>,
}

impl TraceContext {
    /// A new trace: this span is its root, with no parent. Sampled, as a context nobody asked about is recorded.
    /// An all-zero id is not valid; the caller draws a non-zero one.
    pub fn root(trace_id: [u8; 16], span_id: [u8; 8]) -> TraceContext {
        TraceContext { trace_id, span_id, parent_span_id: None, flags: 1, state: None }
    }

    /// The context a request's headers carry, as the span of the caller that sent it (its `span_id` is the caller's,
    /// not yet this server's: call [`Self::child`]). `None` for a missing, malformed or all-zero `traceparent`.
    /// A `tracestate` that is longer than [`MAX_TRACESTATE_BYTES`] or not printable ASCII is dropped.
    ///
    /// Version `00` must be exactly `00-<32 hex>-<16 hex>-<2 hex>`; a later version is read by the same four fields
    /// and may carry more after them, separated by `-`, as the spec asks of a receiver that does not know it. Version
    /// `ff` is invalid. Hex is lower case.
    pub fn parse(traceparent: &str, tracestate: Option<&str>) -> Option<TraceContext> {
        let mut parts = traceparent.splitn(5, '-');
        let (version, trace, span, flags) = (parts.next()?, parts.next()?, parts.next()?, parts.next()?);
        let extra = parts.next();
        let version = hex_byte(version)?;
        match version {
            0xff => return None,
            0x00 if extra.is_some() => return None,
            _ => {}
        }
        // A later version's extra fields start after a `-`; the flags field is still exactly two characters.
        let trace_id = hex_array::<16>(trace)?;
        let span_id = hex_array::<8>(span)?;
        let flags = hex_byte(flags)?;
        if trace_id == [0; 16] || span_id == [0; 8] {
            return None;
        }
        let state = tracestate.filter(|s| !s.is_empty() && s.len() <= MAX_TRACESTATE_BYTES && s.bytes().all(|b| (0x20..0x7f).contains(&b))).map(str::to_string);
        Some(TraceContext { trace_id, span_id, parent_span_id: None, flags, state })
    }

    /// The context of the request whose headers are `traceparent` and `tracestate` (a header repeated is joined
    /// with `,` by the caller; a repeated `traceparent` is the caller's to refuse): `parse`, or `None`.
    pub fn from_headers(traceparent: Option<&str>, tracestate: Option<&str>) -> Option<TraceContext> {
        TraceContext::parse(traceparent?, tracestate)
    }

    /// A span inside this trace, whose parent is this span: the same trace id, flags and `tracestate`, the new id.
    pub fn child(&self, span_id: [u8; 8]) -> TraceContext {
        TraceContext { trace_id: self.trace_id, span_id, parent_span_id: Some(self.span_id), flags: self.flags, state: self.state.clone() }
    }

    /// The `traceparent` header value for this span: version `00`, whatever version the caller sent.
    pub fn traceparent(&self) -> String {
        let mut out = String::with_capacity(55);
        out.push_str("00-");
        push_hex(&mut out, &self.trace_id);
        out.push('-');
        push_hex(&mut out, &self.span_id);
        let _ = write!(out, "-{:02x}", self.flags);
        out
    }

    /// The `tracestate` the caller sent, carried unread; `None` when it sent none or it was dropped.
    pub fn tracestate(&self) -> Option<&str> {
        self.state.as_deref()
    }

    /// The trace id as 32 lower-case hex characters.
    pub fn trace_id(&self) -> String {
        let mut out = String::with_capacity(32);
        push_hex(&mut out, &self.trace_id);
        out
    }

    /// This span's id as 16 lower-case hex characters.
    pub fn span_id(&self) -> String {
        let mut out = String::with_capacity(16);
        push_hex(&mut out, &self.span_id);
        out
    }

    /// The span this one runs under, as 16 hex characters: the caller's, for a request that carried one.
    pub fn parent_span_id(&self) -> Option<String> {
        self.parent_span_id.map(|id| {
            let mut out = String::with_capacity(16);
            push_hex(&mut out, &id);
            out
        })
    }

    /// Whether the caller's trace is sampled (the low flag bit).
    pub fn sampled(&self) -> bool {
        self.flags & 1 == 1
    }
}

fn push_hex(out: &mut String, bytes: &[u8]) {
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
}

fn hex_digit(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    }
}

fn hex_byte(s: &str) -> Option<u8> {
    let b = s.as_bytes();
    (b.len() == 2).then(|| Some(hex_digit(b[0])? << 4 | hex_digit(b[1])?))?
}

fn hex_array<const N: usize>(s: &str) -> Option<[u8; N]> {
    let b = s.as_bytes();
    if b.len() != 2 * N {
        return None;
    }
    let mut out = [0u8; N];
    for (byte, pair) in out.iter_mut().zip(b.as_chunks::<2>().0) {
        *byte = hex_digit(pair[0])? << 4 | hex_digit(pair[1])?;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TRACE: &str = "4bf92f3577b34da6a3ce929d0e0e4736";
    const SPAN: &str = "00f067aa0ba902b7";

    fn header(version: &str, trace: &str, span: &str, flags: &str) -> String {
        format!("{version}-{trace}-{span}-{flags}")
    }

    #[test]
    fn a_valid_traceparent_is_read_and_a_child_span_keeps_the_trace_and_names_the_caller_as_parent() {
        let caller = TraceContext::parse(&header("00", TRACE, SPAN, "01"), Some("vendor=opaque")).expect("valid");
        assert_eq!((caller.trace_id(), caller.span_id()), (TRACE.to_string(), SPAN.to_string()));
        let server = caller.child([0xab; 8]);
        assert_eq!(server.trace_id(), TRACE);
        assert_eq!(server.span_id(), "abababababababab");
        assert_eq!(server.parent_span_id().as_deref(), Some(SPAN));
        assert_eq!(server.traceparent(), format!("00-{TRACE}-abababababababab-01"));
        assert_eq!(server.tracestate(), Some("vendor=opaque"));
        assert!(server.sampled());
    }

    #[test]
    fn a_root_has_no_parent_and_serializes_to_what_parse_reads_back() {
        let root = TraceContext::root([7; 16], [9; 8]);
        assert_eq!(root.parent_span_id(), None);
        let back = TraceContext::parse(&root.traceparent(), None).unwrap();
        assert_eq!((back.trace_id(), back.span_id()), (root.trace_id(), root.span_id()));
    }

    #[test]
    fn malformed_all_zero_and_wrongly_cased_headers_are_not_a_context() {
        let ok = header("00", TRACE, SPAN, "01");
        assert!(TraceContext::parse(&ok, None).is_some());
        for bad in [
            String::new(),
            "garbage".to_string(),
            header("00", &TRACE[..31], SPAN, "01"),
            header("00", TRACE, &SPAN[..15], "01"),
            header("00", &"0".repeat(32), SPAN, "01"),
            header("00", TRACE, &"0".repeat(16), "01"),
            header("00", &TRACE.to_uppercase(), SPAN, "01"),
            header("00", &TRACE.replace('4', "g"), SPAN, "01"),
            header("ff", TRACE, SPAN, "01"),
            header("00", TRACE, SPAN, "1"),
            format!("{ok}-extra"),
            format!(" {ok}"),
        ] {
            assert!(TraceContext::parse(&bad, None).is_none(), "{bad:?} must not be a context");
        }
    }

    #[test]
    fn a_later_version_is_read_by_its_first_four_fields_and_flags_are_kept() {
        let future = format!("{}-whatever-fields", header("01", TRACE, SPAN, "ff"));
        let ctx = TraceContext::parse(&future, None).expect("a later version is read permissively");
        assert_eq!(ctx.traceparent(), format!("00-{TRACE}-{SPAN}-ff"), "re-serialized as version 00 with the flags it came with");
        assert!(TraceContext::parse(&header("01", TRACE, SPAN, "01"), None).is_some());
    }

    #[test]
    fn a_tracestate_over_the_bound_or_not_printable_is_dropped_and_the_trace_kept() {
        let tp = header("00", TRACE, SPAN, "00");
        let at_bound = "a=".to_string() + &"b".repeat(MAX_TRACESTATE_BYTES - 2);
        assert_eq!(TraceContext::parse(&tp, Some(&at_bound)).unwrap().tracestate(), Some(at_bound.as_str()));
        let over = "a=".to_string() + &"b".repeat(MAX_TRACESTATE_BYTES - 1);
        let ctx = TraceContext::parse(&tp, Some(&over)).unwrap();
        assert_eq!((ctx.tracestate(), ctx.trace_id()), (None, TRACE.to_string()));
        assert_eq!(TraceContext::parse(&tp, Some("a=b\u{7f}")).unwrap().tracestate(), None);
        assert_eq!(TraceContext::parse(&tp, Some("a=\u{e5}")).unwrap().tracestate(), None);
        assert!(!ctx.sampled());
    }
}
