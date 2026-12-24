// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for finding where the time of one request goes in a model server, for its
// clients. If your team needs expertise in observable LLM serving then you can procure our services by sending an
// email to info@swedishembedded.com.

//! Trace context on the HTTP API, and the per-request stage records a request leaves.
//!
//! [`propagate`] reads `traceparent` and `tracestate` from every request ([`capability::trace_context`]), starts the
//! server's own span under the caller's (a new root when there is none or it is malformed), hands the context to the
//! handlers ([`crate::AppState::trace`]) and answers with `traceparent` carrying that span, so a caller can join its
//! records to this server's. It never refuses, delays or changes a request, and nothing is decided by it.
//!
//! A request's context rides its [`capability::Invocation`] through admission, the queue, the scheduler and the
//! stream. Each request leaves [`StageRecord`]s in the surface's [`StageLog`], a bounded ring: how long it waited for
//! a lane (`admission`), what its scheduler charged it (`queue_wait`, `prefill`, `decode`: the model's own account,
//! [`capability::Outcome`]'s `resources`), when a stream's first token and end reached the server (`first_token`,
//! `stream_end`) and, for a client that left, `cancel`. Records carry ids, a bounded stage name, the model name, times
//! and an outcome, never a prompt, a reply or a token, and the trace id is never a metric label: the records are
//! listed in `/metrics` and logged at verbosity 2.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::extract::{FromRequestParts, Request};
use axum::http::header::{HeaderName, HeaderValue};
use axum::http::request::Parts;
use axum::middleware::Next;
use axum::response::Response;
use capability::trace_context::TraceContext;
use serde_json::Value;

use crate::state::AppState;

const TRACEPARENT: HeaderName = HeaderName::from_static("traceparent");
const TRACESTATE: HeaderName = HeaderName::from_static("tracestate");

/// Stage records kept: the newest this many, whatever the request rate.
pub const STAGE_LOG_CAPACITY: usize = 1024;

/// The bounded set of stages a request is recorded under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// From the request reaching the model's queue until a lane took it (or refused it).
    Admission,
    /// In the scheduler's queue, before its first admission to a batch.
    QueueWait,
    /// Reading the prompt, until the first token.
    Prefill,
    /// A stream's first token reaching the server, from the request's start.
    FirstToken,
    /// From the first token until the model finished.
    Decode,
    /// A stream's last message reaching the server, from the request's start.
    StreamEnd,
    /// The client left, or the request was dropped, before it finished.
    Cancel,
}

impl Stage {
    pub fn as_str(self) -> &'static str {
        match self {
            Stage::Admission => "admission",
            Stage::QueueWait => "queue_wait",
            Stage::Prefill => "prefill",
            Stage::FirstToken => "first_token",
            Stage::Decode => "decode",
            Stage::StreamEnd => "stream_end",
            Stage::Cancel => "cancel",
        }
    }
}

/// One stage of one request.
#[derive(Clone, Debug, PartialEq)]
pub struct StageRecord {
    pub trace_id: String,
    /// The server's own span for the request.
    pub span_id: String,
    /// The caller's span; `None` for a request that started its own trace.
    pub parent_span_id: Option<String>,
    pub stage: Stage,
    pub model: String,
    pub start_unix_ms: u64,
    pub duration_ms: f64,
    /// `ok`, `refused`, `error` or `cancelled`.
    pub outcome: &'static str,
}

/// The newest [`STAGE_LOG_CAPACITY`] stage records of a surface. Owned by the surface's state and shared by its
/// requests; a record pushed past the bound drops the oldest.
#[derive(Default)]
pub struct StageLog(Mutex<VecDeque<StageRecord>>);

impl StageLog {
    fn push(&self, record: StageRecord) {
        if residency::log::verbosity() >= 2 {
            residency::log::info(&format!(
                "trace={} span={} parent={} stage={} model={} duration_ms={:.3} outcome={}",
                record.trace_id,
                record.span_id,
                record.parent_span_id.as_deref().unwrap_or("-"),
                record.stage.as_str(),
                record.model,
                record.duration_ms,
                record.outcome
            ));
        }
        let mut ring = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if ring.len() == STAGE_LOG_CAPACITY {
            ring.pop_front();
        }
        ring.push_back(record);
    }

    /// The records kept, oldest first.
    pub fn snapshot(&self) -> Vec<StageRecord> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).iter().cloned().collect()
    }
}

fn unix_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

fn nonzero<const N: usize>() -> [u8; N] {
    loop {
        let id: [u8; N] = std::array::from_fn(|_| rand::random());
        if id.iter().any(|&b| b != 0) {
            return id;
        }
    }
}

/// The request's headers as a [`TraceContext`] for the server's own span: a child of the caller's span, or a new
/// root when the caller sent none that is valid. A `tracestate` split over several headers is joined with `,`.
fn context_of(headers: &axum::http::HeaderMap) -> TraceContext {
    let mut parents = headers.get_all(&TRACEPARENT).iter();
    let traceparent = match (parents.next(), parents.next()) {
        (Some(one), None) => one.to_str().ok(),
        _ => None,
    };
    let state: Vec<&str> = headers.get_all(&TRACESTATE).iter().filter_map(|v| v.to_str().ok()).collect();
    let state = (!state.is_empty()).then(|| state.join(","));
    match TraceContext::from_headers(traceparent, state.as_deref()) {
        Some(caller) => caller.child(nonzero()),
        None => TraceContext::root(nonzero(), nonzero()),
    }
}

/// Middleware: the request's context goes to the handlers, the server's span to the caller.
pub async fn propagate(mut req: Request, next: Next) -> Response {
    let ctx = context_of(req.headers());
    let echo = HeaderValue::from_str(&ctx.traceparent());
    req.extensions_mut().insert(ctx);
    let mut resp = next.run(req).await;
    if let Ok(echo) = echo {
        resp.headers_mut().insert(TRACEPARENT, echo);
    }
    resp
}

/// What the middleware knows of the request being handled: who it is from and the trace it belongs to. Handlers take
/// it as an extractor and pass it to [`AppState::scoped`].
pub struct CallerExt {
    pub(crate) caller: Option<crate::auth::Principal>,
    pub(crate) trace: Option<TraceContext>,
}

impl<S: Send + Sync> FromRequestParts<S> for CallerExt {
    type Rejection = std::convert::Infallible;

    async fn from_request_parts(parts: &mut Parts, _state: &S) -> Result<Self, Self::Rejection> {
        Ok(CallerExt { caller: parts.extensions.get::<crate::auth::Principal>().cloned(), trace: parts.extensions.get::<TraceContext>().cloned() })
    }
}

/// One request's stage records, owned by the code that serves it: it notes when each stage happened and writes the
/// records when the request ends. Inert for a request that carries no context. Dropped before it ended, it records
/// `cancel`: the client hung up, or the handler future was dropped.
pub(crate) struct RequestTrace {
    ctx: Option<TraceContext>,
    log: Arc<StageLog>,
    model: String,
    started: Instant,
    started_unix_ms: u64,
    /// When a lane took the request, from `started`.
    admitted: Option<Duration>,
    saw_first_token: bool,
    ended: bool,
}

impl RequestTrace {
    pub(crate) fn start(state: &AppState, model: &str) -> RequestTrace {
        RequestTrace { ctx: state.trace.clone(), log: state.stages.clone(), model: model.to_string(), started: Instant::now(), started_unix_ms: unix_ms(), admitted: None, saw_first_token: false, ended: false }
    }

    fn record(&self, stage: Stage, offset: Duration, duration: Duration, outcome: &'static str) {
        let Some(ctx) = &self.ctx else { return };
        self.log.push(StageRecord {
            trace_id: ctx.trace_id(),
            span_id: ctx.span_id(),
            parent_span_id: ctx.parent_span_id(),
            stage,
            model: self.model.clone(),
            start_unix_ms: self.started_unix_ms + offset.as_millis() as u64,
            duration_ms: duration.as_secs_f64() * 1000.0,
            outcome,
        });
    }

    /// A lane took the request (`ok`) or the wait ended without one (`refused`).
    pub(crate) fn admitted(&mut self, outcome: &'static str) {
        let waited = self.started.elapsed();
        self.record(Stage::Admission, Duration::ZERO, waited, outcome);
        if outcome == "ok" {
            self.admitted = Some(waited);
        } else {
            self.ended = true;
        }
    }

    /// A streamed delta reached the server; the first one is the first token.
    pub(crate) fn delta(&mut self) {
        if !std::mem::replace(&mut self.saw_first_token, true) {
            self.record(Stage::FirstToken, Duration::ZERO, self.started.elapsed(), "ok");
        }
    }

    /// The model answered: its scheduler's account of the request (`resources`, milliseconds) becomes the queue,
    /// prefill and decode records, laid end to end from when the lane took the request.
    pub(crate) fn completed(&mut self, resources: Option<&Value>, streamed: bool) {
        self.ended = true;
        let mut at = self.admitted.unwrap_or_default();
        for (stage, key) in [(Stage::QueueWait, "queue_ms"), (Stage::Prefill, "prefill_ms"), (Stage::Decode, "decode_ms")] {
            if let Some(ms) = resources.and_then(|r| r.get(key)).and_then(Value::as_f64).filter(|ms| ms.is_finite() && *ms >= 0.0) {
                let duration = Duration::from_secs_f64(ms / 1000.0);
                self.record(stage, at, duration, "ok");
                at += duration;
            }
        }
        if streamed {
            self.record(Stage::StreamEnd, Duration::ZERO, self.started.elapsed(), "ok");
        }
    }

    /// A message of the request's stream reached the server.
    pub(crate) fn observe(&mut self, msg: &crate::bridge::StreamMsg) {
        use crate::bridge::StreamMsg;
        match msg {
            StreamMsg::Delta(_) => self.delta(),
            StreamMsg::Done(outcome) => self.completed(outcome.outputs.get("resources"), true),
            StreamMsg::Err(_) => self.failed(true),
            StreamMsg::Event(_) | StreamMsg::Progress(..) | StreamMsg::Fetching(_) => {}
        }
    }

    /// The request failed with an error the client was told.
    pub(crate) fn failed(&mut self, streamed: bool) {
        self.ended = true;
        if streamed {
            self.record(Stage::StreamEnd, Duration::ZERO, self.started.elapsed(), "error");
        }
    }
}

impl Drop for RequestTrace {
    fn drop(&mut self) {
        if !self.ended {
            self.record(Stage::Cancel, Duration::ZERO, self.started.elapsed(), "cancelled");
        }
    }
}

/// `records` as the `/metrics` document lists them.
pub fn stages_json(records: &[StageRecord]) -> Value {
    Value::Array(
        records
            .iter()
            .map(|r| {
                serde_json::json!({
                    "trace_id": r.trace_id,
                    "span_id": r.span_id,
                    "parent_span_id": r.parent_span_id,
                    "stage": r.stage.as_str(),
                    "model": r.model,
                    "start_unix_ms": r.start_unix_ms,
                    "duration_ms": r.duration_ms,
                    "outcome": r.outcome,
                })
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_log_is_bounded_and_keeps_the_newest() {
        let log = StageLog::default();
        for i in 0..STAGE_LOG_CAPACITY + 5 {
            log.push(StageRecord { trace_id: format!("{i}"), span_id: String::new(), parent_span_id: None, stage: Stage::Admission, model: String::new(), start_unix_ms: 0, duration_ms: 0.0, outcome: "ok" });
        }
        let kept = log.snapshot();
        assert_eq!((kept.len(), kept[0].trace_id.as_str()), (STAGE_LOG_CAPACITY, "5"));
    }
}
