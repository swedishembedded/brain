// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for following one request through a model server's admission, queue,
// prefill and decode, for its clients. If your team needs expertise in observable LLM serving then you can procure
// our services by sending an email to info@swedishembedded.com.

//! Trace context on the HTTP API: a request's `traceparent` is read, the response echoes the server's own span under
//! the same trace, and the stage records the server keeps for the request all carry that trace.

use std::time::{Duration, Instant};

use apiserve::{router, AppState, Provider, Stage};
use axum::body::Body;
use axum::http::{header, Request, Response, StatusCode};
use axum::Router;
use capability::{ActionResult, ActionSpec, Blob, BlobSpec, Invocation, Manifest, Media, Outcome, ParamSpec, ParamType, Progress};
use residency::budget::Budgets;
use residency::{Device, Executor, Instance, InstanceKey, MemCost, Policy, ResidentModel};
use serde_json::{json, Value};
use tower::ServiceExt;

const KEY: &str = "sk-brain-test-key";
const TRACE: &str = "4bf92f3577b34da6a3ce929d0e0e4736";
const CALLER_SPAN: &str = "00f067aa0ba902b7";

/// A streaming chat model that reports what the request cost its scheduler and paces its deltas, so a client can
/// leave in the middle.
pub(crate) struct Chat {
    pieces: usize,
    pace: Duration,
}
impl Chat {
    pub(crate) fn new(pieces: usize, pace: Duration) -> Chat {
        Chat { pieces, pace }
    }
}
struct ChatInst {
    pieces: usize,
    pace: Duration,
}
impl ResidentModel for Chat {
    fn manifest(&self) -> Manifest {
        Manifest::new(
            "brain-chat",
            "a chat model",
            vec![crate::chat_contract(ActionSpec::new("generate", "generate text").streaming().param(ParamSpec::new("prompt", ParamType::Str, "the prompt")).output(BlobSpec::new("text", Media::Text, "generated text")))],
        )
    }
    fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
        InstanceKey::new("brain-chat", "default")
    }
    fn estimate(&self, _k: &InstanceKey) -> MemCost {
        MemCost::default()
    }
    fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
        Ok(Box::new(ChatInst { pieces: self.pieces, pace: self.pace }))
    }
}
impl Instance for ChatInst {
    fn run(&mut self, _a: &str, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
        // The request's context reaches the model on its invocation, explicitly, with the server's own span.
        let ctx = inv.trace.as_ref().ok_or("the invocation carries no trace context")?;
        assert_eq!(ctx.span_id().len(), 16);
        for i in 0..self.pieces {
            if inv.cancel.is_cancelled() {
                return Err("cancelled".into());
            }
            progress(Progress::token(i as u32, 0, "tok "));
            std::thread::sleep(self.pace);
        }
        Ok(Outcome::new()
            .set("prompt_tokens", json!(3))
            .set("completion_tokens", json!(self.pieces))
            .set("finish_reason", json!("stop"))
            .set("resources", json!({"queue_ms": 1.5, "prefill_ms": 20.0, "decode_ms": 80.25, "compute_ms": 40.0}))
            .blob("text", Blob::new(Media::Text, b"tok ".repeat(self.pieces))))
    }
}

fn rig(pieces: usize, pace: Duration) -> (Router, AppState) {
    let mut budgets = Budgets::new();
    budgets.set(Device::Cpu, 8 << 30, 0);
    let exec = Executor::start(vec![std::sync::Arc::new(Chat { pieces, pace })], budgets, Policy::default());
    let state = AppState::new(exec, KEY, Provider::OpenAI);
    (router(state.clone()), state)
}

fn chat(stream: bool, traceparent: Option<&str>, tracestate: Option<&str>) -> Request<Body> {
    let mut req = Request::builder().method("POST").uri("/v1/chat/completions").header(header::AUTHORIZATION, format!("Bearer {KEY}")).header(header::CONTENT_TYPE, "application/json");
    if let Some(v) = traceparent {
        req = req.header("traceparent", v);
    }
    if let Some(v) = tracestate {
        req = req.header("tracestate", v);
    }
    req.body(Body::from(json!({"model": "brain-chat", "stream": stream, "messages": [{"role": "user", "content": "a secret prompt"}]}).to_string())).unwrap()
}

fn echoed(resp: &Response<Body>) -> (String, String) {
    let tp = resp.headers().get("traceparent").expect("the response echoes traceparent").to_str().unwrap().to_string();
    let parts: Vec<&str> = tp.split('-').collect();
    assert_eq!((parts.len(), parts[0], parts[1].len(), parts[2].len()), (4, "00", 32, 16), "{tp}");
    (parts[1].to_string(), parts[2].to_string())
}

async fn eventually(what: &str, check: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !check() {
        assert!(Instant::now() < deadline, "never happened: {what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

fn stages(state: &AppState, trace: &str) -> Vec<Stage> {
    state.stage_records().iter().filter(|r| r.trace_id == trace).map(|r| r.stage).collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn the_response_echoes_the_callers_trace_under_the_servers_own_span_and_stages_carry_it() {
    let (app, state) = rig(3, Duration::ZERO);
    let caller = format!("00-{TRACE}-{CALLER_SPAN}-01");
    let resp = app.clone().oneshot(chat(false, Some(&caller), Some("vendor=x"))).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let (trace, span) = echoed(&resp);
    assert_eq!(trace, TRACE);
    assert_ne!(span, CALLER_SPAN, "the server answers under a span of its own");
    assert!(resp.headers().get("traceparent").unwrap().to_str().unwrap().ends_with("-01"), "flags are kept");
    let _ = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    let records = state.stage_records();
    let mine: Vec<_> = records.iter().filter(|r| r.trace_id == TRACE).collect();
    for want in [Stage::Admission, Stage::QueueWait, Stage::Prefill, Stage::Decode] {
        assert!(mine.iter().any(|r| r.stage == want), "{want:?} missing from {mine:?}");
    }
    assert!(mine.iter().all(|r| r.span_id == span && r.parent_span_id.as_deref() == Some(CALLER_SPAN) && r.outcome == "ok"), "{mine:?}");
    let by = |s: Stage| mine.iter().find(|r| r.stage == s).unwrap().duration_ms;
    assert_eq!((by(Stage::QueueWait), by(Stage::Prefill), by(Stage::Decode)), (1.5, 20.0, 80.25), "the scheduler's own figures");
    assert!(!format!("{records:?}").contains("secret"), "no prompt text in a record");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_missing_malformed_or_all_zero_context_is_a_fresh_root_and_the_request_is_served_the_same() {
    let (app, state) = rig(2, Duration::ZERO);
    let zero = format!("00-{}-{CALLER_SPAN}-01", "0".repeat(32));
    for tp in [None, Some("not-a-traceparent"), Some(zero.as_str()), Some("00-4BF92F3577B34DA6A3CE929D0E0E4736-00f067aa0ba902b7-01")] {
        let resp = app.clone().oneshot(chat(false, tp, None)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "{tp:?}");
        let (trace, span) = echoed(&resp);
        assert_ne!(trace, TRACE);
        assert_ne!(trace, "0".repeat(32));
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        assert_eq!(serde_json::from_slice::<Value>(&body).unwrap()["choices"][0]["message"]["content"], "tok tok ");
        let rec = state.stage_records().into_iter().find(|r| r.trace_id == trace).expect("a root is recorded too");
        assert_eq!((rec.span_id, rec.parent_span_id), (span, None), "a root has no parent");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_oversized_tracestate_is_ignored_and_never_fails_the_request() {
    let (app, _state) = rig(1, Duration::ZERO);
    let caller = format!("00-{TRACE}-{CALLER_SPAN}-01");
    let huge = format!("a={}", "b".repeat(4096));
    let resp = app.oneshot(chat(false, Some(&caller), Some(&huge))).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(echoed(&resp).0, TRACE);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_streamed_request_records_first_token_and_stream_end_under_the_same_trace() {
    let (app, state) = rig(4, Duration::from_millis(5));
    let caller = format!("00-{TRACE}-{CALLER_SPAN}-01");
    let resp = app.oneshot(chat(true, Some(&caller), None)).await.unwrap();
    assert_eq!(echoed(&resp).0, TRACE, "echoed before the first byte of the stream");
    let _ = axum::body::to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    eventually("the stream end", || stages(&state, TRACE).contains(&Stage::StreamEnd)).await;
    let got = stages(&state, TRACE);
    for want in [Stage::Admission, Stage::FirstToken, Stage::Prefill, Stage::Decode, Stage::StreamEnd] {
        assert!(got.contains(&want), "{want:?} missing from {got:?}");
    }
    assert!(!got.contains(&Stage::Cancel));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_client_that_leaves_mid_stream_leaves_a_cancel_record_in_its_trace() {
    let (app, state) = rig(1000, Duration::from_millis(5));
    let caller = format!("00-{TRACE}-{CALLER_SPAN}-01");
    let resp = app.oneshot(chat(true, Some(&caller), None)).await.unwrap();
    let mut body = Box::pin(resp.into_body().into_data_stream());
    // Read one chunk, then hang up.
    assert!(futures::StreamExt::next(&mut body).await.is_some());
    drop(body);
    eventually("the cancel record", || stages(&state, TRACE).contains(&Stage::Cancel)).await;
    let rec = state.stage_records().into_iter().find(|r| r.stage == Stage::Cancel).unwrap();
    assert_eq!((rec.trace_id.as_str(), rec.parent_span_id.as_deref(), rec.outcome), (TRACE, Some(CALLER_SPAN), "cancelled"));
    assert!(!stages(&state, TRACE).contains(&Stage::StreamEnd));
}
