// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for inference servers whose memory
// stays bounded however slowly their clients read for its clients. If your
// team needs expertise in streaming backpressure and cancellation then you can
// procure our services by sending an email to info@swedishembedded.com.

//! A streamed generation against a client that reads slowly or not at all.
//!
//! The models here produce deltas without waiting for anything; the response
//! body is read in process (`tower::ServiceExt::oneshot`), so an unread body is
//! an unpolled stream and nothing between the model and the reader buffers on
//! its behalf. What is pinned: no reader holds a generation back, its own or
//! one batched beside it on the same lane; a slow reader still gets every byte
//! in order; a reader that stops is cancelled after the stall deadline, and one
//! that falls past the unread bound at once, each with a terminal error event;
//! a reader that disconnects stops its generation at once. Each call is
//! settled with the hooks exactly once.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use apiserve::bridge::STREAM_UNREAD_BYTES;
use apiserve::{router, ApiError, AppState, Call, CallResult, Provider, RequestHooks, Ticket};
use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use axum::Router;
use capability::{ActionResult, ActionSpec, Blob, BlobSpec, Invocation, Manifest, Media, Outcome, ParamSpec, ParamType, Progress};
use futures::StreamExt;
use residency::budget::Budgets;
use residency::{Device, Executor, Instance, InstanceKey, JobFeed, MemCost, Policy, ResidentModel};
use serde_json::{json, Value};
use tower::ServiceExt;

/// Bytes in each delta [`Flood`] produces (`"00042 "`).
const PIECE_BYTES: usize = 6;

/// The delta a [`Flood`] produces at step `i`.
fn piece(i: usize) -> String {
    format!("{:05} ", i % 100_000)
}

/// What the model has done, as the test observes it.
#[derive(Default)]
struct Meter {
    /// Bytes of delta text handed to the progress callback so far.
    emitted: AtomicUsize,
    /// Set when `run` has returned, by finishing or by observing its cancel.
    stopped: AtomicBool,
}

/// A chat model that streams `pieces` deltas, one every `pace` (none when
/// zero), checking its cancel token before each one.
struct Flood {
    pieces: usize,
    pace: Duration,
    meter: Arc<Meter>,
}
struct FloodInst {
    pieces: usize,
    pace: Duration,
    meter: Arc<Meter>,
}

impl ResidentModel for Flood {
    fn manifest(&self) -> Manifest {
        Manifest::new(
            "brain-chat",
            "a chat model that never waits for its tokens",
            vec![crate::chat_contract(ActionSpec::new("generate", "generate text")
                .streaming()
                .param(ParamSpec::new("prompt", ParamType::Str, "the prompt"))
                .output(BlobSpec::new("text", Media::Text, "generated text")))],
        )
    }
    fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
        InstanceKey::new("brain-chat", "default")
    }
    fn estimate(&self, _k: &InstanceKey) -> MemCost {
        MemCost::default()
    }
    fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
        Ok(Box::new(FloodInst { pieces: self.pieces, pace: self.pace, meter: Arc::clone(&self.meter) }))
    }
}

impl Instance for FloodInst {
    fn run(&mut self, _a: &str, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
        let mut text = String::new();
        let mut result = Err("cancelled".to_string());
        for i in 0..self.pieces {
            if inv.cancel.is_cancelled() {
                break;
            }
            let p = piece(i);
            progress(Progress::token(i as u32, 0, &p));
            self.meter.emitted.fetch_add(p.len(), Ordering::SeqCst);
            text.push_str(&p);
            if !self.pace.is_zero() {
                std::thread::sleep(self.pace);
            }
        }
        if !inv.cancel.is_cancelled() {
            result = Ok(Outcome::new()
                .set("prompt_tokens", json!(1))
                .set("completion_tokens", json!(self.pieces))
                .set("finish_reason", json!("stop"))
                .blob("text", Blob::new(Media::Text, text.into_bytes())));
        }
        self.meter.stopped.store(true, Ordering::SeqCst);
        result
    }
}

/// How each call was settled with the hooks.
#[derive(Debug, PartialEq, Eq)]
enum Settled {
    Done,
    Failed,
    Refused,
}

struct Recorder(Arc<Mutex<Vec<Settled>>>);
struct RecorderTicket(Arc<Mutex<Vec<Settled>>>);

impl RequestHooks for Recorder {
    fn begin(&self, _call: &Call<'_>) -> Result<Box<dyn Ticket>, ApiError> {
        Ok(Box::new(RecorderTicket(Arc::clone(&self.0))))
    }
}

impl Ticket for RecorderTicket {
    fn finish(self: Box<Self>, result: CallResult<'_>) -> Result<(), ApiError> {
        let settled = match result {
            CallResult::Done(_) => Settled::Done,
            CallResult::Failed(_) => Settled::Failed,
            CallResult::Refused => Settled::Refused,
        };
        self.0.lock().unwrap().push(settled);
        Ok(())
    }
}

struct Rig {
    app: Router,
    state: AppState,
    meter: Arc<Meter>,
    settled: Arc<Mutex<Vec<Settled>>>,
}

fn rig(pieces: usize, pace: Duration, stall: Duration) -> Rig {
    let meter = Arc::new(Meter::default());
    rig_of(Arc::new(Flood { pieces, pace, meter: Arc::clone(&meter) }), meter, stall)
}

fn rig_of(model: Arc<dyn ResidentModel>, meter: Arc<Meter>, stall: Duration) -> Rig {
    let models: Vec<Arc<dyn ResidentModel>> = vec![model];
    let mut budgets = Budgets::new();
    budgets.set(Device::Cpu, 8 << 30, 0);
    let exec = Executor::start(models, budgets, Policy::default());
    let settled = Arc::new(Mutex::new(Vec::new()));
    let state = AppState::new(exec, "sk-brain-test-key", Provider::OpenAI).with_hooks(Arc::new(Recorder(Arc::clone(&settled)))).with_stream_stall(stall);
    Rig { app: router(state.clone()), state, meter, settled }
}

fn chat_request() -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::AUTHORIZATION, "Bearer sk-brain-test-key")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(json!({"model": "brain-chat", "stream": true, "messages": [{"role": "user", "content": "hi"}]}).to_string()))
        .unwrap()
}

/// The `data:` payloads of an SSE body, in order.
fn sse_data(body: &str) -> Vec<Value> {
    body.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|d| *d != "[DONE]").map(|d| serde_json::from_str(d).unwrap()).collect()
}

/// The assistant text an OpenAI chat stream carried, concatenated.
fn streamed_text(body: &str) -> String {
    sse_data(body).iter().filter_map(|v| v["choices"][0]["delta"]["content"].as_str().map(str::to_string)).collect()
}

/// Waits until `check` holds, failing the test after `within`.
async fn eventually(what: &str, within: Duration, check: impl Fn() -> bool) {
    let deadline = Instant::now() + within;
    while !check() {
        assert!(Instant::now() < deadline, "never happened: {what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// A chat model that decodes every request of its lane in one loop, the way a
/// continuous-batching engine does: each step hands one piece to every running
/// request's progress callback in turn, then admits whatever joined. A callback
/// that waited for its reader would hold every request on the lane.
struct Lockstep {
    pieces: usize,
    meter: Arc<Meter>,
}
struct LockstepInst {
    pieces: usize,
    meter: Arc<Meter>,
}

impl ResidentModel for Lockstep {
    fn manifest(&self) -> Manifest {
        Flood { pieces: 0, pace: Duration::ZERO, meter: Arc::clone(&self.meter) }.manifest()
    }
    fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
        InstanceKey::new("brain-chat", "default")
    }
    fn estimate(&self, _k: &InstanceKey) -> MemCost {
        MemCost::default()
    }
    fn batch_limit(&self) -> Option<usize> {
        Some(8)
    }
    fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
        Ok(Box::new(LockstepInst { pieces: self.pieces, meter: Arc::clone(&self.meter) }))
    }
}

impl Instance for LockstepInst {
    fn run(&mut self, _a: &str, _inv: &Invocation, _progress: &mut dyn FnMut(Progress)) -> ActionResult {
        Err("a lockstep model runs open groups only".into())
    }

    fn run_open(&mut self, _a: &str, invs: &[Invocation], progress: &mut dyn FnMut(usize, Progress), feed: &mut dyn JobFeed) -> bool {
        // (group index, invocation, pieces produced, text)
        let mut running: Vec<(usize, Invocation, usize, String)> = invs.iter().cloned().enumerate().map(|(i, inv)| (i, inv, 0, String::new())).collect();
        let mut next = running.len();
        loop {
            for inv in feed.take(8) {
                running.push((next, inv, 0, String::new()));
                next += 1;
            }
            if running.is_empty() {
                if feed.close() {
                    self.meter.stopped.store(true, Ordering::SeqCst);
                    return true;
                }
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
            running.retain_mut(|(index, inv, produced, text)| {
                if inv.cancel.is_cancelled() {
                    feed.finish(*index, Err("cancelled".into()));
                    return false;
                }
                if *produced == self.pieces {
                    let outcome = Outcome::new()
                        .set("prompt_tokens", json!(1))
                        .set("completion_tokens", json!(self.pieces))
                        .set("finish_reason", json!("stop"))
                        .blob("text", Blob::new(Media::Text, std::mem::take(text).into_bytes()));
                    feed.finish(*index, Ok(outcome));
                    return false;
                }
                let p = piece(*produced);
                progress(*index, Progress::token(*produced as u32, 0, &p));
                self.meter.emitted.fetch_add(p.len(), Ordering::SeqCst);
                text.push_str(&p);
                *produced += 1;
                true
            });
            std::thread::sleep(Duration::from_micros(200));
        }
    }
}

/// Reads a whole SSE body.
async fn read_all(body: &mut (impl futures::Stream<Item = Result<axum::body::Bytes, axum::Error>> + Unpin)) -> String {
    let mut raw = String::new();
    while let Some(chunk) = body.next().await {
        raw.push_str(std::str::from_utf8(&chunk.unwrap()).unwrap());
    }
    raw
}

/// The isolation property a batching lane needs: one client that stops
/// reading does not slow down another client's stream decoded in the same
/// loop. With a producer that waits for its reader, the lane would stand still
/// until the stall deadline.
#[tokio::test]
async fn a_reader_that_stops_reading_never_holds_back_a_stream_batched_beside_it() {
    let pieces = 4000;
    let meter = Arc::new(Meter::default());
    let rig = rig_of(Arc::new(Lockstep { pieces, meter: Arc::clone(&meter) }), meter, Duration::from_secs(30));
    let stopped = rig.app.clone().oneshot(chat_request()).await.unwrap();
    assert_eq!(stopped.status(), StatusCode::OK);
    let mut stopped = stopped.into_body().into_data_stream();
    let _ = stopped.next().await;

    // The second stream joins the running group and reads as fast as it can.
    let started = Instant::now();
    let reading = rig.app.clone().oneshot(chat_request()).await.unwrap();
    assert_eq!(reading.status(), StatusCode::OK);
    let raw = tokio::time::timeout(Duration::from_secs(15), read_all(&mut reading.into_body().into_data_stream()))
        .await
        .expect("the reading stream finished well inside the stall deadline");
    assert_eq!(streamed_text(&raw), (0..pieces).map(piece).collect::<String>());
    assert!(started.elapsed() < Duration::from_secs(15));

    // The reader that stopped comes back and still gets its whole answer.
    let raw = read_all(&mut stopped).await;
    assert_eq!(streamed_text(&raw), (0..pieces).map(piece).collect::<String>());
    assert!(raw.trim_end().ends_with("data: [DONE]"));
}

#[tokio::test]
async fn a_slow_reader_never_holds_the_generation_back_and_still_receives_every_byte() {
    let pieces = 20_000;
    let rig = rig(pieces, Duration::ZERO, Duration::from_secs(30));
    let response = rig.app.clone().oneshot(chat_request()).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body().into_data_stream();
    let mut raw = String::new();
    let mut frames = 0usize;
    while let Some(chunk) = body.next().await {
        raw.push_str(std::str::from_utf8(&chunk.unwrap()).unwrap());
        frames += 1;
        if frames == 3 {
            // The reader pauses: the model finishes without it.
            eventually("the model finishes while the reader pauses", Duration::from_secs(10), || rig.meter.stopped.load(Ordering::SeqCst)).await;
        } else if frames.is_multiple_of(97) {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    }
    let expected: String = (0..pieces).map(piece).collect();
    assert_eq!(streamed_text(&raw), expected, "the concatenated deltas are the generation, in order");
    assert!(raw.trim_end().ends_with("data: [DONE]"), "the stream ends normally");
    eventually("the settlement", Duration::from_secs(10), || !rig.settled.lock().unwrap().is_empty()).await;
    assert_eq!(*rig.settled.lock().unwrap(), [Settled::Done]);
}

/// Reads the rest of a stream a reader came back to and returns its one terminal error.
async fn the_terminal_error(raw: &mut String, body: &mut (impl futures::Stream<Item = Result<axum::body::Bytes, axum::Error>> + Unpin)) -> Value {
    raw.push_str(&read_all(body).await);
    let errors: Vec<Value> = sse_data(raw).into_iter().filter(|v| v.get("error").is_some()).collect();
    assert_eq!(errors.len(), 1, "one terminal error event: {raw}");
    assert!(raw.trim_end().ends_with("data: [DONE]"));
    errors[0].clone()
}

#[tokio::test]
async fn a_reader_that_stops_reading_is_cancelled_after_the_stall_deadline() {
    let rig = rig(usize::MAX, Duration::from_millis(5), Duration::from_millis(200));
    let response = rig.app.clone().oneshot(chat_request()).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body().into_data_stream();
    let mut raw = String::new();
    raw.push_str(std::str::from_utf8(&body.next().await.unwrap().unwrap()).unwrap());

    // The body is kept but not read: the stall deadline cancels the generation.
    eventually("the stalled generation stops", Duration::from_secs(10), || rig.meter.stopped.load(Ordering::SeqCst)).await;
    eventually("the settlement", Duration::from_secs(10), || !rig.settled.lock().unwrap().is_empty()).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(*rig.settled.lock().unwrap(), [Settled::Failed], "settled once, as a failure");

    // The reader comes back: what was queued, then a terminal error event.
    let error = the_terminal_error(&mut raw, &mut body).await;
    assert_eq!(error["error"]["code"], "timeout");
    assert!(error["error"]["message"].as_str().unwrap().contains("read none"), "{error}");
    drop(body);
    assert_eq!(rig.state.active(), 0, "the request's registration is released");
}

#[tokio::test]
async fn a_reader_past_the_unread_bound_is_cancelled_at_once() {
    let rig = rig(usize::MAX, Duration::ZERO, Duration::from_secs(30));
    let response = rig.app.clone().oneshot(chat_request()).await.unwrap();
    let mut body = response.into_body().into_data_stream();
    let mut raw = String::new();
    raw.push_str(std::str::from_utf8(&body.next().await.unwrap().unwrap()).unwrap());

    eventually("the generation stops at the bound", Duration::from_secs(10), || rig.meter.stopped.load(Ordering::SeqCst)).await;
    let emitted = rig.meter.emitted.load(Ordering::SeqCst);
    assert!(emitted <= STREAM_UNREAD_BYTES + raw.len() + 2 * PIECE_BYTES, "{emitted} bytes produced for a reader that read {}", raw.len());

    let error = the_terminal_error(&mut raw, &mut body).await;
    assert_eq!(error["error"]["code"], "timeout");
    assert!(error["error"]["message"].as_str().unwrap().contains("behind"), "{error}");
    eventually("the settlement", Duration::from_secs(10), || !rig.settled.lock().unwrap().is_empty()).await;
    assert_eq!(*rig.settled.lock().unwrap(), [Settled::Failed]);
}

#[tokio::test]
async fn a_reader_that_disconnects_stops_its_generation_at_once() {
    let rig = rig(usize::MAX, Duration::from_millis(1), Duration::from_secs(30));
    let response = rig.app.clone().oneshot(chat_request()).await.unwrap();
    let mut body = response.into_body().into_data_stream();
    let _ = body.next().await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(!rig.meter.stopped.load(Ordering::SeqCst));

    let dropped = Instant::now();
    drop(body);
    eventually("the generation stops", Duration::from_secs(5), || rig.meter.stopped.load(Ordering::SeqCst)).await;
    assert!(dropped.elapsed() < Duration::from_secs(5), "well inside the stall deadline");
    eventually("the settlement", Duration::from_secs(10), || !rig.settled.lock().unwrap().is_empty()).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(*rig.settled.lock().unwrap(), [Settled::Failed]);
    assert_eq!(rig.state.active(), 0);
}
