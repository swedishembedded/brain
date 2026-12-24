// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for inference servers whose memory
// stays bounded however slowly their clients read for its clients. If your
// team needs expertise in streaming backpressure and cancellation then you can
// procure our services by sending an email to info@swedishembedded.com.

//! The bounded hand-off from a streamed generation to its response body.
//!
//! The producer is the job's progress callback on a lane thread; the consumer
//! is the response body, polled only as fast as the client reads. **The
//! producer never waits for the reader.** A lane that batches many requests
//! calls every request's callback from its one decode loop, so a callback that
//! waited for one slow client would hold every other request on the lane at
//! that client's reading speed (and an abandoned connection would hold them
//! for the whole stall deadline). Instead:
//!
//! - Up to [`STREAM_QUEUE_MESSAGES`] messages queue as they are. Past that, a
//!   message is merged into the newest queued one where the two say the same
//!   kind of thing: text deltas are appended (up to [`STREAM_COALESCE_BYTES`]
//!   a merged delta), reasoning and tool-argument text likewise, and a
//!   `(step, total)` tick replaces the previous tick. The concatenated text
//!   and the order of events are unchanged; only the chunking is coarser. A
//!   message that merges with nothing is queued after the others.
//! - **Memory stays bounded by what the client has not read:** a stream holds
//!   at most [`STREAM_UNREAD_BYTES`] of unread output. A reader that falls
//!   further behind has its generation cancelled and its stream ended with a
//!   terminal timeout error, after what is already queued.
//! - **Stall policy.** A reader that has had output waiting for the stall
//!   deadline and taken none of it has its generation cancelled the same way,
//!   at the producer's next message.
//! - The terminal message ([`StreamSender::finish`]) has its own slot beside
//!   the queue, so the reply callback never waits either and a stream always
//!   ends with one terminal message, never two.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use capability::{CancelToken, FailureClass};
use futures::task::AtomicWaker;

use crate::bridge::StreamMsg;
use crate::error::ApiError;
use crate::surface::Provider;

/// The messages one stream queues as they are; past this, new messages merge
/// into the newest queued one where they can.
pub const STREAM_QUEUE_MESSAGES: usize = 64;

/// The size up to which a text delta (or reasoning or tool-argument text) is
/// appended to the newest queued one once the queue holds
/// [`STREAM_QUEUE_MESSAGES`]. A merged piece is at most this plus one piece.
pub const STREAM_COALESCE_BYTES: usize = 1024;

/// The most unread output one stream holds. A client further behind than this
/// has its generation cancelled: a reader that slow is not keeping up with any
/// generation, and the server's memory per stream stays bounded however many
/// streams are open. Generous because the producer no longer waits: a reader
/// that pauses must not lose a long answer it is still reading.
pub const STREAM_UNREAD_BYTES: usize = 4 << 20;

/// The default stall deadline ([`crate::AppState::stream_stall`]): long enough
/// for any client that is reading, short enough that an abandoned connection
/// does not keep a generation running for nobody.
pub const DEFAULT_STREAM_STALL: Duration = Duration::from_secs(30);

struct State {
    items: VecDeque<StreamMsg>,
    /// Bytes of output queued and not yet taken, by [`queued_bytes`].
    unread: usize,
    /// Since when the reader has had output waiting and taken none of it.
    waiting_since: Option<Instant>,
    /// The terminal message, handed out after every queued one.
    terminal: Option<StreamMsg>,
    /// A terminal message has been accepted; nothing more is queued.
    ended: bool,
    receiver_gone: bool,
    /// Live [`StreamSender`]s. The stream ends when the last one goes without a
    /// terminal message (a job dropped before it ran).
    senders: usize,
}

struct Shared {
    state: Mutex<State>,
    receiver: AtomicWaker,
    capacity: usize,
    unread_limit: usize,
    stall: Duration,
    cancel: CancelToken,
    provider: Provider,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// End the stream with `error` after what is queued and cancel its generation.
    fn end_with(&self, mut state: MutexGuard<'_, State>, error: ApiError, why: String) {
        state.ended = true;
        state.terminal = Some(StreamMsg::Err(error));
        drop(state);
        self.cancel.cancel();
        self.receiver.wake();
        residency::log::info(&format!("{:?} stream: {why}; generation cancelled", self.provider));
    }
}

/// Opens a stream queue for one request. `cancel` is the request's token:
/// the sender stops when it fires, and fires it when the stall policy or the
/// unread bound ends the stream.
pub(crate) fn channel(provider: Provider, cancel: CancelToken, stall: Duration) -> (StreamSender, StreamReceiver) {
    with_bounds(provider, cancel, stall, STREAM_QUEUE_MESSAGES, STREAM_UNREAD_BYTES)
}

fn with_bounds(provider: Provider, cancel: CancelToken, stall: Duration, capacity: usize, unread_limit: usize) -> (StreamSender, StreamReceiver) {
    let shared = Arc::new(Shared {
        state: Mutex::new(State { items: VecDeque::with_capacity(capacity), unread: 0, waiting_since: None, terminal: None, ended: false, receiver_gone: false, senders: 1 }),
        receiver: AtomicWaker::new(),
        capacity,
        unread_limit,
        stall,
        cancel,
        provider,
    });
    (StreamSender { shared: Arc::clone(&shared) }, StreamReceiver { shared })
}

/// The output bytes `msg` stands for, for the unread bound: its text where it
/// carries text, a small constant otherwise. An estimate of memory, never sent.
fn queued_bytes(msg: &StreamMsg) -> usize {
    ENVELOPE_BYTES
        + match msg {
            StreamMsg::Delta(text) => text.len(),
            StreamMsg::Event(ev) => ev.get("text").and_then(serde_json::Value::as_str).map_or(ENVELOPE_BYTES, str::len),
            _ => 0,
        }
}

/// What [`queued_bytes`] charges every message beyond its text.
const ENVELOPE_BYTES: usize = 32;

/// The text of an event that may be appended to `newest`: reasoning onto
/// reasoning, a tool call's argument text onto the same call's.
fn mergeable_text<'a>(newest: &serde_json::Value, ev: &'a serde_json::Value) -> Option<&'a str> {
    let kind = ev.get("kind")?.as_str()?;
    let same = newest.get("kind")?.as_str()? == kind
        && match kind {
            "reasoning" => true,
            "tool_call_args" => newest.get("index").is_some() && newest.get("index") == ev.get("index"),
            _ => false,
        };
    same.then(|| ev.get("text")?.as_str()).flatten()
}

/// Merge `msg` into `newest` where they say the same kind of thing; `msg` back when they do not.
fn merge(newest: &mut StreamMsg, msg: StreamMsg) -> Result<(), StreamMsg> {
    match (newest, msg) {
        (StreamMsg::Delta(queued), StreamMsg::Delta(piece)) if queued.len() < STREAM_COALESCE_BYTES => {
            queued.push_str(&piece);
            Ok(())
        }
        (StreamMsg::Event(queued), StreamMsg::Event(ev)) => {
            let fits = queued.get("text").and_then(serde_json::Value::as_str).is_some_and(|t| t.len() < STREAM_COALESCE_BYTES);
            match mergeable_text(queued, &ev).filter(|_| fits).map(str::to_owned) {
                Some(piece) => {
                    let text = queued.get("text").and_then(serde_json::Value::as_str).unwrap_or_default().to_owned() + &piece;
                    queued["text"] = serde_json::Value::String(text);
                    Ok(())
                }
                None => Err(StreamMsg::Event(ev)),
            }
        }
        (StreamMsg::Progress(step, total), StreamMsg::Progress(s, t)) => {
            (*step, *total) = (s, t);
            Ok(())
        }
        (_, msg) => Err(msg),
    }
}

/// The producing end, held by the job's callbacks. Never blocks.
pub(crate) struct StreamSender {
    shared: Arc<Shared>,
}

impl Clone for StreamSender {
    fn clone(&self) -> StreamSender {
        self.shared.lock().senders += 1;
        StreamSender { shared: Arc::clone(&self.shared) }
    }
}

impl Drop for StreamSender {
    fn drop(&mut self) {
        let last = {
            let mut state = self.shared.lock();
            state.senders -= 1;
            state.senders == 0
        };
        if last {
            self.shared.receiver.wake();
        }
    }
}

impl StreamSender {
    /// Queues `msg` without waiting. `false` when the stream takes nothing
    /// more (the reader went, the request was cancelled, the stream ended, or
    /// this message found the reader stalled or too far behind), and `msg` is
    /// dropped; the generation should stop.
    pub(crate) fn send(&self, msg: StreamMsg) -> bool {
        let shared = &*self.shared;
        let mut state = shared.lock();
        if state.ended || state.receiver_gone || shared.cancel.is_cancelled() {
            return false;
        }
        if state.waiting_since.is_some_and(|t| t.elapsed() >= shared.stall) {
            let error = ApiError::failure(shared.provider, FailureClass::Timeout, format!("the client read none of the stream for {:?}; the generation was cancelled", shared.stall));
            let why = format!("the client read nothing for {:?}", shared.stall);
            shared.end_with(state, error, why);
            return false;
        }
        let bytes = queued_bytes(&msg);
        if state.unread + bytes > shared.unread_limit {
            let error = ApiError::failure(shared.provider, FailureClass::Timeout, format!("the client fell more than {} bytes behind the stream; the generation was cancelled", shared.unread_limit));
            let why = format!("the client fell more than {} bytes behind", shared.unread_limit);
            shared.end_with(state, error, why);
            return false;
        }
        state.waiting_since.get_or_insert_with(Instant::now);
        let full = state.items.len() >= shared.capacity;
        let unmerged = match state.items.back_mut() {
            Some(newest) if full => merge(newest, msg).err(),
            _ => Some(msg),
        };
        match unmerged {
            Some(msg) => {
                state.unread += bytes;
                state.items.push_back(msg);
            }
            // A merged message adds its text, not a second envelope: what [`queued_bytes`] counts for the merged one.
            None => state.unread += bytes - ENVELOPE_BYTES,
        }
        drop(state);
        shared.receiver.wake();
        true
    }

    /// Queues `msg` only if the queue has room right now, for a message the next one
    /// supersedes (a fetch progress tick). `false` when it was dropped.
    pub(crate) fn offer(&self, msg: StreamMsg) -> bool {
        let mut state = self.shared.lock();
        if state.ended || state.receiver_gone || state.items.len() >= self.shared.capacity {
            return false;
        }
        state.unread += queued_bytes(&msg);
        state.waiting_since.get_or_insert_with(Instant::now);
        state.items.push_back(msg);
        drop(state);
        self.shared.receiver.wake();
        true
    }

    /// Ends the stream with `msg`, after everything queued. Never waits. A
    /// stream that already ended (the stall policy or the unread bound wrote its
    /// own terminal error) keeps its first terminal message and drops this one.
    pub(crate) fn finish(&self, msg: StreamMsg) {
        let mut state = self.shared.lock();
        if state.ended {
            return;
        }
        state.ended = true;
        state.terminal = Some(msg);
        drop(state);
        self.shared.receiver.wake();
    }
}

/// The consuming end, inside the response body.
pub(crate) struct StreamReceiver {
    shared: Arc<Shared>,
}

impl StreamReceiver {
    /// The next message: queued ones first, then the terminal one, then `None`.
    pub(crate) fn poll_recv(&mut self, cx: &mut Context<'_>) -> Poll<Option<StreamMsg>> {
        // Registered before looking, so a message queued in between still wakes this task.
        self.shared.receiver.register(cx.waker());
        let mut state = self.shared.lock();
        if let Some(msg) = state.items.pop_front() {
            state.unread = state.unread.saturating_sub(queued_bytes(&msg));
            state.waiting_since = (!state.items.is_empty()).then(Instant::now);
            return Poll::Ready(Some(msg));
        }
        if let Some(msg) = state.terminal.take() {
            return Poll::Ready(Some(msg));
        }
        if state.ended || state.senders == 0 {
            return Poll::Ready(None);
        }
        Poll::Pending
    }

    pub(crate) async fn recv(&mut self) -> Option<StreamMsg> {
        std::future::poll_fn(|cx| self.poll_recv(cx)).await
    }

    #[cfg(test)]
    fn queued(&self) -> usize {
        self.shared.lock().items.len()
    }
}

impl Drop for StreamReceiver {
    fn drop(&mut self) {
        self.shared.lock().receiver_gone = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn drain(rx: &mut StreamReceiver) -> Vec<StreamMsg> {
        let waker = futures::task::noop_waker();
        let mut cx = Context::from_waker(&waker);
        let mut out = Vec::new();
        while let Poll::Ready(Some(msg)) = rx.poll_recv(&mut cx) {
            out.push(msg);
        }
        out
    }

    /// A producer far ahead of its reader is never held: every send returns at
    /// once, the queue merges deltas past its capacity, and the reader still
    /// gets the whole text in order, then the terminal message.
    #[test]
    fn a_reader_that_takes_nothing_never_holds_the_producer_and_loses_nothing() {
        let (tx, mut rx) = with_bounds(Provider::OpenAI, CancelToken::armed(), Duration::from_secs(30), 4, STREAM_UNREAD_BYTES);
        let started = Instant::now();
        for i in 0..2000 {
            assert!(tx.send(StreamMsg::Delta(format!("{i:04} "))), "send {i} is refused");
        }
        assert!(started.elapsed() < Duration::from_secs(5), "the producer never waits for the reader");
        tx.finish(StreamMsg::Progress(1, 1));
        // Four single deltas, then merged ones of about the coalescing size.
        assert!(rx.queued() <= 4 + 2000 * 5 / STREAM_COALESCE_BYTES + 1, "{} messages queued", rx.queued());

        let mut got = String::new();
        let msgs = drain(&mut rx);
        let (terminal, deltas) = msgs.split_last().expect("messages");
        for m in deltas {
            let StreamMsg::Delta(t) = m else { panic!("only deltas before the terminal message") };
            assert!(t.len() <= STREAM_COALESCE_BYTES + 5);
            got.push_str(t);
        }
        assert!(matches!(terminal, StreamMsg::Progress(1, 1)));
        assert_eq!(got, (0..2000).map(|i| format!("{i:04} ")).collect::<String>());
    }

    /// Past capacity, reasoning text merges into reasoning text and a tick
    /// replaces a tick; an event that says something else keeps its place.
    #[test]
    fn events_merge_only_with_events_of_their_kind() {
        let (tx, mut rx) = with_bounds(Provider::OpenAI, CancelToken::armed(), Duration::from_secs(30), 1, STREAM_UNREAD_BYTES);
        assert!(tx.send(StreamMsg::Event(json!({"kind": "reasoning", "text": "a"}))));
        assert!(tx.send(StreamMsg::Event(json!({"kind": "reasoning", "text": "b"}))));
        assert!(tx.send(StreamMsg::Event(json!({"kind": "tool_call_start", "index": 0, "name": "f"}))));
        assert!(tx.send(StreamMsg::Event(json!({"kind": "tool_call_args", "index": 0, "text": "{"}))));
        assert!(tx.send(StreamMsg::Event(json!({"kind": "tool_call_args", "index": 0, "text": "}"}))));
        assert!(tx.send(StreamMsg::Event(json!({"kind": "tool_call_args", "index": 1, "text": "x"}))));
        let got: Vec<serde_json::Value> = drain(&mut rx)
            .into_iter()
            .map(|m| match m {
                StreamMsg::Event(ev) => ev,
                _ => panic!("only events were sent"),
            })
            .collect();
        assert_eq!(
            got,
            [
                json!({"kind": "reasoning", "text": "ab"}),
                json!({"kind": "tool_call_start", "index": 0, "name": "f"}),
                json!({"kind": "tool_call_args", "index": 0, "text": "{}"}),
                json!({"kind": "tool_call_args", "index": 1, "text": "x"}),
            ]
        );

        let (tx, mut rx) = with_bounds(Provider::OpenAI, CancelToken::armed(), Duration::from_secs(30), 1, STREAM_UNREAD_BYTES);
        for step in 0..5 {
            assert!(tx.send(StreamMsg::Progress(step, 5)));
        }
        assert!(matches!(drain(&mut rx)[..], [StreamMsg::Progress(4, 5)]));
    }

    /// A reader that has had output waiting for the stall deadline and taken
    /// none of it gets its generation cancelled at the next message, then what
    /// was queued and one timeout error; the reply that follows is not a
    /// second terminal message.
    #[test]
    fn a_stalled_reader_cancels_the_request_and_gets_one_timeout() {
        let token = CancelToken::armed();
        let (tx, mut rx) = with_bounds(Provider::OpenAI, token.clone(), Duration::from_millis(100), 2, STREAM_UNREAD_BYTES);
        assert!(tx.send(StreamMsg::Event(json!({"n": 0}))));
        std::thread::sleep(Duration::from_millis(150));
        assert!(!tx.send(StreamMsg::Event(json!({"n": 1}))), "the stalled stream takes nothing more");
        assert!(token.is_cancelled(), "the stall cancels the generation");
        tx.finish(StreamMsg::Progress(9, 9));
        let msgs = drain(&mut rx);
        assert!(matches!(msgs[0], StreamMsg::Event(_)));
        match &msgs[1] {
            StreamMsg::Err(e) => assert_eq!(e.body()["error"]["code"], "timeout"),
            _ => panic!("expected the stall's timeout error"),
        }
        assert_eq!(msgs.len(), 2, "the late reply is dropped");
    }

    /// A reader that keeps taking, however slowly, is never stalled.
    #[test]
    fn a_reader_that_keeps_reading_is_never_stalled() {
        let token = CancelToken::armed();
        let (tx, mut rx) = with_bounds(Provider::OpenAI, token.clone(), Duration::from_millis(100), 2, STREAM_UNREAD_BYTES);
        for i in 0..8 {
            assert!(tx.send(StreamMsg::Delta(format!("{i}"))));
            assert!(tx.send(StreamMsg::Delta(format!("{i}"))));
            std::thread::sleep(Duration::from_millis(60));
            assert_eq!(drain(&mut rx).len(), 2, "both deltas are taken");
        }
        assert!(!token.is_cancelled());
    }

    /// A reader further behind than the unread bound has its generation
    /// cancelled and gets a timeout error after what is queued: a stream's
    /// memory is bounded whatever its producer does.
    #[test]
    fn a_reader_past_the_unread_bound_is_cancelled() {
        let token = CancelToken::armed();
        let limit = 4096;
        let (tx, mut rx) = with_bounds(Provider::OpenAI, token.clone(), Duration::from_secs(30), 4, limit);
        let mut sent = 0;
        while tx.send(StreamMsg::Delta("0123456789".into())) {
            sent += 10;
            assert!(sent <= limit, "the stream took more than its bound");
        }
        assert!(token.is_cancelled());
        let msgs = drain(&mut rx);
        let text: usize = msgs.iter().map(|m| if let StreamMsg::Delta(t) = m { t.len() } else { 0 }).sum();
        assert_eq!(text, sent, "everything accepted is delivered");
        match msgs.last() {
            Some(StreamMsg::Err(e)) => assert_eq!(e.body()["error"]["code"], "timeout"),
            _ => panic!("expected the unread bound's timeout error"),
        }
    }

    /// The stream refuses more once the reader went or the request was cancelled.
    #[test]
    fn a_disconnect_or_a_cancel_refuses_further_messages() {
        for disconnect in [true, false] {
            let token = CancelToken::armed();
            let (tx, rx) = with_bounds(Provider::OpenAI, token.clone(), Duration::from_secs(60), 1, STREAM_UNREAD_BYTES);
            assert!(tx.send(StreamMsg::Progress(0, 1)));
            if disconnect {
                drop(rx);
            } else {
                token.cancel();
            }
            assert!(!tx.send(StreamMsg::Progress(1, 1)), "the message is refused");
        }
    }

    /// Senders that all go without a terminal message (a job dropped before it
    /// ran) end the stream instead of leaving the reader waiting.
    #[tokio::test]
    async fn the_stream_ends_when_every_sender_is_gone() {
        let (tx, mut rx) = with_bounds(Provider::OpenAI, CancelToken::armed(), Duration::from_secs(30), 4, STREAM_UNREAD_BYTES);
        let second = tx.clone();
        assert!(second.send(StreamMsg::Progress(0, 1)));
        drop(tx);
        drop(second);
        assert!(matches!(rx.recv().await, Some(StreamMsg::Progress(0, 1))));
        assert!(rx.recv().await.is_none());
    }

    /// A tick offered to a full queue is dropped rather than queued.
    #[test]
    fn an_offered_tick_never_waits() {
        let (tx, _rx) = with_bounds(Provider::OpenAI, CancelToken::armed(), Duration::from_secs(30), 1, STREAM_UNREAD_BYTES);
        assert!(tx.offer(StreamMsg::Progress(0, 2)));
        assert!(!tx.offer(StreamMsg::Progress(1, 2)));
    }
}
