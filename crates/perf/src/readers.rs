// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for inference servers that keep every tenant fast while some of their
// clients read slowly or not at all, for its clients. If your team needs expertise in streaming isolation under
// many concurrent clients then you can procure our services by sending an email to info@swedishembedded.com.

//! **Antagonist stream readers**: clients that read a streamed generation slowly, or stop reading it, kept open
//! beside a run's measured requests.
//!
//! The measured requests read as fast as the server writes. What a served engine owes them is that no other client
//! can slow them down by how it reads its own stream: a phone on a bad link, a tab in the background, a process that
//! hung with its socket open. A run with [`Readers`] keeps that many such streams open for its whole measurement, each
//! reopened when it ends, and the measured requests' latency and goodput are compared with and without them (or
//! between two builds under the same antagonists).
//!
//! Spec grammar (`--readers`): comma-separated `slow:<N>@<ms>` (N streams that take one body chunk per `ms`),
//! `abandoned:<N>@<ms>` (N streams that take their first chunk, then nothing for `ms`, then hang up) and
//! `output:<N>` (the tokens each antagonist asks for; default [`DEFAULT_OUTPUT`]).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// The tokens an antagonist asks for unless the spec says otherwise: long enough that its stream outlives any queue
/// between the model and the reader.
pub const DEFAULT_OUTPUT: usize = 2048;

/// How many antagonist streams a run keeps open, and how each reads.
#[derive(Clone, Debug, PartialEq)]
pub struct Readers {
    pub slow: usize,
    /// A slow reader takes one body chunk per this interval.
    pub slow_every: Duration,
    pub abandoned: usize,
    /// An abandoned reader takes its first chunk, then nothing for this long, then hangs up.
    pub abandoned_hold: Duration,
    /// Tokens each antagonist asks for.
    pub output: usize,
}

impl Readers {
    /// Parse the `--readers` grammar of the module doc. Every field is validated; an unknown key, a zero count with
    /// an interval, or a zero interval is refused rather than read as "none".
    pub fn parse(spec: &str) -> Result<Readers, String> {
        let mut r = Readers { slow: 0, slow_every: Duration::ZERO, abandoned: 0, abandoned_hold: Duration::ZERO, output: DEFAULT_OUTPUT };
        let bad = |part: &str, why: &str| format!("--readers {spec:?}: {part:?} {why} (slow:<N>@<ms>, abandoned:<N>@<ms>, output:<N>)");
        for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (key, value) = part.split_once(':').ok_or_else(|| bad(part, "has no value"))?;
            let positive = |s: &str| s.parse::<u64>().ok().filter(|&n| n > 0).ok_or_else(|| bad(part, "needs a positive integer"));
            match key {
                "slow" | "abandoned" => {
                    let (n, ms) = value.split_once('@').ok_or_else(|| bad(part, "needs <N>@<ms>"))?;
                    let (n, every) = (positive(n)? as usize, Duration::from_millis(positive(ms)?));
                    if key == "slow" {
                        (r.slow, r.slow_every) = (n, every);
                    } else {
                        (r.abandoned, r.abandoned_hold) = (n, every);
                    }
                }
                "output" => r.output = positive(value)? as usize,
                _ => return Err(bad(part, "is not a reader kind")),
            }
        }
        if r.slow + r.abandoned == 0 {
            return Err(format!("--readers {spec:?} opens no antagonist stream"));
        }
        Ok(r)
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "slow": self.slow,
            "slow_every_ms": self.slow_every.as_millis() as u64,
            "abandoned": self.abandoned,
            "abandoned_hold_ms": self.abandoned_hold.as_millis() as u64,
            "output": self.output,
        })
    }
}

/// What the antagonists did, for the artifact's counters.
#[derive(Default)]
pub struct Tally {
    opened: AtomicU64,
    /// Streams that ended with an error event whose code is `timeout` (the server gave up on a reader).
    timed_out: AtomicU64,
    /// Body chunks the slow readers took.
    chunks: AtomicU64,
    /// Streams that could not open (refused, failed) - a run whose antagonists never ran measured nothing extra.
    refused: AtomicU64,
}

impl Tally {
    pub fn counters(&self) -> Vec<(String, serde_json::Value)> {
        let get = |a: &AtomicU64| serde_json::Value::from(a.load(Ordering::Relaxed));
        vec![
            ("antagonist_streams_opened".into(), get(&self.opened)),
            ("antagonist_streams_timed_out".into(), get(&self.timed_out)),
            ("antagonist_slow_chunks".into(), get(&self.chunks)),
            ("antagonist_streams_refused".into(), get(&self.refused)),
        ]
    }
}

/// The running antagonists of one target. Dropping it stops them: each loop sees the flag at its next chunk or
/// wake-up and hangs up.
pub struct Antagonists {
    stop: Arc<AtomicBool>,
    pub tally: Arc<Tally>,
}

impl Drop for Antagonists {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// How often a holding or sleeping antagonist looks at the stop flag.
const STOP_POLL: Duration = Duration::from_millis(50);

/// Start `readers` on `rt`. `request(n)` builds the n-th antagonist's streaming request (the caller owns the request
/// shape so antagonists hit exactly the route the measured requests do).
pub fn start(
    rt: &tokio::runtime::Runtime,
    router: axum::Router,
    readers: &Readers,
    request: Arc<dyn Fn(u64) -> axum::http::Request<axum::body::Body> + Send + Sync>,
) -> Antagonists {
    let stop = Arc::new(AtomicBool::new(false));
    let tally = Arc::new(Tally::default());
    let next = Arc::new(AtomicU64::new(0));
    let kinds = std::iter::repeat_n(Kind::Slow(readers.slow_every), readers.slow).chain(std::iter::repeat_n(Kind::Abandoned(readers.abandoned_hold), readers.abandoned));
    for kind in kinds {
        let (router, request, stop, tally, next) = (router.clone(), Arc::clone(&request), Arc::clone(&stop), Arc::clone(&tally), Arc::clone(&next));
        rt.spawn(async move {
            while !stop.load(Ordering::Relaxed) {
                let req = request(next.fetch_add(1, Ordering::Relaxed));
                one_stream(&router, req, kind, &stop, &tally).await;
            }
        });
    }
    Antagonists { stop, tally }
}

#[derive(Clone, Copy)]
enum Kind {
    Slow(Duration),
    Abandoned(Duration),
}

/// Sleep `total`, waking early when `stop` is set. `true` when it was.
async fn sleep_unless_stopped(total: Duration, stop: &AtomicBool) -> bool {
    let mut left = total;
    while !left.is_zero() {
        if stop.load(Ordering::Relaxed) {
            return true;
        }
        let nap = left.min(STOP_POLL);
        tokio::time::sleep(nap).await;
        left -= nap;
    }
    stop.load(Ordering::Relaxed)
}

async fn one_stream(router: &axum::Router, req: axum::http::Request<axum::body::Body>, kind: Kind, stop: &AtomicBool, tally: &Tally) {
    use futures::StreamExt;
    use tower::ServiceExt;

    tally.opened.fetch_add(1, Ordering::Relaxed);
    let resp = match router.clone().oneshot(req).await {
        Ok(r) if r.status().is_success() => r,
        _ => {
            tally.refused.fetch_add(1, Ordering::Relaxed);
            // A refused antagonist retries after a pause rather than spinning against a full server.
            sleep_unless_stopped(Duration::from_millis(200), stop).await;
            return;
        }
    };
    let mut body = resp.into_body().into_data_stream();
    match kind {
        Kind::Abandoned(hold) => {
            let _ = body.next().await;
            sleep_unless_stopped(hold, stop).await;
            // Dropping the body is the hang-up.
        }
        Kind::Slow(every) => {
            let mut timed_out = false;
            while let Some(chunk) = body.next().await {
                let Ok(bytes) = chunk else { break };
                tally.chunks.fetch_add(1, Ordering::Relaxed);
                timed_out |= std::str::from_utf8(&bytes).is_ok_and(|s| s.contains("\"code\":\"timeout\""));
                if sleep_unless_stopped(every, stop).await {
                    return;
                }
            }
            if timed_out {
                tally.timed_out.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_grammar_reads_every_kind_and_refuses_what_it_cannot_honour() {
        let r = Readers::parse("slow:2@250, abandoned:1@10000, output:512").expect("valid spec");
        assert_eq!(r, Readers { slow: 2, slow_every: Duration::from_millis(250), abandoned: 1, abandoned_hold: Duration::from_secs(10), output: 512 });
        assert_eq!(Readers::parse("abandoned:3@100").unwrap().output, DEFAULT_OUTPUT);
        for bad in ["", "slow:0@100", "slow:1@0", "slow:1", "fast:1@10", "output:9", "slow:x@10"] {
            assert!(Readers::parse(bad).is_err(), "{bad:?} must be refused");
        }
    }
}
