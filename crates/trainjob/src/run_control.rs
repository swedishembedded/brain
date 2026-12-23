// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for steering a pretraining run while it trains - its learning rate, its data
// mixture, when it saves and when it stops - through the service that runs it, for its clients. If your team needs
// expertise in controllable long-running training jobs then you can procure our services by sending an email to
// info@swedishembedded.com.

//! The `control` input of a running `pretrain` job: a caller steers its own run through the job's inbox
//! ([`capability::inbox`], `POST /v1/jobs/{id}/control` or D-Bus `Input(job, "control", ...)`, each reaching only the
//! caller's job). The body is `{"if_version"?: N, "lr_scale"?: f, "checkpoint_now"?: bool, "stop_after"?: N,
//! "domain_weights"?: {"<domain>": w}}`: each update is numbered by the run's [`brain::RunControl`] and applied at the
//! next step boundary, recorded in the report's `control` with the step it took effect after and carried by the
//! resume state. With `if_version` the update is sent only on top of that version (a conflict otherwise), so a caller
//! never overrides an update it has not seen. `domain_weights` name the run's mixture domains (one left out is not
//! drawn); `checkpoint_now` needs a resumable run.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Duration;

use capability::inbox::{InputRefusal, InputRefusalKind, JobInput};
use serde::Deserialize;
use serde_json::json;

/// The input kind a pretraining run reads.
pub const KIND: &str = "control";
/// The longest control document accepted, in bytes.
pub const MAX_CONTROL_BYTES: usize = 16 * 1024;
/// How often the answering thread looks whether the run has ended.
const POLL: Duration = Duration::from_millis(50);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ControlDoc {
    if_version: Option<u64>,
    lr_scale: Option<f32>,
    #[serde(default)]
    checkpoint_now: bool,
    stop_after: Option<u32>,
    domain_weights: Option<BTreeMap<String, f64>>,
}

/// What a run can be steered by: its control handle, its mixture's domains in order (empty without a mixture), and
/// whether it keeps a resume state a `checkpoint_now` writes.
#[derive(Clone)]
pub struct Steerable {
    pub handle: brain::RunControl,
    pub domains: Vec<String>,
    pub resumable: bool,
}

impl Steerable {
    /// The update the document `body` asks for, checked, and the version it must be sent on top of.
    fn update_of(&self, body: &[u8]) -> Result<(Option<u64>, brain::ControlUpdate), String> {
        if body.len() > MAX_CONTROL_BYTES {
            return Err(format!("control: the document is {} bytes; at most {MAX_CONTROL_BYTES} are accepted", body.len()));
        }
        let doc: ControlDoc = serde_json::from_slice(body).map_err(|e| format!("control: {e}"))?;
        if doc.checkpoint_now && !self.resumable {
            return Err("control: checkpoint_now writes the run's resume state, and this run names no resume_key".to_string());
        }
        if doc.stop_after == Some(0) {
            return Err("control: stop_after is a positive number of steps".to_string());
        }
        let domain_weights = match doc.domain_weights {
            None => None,
            Some(_) if self.domains.is_empty() => return Err("control: domain_weights steer a run's mixture, and this run draws no mixture".to_string()),
            Some(named) => {
                if let Some(unknown) = named.keys().find(|d| !self.domains.contains(d)) {
                    return Err(format!("control: domain_weights name {unknown:?}, which is not one of the run's mixture domains {:?}", self.domains));
                }
                Some(self.domains.iter().map(|d| named.get(d).copied().unwrap_or(0.0) as f32).collect())
            }
        };
        let update = brain::ControlUpdate { lr_scale: doc.lr_scale, checkpoint_now: doc.checkpoint_now, stop_after: doc.stop_after, domain_weights };
        if update == brain::ControlUpdate::default() {
            return Err("control: the document asks for nothing".to_string());
        }
        Ok((doc.if_version, update))
    }

    /// One input: a control update sent, or why not.
    fn answer(&self, input: JobInput) {
        if input.kind != KIND {
            let kind = input.kind.clone();
            input.answer(Err(InputRefusal::new(InputRefusalKind::Invalid, format!("a pretraining run takes control input, not {kind:?}"))));
            return;
        }
        let reply = match self.update_of(&input.body) {
            Err(why) => Err(InputRefusal::new(InputRefusalKind::Invalid, why)),
            Ok((seen, update)) => {
                let sent = match seen {
                    Some(seen) => self.handle.send_if(seen, update),
                    None => self.handle.send(update).map(Some),
                };
                match sent {
                    Ok(Some(version)) => Ok(json!({"version": version, "applies": "at the next step boundary"})),
                    Ok(None) => Err(InputRefusal::new(InputRefusalKind::Conflict, format!("control: if_version {} is not the run's last update", seen.unwrap_or_default())).with_detail(json!({"version": self.handle.version()}))),
                    Err(why) => Err(InputRefusal::new(InputRefusalKind::Invalid, format!("control: {why}"))),
                }
            }
        };
        input.answer(reply);
    }
}

/// The thread answering a run's control input until the run ends: dropped, it stops answering (later input is refused
/// as gone) and is joined.
pub struct Answering {
    done: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

/// Answer the inputs `receiver` brings with `steer` on a thread of its own.
pub fn answer(receiver: mpsc::Receiver<JobInput>, steer: Steerable) -> Answering {
    let done = Arc::new(AtomicBool::new(false));
    let stop = Arc::clone(&done);
    let thread = std::thread::spawn(move || {
        while !stop.load(Ordering::SeqCst) {
            match receiver.recv_timeout(POLL) {
                Ok(input) => steer.answer(input),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
    });
    Answering { done, thread: Some(thread) }
}

impl Drop for Answering {
    fn drop(&mut self) {
        self.done.store(true, Ordering::SeqCst);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
