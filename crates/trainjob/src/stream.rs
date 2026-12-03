// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training a served policy online, on the rollout groups an orchestrator
// produces against the same server while it trains, for its clients. If your team needs expertise in asynchronous
// policy-gradient training with bounded staleness and backpressure then you can procure our services by sending an
// email to info@swedishembedded.com.

//! A policy-gradient job fed while it runs: `brain/train` with `stream` instead of `data`.
//!
//! The job is created like any training job (`POST /v1/jobs`, D-Bus `Subscribe`) and then takes input from its
//! client through the job's inbox ([`capability::inbox`]): `records` (a JSONL body of training-record contract v2
//! rollout records forming complete groups) and `finish`. The records go through [`brain::RolloutStream`] (the batch
//! path's checks, the group advantages on arrival, the token-bounded queue, deduplication by group key; see
//! [`rl::objective::stream_pg`]), and the fine-tune trains a step whenever `step_tokens` policy tokens are queued.
//! Every `publish_every` steps the adapter is offered to the serving bank under `publish_adapter` as its next version
//! ([`crate::bank`]), and staleness is measured against that version. `finish` trains what is queued, publishes the
//! final adapter (to the bank and the artifact store, as a batch run's) and ends the job.
//!
//! **Receipts.** The job's events carry, beside each `step`: `applied {step, groups}` once a step's update is taken
//! (`skipped` names why when a guard skipped it), `committed {step, groups}` once a training state holding that update
//! is written (`checkpoint_every`, a stop, and the job's completion), `dropped {reason, groups}` for groups too stale to
//! train, and `published {version, digest, step, lineage}` once a version is routable. `lineage` is the version's
//! run-level identity, `{run, epoch, update, base_digest, adapter_digest}`, which its card records and every reply it
//! decodes names (`brain.adapter.lineage`): the run is the resume key (or `job:<hex>` drawn for a run without one,
//! named in the `stream` frame, beside the base's `tokenizer_digest`), the update the step. The consumed keys ride in the training
//! state, so a job that resumes the run (`resume_key`) answers every committed key as a duplicate; a client re-sends
//! every group it has no `committed` receipt for.
//!
//! **Epochs.** The first frame (`stream`) and every answer carry the run's epoch, one more for each job that continued
//! it ([`crate::runs::Record::epoch`]). A job that ended (a server restart included) leaves its id unknown to the
//! surface, so the client's next call is refused; a client that names the epoch it believes in (`?epoch=N`) is refused
//! with the current one when another job has taken the run over since.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use capability::inbox::{InputRefusal, InputRefusalKind, InputReply, JobInput};
use capability::{Blob, Invocation, Progress};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::job::{self, Inputs, JobEnv, RunFiles, Staged, Trained, Workdir};
use crate::request::{Objective, Params, Request, Source, SourceDoc};
use crate::store::{ArtifactStore, Digest};

/// The most optimiser steps a stream runs, and what one without `max_steps` runs: open-ended, at its peak rate.
pub const MAX_STREAM_STEPS: u32 = brain::OPEN_ENDED_STREAM_STEPS;
/// The most policy tokens one step trains.
pub const MAX_STEP_TOKENS: u64 = 1 << 24;
/// The most policy tokens a queue holds.
pub const MAX_QUEUE_TOKENS: u64 = 1 << 26;
/// The most published versions a stream keeps served under ids of their own: each holds a slot of the bank's.
pub const MAX_RETAINED_VERSIONS: u32 = 16;
/// The versions of whole weights a stream keeps served when its document names no `retain_versions`.
pub const DEFAULT_RETAINED_WEIGHT_VERSIONS: usize = 2;
/// The longest `stream` document accepted, in bytes.
pub const MAX_STREAM_DOCUMENT_BYTES: usize = 16 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamDoc {
    publish_adapter: Option<String>,
    publish_weights: Option<String>,
    publish_every: u32,
    step_tokens: u64,
    queue_tokens: u64,
    max_staleness: Option<u64>,
    max_steps: Option<u32>,
    top_k: Option<u64>,
    support: Option<u64>,
    start_adapter: Option<SourceDoc>,
    start_weights: Option<StartWeightsDoc>,
    retain_versions: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StartWeightsDoc {
    version: String,
}

/// What a stream job trains and publishes, and the id its versions are served under.
#[derive(Clone, Debug, PartialEq)]
pub enum Publish {
    /// A LoRA adapter, served as release `<id>` of the one adapter id (`<vendor>/<repo>:<owner>:<name>:<tag>`).
    Adapter(String),
    /// Every weight of the base, each version served as a model of its own, `<id>-v<N>`, for an `<id>` of the same form
    /// as an adapter's (`<vendor>/<repo>:<owner>:<name>:<tag>`; [`llmserve::weight_versions`]).
    Weights(String),
}

impl Publish {
    pub fn id(&self) -> &str {
        match self {
            Publish::Adapter(id) | Publish::Weights(id) => id,
        }
    }
}

/// The `stream` document of a request.
#[derive(Clone, Debug, PartialEq)]
pub struct StreamRefs {
    pub publish: Publish,
    pub publish_every: u32,
    pub step_tokens: usize,
    pub queue_tokens: usize,
    pub max_staleness: Option<u64>,
    pub max_steps: Option<u32>,
    /// The sampler top-K every record carries, for the score-centred estimator.
    pub top_k: Option<usize>,
    /// The widest sampler support a record may carry per token (`behavior_support_*`).
    pub support: Option<usize>,
    pub start_adapter: Option<Source>,
    /// A run over whole weights starts from the weights of this version, a model of this server served as a version of
    /// whole weights (its version id, [`llmserve::version_retention::version_id`]), instead of from its base.
    pub start_weights: Option<String>,
    /// How many of the newest published versions are also served under an id of their own (`<id>-v<N>`), so a
    /// client can stay on the version it started on, each also kept in the artifact store (named in its published
    /// frame's `artifact_digest`) so a later run can start from it; 0 serves and keeps none. For whole weights, how
    /// many versions are served at all (at least one; [`DEFAULT_RETAINED_WEIGHT_VERSIONS`] when unnamed).
    pub retain_versions: usize,
}

impl StreamRefs {
    /// Parses and bounds the document; unknown fields are refused.
    pub fn parse(text: &str) -> Result<StreamRefs, String> {
        let refuse = |why: String| Err(format!("stream: {why}"));
        if text.len() > MAX_STREAM_DOCUMENT_BYTES {
            return refuse(format!("the document is {} bytes; at most {MAX_STREAM_DOCUMENT_BYTES} are accepted", text.len()));
        }
        let doc: StreamDoc = serde_json::from_str(text).map_err(|e| format!("stream: {e}"))?;
        let (publish, field) = match (doc.publish_adapter, doc.publish_weights) {
            (Some(id), None) => (Publish::Adapter(id), "publish_adapter"),
            (None, Some(id)) => (Publish::Weights(id), "publish_weights"),
            _ => return refuse("name exactly one of publish_adapter (a LoRA adapter's versions) and publish_weights (every weight of the base, a model per version)".to_string()),
        };
        // Each version is served as `<id>-v<N>`, an adapter-shaped reference like any served fine-tune's id.
        if !brain_modelref::ModelRef::parse(publish.id()).is_ok_and(|r| r.adapter().is_some()) {
            return refuse(format!("{field} {:?} does not name a policy: <vendor>/<repo>:<owner>:<name>:<tag>, as the server offers an adapter", publish.id()));
        }
        if publish.id().len() > crate::request::MAX_ADAPTER_ID_LEN {
            return refuse(format!("the published id is longer than {} characters", crate::request::MAX_ADAPTER_ID_LEN));
        }
        if !(1..=MAX_STREAM_STEPS).contains(&doc.publish_every) {
            return refuse(format!("publish_every must be 1 to {MAX_STREAM_STEPS} steps"));
        }
        if !(1..=MAX_STEP_TOKENS).contains(&doc.step_tokens) {
            return refuse(format!("step_tokens must be 1 to {MAX_STEP_TOKENS}"));
        }
        if !(doc.step_tokens..=MAX_QUEUE_TOKENS).contains(&doc.queue_tokens) {
            return refuse(format!("queue_tokens must be step_tokens ({}) to {MAX_QUEUE_TOKENS}: the queue holds at least one step", doc.step_tokens));
        }
        if doc.max_steps.is_some_and(|n| !(1..=MAX_STREAM_STEPS).contains(&n)) {
            return refuse(format!("max_steps must be 1 to {MAX_STREAM_STEPS}"));
        }
        if doc.top_k.is_some_and(|k| !(1..=brain::MAX_STREAM_TOP_K as u64).contains(&k)) {
            return refuse(format!("top_k must be 1 to {}", brain::MAX_STREAM_TOP_K));
        }
        if doc.support.is_some_and(|n| !(1..=brain::MAX_STREAM_SUPPORT as u64).contains(&n)) {
            return refuse(format!("support must be 1 to {}", brain::MAX_STREAM_SUPPORT));
        }
        if doc.retain_versions.is_some_and(|n| n > MAX_RETAINED_VERSIONS) {
            return refuse(format!("retain_versions must be 0 to {MAX_RETAINED_VERSIONS}"));
        }
        if matches!(publish, Publish::Weights(_)) && doc.start_adapter.is_some() {
            return refuse("a run over whole weights starts from its base: name the checkpoint to continue as the job's base, not a start_adapter".to_string());
        }
        if matches!(publish, Publish::Adapter(_)) && doc.start_weights.is_some() {
            return refuse("start_weights is the weights a run over whole weights starts from; an adapter run starts from a start_adapter".to_string());
        }
        let retain_versions = match &publish {
            Publish::Weights(_) if doc.retain_versions == Some(0) => return refuse("retain_versions must be at least 1 for publish_weights: a published version is a served model".to_string()),
            Publish::Weights(_) => doc.retain_versions.map_or(DEFAULT_RETAINED_WEIGHT_VERSIONS, |n| n as usize),
            Publish::Adapter(_) => doc.retain_versions.unwrap_or(0) as usize,
        };
        let start_adapter = doc.start_adapter.map(|s| s.resolve("start_adapter").map_err(|e| format!("stream: {}", e.trim_start_matches("data.")))).transpose()?;
        if let Some(Source::Blob(name)) = &start_adapter {
            if name != "adapter" {
                return refuse(format!("start_adapter names the input blob {name:?}; the starting adapter is the input \"adapter\""));
            }
        }
        Ok(StreamRefs { publish, publish_every: doc.publish_every, step_tokens: doc.step_tokens as usize, queue_tokens: doc.queue_tokens as usize, max_staleness: doc.max_staleness, max_steps: doc.max_steps, top_k: doc.top_k.map(|k| k as usize), support: doc.support.map(|n| n as usize), start_adapter, start_weights: doc.start_weights.map(|s| s.version), retain_versions })
    }

    pub fn digests(&self) -> Vec<Digest> {
        match &self.start_adapter {
            Some(Source::Digest(d)) => vec![*d],
            _ => Vec::new(),
        }
    }

    /// The call carries the starting adapter's blob when the document names it, and no other.
    pub(crate) fn check_attached(&self, inv: &Invocation) -> Result<(), String> {
        let named = matches!(self.start_adapter, Some(Source::Blob(_)));
        match (named, inv.blobs.keys().next()) {
            (true, None) => Err("stream: the input blob \"adapter\" is named but not attached".to_string()),
            (false, Some(extra)) => Err(format!("stream: the input blob \"{extra}\" is attached but the document does not use it")),
            (true, Some(_)) if inv.blobs.len() > 1 || !inv.blobs.contains_key("adapter") => Err("stream: a stream job takes the input blob \"adapter\" alone".to_string()),
            _ => Ok(()),
        }
    }
}

/// The settings of the request a stream cannot honour, refused before a job exists.
pub(crate) fn check_request(params: &Params, refs: &StreamRefs) -> Result<(), String> {
    let refuse = |why: &str| Err(format!("train: stream: {why}"));
    if params.objective != Objective::PolicyGradient {
        return refuse(&format!("a stream trains the policy gradient; the objective is {}", params.objective.name()));
    }
    let foreign = [
        (params.cards != 1, "cards"),
        (params.job.is_some(), "job"),
        (params.grad_accum != 1, "grad_accum (a step is cut by step_tokens)"),
        (params.eval_every > 0, "eval_every"),
        (params.keep_evaluations, "keep_evaluations"),
        (params.replay_share.is_some(), "replay_share"),
        (params.distill_teacher.is_some(), "distill_teacher"),
    ];
    if let Some((_, name)) = foreign.iter().find(|(named, _)| *named) {
        return refuse(&format!("{name} is not taken by a stream job"));
    }
    let config = crate::job::policy_gradient_config(params)?;
    match &refs.publish {
        Publish::Adapter(_) => {
            if params.adapter_id.is_some() {
                return refuse("the adapter is written under stream.publish_adapter; drop adapter_id");
            }
            if params.train_precision.is_some() {
                return refuse("train_precision is the precision of a run over every weight: this stream trains an adapter (publish_weights trains the weights)");
            }
        }
        Publish::Weights(_) => {
            // What an adapter is, a run over every weight has none of; its base is the checkpoint it trains.
            let adapter = [
                (params.rank.is_some(), "rank"),
                (params.alpha.is_some(), "alpha"),
                (params.adapter_id.is_some(), "adapter_id"),
                (params.base_format.is_some(), "base_format (the weights train in train_precision)"),
                (params.pack_answers, "pack_answers"),
                (params.return_adapter, "return_adapter (a run over every weight leaves a checkpoint)"),
            ];
            if let Some((_, name)) = adapter.iter().find(|(named, _)| *named) {
                return refuse(&format!("{name} belongs to an adapter; publish_weights trains every weight of the base"));
            }
            if let Some(spec) = &params.train_precision {
                brain::TrainPrecision::parse(spec).map_err(|e| format!("train: stream: train_precision: {e}"))?;
            }
            // A full-weight run holds no frozen copy of the policy it trains.
            crate::job::full_policy_gradient_config(params)?.validate_direct_weights().map_err(|why| format!("train: stream: {why}"))?;
        }
    }
    brain::check_streamable(&config, refs.top_k).map_err(|why| format!("train: stream: {why}"))
}

/// What a stream job needs of the server beyond the request: a bank to publish to and a surface that delivers input.
pub(crate) fn admit(env: &JobEnv, refs: &StreamRefs, inv: &Invocation) -> Result<(), String> {
    let Some(bank) = env.bank.get() else {
        return Err("train: stream: this server offers no adapter bank to publish the policy to (serve a base with --adapter-slots, --serve-adapters or another adapter flag)".to_string());
    };
    if let Publish::Weights(id) = &refs.publish {
        if !bank.serves_weights(id) {
            return Err(format!("train: stream: this server serves no base that {id} names as the policy to publish versions of whole weights under (the id starts with the served base's `<vendor>/<repo>`)"));
        }
    }
    if let Some(version) = &refs.start_weights {
        if bank.weights_snapshot(version).is_none() {
            return Err(format!("train: stream: start_weights {version:?} is not a version of whole weights this server serves (a version id from a publish_weights stream, held or retained)"));
        }
    }
    if !inv.inbox.is_armed() {
        return Err("train: stream: a stream job takes its records from the surface that started it (HTTP POST /v1/jobs, D-Bus Subscribe), and this call came without one".to_string());
    }
    // Records sent before the job starts wait for it.
    inv.inbox.will_read();
    Ok(())
}

/// The starting adapter, when the document names one, in the job's directory.
pub(crate) fn stage(refs: &StreamRefs, blobs: &BTreeMap<String, Blob>, store: Option<&ArtifactStore>, work: &Workdir) -> Result<Staged, String> {
    let start_adapter = match &refs.start_adapter {
        Some(source) => {
            let dest = work.path().join("start-adapter");
            job::bring(source, blobs, store, work.staging(), &dest)?;
            Some(dest)
        }
        None => None,
    };
    Ok(Staged { start_adapter, ..Staged::default() })
}

/// A streamed run's adapter and report, and the keys it trained since its last saved state.
pub(crate) struct Streamed {
    pub(crate) trained: Trained,
    pub(crate) uncommitted: Vec<String>,
}

/// The groups of an `applied`, `dropped` or `committed` frame.
fn groups_of(frame: &Value) -> Vec<String> {
    frame["groups"].as_array().into_iter().flatten().filter_map(|g| g.as_str().map(str::to_string)).collect()
}

/// Trains `request`'s stream, reporting every step and receipt as a frame, while a thread answers the job's input.
#[allow(clippy::too_many_arguments)]
pub(crate) fn train(env: &JobEnv, request: &Request, inputs: &Inputs<'_>, files: &RunFiles, inv: &Invocation, epoch: u64, began: Instant, progress: &mut dyn FnMut(Progress)) -> Result<Streamed, String> {
    let refs = request.stream.as_ref().expect("a stream request");
    let bank = env.bank.get().cloned().ok_or("train: stream: this server offers no adapter bank to publish the policy to")?;
    let receiver = inv.inbox.take().ok_or("train: stream: the job's input was taken already, or this call came without one")?;
    let steps = refs.max_steps.unwrap_or(MAX_STREAM_STEPS);
    // A run that continues one whose versions are served already serves from the start; any other offers the policy
    // it starts from as its first version, which its first rollouts are drawn from.
    let served_already = bank.identity(refs.publish.id()).is_some();
    let run = run_id(request);
    let publish_id = refs.publish.id().to_string();
    let mut ft = job::fine_tune_settings(request, inputs.base_dir, None, files)?.adapter_id(publish_id.as_str()).publish_every(refs.publish_every).publish_initial(!served_already).steps(steps).run_lineage(run.as_str(), epoch);
    if let Some(path) = &inputs.staged.start_adapter {
        ft = ft.continue_from(path);
    }
    let cancel = inv.cancel.clone();
    let stream = Arc::new(ft.open_rollout_stream(refs.step_tokens, refs.queue_tokens, refs.max_staleness, refs.top_k, refs.support, move || !cancel.is_cancelled(), inv.lease.clone()).map_err(job::trainer_failure)?);
    let ft = ft.rollout_stream(&stream);
    let published_at_start = bank.identity(refs.publish.id()).map_or(0, |identity| identity.version);
    stream.set_version(published_at_start);
    progress(Progress::event(0, steps, json!({"type": "stream", "run": run, "epoch": epoch, "tokenizer_digest": stream.tokenizer_digest(), "publish_adapter": publish_id, "version": published_at_start, "step_tokens": refs.step_tokens, "queue_tokens": refs.queue_tokens, "max_staleness": refs.max_staleness})));

    let done = Arc::new(AtomicBool::new(false));
    let hold: Option<OwnedHold> = (refs.retain_versions > 0).then(|| {
        let (bank, publish_id) = (Arc::clone(&bank), refs.publish.id().to_string());
        Box::new(move |version: u64, held: bool| bank.hold_version(&publish_id, version, held)) as OwnedHold
    });
    let listener = spawn_input_thread(receiver, Arc::clone(&stream), epoch, Arc::clone(&done), hold)?;
    // Frames the publisher made, emitted with the step they belong to; the keys trained and not yet in a saved state.
    let published: RefCell<Vec<Value>> = RefCell::new(Vec::new());
    let last_published: RefCell<Option<u32>> = RefCell::new(None);
    let mut open: Vec<String> = Vec::new();
    let emit = |frames: Vec<Value>, open: &mut Vec<String>, progress: &mut dyn FnMut(Progress)| emit_frames(frames, open, steps, progress);
    let mut publish = |step: u32, path: &std::path::Path| -> std::io::Result<()> {
        // A retained version is kept in the artifact store too, so a client can continue a later run from it.
        let artifact = match (&env.store, refs.retain_versions > 0) {
            (Some(store), true) => Some(store.publish(path).map_err(|e| std::io::Error::other(job::store_failure(&e)))?.0.hex()),
            _ => None,
        };
        let (identity, version_id) = bank.publish_retaining(&publish_id, path, refs.retain_versions).map_err(std::io::Error::other)?;
        std::fs::remove_file(path).ok();
        // The bank read the identity from the card this run wrote: it must be this run's, at this step.
        let lineage = identity.lineage.as_ref().filter(|l| l.run == run && l.epoch == epoch && l.update == step).ok_or_else(|| std::io::Error::other(format!("publishing adapter {publish_id}: the served release names {:?}, not run {run:?} epoch {epoch} update {step}", identity.lineage)))?;
        stream.set_version(identity.version);
        let mut frame = json!({"type": "published", "version": identity.version, "digest": identity.digest, "step": step, "lineage": lineage});
        if let Some(version_id) = version_id {
            frame["version_id"] = json!(version_id);
        }
        if let Some(artifact) = artifact {
            frame["artifact_digest"] = json!(artifact);
        }
        published.borrow_mut().push(frame);
        *last_published.borrow_mut() = Some(step);
        Ok(())
    };
    let outcome = ft.run_publishing(
        &inv.cancel,
        |step| {
            emit(stream.drain_events(), &mut open, progress);
            emit(std::mem::take(&mut *published.borrow_mut()), &mut open, progress);
            progress(Progress::event(step.step, step.steps, job::step_frame(step, began.elapsed().as_secs_f64())));
        },
        &mut publish,
    );
    done.store(true, Ordering::SeqCst);
    let _ = listener.join();
    // What the run reported after its last step: the state it wrote when it stopped, the groups dropped at the end.
    emit(stream.drain_events(), &mut open, progress);
    let outcome = outcome.map_err(job::trainer_failure)?;
    if outcome.status != brain::FineTuneStatus::Completed {
        return Err("cancelled".to_string());
    }
    let adapter = outcome.adapter.clone().ok_or("train: the run completed with no adapter")?;
    if outcome.steps_completed > 0 && *last_published.borrow() != Some(outcome.steps_completed) {
        publish(outcome.steps_completed, &adapter).map_err(|e| format!("train: {e}"))?;
        // The exported adapter also goes to the artifact store: it was read, not consumed.
    }
    emit(std::mem::take(&mut *published.borrow_mut()), &mut open, progress);
    let trained = Trained { adapter, record: outcome.record.clone(), adapter_sha256: outcome.adapter_digest.clone().unwrap_or_default(), evaluations: Vec::new(), resumed_at: outcome.resumed_at, summary: outcome.report() };
    Ok(Streamed { trained, uncommitted: open })
}

/// Answers the job's input on a thread of its own until `done` is set or the surface has gone.
fn spawn_input_thread(receiver: std::sync::mpsc::Receiver<JobInput>, stream: Arc<brain::RolloutStream>, epoch: u64, done: Arc<AtomicBool>, hold: Option<OwnedHold>) -> Result<std::thread::JoinHandle<()>, String> {
    std::thread::Builder::new()
        .name("brain-train-input".into())
        .spawn(move || serve_inputs(&receiver, &stream, epoch, &done, hold.as_ref().map(|hold| &**hold as &Hold<'_>)))
        .map_err(|e| format!("train: stream: cannot start the input thread: {e}"))
}

/// Reports `frames` the stream or the publisher made, keeping `open`: the keys trained and not yet in a saved state.
fn emit_frames(frames: Vec<Value>, open: &mut Vec<String>, steps: u32, progress: &mut dyn FnMut(Progress)) {
    for frame in frames {
        match frame["type"].as_str() {
            Some("applied" | "dropped") => open.extend(groups_of(&frame)),
            Some("committed") => {
                let committed = groups_of(&frame);
                open.retain(|g| !committed.contains(g));
            }
            _ => {}
        }
        progress(Progress::event(0, steps, frame));
    }
}

/// The versions of whole weights this process has made a copy of for the bank: names their directories.
static SERVED_VERSIONS: AtomicU64 = AtomicU64::new(0);

/// The files of the checkpoint directory `from` in a new directory `to`, hard-linked where the file system allows it
/// (the copy is served while the original is published to the artifact store).
fn copy_checkpoint(from: &std::path::Path, to: &std::path::Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            let target = to.join(entry.file_name());
            std::fs::hard_link(entry.path(), &target).or_else(|_| std::fs::copy(entry.path(), &target).map(drop))?;
        }
    }
    Ok(())
}

/// A streamed run over every weight: its outcome (the checkpoint it left), and the keys it trained since its last
/// saved state.
pub(crate) struct FullStreamed {
    pub(crate) outcome: brain::ChatFullFineTuneOutcome,
    pub(crate) uncommitted: Vec<String>,
}

/// [`train`] for a stream that publishes whole weights (`publish_weights`): every weight of the base trains, and each
/// `publish_every` steps the weights the run holds are exported as a checkpoint and offered to the serving bank as the
/// policy's next version, a model of its own named `<id>-v<N>` ([`crate::bank::PolicyBank::publish_weights`]). The run
/// starts by offering the weights it starts from (a continued run, the weights it continues from), so the first
/// rollouts are drawn from a served version.
#[allow(clippy::too_many_arguments)]
pub(crate) fn train_full(env: &JobEnv, request: &Request, inputs: &Inputs<'_>, files: &RunFiles, inv: &Invocation, epoch: u64, began: Instant, progress: &mut dyn FnMut(Progress)) -> Result<FullStreamed, String> {
    let refs = request.stream.as_ref().expect("a stream request");
    let Publish::Weights(publish_id) = &refs.publish else { unreachable!("a stream over whole weights") };
    let bank = env.bank.get().cloned().ok_or("train: stream: this server offers no bank to publish the policy to")?;
    let receiver = inv.inbox.take().ok_or("train: stream: the job's input was taken already, or this call came without one")?;
    let steps = refs.max_steps.unwrap_or(MAX_STREAM_STEPS);
    let run = run_id(request);
    let base_digest = brain_modelstore::fetch::base_digest_sidecar(inputs.base_dir).map_err(|e| format!("train: stream: digesting the base: {e}"))?;
    // The run starts from the weights of a served version when it names one: the snapshot is held for the run, so it
    // stays on disk if the version is withdrawn meanwhile.
    let start = refs.start_weights.as_ref().map(|version| bank.weights_snapshot(version).ok_or_else(|| format!("train: stream: start_weights {version:?} is no longer served"))).transpose()?;
    let ft = job::full_tune_settings(request, start.as_ref().map_or(inputs.base_dir, |snapshot| snapshot.path()), files)?.steps(steps).publish_every(refs.publish_every).publish_initial(true);
    let cancel = inv.cancel.clone();
    let stream = Arc::new(
        ft.open_rollout_stream(brain::RolloutStreamSpec { step_tokens: refs.step_tokens, queue_tokens: refs.queue_tokens, max_staleness: refs.max_staleness, top_k: refs.top_k, support: refs.support }, move || !cancel.is_cancelled(), inv.lease.clone()).map_err(job::trainer_failure)?,
    );
    let ft = ft.rollout_stream(&stream);
    let published_at_start = bank.newest_weights(publish_id).map_or(0, |identity| identity.version);
    stream.set_version(published_at_start);
    progress(Progress::event(0, steps, json!({"type": "stream", "run": run, "epoch": epoch, "tokenizer_digest": stream.tokenizer_digest(), "publish_weights": publish_id, "version": published_at_start, "step_tokens": refs.step_tokens, "queue_tokens": refs.queue_tokens, "max_staleness": refs.max_staleness})));

    let done = Arc::new(AtomicBool::new(false));
    let hold: OwnedHold = {
        let (bank, publish_id) = (Arc::clone(&bank), publish_id.clone());
        Box::new(move |version: u64, held: bool| bank.hold_weights(&publish_id, version, held))
    };
    let listener = spawn_input_thread(receiver, Arc::clone(&stream), epoch, Arc::clone(&done), Some(hold))?;
    let published: RefCell<Vec<Value>> = RefCell::new(Vec::new());
    let last_published: Cell<Option<u32>> = Cell::new(None);
    let mut open: Vec<String> = Vec::new();
    let mut publish = |step: u32, checkpoint: &std::path::Path| -> std::io::Result<()> {
        // A version outlives the job that published it (a held one for as long as a client refers to it), so the bank
        // takes a copy of its own, outside the job's directory, and removes it when the version is withdrawn.
        let own = env.work_root.join(format!("version-{}-{}", std::process::id(), SERVED_VERSIONS.fetch_add(1, Ordering::Relaxed)));
        copy_checkpoint(checkpoint, &own)?;
        let snapshot = llmserve::weight_versions::Snapshot::own(own);
        let identity = bank.publish_weights(publish_id, snapshot, llmserve::weight_versions::Provenance { run: run.clone(), epoch, update: step, base_digest: base_digest.clone() }, refs.retain_versions).map_err(std::io::Error::other)?;
        // The bank's copy shares the snapshot's files (hard links where the filesystem allows): the job's own links
        // would keep every version on the disk until the job ends, a withdrawn one too.
        std::fs::remove_dir_all(checkpoint)?;
        stream.set_version(identity.version);
        published.borrow_mut().push(json!({"type": "published", "version": identity.version, "digest": identity.digest, "step": step, "lineage": identity.lineage, "version_id": identity.id}));
        last_published.set(Some(step));
        Ok(())
    };
    let outcome = ft.run_publishing(
        &inv.cancel,
        |step| {
            emit_frames(stream.drain_events(), &mut open, steps, progress);
            emit_frames(std::mem::take(&mut *published.borrow_mut()), &mut open, steps, progress);
            progress(Progress::event(step.step, step.steps, job::step_frame(step, began.elapsed().as_secs_f64())));
        },
        &mut publish,
    );
    done.store(true, Ordering::SeqCst);
    let _ = listener.join();
    emit_frames(stream.drain_events(), &mut open, steps, progress);
    let outcome = outcome.map_err(job::trainer_failure)?;
    if outcome.status != brain::FineTuneStatus::Completed {
        return Err("cancelled".to_string());
    }
    // The weights the run ends on are served even when its last step is not a publishing step; the checkpoint itself
    // goes to the artifact store, so the version is a copy of it.
    if outcome.steps_completed > 0 && last_published.get() != Some(outcome.steps_completed) {
        let checkpoint = outcome.checkpoint.as_ref().ok_or("train: the run completed with no checkpoint")?;
        let copy = files.out_dir.join("versions").join(format!("step-{}", outcome.steps_completed));
        copy_checkpoint(checkpoint, &copy).map_err(|e| format!("train: stream: copying the final checkpoint to serve it: {e}"))?;
        publish(outcome.steps_completed, &copy).map_err(|e| format!("train: {e}"))?;
    }
    emit_frames(std::mem::take(&mut *published.borrow_mut()), &mut open, steps, progress);
    Ok(FullStreamed { outcome, uncommitted: open })
}

/// The run every version a stream publishes names (`TrainingProvenance::run`): its resume key, which every job that
/// continues the run shares, or for a run without one an id drawn once (`job:<32 hex>`; a key holds no `:`).
fn run_id(request: &Request) -> String {
    match &request.params.resume_key {
        Some(key) => key.clone(),
        None => format!("job:{:016x}{:016x}", brain::random_seed(), brain::random_seed()),
    }
}

/// Answers the job's input until the job is done or its surface has gone.
fn serve_inputs(receiver: &std::sync::mpsc::Receiver<JobInput>, stream: &brain::RolloutStream, epoch: u64, done: &AtomicBool, hold: Option<&Hold<'_>>) {
    while !done.load(Ordering::SeqCst) {
        // Input waits in the channel until the run is ready: a resumed run first restores the keys it took.
        if !stream.wait_ready(Duration::from_millis(100)) {
            continue;
        }
        match receiver.recv_timeout(Duration::from_millis(100)) {
            Ok(input) => {
                let reply = answer_holding(stream, epoch, &input.kind, &input.query, &input.body, hold);
                input.answer(reply);
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
        }
    }
}

/// The job's answer to one input: `records` or `finish`, refused when it names another epoch than the run's.
pub fn answer(stream: &brain::RolloutStream, epoch: u64, kind: &str, query: &Value, body: &[u8]) -> InputReply {
    answer_holding(stream, epoch, kind, query, body, None)
}

/// How a stream holds a published version served under its version id: `(version, held)` to the version id.
pub type Hold<'a> = dyn Fn(u64, bool) -> Result<String, String> + 'a;

/// A [`Hold`] a thread owns.
type OwnedHold = Box<dyn Fn(u64, bool) -> Result<String, String> + Send>;

/// [`answer`], also answering `hold` (`{"version": N, "held": BOOL}`: keep version N served under its version id
/// while a client refers to it, past the retention, or let it go) through `hold`.
pub fn answer_holding(stream: &brain::RolloutStream, epoch: u64, kind: &str, query: &Value, body: &[u8], hold: Option<&Hold<'_>>) -> InputReply {
    let refuse = |kind: InputRefusalKind, message: String| Err(InputRefusal::new(kind, message).with_detail(json!({"epoch": epoch})));
    match query.get("epoch") {
        None | Some(Value::Null) => {}
        Some(asked) if asked.as_u64() == Some(epoch) => {}
        Some(asked) => return refuse(InputRefusalKind::Conflict, format!("the run is at epoch {epoch}, and the request names epoch {asked}: a job continued the run from its last saved state since; re-send every group without a committed receipt")),
    }
    let settings = stream.settings();
    match kind {
        "records" => match stream.ingest(body) {
            Ok(admission) => Ok(json!({
                "accepted": admission.accepted,
                "duplicates": admission.duplicates,
                "zero_advantage": admission.zero_advantage,
                "queued_groups": admission.queued_groups,
                "queued_tokens": admission.queued_tokens,
                "allowance": admission.allowance,
                "epoch": epoch,
                "version": stream.version(),
            })),
            Err(brain::StreamRefusal::Invalid(why)) => refuse(InputRefusalKind::Invalid, format!("records: {why}")),
            Err(brain::StreamRefusal::Full { queued_tokens, allowance, offered_tokens }) => Err(InputRefusal::new(
                InputRefusalKind::Busy,
                format!("the queue holds {queued_tokens} of its {} policy tokens and these records add {offered_tokens}; send at most {allowance} more, or retry once the learner has taken a step", settings.queue_tokens),
            )
            .with_detail(json!({"allowance": allowance, "queued_tokens": queued_tokens, "offered_tokens": offered_tokens, "epoch": epoch}))),
            Err(brain::StreamRefusal::Closed) => refuse(InputRefusalKind::Conflict, "the job was told to finish; it takes no more records".to_string()),
            Err(brain::StreamRefusal::Starting) => refuse(InputRefusalKind::Unavailable, "the job is starting; retry".to_string()),
        },
        "finish" => {
            let admission = stream.finish();
            Ok(json!({"finishing": true, "queued_groups": admission.queued_groups, "queued_tokens": admission.queued_tokens, "epoch": epoch}))
        }
        "hold" => {
            let hold = match hold {
                Some(hold) => hold,
                None => return refuse(InputRefusalKind::Invalid, "this stream retains no versions to hold".to_string()),
            };
            let asked: Value = match serde_json::from_slice(body) {
                Ok(asked) => asked,
                Err(e) => return refuse(InputRefusalKind::Invalid, format!("hold: {e}")),
            };
            let (Some(version), Some(held)) = (asked["version"].as_u64(), asked["held"].as_bool()) else {
                return refuse(InputRefusalKind::Invalid, "hold takes {\"version\": N, \"held\": true|false}".to_string());
            };
            match hold(version, held) {
                Ok(version_id) => Ok(json!({"version": version, "held": held, "version_id": version_id, "epoch": epoch})),
                Err(why) => refuse(InputRefusalKind::Conflict, why),
            }
        }
        other => refuse(InputRefusalKind::Invalid, format!("a stream job takes records, finish and hold, not {other:?}")),
    }
}
