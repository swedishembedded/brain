// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Concrete [`PerfTarget`] adapters.
//!
//! * [`CapabilityTarget`] — wraps any `capability::Provider`. The strategic
//!   path: a model that implements the seam becomes benchmarkable with **zero**
//!   new benchmark code, because `Action::run` already takes a `Progress`
//!   callback that gives the harness its artifact timeline.
//! * [`PagedLlmTarget`] - wraps `model::serve::Scheduler` over any `PagedDecoder` directly. The
//!   paged continuous-batching engine is the thing most worth measuring today
//!   and does not yet sit behind a `Provider`.
//! * [`ExecutorTarget`] — wraps a [`residency::Executor`] holding a real
//!   `ResidentModel`: the scheduler + budgets + per-device lanes production
//!   serving (D-Bus) uses, so concurrency numbers reflect real batching/placement.
//! * [`HttpTarget`] — wraps the REAL served path: `apiserve::router()`, called
//!   in-process via `tower::Service::oneshot`. The only adapter here that
//!   exercises JSON parsing, the edge concurrency limiter, and the admission
//!   race in `apiserve::bridge` - the layer a serving-performance audit's
//!   headline regression actually lived in, and that `ExecutorTarget`/`PagedLlmTarget`
//!   skip by construction (they drive the executor/engine directly).
//!
//! As `qwen`, `yolo`, `depth` and `tts` adopt `capability::Provider`, they
//! become measurable through the first adapter and need nothing here.

use std::sync::Arc;
use std::time::Instant;

use capability::{Invocation, Progress, Provider};
use model::serve::{PagedDecoder, Request, Scheduler};

use crate::target::{Emission, EmissionKind, PerfRequest, PerfTarget, ReqId, TargetInfo};

// ===================== capability seam =====================

/// Drives any `capability::Provider` action. Each `step` runs one queued
/// invocation to completion, timestamping every `Progress` callback as an
/// artifact — so streaming models yield a real TTFA/IAL timeline and one-shot
/// models collapse to a single artifact with no special-casing.
///
/// **This target has no correctness gate, and that is deliberate.** The other
/// three adapters self-verify by running the same work two *independent* ways
/// through one engine - batched vs sequential decode ([`PagedLlmTarget`]),
/// grouped vs one-at-a-time through the scheduler ([`ExecutorTarget`]),
/// concurrent vs serial over the served endpoint ([`HttpTarget`]) - and demand
/// the outputs agree. A `Provider` reached through this adapter has no second
/// path: `step` calls `Action::run` synchronously on the caller's thread, so
/// there is exactly one code path and running it twice would compare an
/// optimisation against *itself*. That check passes by construction, including
/// for a provider whose kernels are silently wrong, and a gate that cannot
/// fail is worse than an absent one because it reads as verification.
///
/// So the gap stays open and visible instead: this target's artifacts keep
/// `correctness: not_checked()` (asserted by
/// `capability_target_leaves_its_result_honestly_unverified`), and
/// `report::compare`/`gate::render` say out loud that a compared result was
/// never fidelity-checked rather than treating it as a verified pass. A
/// provider that wants a real gate gets one by being benchmarked through
/// [`ExecutorTarget`] - the residency seam production serving uses anyway.
pub struct CapabilityTarget {
    provider: Arc<dyn Provider>,
    model: String,
    action: String,
    artifact_unit: String,
    /// Builds the invocation for a request (so the caller owns payload shape).
    build: Box<dyn Fn(&PerfRequest) -> Invocation>,
    queue: std::collections::VecDeque<(ReqId, PerfRequest)>,
    next: ReqId,
}

impl CapabilityTarget {
    pub fn new(
        provider: Arc<dyn Provider>,
        action: &str,
        artifact_unit: &str,
        build: Box<dyn Fn(&PerfRequest) -> Invocation>,
    ) -> CapabilityTarget {
        let model = provider.manifest().model.clone();
        CapabilityTarget {
            provider,
            model,
            action: action.to_string(),
            artifact_unit: artifact_unit.to_string(),
            build,
            queue: Default::default(),
            next: 0,
        }
    }
}

impl PerfTarget for CapabilityTarget {
    fn describe(&self) -> TargetInfo {
        TargetInfo::new(&self.model, &self.artifact_unit).with("action", self.action.clone().into())
    }

    fn submit(&mut self, req: PerfRequest) -> ReqId {
        let id = self.next;
        self.next += 1;
        self.queue.push_back((id, req));
        id
    }

    fn step(&mut self, out: &mut Vec<Emission>) -> bool {
        let Some((id, req)) = self.queue.pop_front() else { return false };
        let Some(action) = self.provider.action(&self.action) else {
            out.push(Emission { id, at: Instant::now(), kind: EmissionKind::Failed, error: Some(format!("provider has no action '{}'", self.action)) });
            return self.busy();
        };
        let inv = (self.build)(&req);
        out.push(Emission { id, at: Instant::now(), kind: EmissionKind::Admitted, error: None });

        let mut emitted = 0usize;
        let mut progress_times: Vec<Instant> = Vec::new();
        let mut on_progress = |_p: Progress| {
            progress_times.push(Instant::now());
        };
        let res = action.run(&inv, &mut on_progress);
        for at in progress_times {
            out.push(Emission { id, at, kind: EmissionKind::Artifact, error: None });
            emitted += 1;
        }
        let now = Instant::now();
        match res {
            Ok(_) => {
                // A one-shot action reports no progress; its single result IS the
                // artifact, so record one rather than reporting zero output.
                if emitted == 0 {
                    out.push(Emission { id, at: now, kind: EmissionKind::Artifact, error: None });
                }
                out.push(Emission { id, at: now, kind: EmissionKind::Done, error: None });
            }
            Err(e) => out.push(Emission { id, at: now, kind: EmissionKind::Failed, error: Some(e) }),
        }
        self.busy()
    }

    fn busy(&self) -> bool {
        !self.queue.is_empty()
    }
}

/// [`PagedLlmTarget::fidelity`]'s fixed correctness-probe prompt length. Any
/// caller sizing this target's KV pool (`crates/cli/src/perf_cli.rs::pool_for`)
/// must reserve at least this much per-sequence capacity regardless of the
/// measured workload's own (possibly much smaller, e.g. under `--smoke`)
/// `--input`, or the probe's own requests get rejected at admission --
/// `compared == 0` positions, which reads as a confusing gate failure rather
/// than the capacity shortfall it actually is.
pub const FIDELITY_PROMPT_TOKENS: u32 = 24;
/// [`PagedLlmTarget::fidelity`]'s fixed correctness-probe generation length --
/// same reasoning as [`FIDELITY_PROMPT_TOKENS`], for `--output`.
pub const FIDELITY_MAX_NEW: u32 = 12;

/// How many requests a correctness probe submits. Three, matching
/// [`PagedLlmTarget::fidelity`] - and for a second reason on the targets that
/// go through a scheduler: the first request is claimed onto a lane while
/// nothing else has arrived yet, so the remaining two are what actually
/// accumulate into ONE batched group. A probe of one could never reach the
/// batched path it exists to check.
pub const FIDELITY_PROBES: u64 = 3;

/// The fixed correctness-probe requests, shared by every target that
/// self-verifies by running the same work two ways. Deterministic in their
/// seeds, so a target's own payload builder produces byte-identical
/// invocations on every phase of the check - the ONLY thing allowed to differ
/// between phases is HOW the requests reach the engine.
pub fn fidelity_requests() -> Vec<PerfRequest> {
    (0..FIDELITY_PROBES)
        .map(|i| PerfRequest {
            input_artifacts: FIDELITY_PROMPT_TOKENS as usize,
            output_artifacts: FIDELITY_MAX_NEW as usize,
            class: 0,
            seed: 0x5EED ^ i,
            // Nothing is shared, so the prefix seed is never drawn from.
            shared_prefix: 0,
            prefix_seed: 0x5EED ^ i,
        })
        .collect()
}

/// Decide a two-path self-check, given the two independent runs and a way to
/// repeat the reference path.
///
/// The shared half of [`ExecutorTarget::fidelity`] and [`HttpTarget::fidelity`]:
/// both submit the same requests sequentially and concurrently and demand exact
/// agreement, and both face the same question when the two disagree - *is this
/// engine broken, or is this action simply not deterministic?* Neither answer
/// may be assumed:
///
/// * a mismatch is reported as a FAILURE only once a second sequential run
///   reproduces the first, i.e. the reference path is stable and the concurrent
///   path really did compute something else;
/// * if the two sequential runs disagree with EACH OTHER, this action has no
///   deterministic output to gate, and the target reports `None` ("no way to
///   check itself") rather than manufacturing a verdict out of the model's own
///   noise. An honest gap is recoverable; a gate that fires on legitimate
///   nondeterminism gets switched off, and then nothing is checked at all.
fn two_path_verdict(
    reference: &str,
    sequential: Vec<Vec<u8>>,
    concurrent: Vec<Vec<u8>>,
    repeat_sequential: impl FnOnce() -> Result<Vec<Vec<u8>>, String>,
) -> Option<crate::fidelity::Fidelity> {
    let f = crate::fidelity::Fidelity::exact_bytes(reference, &concurrent, &sequential, crate::fidelity::EXACT);
    if f.passed {
        return Some(f);
    }
    // A repeat that cannot even run is no evidence of nondeterminism, so it
    // does not get to excuse the disagreement two SUCCESSFUL runs already
    // showed; keep the failure, which names exactly what diverged.
    let Ok(again) = repeat_sequential() else { return Some(f) };
    let stable = crate::fidelity::Fidelity::exact_bytes(reference, &again, &sequential, crate::fidelity::EXACT);
    stable.passed.then_some(f)
}

// ===================== paged LLM engine =====================

/// Drives `model::serve::Scheduler` over any [`PagedDecoder`] (the Qwen3 paged
/// engine, the Qwen3.8 GGUF engine, ...): the same scheduler `brain serve` runs,
/// so the numbers are the served behaviour. One [`PerfTarget::step`] is one scheduler
/// iteration — admit what fits, one batched decode over the running set, reap
/// completions — which is exactly the granularity TTFA and IAL are defined at.
pub struct PagedLlmTarget<D: PagedDecoder> {
    sched: Scheduler<D>,
    info: TargetInfo,
    stop: Vec<u32>,
    /// Deterministic synthetic prompt vocabulary bound (avoids tokenizer I/O in
    /// the measurement path; the engine cost is the same for any token id).
    vocab: u32,
    submitted: usize,
    /// The most sequences one scheduler iteration produced a token for: how many the engine really ran at once.
    peak_rows: usize,
    /// How requests draw their tokens ([`PerfTarget::set_sampling`]); `None` is greedy.
    sample: Option<model::serve::SampleParams>,
}

impl<D: PagedDecoder> PagedLlmTarget<D> {
    pub fn new(sched: Scheduler<D>, info: TargetInfo, stop: Vec<u32>, vocab: u32) -> PagedLlmTarget<D> {
        PagedLlmTarget { sched, info, stop, vocab, submitted: 0, peak_rows: 0, sample: None }
    }
}

/// The reference's logit of `reference` less its logit of `token` at the position after `prompt` and `prefix`, over
/// the largest logit magnitude there: the sequence replayed alone (a prefill, then one single-row step per prefix
/// token), the arithmetic of a sequential reference run. `None` when either token is outside the decoder's top-k there
/// (no near-tie), or the replay cannot be admitted.
fn reference_gap<D: PagedDecoder>(dec: &mut D, prompt: &[u32], prefix: &[u32], token: u32, reference: u32) -> Option<f32> {
    let mut table = model::paged::BlockTable::new();
    let k = dec.topk_capacity().max(2);
    let need = dec.blocks_for((prompt.len() + prefix.len() + 1) as u32);
    let row = (dec.free_blocks() >= need).then(|| {
        let hidden = dec.prefill(&mut table, prompt);
        let mut row = dec.admit_topk(&hidden, k);
        for &t in prefix {
            row = dec.forward_batched_topk(&mut [&mut table], &[t], k).pop().unwrap_or_default();
        }
        row
    });
    dec.release_table(&mut table);
    let row = row?;
    let logit = |t: u32| row.iter().find(|(id, _)| *id == t).map(|(_, l)| *l);
    let scale = row.iter().fold(0f32, |m, (_, l)| m.max(l.abs()));
    (scale > 0.0).then_some(())?;
    Some((logit(reference)? - logit(token)?) / scale)
}

/// `n` synthetic token ids below `vocab`, deterministic in the seeds: the first `shared` drawn from `prefix_seed`
/// (identical across the requests of a class), the rest from `seed`. Content is irrelevant to cost; only length,
/// determinism and what is shared matter.
fn synthetic_prompt(n: usize, shared: usize, prefix_seed: u64, seed: u64, vocab: u32) -> Vec<u32> {
    let draw = |rng: &mut data::rng::Rng| (rng.next_u64() % vocab.max(1) as u64) as u32;
    let (mut common, mut own) = (data::rng::Rng::new(prefix_seed), data::rng::Rng::new(seed));
    let shared = shared.min(n);
    (0..shared).map(|_| draw(&mut common)).chain((shared..n).map(|_| draw(&mut own))).collect()
}

impl<D: PagedDecoder> PerfTarget for PagedLlmTarget<D> {
    fn describe(&self) -> TargetInfo {
        self.info.clone()
    }

    fn submit(&mut self, req: PerfRequest) -> ReqId {
        let prompt = synthetic_prompt(req.input_artifacts, req.shared_prefix, req.prefix_seed, req.seed, self.vocab);
        self.submitted += 1;
        // `ignore_stop` is expressed by passing no stop ids: a synthetic run must
        // produce the full requested length, or the workload silently shortens
        // and the reported rate is inflated.
        let request = Request { prompt, max_new: req.output_artifacts, stop: self.stop.clone() };
        match self.sample {
            Some(sample) => self.sched.submit_sampled(request, sample, req.seed),
            None => self.sched.submit(request),
        }
    }

    fn step(&mut self, out: &mut Vec<Emission>) -> bool {
        let report = self.sched.step_report();
        let now = Instant::now();
        for id in report.admitted {
            out.push(Emission { id, at: now, kind: EmissionKind::Admitted, error: None });
        }
        for (id, reason) in report.rejected {
            out.push(Emission { id, at: now, kind: EmissionKind::Rejected, error: Some(reason.to_string()) });
        }
        self.peak_rows = self.peak_rows.max(report.produced.len());
        for (id, n) in report.produced {
            for _ in 0..n {
                out.push(Emission { id, at: now, kind: EmissionKind::Artifact, error: None });
            }
        }
        for id in report.finished {
            out.push(Emission { id, at: now, kind: EmissionKind::Done, error: None });
        }
        self.busy()
    }

    fn busy(&self) -> bool {
        self.sched.pending()
    }

    fn counters(&self) -> Vec<(String, serde_json::Value)> {
        let (hit, looked, cached) = self.sched.prefix_stats();
        // Hit rate only once something was looked up — never a fabricated 0.
        let rate = (looked > 0).then(|| hit as f64 / looked as f64);
        vec![
            ("kv_free_blocks".into(), serde_json::json!(self.sched.free_blocks())),
            ("peak_running_sequences".into(), serde_json::json!(self.peak_rows)),
            (
                "kv_prefix_hit_rate".into(),
                rate.map(serde_json::Value::from).unwrap_or(serde_json::Value::Null),
            ),
            ("kv_prefix_cached_blocks".into(), serde_json::json!(cached)),
            // The raw token counts behind the rate, so runs can be pooled.
            ("kv_prefix_hit_tokens".into(), serde_json::json!(hit)),
            ("kv_prefix_lookup_tokens".into(), serde_json::json!(looked)),
            ("kv_offload".into(), {
                let o = self.sched.offload_stats();
                serde_json::json!({
                    "demotions": o.demotions,
                    "promotions": o.promotions,
                    "blocks_out": o.blocks_out,
                    "blocks_in": o.blocks_in,
                    "refused": o.refused,
                    "peak_bytes": o.peak_bytes,
                })
            }),
            // Device-op accounting (K): submits/dispatches/readbacks since the
            // engine was built. Null where the backend does not count.
            (
                "device_ops".into(),
                self.sched
                    .device_stats()
                    .map(|d| {
                        serde_json::json!({
                            "submits": d.submits,
                            "dispatches": d.dispatches,
                            "readbacks": d.readbacks,
                        })
                    })
                    .unwrap_or(serde_json::Value::Null),
            ),
            // The int8-KV memory claim, measured rather than asserted: an
            // analytic byte count derived from the SAME arithmetic the engine
            // allocated from (`PagedDecoder::kv_pool_bytes`), not a device
            // counter -- see that function's doc comment for why. `kv_dtype`
            // itself is already reported in the artifact's `target.config`
            // (`build_qwen_synth`/`build_qwen`'s `.with("kv_dtype", ...)`).
            ("kv_pool_bytes".into(), serde_json::json!(self.sched.kv_pool_bytes())),
            ("kv_theoretical_artifacts".into(), serde_json::json!(self.sched.kv_pool_capacity_tokens())),
            // A point sample, not a tracked peak (no backend exposes device
            // memory here -- see `kv_pool_bytes` for the honest device-side
            // number). On a box with no discrete GPU, host RSS genuinely IS
            // device memory, so this is the field to fill rather than
            // fabricate `peak_device_mb`.
            (
                "peak_host_mb".into(),
                crate::scenarios::soak::host_mem_mb().map(|v| serde_json::json!(v)).unwrap_or(serde_json::Value::Null),
            ),
        ]
    }

    fn set_sampling(&mut self, s: crate::target::Sampling) -> bool {
        let sample = model::serve::SampleParams { temp: s.temperature, top_p: s.top_p, top_k: s.top_k, min_p: s.min_p, ..model::serve::SampleParams::greedy() };
        if let Some(why) = self.sched.sampling_refusal(sample) {
            eprintln!("perf: this engine refuses {s:?}: {why}");
            return false;
        }
        self.sample = Some(sample);
        self.info = self.info.clone().with("sampling", s.to_json());
        true
    }

    /// Map the harness policy names onto the engine's admission seam.
    fn set_admission(&mut self, policy: &str) -> bool {
        use model::serve::{DeadlineAware, MaxQueueDepth, UnboundedQueue};
        match policy.split_once(':') {
            None if policy == "unbounded" => {
                self.sched.set_admission(Box::new(UnboundedQueue));
                true
            }
            Some(("depth", n)) => match n.parse::<usize>() {
                Ok(n) if n > 0 => {
                    self.sched.set_admission(Box::new(MaxQueueDepth(n)));
                    true
                }
                _ => false,
            },
            Some(("deadline", ms)) => match ms.parse::<f64>() {
                Ok(ms) if ms > 0.0 => {
                    self.sched.set_admission(Box::new(DeadlineAware { deadline_ms: ms }));
                    true
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// Batched-vs-sequential greedy equality through the SAME engine instance —
    /// the numeric paths a batching/kernel optimisation can break. Greedy is
    /// deterministic, so the gate demands exactness.
    fn fidelity(&mut self) -> Option<crate::fidelity::Fidelity> {
        let prompts: Vec<Vec<u32>> =
            (0..3u64).map(|i| synthetic_prompt(FIDELITY_PROMPT_TOKENS as usize, 0, 0, 0x5EED ^ i, self.vocab)).collect();
        let max_new = FIDELITY_MAX_NEW as usize;

        // Sequential reference: one request at a time, drained to completion.
        let mut seq_out = Vec::new();
        for p in &prompts {
            let id = self.sched.submit(Request {
                prompt: p.clone(),
                max_new,
                stop: Vec::new(),
            });
            let done = self.sched.run();
            seq_out.push(done.get(&id).cloned().unwrap_or_default());
        }

        // Batched candidate: all three in flight together.
        let ids: Vec<u64> = prompts
            .iter()
            .map(|p| {
                self.sched.submit(Request { prompt: p.clone(), max_new, stop: Vec::new() })
            })
            .collect();
        let done = self.sched.run();
        let bat_out: Vec<Vec<u32>> =
            ids.iter().map(|id| done.get(id).cloned().unwrap_or_default()).collect();

        // A divergence is a failure unless the decoder's numeric contract lets a batching difference flip a tie, and
        // the reference's own logits there show one: its sequence is replayed alone to that position.
        let tolerance = self.sched.decoder().greedy_tie_tolerance();
        let sched = &mut self.sched;
        Some(crate::fidelity::Fidelity::greedy_tie_aware(
            "sequential-greedy-same-engine",
            &bat_out,
            &seq_out,
            crate::fidelity::EXACT,
            tolerance,
            |seq, pos, token, reference| reference_gap(sched.decoder_mut(), &prompts[seq], &seq_out[seq][..pos], token, reference),
        ))
    }
}

// ===================== residency executor seam =====================

/// Predicate over a streaming `Progress` callback: `true` means that callback
/// is one output artifact, `false` means it is bookkeeping and counts as none.
pub type ArtifactFilter = Arc<dyn Fn(&Progress) -> bool + Send + Sync>;

/// Drives a [`residency::Executor`] — the scheduler + budgets + per-device
/// lanes that production serving (D-Bus) uses — so concurrency numbers reflect
/// brain's real batching/placement, not a synchronous provider mutex.
///
/// `submit` hands the job to the executor immediately (arrivals are genuinely async);
/// emissions come back on a channel from the job callbacks: the first
/// `Progress` marks `Admitted` (the lane started the group this job is in),
/// the reply marks `Artifact` + `Done` (one-shot models) or `Failed`.
/// `step` drains the channel; the executor's own threads make the progress.
///
/// For a **streaming** resident action ([`ExecutorTarget::new_streaming`]) the
/// in-flight `Progress` callbacks themselves are the artifact timeline — the
/// same contract [`CapabilityTarget`] gives a `Provider` — filtered by a
/// predicate so bookkeeping callbacks ("encoding", "decoding") never count as
/// output units.
pub struct ExecutorTarget {
    exec: residency::Executor,
    info: TargetInfo,
    model: String,
    action: String,
    build: Box<dyn Fn(&PerfRequest) -> Invocation>,
    /// `Some` = streaming: a `Progress` this predicate accepts is timestamped
    /// as one `Artifact`. `None` = one-shot: the reply is the single artifact.
    is_artifact: Option<ArtifactFilter>,
    rx: std::sync::mpsc::Receiver<Emission>,
    tx: std::sync::mpsc::Sender<Emission>,
    inflight: std::collections::HashSet<ReqId>,
    next: ReqId,
}

impl ExecutorTarget {
    pub fn new(
        exec: residency::Executor,
        model: &str,
        action: &str,
        artifact_unit: &str,
        info_extra: Vec<(String, serde_json::Value)>,
        build: Box<dyn Fn(&PerfRequest) -> Invocation>,
    ) -> ExecutorTarget {
        let mut info = TargetInfo::new(model, artifact_unit);
        info.config = info_extra;
        ExecutorTarget::build(exec, model, action, info, build, None)
    }

    /// Streaming variant: every `Progress` accepted by `is_artifact` becomes an
    /// `Artifact` emission at its callback time, so a multi-step resident model
    /// (diffusion denoise steps, TTS chunks) yields a real TTFA/IAL timeline
    /// through the real scheduler. `job_model` routes to the resident's
    /// manifest id; `info.model` may name the variant more precisely. An action
    /// that streams no accepted progress still records its reply as one
    /// artifact (one-shot collapse, as [`CapabilityTarget`] does).
    pub fn new_streaming(
        exec: residency::Executor,
        job_model: &str,
        action: &str,
        info: TargetInfo,
        build: Box<dyn Fn(&PerfRequest) -> Invocation>,
        is_artifact: ArtifactFilter,
    ) -> ExecutorTarget {
        ExecutorTarget::build(exec, job_model, action, info, build, Some(is_artifact))
    }

    fn build(
        exec: residency::Executor,
        job_model: &str,
        action: &str,
        info: TargetInfo,
        build: Box<dyn Fn(&PerfRequest) -> Invocation>,
        is_artifact: Option<ArtifactFilter>,
    ) -> ExecutorTarget {
        let (tx, rx) = std::sync::mpsc::channel();
        ExecutorTarget {
            exec,
            info,
            model: job_model.to_string(),
            action: action.to_string(),
            build,
            is_artifact,
            rx,
            tx,
            inflight: std::collections::HashSet::new(),
            next: 1,
        }
    }

    /// Run the correctness probe's requests through the executor and capture
    /// each one's OUTPUT bytes.
    ///
    /// `concurrent` submits every request before draining any of them, so the
    /// scheduler is free to group them into one [`residency::Instance::run_batch`]
    /// call; otherwise each request is drained to completion before the next
    /// is submitted, which is the same engine reached one job at a time.
    ///
    /// A failed request returns `Err` rather than being captured as output: an
    /// error string compared against itself would let two identically broken
    /// runs agree and score a perfect pass.
    fn probe(&self, reqs: &[PerfRequest], concurrent: bool) -> Result<Vec<Vec<u8>>, String> {
        let (tx, rx) = std::sync::mpsc::channel::<(usize, Result<Vec<u8>, String>)>();
        let mut got: Vec<Option<Vec<u8>>> = vec![None; reqs.len()];
        let mut outstanding = 0usize;
        for (i, req) in reqs.iter().enumerate() {
            let inv = (self.build)(req);
            let streamed = Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
            let streamed_p = streamed.clone();
            let tx = tx.clone();
            self.exec.submit(
                residency::executor::Job::new(self.model.clone(), self.action.clone(), inv)
                    .on_progress(move |p| {
                        // The streamed half of the output: a generation's own
                        // token deltas, which for a streaming action ARE the
                        // answer (the terminal Outcome may carry only counts).
                        if let Some(d) = &p.delta {
                            lock(&streamed_p).extend_from_slice(d.as_bytes());
                        }
                    })
                    .reply(move |r| {
                        let text = std::mem::take(&mut *lock(&streamed));
                        let _ = tx.send((i, capture_output(text, r)));
                    }),
            );
            outstanding += 1;
            if !concurrent {
                let (j, out) = rx.recv().map_err(|e| format!("probe request {i} never replied: {e}"))?;
                got[j] = Some(out.map_err(|e| format!("probe request {j} failed: {e}"))?);
                outstanding -= 1;
            }
        }
        for _ in 0..outstanding {
            let (j, out) = rx.recv().map_err(|e| format!("a probe request never replied: {e}"))?;
            got[j] = Some(out.map_err(|e| format!("probe request {j} failed: {e}"))?);
        }
        Ok(got.into_iter().map(|o| o.unwrap_or_default()).collect())
    }
}

/// A mutex a probe callback owns both sides of; poisoning it needs a panic in
/// one of the two closures above, neither of which can.
fn lock(m: &std::sync::Mutex<Vec<u8>>) -> std::sync::MutexGuard<'_, Vec<u8>> {
    m.lock().expect("perf: fidelity probe capture buffer")
}

/// One probe run's output as bytes: everything the action streamed, then its
/// terminal `Outcome` - scalar outputs first, then every named blob. Covers a
/// streaming generation (deltas), a one-shot model (`outputs`) and a model
/// whose real answer is binary (blobs) with one representation, because
/// [`ExecutorTarget`] is model-agnostic and cannot know which it wrapped.
fn capture_output(streamed: Vec<u8>, r: capability::ActionResult) -> Result<Vec<u8>, String> {
    let out = r?;
    let mut v = streamed;
    v.extend_from_slice(b"\noutputs=");
    // serde_json's Map is a BTreeMap here (no `preserve_order`), so the
    // rendering is key-order stable across runs.
    v.extend_from_slice(out.outputs.to_string().as_bytes());
    for (name, b) in &out.blobs {
        v.extend_from_slice(b"\nblob=");
        v.extend_from_slice(name.as_bytes());
        v.push(b':');
        v.extend_from_slice(&b.bytes);
    }
    Ok(v)
}

impl PerfTarget for ExecutorTarget {
    fn describe(&self) -> TargetInfo {
        self.info.clone()
    }

    fn submit(&mut self, req: PerfRequest) -> ReqId {
        let id = self.next;
        self.next += 1;
        self.inflight.insert(id);
        let inv = (self.build)(&req);
        let tx_p = self.tx.clone();
        let tx_r = self.tx.clone();
        let mut admitted = false;
        let is_artifact = self.is_artifact.clone();
        // Shared between the two callbacks: how many artifacts streamed, so the
        // reply knows whether it must stand in as the single artifact.
        let streamed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let streamed_r = streamed.clone();
        self.exec.submit(
            residency::executor::Job::new(self.model.clone(), self.action.clone(), inv)
                .on_progress(move |p| {
                    if !admitted {
                        admitted = true;
                        let _ = tx_p.send(Emission { id, at: Instant::now(), kind: EmissionKind::Admitted, error: None });
                    }
                    if let Some(accept) = &is_artifact {
                        if accept(&p) {
                            streamed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let _ = tx_p.send(Emission { id, at: Instant::now(), kind: EmissionKind::Artifact, error: None });
                        }
                    }
                })
                .reply(move |r| {
                    let at = Instant::now();
                    match r {
                        Ok(_) => {
                            if streamed_r.load(std::sync::atomic::Ordering::Relaxed) == 0 {
                                let _ = tx_r.send(Emission { id, at, kind: EmissionKind::Artifact, error: None });
                            }
                            let _ = tx_r.send(Emission { id, at, kind: EmissionKind::Done, error: None });
                        }
                        Err(e) => {
                            let _ = tx_r.send(Emission { id, at, kind: EmissionKind::Failed, error: Some(e) });
                        }
                    }
                }),
        );
        id
    }

    fn step(&mut self, out: &mut Vec<Emission>) -> bool {
        // The executor's threads do the work; drain what they emitted. Block
        // briefly when something is in flight so the driver doesn't spin.
        if self.inflight.is_empty() {
            while let Ok(e) = self.rx.try_recv() {
                out.push(e);
            }
            return false;
        }
        if let Ok(e) = self.rx.recv_timeout(std::time::Duration::from_millis(2)) {
            if matches!(e.kind, EmissionKind::Done | EmissionKind::Failed) {
                self.inflight.remove(&e.id);
            }
            out.push(e);
        }
        while let Ok(e) = self.rx.try_recv() {
            if matches!(e.kind, EmissionKind::Done | EmissionKind::Failed) {
                self.inflight.remove(&e.id);
            }
            out.push(e);
        }
        !self.inflight.is_empty()
    }

    fn busy(&self) -> bool {
        !self.inflight.is_empty()
    }

    /// The scheduler's own counters — **the proof that batching happened**.
    /// `sched_max_batch > 1` means concurrent same-key jobs really were handed
    /// to one `Instance::run_batch` call; `sched_jobs / sched_batches` is the
    /// mean group size the model actually saw. Without these, a throughput
    /// number cannot distinguish "the model batched" from "the scheduler ran
    /// them one at a time and the GPU happened to be idle".
    fn counters(&self) -> Vec<(String, serde_json::Value)> {
        let s = self.exec.stats();
        vec![
            ("sched_batches".into(), s.batches.into()),
            ("sched_jobs".into(), s.jobs.into()),
            ("sched_max_batch".into(), s.max_batch.into()),
            ("sched_mean_batch".into(), serde_json::json!(if s.batches > 0 { s.jobs as f64 / s.batches as f64 } else { 0.0 })),
            ("sched_queue_peak".into(), s.queue_peak.into()),
            ("sched_max_parallel".into(), s.max_parallel.into()),
            ("sched_builds".into(), s.builds.into()),
            ("sched_evictions".into(), s.evictions.into()),
        ]
    }

    /// Sequential-drain vs concurrent submission through the SAME executor -
    /// [`PagedLlmTarget::fidelity`]'s batched-vs-sequential idea, generalised
    /// to a target that knows nothing about its model.
    ///
    /// Both phases submit the same three [`fidelity_requests`] through the
    /// caller's own payload builder, so the invocations are byte-identical and
    /// the ONLY difference is how they reach the model: one at a time, drained
    /// to completion, versus all in flight together - where the scheduler
    /// groups them by instance key and hands them to ONE
    /// [`residency::Instance::run_batch`] call. That is the seam this target
    /// exists to measure and the one an optimisation can silently break
    /// (batching, placement, lane reuse, a stale instance), so the comparison
    /// is over the real output bytes and the gate demands exactness.
    ///
    /// Determinism is a precondition and is **measured, not assumed** - see
    /// [`two_path_verdict`] for what a disagreement has to survive before it
    /// is reported as a failure, and why a nondeterministic action reports no
    /// verdict instead of a fabricated one.
    fn fidelity(&mut self) -> Option<crate::fidelity::Fidelity> {
        const REFERENCE: &str = "sequential-drain-same-executor";
        let reqs = fidelity_requests();
        let failed = |e: String| {
            Some(crate::fidelity::Fidelity::probe_failed(crate::fidelity::BYTE_GATE, REFERENCE, e))
        };
        let sequential = match self.probe(&reqs, false) {
            Ok(v) => v,
            Err(e) => return failed(e),
        };
        let concurrent = match self.probe(&reqs, true) {
            Ok(v) => v,
            Err(e) => return failed(e),
        };
        two_path_verdict(REFERENCE, sequential, concurrent, || self.probe(&reqs, false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_synthetic_prompt_starts_with_its_classs_shared_tokens() {
        let a = synthetic_prompt(64, 48, 9, 1, 1000);
        let b = synthetic_prompt(64, 48, 9, 2, 1000);
        assert_eq!(a.len(), 64);
        assert_eq!(a[..48], b[..48], "the shared part depends only on the prefix seed");
        assert_ne!(a[48..], b[48..], "the rest is the request's own");
        assert_eq!(synthetic_prompt(16, 48, 9, 1, 1000)[..], a[..16], "a prompt shorter than the shared part is all shared");
        assert!(a.iter().all(|&t| t < 1000));
    }
    use capability::{Action, ActionResult, ActionSpec, Manifest, Outcome};

    /// A provider whose action streams `steps` progress callbacks.
    struct Streamer {
        steps: u32,
    }
    struct StreamAction {
        steps: u32,
    }
    impl Action for StreamAction {
        fn spec(&self) -> ActionSpec {
            ActionSpec::new("gen", "streams N artifacts")
        }
        fn run(&self, _inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
            for i in 0..self.steps {
                progress(Progress::step(i, self.steps, ""));
            }
            Ok(Outcome::new())
        }
    }
    impl Provider for Streamer {
        fn manifest(&self) -> Manifest {
            Manifest::new("streamer", "test", vec![ActionSpec::new("gen", "streams N artifacts").streaming()])
        }
        fn action(&self, name: &str) -> Option<Arc<dyn Action>> {
            (name == "gen").then(|| Arc::new(StreamAction { steps: self.steps }) as Arc<dyn Action>)
        }
    }

    /// A provider whose action returns a single result with no progress.
    struct OneShot;
    struct OneShotAction;
    impl Action for OneShotAction {
        fn spec(&self) -> ActionSpec {
            ActionSpec::new("detect", "one-shot")
        }
        fn run(&self, _inv: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
            Ok(Outcome::new())
        }
    }
    impl Provider for OneShot {
        fn manifest(&self) -> Manifest {
            Manifest::new("oneshot", "test", vec![ActionSpec::new("detect", "one-shot")])
        }
        fn action(&self, name: &str) -> Option<Arc<dyn Action>> {
            (name == "detect").then(|| Arc::new(OneShotAction) as Arc<dyn Action>)
        }
    }

    fn req(out: usize) -> PerfRequest {
        PerfRequest { input_artifacts: 8, output_artifacts: out, class: 0, seed: data::rng::random_seed(), shared_prefix: 0, prefix_seed: 0 }
    }

    #[test]
    fn streaming_provider_yields_one_artifact_per_progress() {
        let mut t = CapabilityTarget::new(
            Arc::new(Streamer { steps: 5 }),
            "gen",
            "token",
            Box::new(|_| Invocation::new()),
        );
        t.submit(req(5));
        let mut out = Vec::new();
        while t.step(&mut out) {}
        let arts = out.iter().filter(|e| e.kind == EmissionKind::Artifact).count();
        assert_eq!(arts, 5, "each Progress callback is one artifact");
        assert_eq!(out.iter().filter(|e| e.kind == EmissionKind::Done).count(), 1);
    }

    #[test]
    fn one_shot_provider_reports_one_artifact_not_zero() {
        let mut t = CapabilityTarget::new(
            Arc::new(OneShot),
            "detect",
            "frame",
            Box::new(|_| Invocation::new()),
        );
        t.submit(req(1));
        let mut out = Vec::new();
        while t.step(&mut out) {}
        let arts = out.iter().filter(|e| e.kind == EmissionKind::Artifact).count();
        assert_eq!(arts, 1, "a non-streaming action still produced one unit of output");
    }

    /// HONESTY: a `Provider` driven through this adapter has exactly ONE code
    /// path, so no two-run comparison could tell a correct engine from a
    /// broken one - running it twice compares an optimisation against itself.
    /// Rather than fake a check that passes by construction, the target
    /// reports no verdict and the artifact stays explicitly UNVERIFIED. This
    /// test exists so that gap is recorded and cannot be silently "fixed" with
    /// a vacuous self-agreement gate.
    #[test]
    fn capability_target_leaves_its_result_honestly_unverified() {
        let mut t = CapabilityTarget::new(
            Arc::new(Streamer { steps: 2 }),
            "gen",
            "token",
            Box::new(|_| Invocation::new()),
        );
        assert!(t.fidelity().is_none(), "a single-path synchronous target cannot check itself");

        let opt = crate::scenarios::Options { num_requests: 2, warmup_requests: 0, ..Default::default() };
        let art = crate::scenarios::run("serve", &mut t, "interactive", 1, &opt).expect("run");
        assert!(art.valid, "an unchecked run is not a broken run");
        assert!(
            art.to_json()["correctness"]["passed"].is_null(),
            "unchecked must never be recorded as verified"
        );
        assert!(
            crate::scenarios::render(&art).contains("unverified"),
            "the gap must be visible on the run's own report"
        );
    }

    #[test]
    fn missing_action_fails_the_request_rather_than_hanging() {
        let mut t = CapabilityTarget::new(
            Arc::new(OneShot),
            "no-such-action",
            "frame",
            Box::new(|_| Invocation::new()),
        );
        t.submit(req(1));
        let mut out = Vec::new();
        while t.step(&mut out) {}
        assert_eq!(out.iter().filter(|e| e.kind == EmissionKind::Failed).count(), 1);
    }

    /// A resident model whose action streams flux2-shaped progress: one
    /// "encoding" callback, N "denoising" steps, one "decoding" callback.
    struct Diffuser;
    struct DiffuserInst;
    impl residency::ResidentModel for Diffuser {
        fn manifest(&self) -> Manifest {
            Manifest::new("diffuser", "test", vec![ActionSpec::new("gen", "denoise").streaming()])
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> residency::InstanceKey {
            residency::InstanceKey::new("diffuser", "default")
        }
        fn estimate(&self, _k: &residency::InstanceKey) -> residency::MemCost {
            residency::MemCost::new(0, 1 << 20)
        }
        fn activate(
            &self,
            _k: &residency::InstanceKey,
            _d: residency::Device,
        ) -> Result<Box<dyn residency::Instance>, String> {
            Ok(Box::new(DiffuserInst))
        }
    }
    impl residency::Instance for DiffuserInst {
        fn run(&mut self, _a: &str, _i: &Invocation, p: &mut dyn FnMut(Progress)) -> ActionResult {
            p(Progress::step(0, 5, "encoding prompt"));
            for i in 0..3u32 {
                p(Progress::step(i + 1, 5, "denoising"));
            }
            p(Progress::step(5, 5, "decoding"));
            Ok(Outcome::new())
        }
    }

    /// The streaming executor path: only the accepted `Progress` callbacks are
    /// artifacts — bookkeeping callbacks (encode/decode) never inflate the
    /// output count, and the reply does not double-count a streamed run.
    #[test]
    fn streaming_executor_target_counts_only_accepted_progress_as_artifacts() {
        let mut budgets = residency::budget::Budgets::new();
        budgets.set(residency::Device::Cpu, 1 << 30, 0);
        let exec = residency::Executor::start(
            vec![Arc::new(Diffuser)],
            budgets,
            residency::Policy::default(),
        );
        let mut t = ExecutorTarget::new_streaming(
            exec,
            "diffuser",
            "gen",
            TargetInfo::new("diffuser", "denoise_step"),
            Box::new(|_| Invocation::new()),
            Arc::new(|p: &Progress| p.message == "denoising"),
        );
        t.submit(req(3));
        let mut out = Vec::new();
        while t.step(&mut out) {}
        t.step(&mut out); // drain anything raced past the last busy poll
        let arts = out.iter().filter(|e| e.kind == EmissionKind::Artifact).count();
        assert_eq!(arts, 3, "exactly the denoise-step callbacks are artifacts");
        assert_eq!(out.iter().filter(|e| e.kind == EmissionKind::Admitted).count(), 1);
        assert_eq!(out.iter().filter(|e| e.kind == EmissionKind::Done).count(), 1);
    }

    // ---- the executor target's own correctness gate ----

    /// Boilerplate every fake resident below shares: one instance key, a
    /// nominal cost, and a single streaming action.
    macro_rules! fake_resident {
        ($model:ident, $inst:ty, $name:literal) => {
            impl residency::ResidentModel for $model {
                fn manifest(&self) -> Manifest {
                    Manifest::new($name, "test", vec![ActionSpec::new("gen", "generate").streaming()])
                }
                fn instance_key(&self, _a: &str, _i: &Invocation) -> residency::InstanceKey {
                    residency::InstanceKey::new($name, "default")
                }
                fn estimate(&self, _k: &residency::InstanceKey) -> residency::MemCost {
                    residency::MemCost::new(0, 1 << 20)
                }
                fn activate(
                    &self,
                    _k: &residency::InstanceKey,
                    _d: residency::Device,
                ) -> Result<Box<dyn residency::Instance>, String> {
                    Ok(Box::<$inst>::default())
                }
            }
        };
    }

    /// A run slow enough that the probe's later requests are still queued
    /// behind the busy instance key when it finishes - which is what makes the
    /// concurrent phase reach `run_batch` with a group rather than trickling
    /// through one at a time.
    fn work() {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }

    /// A model with a **batching bug**: batched together it computes something
    /// different from the same work run one at a time. Deterministic in both
    /// paths, so the disagreement is real and reproducible.
    struct BatchSensitive;
    #[derive(Default)]
    struct BatchSensitiveInst;
    fake_resident!(BatchSensitive, BatchSensitiveInst, "batch-sensitive");
    impl residency::Instance for BatchSensitiveInst {
        fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
            work();
            Ok(Outcome::new().set("text", "single".into()))
        }
        fn run_batch(&mut self, a: &str, invs: &[Invocation], p: &mut dyn FnMut(usize, Progress)) -> Vec<ActionResult> {
            if invs.len() == 1 {
                return vec![self.run(a, &invs[0], &mut |x| p(0, x))];
            }
            work();
            invs.iter().map(|_| Ok(Outcome::new().set("text", "batched".into()))).collect()
        }
    }

    /// The honest baseline: same answer however it was scheduled.
    struct Deterministic;
    #[derive(Default)]
    struct DeterministicInst;
    fake_resident!(Deterministic, DeterministicInst, "deterministic");
    impl residency::Instance for DeterministicInst {
        fn run(&mut self, _a: &str, inv: &Invocation, p: &mut dyn FnMut(Progress)) -> ActionResult {
            work();
            let seed = inv.get_i64("seed").unwrap_or(0); // seed: test double: echoes the invocation's seed, 0 when the request carries none
            p(Progress::token(0, 1, format!("t{seed}")));
            Ok(Outcome::new().set("text", format!("out{seed}").into()))
        }
    }

    /// A genuinely stochastic action: every call answers differently, with no
    /// seed knob to pin it. There is nothing here a self-check can gate.
    struct Stochastic;
    #[derive(Default)]
    struct StochasticInst {
        n: u64,
    }
    fake_resident!(Stochastic, StochasticInst, "stochastic");
    impl residency::Instance for StochasticInst {
        fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
            work();
            self.n += 1;
            Ok(Outcome::new().set("text", format!("sample{}", self.n).into()))
        }
    }

    fn executor_for(model: Arc<dyn residency::ResidentModel>) -> residency::Executor {
        let mut budgets = residency::budget::Budgets::new();
        budgets.set(residency::Device::Cpu, 1 << 30, 0);
        residency::Executor::start(vec![model], budgets, residency::Policy::default())
    }

    fn executor_target(model: Arc<dyn residency::ResidentModel>, name: &str) -> ExecutorTarget {
        ExecutorTarget::new(
            executor_for(model),
            name,
            "gen",
            "token",
            Vec::new(),
            Box::new(|r: &PerfRequest| Invocation::new().set("seed", r.seed.into())),
        )
    }

    /// SPEC: a target whose two independent paths through the SAME executor
    /// disagree must NOT produce a valid artifact. Before this gate existed,
    /// `ExecutorTarget` had no `fidelity()` at all, so a provably inconsistent
    /// computation still wrote `valid: true` with `correctness: not_checked()`
    /// - a green light for an optimisation that broke the model.
    #[test]
    fn executor_target_batching_divergence_invalidates_the_artifact() {
        let mut t = executor_target(Arc::new(BatchSensitive), "batch-sensitive");
        let f = t.fidelity().expect("a deterministic action must produce a verdict");
        assert!(!f.passed, "batched output differs from sequential; that is a real behavioural change: {f:?}");
        assert!(f.compared > 0, "a verdict that compared nothing verifies nothing: {f:?}");

        let opt = crate::scenarios::Options { num_requests: 2, warmup_requests: 0, ..Default::default() };
        let art = crate::scenarios::run("serve", &mut t, "interactive", 2, &opt).expect("run");
        assert!(!art.valid, "a run whose computation is provably inconsistent must be excluded from comparison");
        assert_eq!(art.to_json()["correctness"]["passed"], false);
    }

    /// The other half of the gate: identical paths must not be flagged. A
    /// check that cannot pass is as useless as one that cannot fail.
    #[test]
    fn executor_target_consistent_paths_pass_the_gate() {
        let mut t = executor_target(Arc::new(Deterministic), "deterministic");
        let opt = crate::scenarios::Options { num_requests: 2, warmup_requests: 0, ..Default::default() };
        let art = crate::scenarios::run("serve", &mut t, "interactive", 2, &opt).expect("run");
        assert!(art.valid, "identical outputs must stay comparable: {:?}", art.invalid_reason);
        assert_eq!(art.to_json()["correctness"]["passed"], true);
        assert!(art.to_json()["correctness"]["compared_positions"].as_u64().unwrap_or(0) > 0);
    }

    /// HONESTY: an action that answers differently on every identical call has
    /// no deterministic output to gate. The target must report NO verdict
    /// (`correctness` stays unchecked, the run stays comparable) rather than
    /// invent a failure out of the model's own noise - a gate that fires on
    /// legitimate nondeterminism gets deleted, and then nothing is checked.
    #[test]
    fn executor_target_reports_no_verdict_for_a_nondeterministic_action() {
        let mut t = executor_target(Arc::new(Stochastic), "stochastic");
        assert!(t.fidelity().is_none(), "nondeterminism is not a correctness failure");
        let opt = crate::scenarios::Options { num_requests: 2, warmup_requests: 0, ..Default::default() };
        let art = crate::scenarios::run("serve", &mut t, "interactive", 2, &opt).expect("run");
        assert!(art.valid);
        assert!(art.to_json()["correctness"]["passed"].is_null(), "an unverifiable run must read as unverified, never as verified");
    }

    #[test]
    fn capability_target_reports_the_model_and_unit() {
        let t = CapabilityTarget::new(
            Arc::new(Streamer { steps: 1 }),
            "gen",
            "audio_chunk",
            Box::new(|_| Invocation::new()),
        );
        let d = t.describe();
        assert_eq!(d.model, "streamer");
        assert_eq!(d.artifact_unit, "audio_chunk");
    }
}

// ===================== HTTP surface seam =====================

/// Drives the REAL served path: `apiserve::router()`, called in-process via
/// `tower::Service::oneshot` (no socket) — so the numbers are exactly what a
/// real client sees: JSON parsing, the edge concurrency limiter, the
/// admission race in `apiserve::bridge`, chat-template rendering,
/// tokenization, and generation, all the way down to `residency::Executor`
/// and the resident model. This is the target the serving-performance audit's
/// headline regression would have shown up in, and the synthetic in-process
/// targets above (measuring the executor or engine directly) do not — they
/// skip exactly the layer the bug lived in.
///
/// Requests are OpenAI-dialect **streaming** chat completions (`stream:
/// true`), so the artifact timeline comes from real SSE `delta.content`
/// chunks as they arrive over the wire, timestamped as each one is read off
/// the response body — not a post-hoc replay after the whole body is
/// buffered. A background multi-thread Tokio runtime drives the actual router
/// calls; `step` only drains what they produced, mirroring
/// [`ExecutorTarget`]'s sync/async seam (the executor's own threads —
/// here, the runtime's worker threads — do the real work; the driver loop
/// stays synchronous and free of runtime-scheduling noise).
///
/// `set_admission` and the device-op counters are NOT yet wired through this
/// target: today's `QwenInstance` (`crates/catalog/src/resident_llm.rs`) is built
/// on `Qwen::from_reader_decode`, which has no `device_stats()`/admission-policy
/// seam to read. Once the LLM residents are rewired onto `qwen3::serve::Engine`
/// (this plan's W5), those numbers become reachable here with no change to this
/// struct's shape - reporting a fabricated number now would violate the "never
/// a fabricated zero" rule, so they are simply absent. `fidelity` **is** wired
/// (see the impl below): it needs nothing from the engine beyond the served
/// endpoint itself.
pub struct HttpTarget {
    rt: tokio::runtime::Runtime,
    router: axum::Router,
    model: String,
    key: String,
    /// One key per tenant: a request of class `c` is sent as caller `c % tenant_keys.len()`. Empty means every request
    /// uses [`Self::key`].
    tenant_keys: Vec<String>,
    info: TargetInfo,
    tx: std::sync::mpsc::Sender<Emission>,
    rx: std::sync::mpsc::Receiver<Emission>,
    inflight: std::collections::HashSet<ReqId>,
    next: ReqId,
    /// The antagonist stream readers kept open beside the measured requests ([`PerfTarget::set_readers`]).
    antagonists: Option<crate::readers::Antagonists>,
}

impl HttpTarget {
    /// `router` is `apiserve::router(state)` built for a `Provider::OpenAI`
    /// `AppState` whose key is `key`; `model` is the id the resident
    /// registered itself under (the `"model"` field every request names).
    pub fn new(router: axum::Router, model: &str, key: &str, info: TargetInfo) -> HttpTarget {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .enable_all()
            .build()
            .expect("perf: build the HttpTarget background tokio runtime");
        let (tx, rx) = std::sync::mpsc::channel();
        HttpTarget { rt, router, model: model.to_string(), key: key.to_string(), tenant_keys: Vec::new(), info, tx, rx, inflight: Default::default(), next: 1, antagonists: None }
    }

    /// Send each traffic class as a caller of its own, with these keys (builder-style): the server tells the tenants of
    /// a [`PerfRequest::class`] apart exactly as it tells its operator's declared callers apart.
    pub fn with_tenant_keys(mut self, keys: Vec<String>) -> HttpTarget {
        self.tenant_keys = keys;
        self
    }

    /// The key a request of `class` presents.
    fn key_for(&self, class: usize) -> &str {
        self.tenant_keys.get(class % self.tenant_keys.len().max(1)).unwrap_or(&self.key)
    }

    /// A deterministic synthetic system-prompt filler of approximately
    /// `n_tokens` words. Real BPE tokenization will not reproduce `n_tokens`
    /// exactly — `PerfRequest::input_artifacts`'s own contract is "the target
    /// decides how to realise it", and the driver records the REQUESTED
    /// length for input-rate accounting (`crates/perf/src/driver.rs`), not a
    /// count re-derived from the target. The realistic-agentic-prompt shape
    /// (long shared system preamble + a short user turn) is what the serving-
    /// performance audit measured against; this is the synthetic stand-in.
    fn synth_system_prompt(n_tokens: usize, shared: usize, prefix_seed: u64, seed: u64) -> String {
        synthetic_prompt(n_tokens.max(1), shared, prefix_seed, seed, 4096).iter().map(|t| format!("tok{t}")).collect::<Vec<_>>().join(" ")
    }

    /// [`streaming_chat_request`] for this target's model and key.
    fn chat_request(&self, req: &PerfRequest) -> axum::http::Request<axum::body::Body> {
        streaming_chat_request(&self.model, self.key_for(req.class), req)
    }

    /// Run the correctness probe's requests through the router and capture the
    /// text each one actually generated.
    ///
    /// `concurrent` puts every request in flight at once - through the same
    /// edge concurrency limiter, admission race and batching the measurement
    /// itself went through; otherwise each is awaited to completion before the
    /// next is sent. A refused or failed request returns `Err`, never a
    /// captured error string that could agree with itself.
    fn probe(&self, reqs: &[PerfRequest], concurrent: bool) -> Result<Vec<Vec<u8>>, String> {
        let calls: Vec<_> = reqs.iter().map(|r| (self.router.clone(), self.chat_request(r))).collect();
        let got: Vec<Result<String, String>> = if concurrent {
            self.rt.block_on(async {
                futures::future::join_all(calls.into_iter().map(|(r, q)| collect_text(r, q))).await
            })
        } else {
            self.rt.block_on(async {
                let mut out = Vec::new();
                for (r, q) in calls {
                    out.push(collect_text(r, q).await);
                }
                out
            })
        };
        got.into_iter()
            .enumerate()
            .map(|(i, r)| r.map(String::into_bytes).map_err(|e| format!("probe request {i} failed: {e}")))
            .collect()
    }
}

impl PerfTarget for HttpTarget {
    fn describe(&self) -> TargetInfo {
        self.info.clone()
    }

    fn submit(&mut self, req: PerfRequest) -> ReqId {
        let id = self.next;
        self.next += 1;
        self.inflight.insert(id);

        let http_req = self.chat_request(&req);
        let router = self.router.clone();
        let tx = self.tx.clone();
        self.rt.spawn(async move { drive_one(router, http_req, id, tx).await });
        id
    }

    fn step(&mut self, out: &mut Vec<Emission>) -> bool {
        // The runtime's worker threads do the real work; drain what they
        // emitted, blocking briefly when something is in flight so the
        // driver doesn't spin (same shape as `ExecutorTarget::step`).
        if self.inflight.is_empty() {
            while let Ok(e) = self.rx.try_recv() {
                out.push(e);
            }
            return false;
        }
        let terminal = |k: EmissionKind| matches!(k, EmissionKind::Done | EmissionKind::Failed | EmissionKind::Rejected);
        if let Ok(e) = self.rx.recv_timeout(std::time::Duration::from_millis(2)) {
            if terminal(e.kind) {
                self.inflight.remove(&e.id);
            }
            out.push(e);
        }
        while let Ok(e) = self.rx.try_recv() {
            if terminal(e.kind) {
                self.inflight.remove(&e.id);
            }
            out.push(e);
        }
        !self.inflight.is_empty()
    }

    fn busy(&self) -> bool {
        !self.inflight.is_empty()
    }

    /// Antagonists ask the same route the measured requests do, with a short prompt and `readers.output` tokens,
    /// each from its own seed.
    fn set_readers(&mut self, readers: &crate::readers::Readers) -> bool {
        let (model, key, output) = (self.model.clone(), self.key.clone(), readers.output);
        let request = Arc::new(move |n: u64| {
            let req = PerfRequest { input_artifacts: 64, output_artifacts: output, class: 0, seed: n, shared_prefix: 0, prefix_seed: 0 };
            streaming_chat_request(&model, &key, &req)
        });
        self.antagonists = Some(crate::readers::start(&self.rt, self.router.clone(), readers, request));
        self.info = self.info.clone().with("readers", readers.to_json());
        true
    }

    fn counters(&self) -> Vec<(String, serde_json::Value)> {
        self.antagonists.as_ref().map(|a| a.tally.counters()).unwrap_or_default()
    }

    /// Sequential vs concurrent through the REAL served path - the same
    /// two-path idea [`PagedLlmTarget`] and [`ExecutorTarget`] use, applied to
    /// the layer they both skip by construction.
    ///
    /// Requests already go out at `temperature: 0` (greedy, deterministic), so
    /// the same prompt must come back with the same text whether it was served
    /// alone or alongside two others. What that covers here and nowhere else:
    /// the edge concurrency limiter, `apiserve::bridge`'s admission race,
    /// chat-template rendering and tokenisation - all of which can reorder or
    /// cross-contaminate work without changing a single kernel.
    ///
    /// Determinism is measured rather than assumed; see [`two_path_verdict`].
    fn fidelity(&mut self) -> Option<crate::fidelity::Fidelity> {
        const REFERENCE: &str = "sequential-greedy-same-endpoint";
        // The measurement is over: the antagonists stop so the probe compares the endpoint's own two paths.
        self.antagonists = None;
        let reqs = fidelity_requests();
        let failed = |e: String| {
            Some(crate::fidelity::Fidelity::probe_failed(crate::fidelity::BYTE_GATE, REFERENCE, e))
        };
        let sequential = match self.probe(&reqs, false) {
            Ok(v) => v,
            Err(e) => return failed(e),
        };
        let concurrent = match self.probe(&reqs, true) {
            Ok(v) => v,
            Err(e) => return failed(e),
        };
        two_path_verdict(REFERENCE, sequential, concurrent, || self.probe(&reqs, false))
    }
}

/// The streaming chat-completion request for one [`PerfRequest`] to `model` under API key `key`, byte-for-byte
/// reproducible from its seed. `temperature: 0` is greedy, which is what makes [`HttpTarget::fidelity`]'s comparison
/// meaningful at all.
fn streaming_chat_request(model: &str, key: &str, req: &PerfRequest) -> axum::http::Request<axum::body::Body> {
    let body = serde_json::json!({
        "model": model,
        "messages": [
            {"role": "system", "content": HttpTarget::synth_system_prompt(req.input_artifacts, req.shared_prefix, req.prefix_seed, req.seed)},
            {"role": "user", "content": "Continue the sequence."},
        ],
        "max_tokens": req.output_artifacts,
        "temperature": 0,
        "stream": true,
    });
    axum::http::Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .header("authorization", format!("Bearer {key}"))
        .body(axum::body::Body::from(serde_json::to_vec(&body).expect("perf: serialize chat body")))
        .expect("perf: build chat request")
}

/// The generated-text fragments carried by one COMPLETE SSE frame, plus
/// whether that frame ended the stream (`data: [DONE]`).
///
/// A thinking-enabled model's early tokens stream as `delta.reasoning_content`,
/// never `delta.content` (`openai::event_delta`'s "reasoning" branch) -- both
/// are real generated tokens, for the artifact timeline and for the
/// correctness probe alike, so both count. One entry per event carrying any
/// text, which is what makes the timeline's artifact count a token count.
fn sse_deltas(frame: &str) -> (Vec<String>, bool) {
    let mut out = Vec::new();
    let mut done = false;
    for line in frame.lines() {
        let Some(data) = line.strip_prefix("data: ") else { continue };
        if data == "[DONE]" {
            done = true;
            continue;
        }
        let Ok(v) = serde_json::from_str::<serde_json::Value>(data) else { continue };
        let delta = &v["choices"][0]["delta"];
        let mut text = String::new();
        for field in ["content", "reasoning_content"] {
            if let Some(s) = delta[field].as_str() {
                text.push_str(s);
            }
        }
        if !text.is_empty() {
            out.push(text);
        }
    }
    (out, done)
}

/// Fire one chat-completion request through the router and return exactly the
/// text it generated. The correctness-probe twin of [`drive_one`], which
/// *times* the same stream rather than keeping it.
async fn collect_text(router: axum::Router, req: axum::http::Request<axum::body::Body>) -> Result<String, String> {
    use futures::StreamExt;
    use tower::ServiceExt;

    let resp = router.oneshot(req).await.map_err(|e| format!("request error: {e}"))?;
    let status = resp.status();
    if !status.is_success() {
        return Err(format!("HTTP {status}"));
    }
    let mut stream = resp.into_body().into_data_stream();
    let mut buf = String::new();
    let mut text = String::new();
    let mut saw_done = false;
    while let Some(chunk) = stream.next().await {
        let bytes = chunk.map_err(|e| format!("body stream error: {e}"))?;
        buf.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(pos) = buf.find("\n\n") {
            let frame: String = buf.drain(..pos + 2).collect();
            let (deltas, done) = sse_deltas(&frame);
            for d in deltas {
                text.push_str(&d);
            }
            saw_done |= done;
        }
    }
    // A truncated stream is not a short answer: comparing it would compare a
    // prefix, which is exactly what the gate refuses to do.
    if !saw_done {
        return Err("stream ended without [DONE]".into());
    }
    Ok(text)
}

/// Fire one chat-completion request through the router and translate the SSE
/// response into a real-time emission timeline. Runs on the target's
/// background runtime, concurrently with every other in-flight request —
/// exactly as real concurrent clients would be served.
async fn drive_one(router: axum::Router, req: axum::http::Request<axum::body::Body>, id: ReqId, tx: std::sync::mpsc::Sender<Emission>) {
    use futures::StreamExt;
    use tower::ServiceExt;

    let resp = match router.oneshot(req).await {
        Ok(r) => r,
        Err(e) => {
            let _ = tx.send(Emission { id, at: Instant::now(), kind: EmissionKind::Failed, error: Some(format!("request error: {e}")) });
            return;
        }
    };
    let status = resp.status();
    if status == axum::http::StatusCode::TOO_MANY_REQUESTS || status == axum::http::StatusCode::SERVICE_UNAVAILABLE {
        let _ = tx.send(Emission { id, at: Instant::now(), kind: EmissionKind::Rejected, error: Some(format!("HTTP {status}")) });
        return;
    }
    if !status.is_success() {
        let _ = tx.send(Emission { id, at: Instant::now(), kind: EmissionKind::Failed, error: Some(format!("HTTP {status}")) });
        return;
    }
    // By the time headers are back, `apiserve::bridge`'s admission race has
    // already resolved — it runs BEFORE the SSE body is returned (see
    // `bridge::stream_inner`) — so "response received" IS the real admit
    // instant, not an approximation of it.
    let _ = tx.send(Emission { id, at: Instant::now(), kind: EmissionKind::Admitted, error: None });

    let mut stream = resp.into_body().into_data_stream();
    let mut buf = String::new();
    let mut saw_done = false;
    while let Some(chunk) = stream.next().await {
        let bytes = match chunk {
            Ok(b) => b,
            Err(e) => {
                let _ = tx.send(Emission { id, at: Instant::now(), kind: EmissionKind::Failed, error: Some(format!("body stream error: {e}")) });
                return;
            }
        };
        buf.push_str(&String::from_utf8_lossy(&bytes));
        // SSE events are separated by a blank line; process every COMPLETE one
        // as soon as it arrives so the timestamp reflects real wire timing,
        // not a post-hoc replay after the whole body was buffered.
        while let Some(pos) = buf.find("\n\n") {
            let frame: String = buf.drain(..pos + 2).collect();
            let at = Instant::now();
            let (deltas, done) = sse_deltas(&frame);
            saw_done |= done;
            for _ in deltas {
                let _ = tx.send(Emission { id, at, kind: EmissionKind::Artifact, error: None });
            }
        }
    }
    let (kind, error) = if saw_done { (EmissionKind::Done, None) } else { (EmissionKind::Failed, Some("stream ended without [DONE]".to_string())) };
    let _ = tx.send(Emission { id, at: Instant::now(), kind, error });
}

#[cfg(test)]
mod http_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// How a fake chat endpoint decides what to answer.
    enum Answer {
        /// Deterministic in the request only: the honest baseline.
        Request,
        /// Answers differently when it is serving more than one request at
        /// once - a concurrency bug in the served path.
        Concurrency,
        /// Answers differently on every call, with no seed knob: genuinely
        /// stochastic, and so unverifiable by any two-run comparison.
        CallCount,
    }

    struct Fake {
        answer: Answer,
        inflight: AtomicUsize,
        calls: AtomicUsize,
    }

    /// The generated text, streamed one character per SSE event and terminated
    /// by `[DONE]`, exactly as `apiserve`'s OpenAI dialect does.
    fn sse(text: &str) -> String {
        let mut s = String::new();
        for ch in text.chars() {
            let ev = serde_json::json!({ "choices": [{ "delta": { "content": ch.to_string() } }] });
            s.push_str(&format!("data: {ev}\n\n"));
        }
        s.push_str("data: [DONE]\n\n");
        s
    }

    async fn chat(
        axum::extract::State(f): axum::extract::State<Arc<Fake>>,
        body: String,
    ) -> axum::response::Response {
        let n = f.inflight.fetch_add(1, Ordering::SeqCst) + 1;
        let calls = f.calls.fetch_add(1, Ordering::SeqCst) + 1;
        // Long enough that concurrently-submitted requests are provably all
        // in flight together before any of them answers.
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        f.inflight.fetch_sub(1, Ordering::SeqCst);
        let text = match f.answer {
            Answer::Request => format!("r{}", body.bytes().map(|b| b as u64).sum::<u64>()),
            Answer::Concurrency => format!("c{n}"),
            Answer::CallCount => format!("n{calls}"),
        };
        axum::response::Response::builder()
            .header("content-type", "text/event-stream")
            .body(axum::body::Body::from(sse(&text)))
            .expect("build the fake SSE response")
    }

    fn target(answer: Answer) -> HttpTarget {
        let state = Arc::new(Fake { answer, inflight: AtomicUsize::new(0), calls: AtomicUsize::new(0) });
        let router = axum::Router::new()
            .route("/v1/chat/completions", axum::routing::post(chat))
            .with_state(state);
        HttpTarget::new(router, "fake", "k", TargetInfo::new("fake", "token"))
    }

    fn opt() -> crate::scenarios::Options {
        crate::scenarios::Options { num_requests: 2, warmup_requests: 0, ..Default::default() }
    }

    /// SPEC: the served path is the only adapter that exercises JSON parsing,
    /// the edge concurrency limiter and the admission race, and it had no
    /// self-check at all - a run whose concurrent responses provably differ
    /// from its sequential ones still wrote `valid: true`.
    #[test]
    fn http_target_concurrency_divergence_invalidates_the_artifact() {
        let mut t = target(Answer::Concurrency);
        let f = t.fidelity().expect("a deterministic endpoint must produce a verdict");
        assert!(!f.passed, "concurrent answers differ from sequential ones: {f:?}");
        assert!(f.compared > 0, "a verdict that compared nothing verifies nothing: {f:?}");

        let art = crate::scenarios::run("serve", &mut t, "interactive", 2, &opt()).expect("run");
        assert!(!art.valid, "the served path computed something else under load; that is not a slower-but-honest number");
        assert_eq!(art.to_json()["correctness"]["passed"], false);
    }

    /// The other half: an endpoint that answers the same request the same way
    /// however it was scheduled must stay comparable.
    #[test]
    fn http_target_consistent_responses_pass_the_gate() {
        let mut t = target(Answer::Request);
        let art = crate::scenarios::run("serve", &mut t, "interactive", 2, &opt()).expect("run");
        assert!(art.valid, "identical responses must not be flagged: {:?}", art.invalid_reason);
        assert_eq!(art.to_json()["correctness"]["passed"], true);
        assert!(art.to_json()["correctness"]["compared_positions"].as_u64().unwrap_or(0) > 0);
    }

    /// HONESTY: `temperature: 0` is what makes this check possible; an
    /// endpoint that answers differently on every identical call has no
    /// deterministic output to gate, and gets no fabricated verdict.
    #[test]
    fn http_target_reports_no_verdict_for_a_nondeterministic_endpoint() {
        let mut t = target(Answer::CallCount);
        assert!(t.fidelity().is_none(), "nondeterminism is not a correctness failure");
        let art = crate::scenarios::run("serve", &mut t, "interactive", 2, &opt()).expect("run");
        assert!(art.valid);
        assert!(art.to_json()["correctness"]["passed"].is_null());
    }

    /// SPEC: a run with antagonist readers keeps them open beside the measured requests, says so in the target's
    /// config, counts what they did, and stops them before the correctness probe; an engine target refuses them.
    #[test]
    fn http_target_keeps_antagonist_readers_open_and_reports_them() {
        let mut t = target(Answer::Request);
        let readers = crate::readers::Readers::parse("slow:1@20,abandoned:1@50,output:8").unwrap();
        assert!(t.set_readers(&readers));
        let art = crate::scenarios::run("serve", &mut t, "interactive", 2, &opt()).expect("run");
        assert!(art.valid, "{:?}", art.invalid_reason);
        let json = art.to_json();
        assert_eq!(json["target"]["config"]["readers"], readers.to_json());
        assert!(json["memory"]["antagonist_streams_opened"].as_u64().unwrap() >= 2, "{}", json["memory"]);
        assert!(json["memory"]["antagonist_slow_chunks"].as_u64().unwrap() >= 1, "{}", json["memory"]);
        assert!(t.antagonists.is_none(), "the probe ran without them");

        let mut engine = crate::target::testing::FakeTarget::new(2, 1);
        assert!(!engine.set_readers(&readers), "a target without a stream cannot honour readers");
    }

    /// A probe whose requests the server refuses has verified NOTHING, and
    /// must say so rather than reporting a clean gate - the same rule the
    /// greedy gate learned from a perf run whose own probe was rejected at
    /// admission.
    #[test]
    fn http_target_reports_a_refused_probe_as_a_failure() {
        let router = axum::Router::new().route(
            "/v1/chat/completions",
            axum::routing::post(|| async { axum::http::StatusCode::INTERNAL_SERVER_ERROR }),
        );
        let mut t = HttpTarget::new(router, "fake", "k", TargetInfo::new("fake", "token"));
        let f = t.fidelity().expect("a refused probe is a verdict, not an absence of one");
        assert!(!f.passed);
        assert_eq!(f.compared, 0);
        assert!(f.failure_reason().contains("compared 0 positions"), "{}", f.failure_reason());
    }
}

#[cfg(test)]
mod paged_tests {
    use super::*;
    use crate::target::Sampling;
    use model::paged::{BlockAllocator, BlockTable};

    const VOCAB: usize = 32;

    /// Every step answers the same flat row: a greedy decode emits token 0 forever, a sampled one spreads out.
    struct Flat {
        alloc: BlockAllocator,
        rows: bool,
    }

    // conformance-exempt: a test double of the perf harness, never served; the engines that serve run the suite themselves
    impl PagedDecoder for Flat {
        fn alloc_mut(&mut self) -> &mut BlockAllocator {
            &mut self.alloc
        }
        fn max_prefill_tokens(&self) -> u32 {
            64
        }
        fn free_blocks(&self) -> u32 {
            self.alloc.free_blocks()
        }
        fn max_seq_len(&self) -> usize {
            512
        }
        fn vocab(&self) -> usize {
            VOCAB
        }
        fn blocks_for(&self, tokens: u32) -> u32 {
            tokens.div_ceil(8)
        }
        fn reclaim_prefix(&mut self, _want: u32) -> u32 {
            0
        }
        fn release_table(&mut self, t: &mut BlockTable) {
            t.release(&mut self.alloc);
        }
        fn prefill(&mut self, table: &mut BlockTable, prompt: &[u32]) -> Vec<f32> {
            table.reserve(prompt.len() as u32, &mut self.alloc).unwrap();
            vec![0.0]
        }
        fn logits(&self, _hidden: &[f32]) -> Vec<f32> {
            vec![0.0; VOCAB]
        }
        fn forward_batched_greedy(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32]) -> Vec<u32> {
            for t in tables.iter_mut() {
                t.append(&mut self.alloc).unwrap();
            }
            vec![0; inputs.len()]
        }
        fn forward_batched_greedy_window(&mut self, _: &mut [&mut BlockTable], _: &[u32], _: usize) -> Vec<Vec<u32>> {
            unreachable!("window capacity is 1")
        }
        fn prefix_stats(&self) -> (u64, u64, usize) {
            (0, 0, 0)
        }
        fn device_stats(&self) -> Option<gpu_core::DeviceStats> {
            None
        }
        fn kv_pool_bytes(&self) -> u64 {
            0
        }
        fn kv_pool_capacity_tokens(&self) -> u64 {
            4096
        }
        fn decode_window_capacity(&self) -> usize {
            1
        }
        fn forward_batched_topk(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32], k: usize) -> Vec<Vec<(u32, f32)>> {
            for t in tables.iter_mut() {
                t.append(&mut self.alloc).unwrap();
            }
            vec![(0..k as u32).map(|t| (t, 0.0)).collect(); inputs.len()]
        }
        fn topk_capacity(&self) -> usize {
            8
        }
        fn full_row_readback(&self) -> bool {
            self.rows
        }
        fn forward_batched_logit_rows(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32]) -> Vec<Vec<f32>> {
            for t in tables.iter_mut() {
                t.append(&mut self.alloc).unwrap();
            }
            vec![vec![0.0; VOCAB]; inputs.len()]
        }
    }

    /// A decoder whose batched decode answers one sequence's token at one position with the runner-up of its batch-1
    /// logits, `gap` below the winner (whose logit 1 is the row's largest magnitude): the shape of a batching difference
    /// that flips a near-tie. `tolerance` is the gap
    /// its numeric contract declares a batching difference may flip.
    struct Flippy {
        alloc: BlockAllocator,
        gap: f32,
        tolerance: f32,
    }

    /// The position (sequence length when the token is chosen) where the batched step answers the runner-up.
    const FLIP_AT: u32 = crate::targets::FIDELITY_PROMPT_TOKENS + 5;

    impl Flippy {
        /// Batch-1 logits for a sequence of `len` tokens: the winner `len % VOCAB`, the runner-up next to it.
        fn row(&self, len: u32) -> Vec<(u32, f32)> {
            let best = len % VOCAB as u32;
            vec![(best, 1.0), ((best + 1) % VOCAB as u32, 1.0 - self.gap), ((best + 2) % VOCAB as u32, -0.5)]
        }
    }

    // conformance-exempt: a test double of the perf harness, never served; the engines that serve run the suite themselves
    impl PagedDecoder for Flippy {
        fn alloc_mut(&mut self) -> &mut BlockAllocator {
            &mut self.alloc
        }
        fn max_prefill_tokens(&self) -> u32 {
            64
        }
        fn free_blocks(&self) -> u32 {
            self.alloc.free_blocks()
        }
        fn max_seq_len(&self) -> usize {
            512
        }
        fn vocab(&self) -> usize {
            VOCAB
        }
        fn blocks_for(&self, tokens: u32) -> u32 {
            tokens.div_ceil(8)
        }
        fn reclaim_prefix(&mut self, _want: u32) -> u32 {
            0
        }
        fn release_table(&mut self, t: &mut BlockTable) {
            t.release(&mut self.alloc);
        }
        fn prefill(&mut self, table: &mut BlockTable, prompt: &[u32]) -> Vec<f32> {
            table.reserve(prompt.len() as u32, &mut self.alloc).unwrap();
            vec![table.len() as f32]
        }
        fn logits(&self, hidden: &[f32]) -> Vec<f32> {
            let mut row = vec![-8.0; VOCAB];
            for (t, l) in self.row(hidden[0] as u32) {
                row[t as usize] = l;
            }
            row
        }
        fn forward_batched_greedy(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32]) -> Vec<u32> {
            let batched = tables.len() > 1;
            tables
                .iter_mut()
                .enumerate()
                .map(|(i, t)| {
                    t.append(&mut self.alloc).unwrap();
                    let row = self.row(t.len());
                    if batched && i == 0 && t.len() == FLIP_AT { row[1].0 } else { row[0].0 }
                })
                .take(inputs.len())
                .collect()
        }
        fn forward_batched_greedy_window(&mut self, _: &mut [&mut BlockTable], _: &[u32], _: usize) -> Vec<Vec<u32>> {
            unreachable!("window capacity is 1")
        }
        fn prefix_stats(&self) -> (u64, u64, usize) {
            (0, 0, 0)
        }
        fn device_stats(&self) -> Option<gpu_core::DeviceStats> {
            None
        }
        fn kv_pool_bytes(&self) -> u64 {
            0
        }
        fn kv_pool_capacity_tokens(&self) -> u64 {
            4096
        }
        fn decode_window_capacity(&self) -> usize {
            1
        }
        fn forward_batched_topk(&mut self, tables: &mut [&mut BlockTable], _inputs: &[u32], k: usize) -> Vec<Vec<(u32, f32)>> {
            tables
                .iter_mut()
                .map(|t| {
                    t.append(&mut self.alloc).unwrap();
                    self.row(t.len()).into_iter().take(k).collect()
                })
                .collect()
        }
        fn topk_capacity(&self) -> usize {
            8
        }
        fn greedy_tie_tolerance(&self) -> f32 {
            self.tolerance
        }
    }

    fn flippy(gap: f32, tolerance: f32) -> PagedLlmTarget<Flippy> {
        PagedLlmTarget::new(Scheduler::new(Flippy { alloc: BlockAllocator::new(512, 8), gap, tolerance }, 4), TargetInfo::new("flippy", "token"), Vec::new(), VOCAB as u32)
    }

    /// SPEC: the batched-vs-sequential probe accepts a batching difference that flips a genuine near-tie of the
    /// reference's logits (within the tolerance the decoder declares) and records it; a flip across a large gap, or any
    /// flip on a decoder that declares exactness, still fails the run.
    #[test]
    fn the_probe_accepts_a_near_tie_flip_and_fails_a_large_gap_one() {
        let tie = flippy(0.01, 0.05).fidelity().expect("the probe runs");
        assert!(tie.passed, "{:?}", tie.detail);
        let found = tie.ties.first().expect("the flip is recorded");
        assert_eq!((found.sequence, found.position), (0, (FLIP_AT - crate::targets::FIDELITY_PROMPT_TOKENS) as usize));
        assert!((found.gap - 0.01).abs() < 1e-6, "the gap is the reference's own: {found:?}");

        let flip = flippy(0.5, 0.05).fidelity().expect("the probe runs");
        assert!(!flip.passed, "a 0.5 gap is no tie at a 0.05 tolerance");
        let exact = flippy(0.01, 0.0).fidelity().expect("the probe runs");
        assert!(!exact.passed, "a decoder that declares exactness accepts no divergence");
    }

    fn target(rows: bool) -> PagedLlmTarget<Flat> {
        PagedLlmTarget::new(Scheduler::new(Flat { alloc: BlockAllocator::new(256, 8), rows }, 4), TargetInfo::new("flat", "token"), Vec::new(), VOCAB as u32)
    }

    fn request(seed: u64) -> PerfRequest {
        PerfRequest { input_artifacts: 4, output_artifacts: 16, class: 0, seed, shared_prefix: 0, prefix_seed: seed }
    }

    /// A sampled run draws its tokens (a flat row is no longer token 0 every step) and says so in its config; an
    /// engine that cannot sample a request exactly refuses the setting instead of measuring something else.
    #[test]
    fn a_sampled_run_draws_its_tokens_and_records_how() {
        let temp = Sampling { temperature: 1.0, ..Sampling::default() };
        assert!(!target(false).set_sampling(temp), "a candidate-list engine cannot draw over the whole row");
        assert!(target(false).set_sampling(Sampling { top_k: 4, ..temp }), "a top_k within the list is exact");
        let mut t = target(true);
        assert!(t.set_sampling(temp));
        assert_eq!(t.describe().config.iter().find(|(k, _)| k == "sampling").map(|(_, v)| v.clone()), Some(temp.to_json()));
        let id = t.submit(request(3)); // seed: test-double, the request whose draws are inspected
        let out = t.sched.run().remove(&id).unwrap();
        assert!(out.iter().any(|&tok| tok != 0), "sixteen draws over a flat row of 32 all landed on token 0: {out:?}");
    }
}
