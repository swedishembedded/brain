// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training services that pretrain language
// models on raw text beside the models being served, for its clients. If your
// team needs expertise in pretraining small models on shared accelerators,
// you can procure our services by sending an email to info@swedishembedded.com.

//! `pretrain`: raw-text causal-LM training of every weight of a base, as a job of the service
//! ([`brain::Pretrain`]). The corpus and an optional held-out corpus come by digest or blob (JSONL `{"text": ...}`
//! documents); each document is encoded with the base's tokenizer and followed by a separator token, trained in
//! windows that never cross a document (every token after a document's first is a target), and the held-out corpus is
//! scored every `eval_every` steps (an `eval_loss` on that step's frame). The report carries the corpus revision and
//! the exposure ledger. The checkpoint leaves like every checkpoint job's.

use std::time::Instant;

use capability::{ActionResult, ActionSpec, Blob, BlobSpec, Invocation, Media, ParamSpec, ParamType, Progress};
use serde::Deserialize;
use serde_json::json;

use crate::consolidate::{allow_cpu_param, check_install_name, check_resume, checkpoint_every_param, checkpoint_outcome_of, exit_entropy_param, open_run, resume_key_param, train_precision_of, train_precision_param};
use crate::job::{self, trainer_failure, utf8, JobEnv, Workdir};
use crate::request::{check_attached, DataRefs};

/// The action's name.
pub const ACTION: &str = "pretrain";
/// The longest separator token named, in bytes.
pub const MAX_SEPARATOR_BYTES: usize = 128;

/// What `pretrain` is.
pub fn spec() -> ActionSpec {
    let f = |name: &str, help: &str, min: f64, max: f64| ParamSpec::new(name, ParamType::Float, help).min(min).max(max);
    let count = |name: &str, help: &str, default: u32, min: f64, max: f64| ParamSpec::new(name, ParamType::Int, help).default(json!(default)).min(min).max(max).step(1.0);
    ActionSpec::new(ACTION, "pretrain every weight of a base on raw text (JSONL {\"text\"} documents, each followed by a separator token, trained in windows that never cross a document), scoring a held-out corpus as it goes: the checkpoint leaves by manifest digest in the artifact store (and optionally into the model store)")
        .training()
        .streaming()
        .cancellable()
        .param(ParamSpec::new("base", ParamType::Str, "the base model, `<vendor>/<repo>` in the server's model store (an init_model checkpoint, or any model of an architecture with a full-parameter trainer)").required())
        .param(ParamSpec::new("data", ParamType::Str, "JSON document naming the corpora: {\"train\": SRC, \"held_out\"?: SRC} where SRC is {\"digest\": \"<blake3 hex>\"} or {\"blob\": \"dataset\" | \"held_out\"}").required())
        .param(count("steps", "optimiser steps", 100, 1.0, capability::bounds::TRAIN_STEPS))
        .param(count("batch", "rows per micro-batch", 8, 1.0, 4096.0))
        .param(count("block", "tokens per row, at most the model's positions", 256, 2.0, capability::bounds::CONTEXT_TOKENS))
        .param(count("grad_accum", "micro-batches averaged into one optimiser step", 1, 1.0, 4096.0))
        .param(f("lr", "peak learning rate (default 1e-3)", 0.0, 1.0))
        .param(f("min_lr", "the rate the cosine decays to (default a tenth of lr)", 0.0, 1.0))
        .param(ParamSpec::new("warmup", ParamType::Int, "linear warmup steps (default a twentieth of the run)").min(0.0).max(capability::bounds::TRAIN_COUNT).step(1.0))
        .param(f("weight_decay", "AdamW weight decay (default 0.1)", 0.0, 1.0))
        .param(f("grad_clip", "global gradient-norm clip (default 1; 0 turns it off)", 0.0, 1e6))
        .param(count("eval_every", "steps between evaluations of the held-out corpus (0: none; needs held_out)", 0, 0.0, capability::bounds::TRAIN_COUNT))
        .param(count("eval_batches", "batches of held-out windows one evaluation averages", 8, 1.0, 4096.0))
        .param(ParamSpec::new("separator", ParamType::Str, "the special token every document is followed by (default `<|endoftext|>`; the vocabulary must hold it)"))
        .param(ParamSpec::new("strict_updates", ParamType::Bool, "abort at the first optimiser step whose loss or gradient is not finite (off: such a step is skipped)").default(json!(false)))
        .param(ParamSpec::new("seed", ParamType::Int, "seed of the window draws (random when omitted; the report carries the one used)").min(0.0).max(capability::bounds::EXACT_INTEGER))
        .param(ParamSpec::new("arch", ParamType::Str, "the base's architecture when its checkpoint does not tell it"))
        .param(ParamSpec::new("install_as", ParamType::Str, "also install the checkpoint in the server's model store as `local/<this name>` (letters, digits, `.`, `_`, `-`; it must not exist yet)"))
        .param(resume_key_param())
        .param(checkpoint_every_param())
        .param(allow_cpu_param())
        .param(exit_entropy_param(&brain::from_scratch::PRETRAIN_EXIT_ENTROPY.to_string()))
        .param(ParamSpec::new("objectives", ParamType::Str, "JSON array of auxiliary objective terms trained beside the next-token loss, each {\"term\": T, \"weight\": w, \"from\"?: first update, \"until\"?: first update past it} with T one of \"z_loss\", \"label_smoothing\", {\"multi_token\": {\"offset\": k}}, {\"intermediate_head\": {\"layer\": l}}, {\"distill\": {\"temperature\"?, \"top_k\"?, \"tail\"?: \"bucket\" | \"renormalize\"}}, {\"hidden_align\": {\"layer\": l, \"teacher_layer\": m, \"loss\"?: \"mse\" | \"cosine\"}}; a term the architecture's trainer cannot run is refused by name"))
        .param(ParamSpec::new("teacher", ParamType::Str, "the teacher a distill or hidden_align term reads, `<vendor>/<repo>` in the server's model store, of the base's architecture (required exactly when such a term is given)"))
        .param(ParamSpec::new("optimizer", ParamType::Str, "JSON document naming the update rule and its parameter groups: {\"rule\": \"adamw\"|\"lion\"|\"sgd\"|\"adafactor\"|\"muon\"|\"hyperball\"|\"muon_gs\"|\"samuon\"|\"variance_adaptive_muon\"|\"monarch_muon\"|\"shampoo\"|\"soap\", ...constants, \"groups\"?: [{\"role\", \"rule\"?, \"lr_scale\"?, \"weight_decay\"?}], \"diagnostics_every\"?: N} (default: AdamW with weight_decay)"))
        .param(ParamSpec::new("schedule", ParamType::Str, "JSON document of the learning-rate (and optional weight-decay) schedule as factors of lr and weight_decay: {\"kind\": \"constant\"|\"linear\"|\"warmup_cosine\"|\"wsd\"|\"piecewise\"|\"cyclic\", \"unit\"?: \"steps\"|\"tokens\", ...fields, \"weight_decay\"?: {\"kind\": ...}} (default: warmup then cosine to min_lr)"))
        .param(train_precision_param())
        .param(crate::parallel::cards_param("one rank of the run, sharded as `sharding` says", "every pretraining run; a resumable run resumes on the cards and sharding it began on"))
        .param(crate::parallel::job_param("its sharding is the run's", ""))
        .param(crate::parallel::sharding_param())
        .param(ParamSpec::new("validate_only", ParamType::Bool, "check the request against the base and its architecture's trainer (train_precision, stages of the plan, lr, warmup, block against the model's positions, the separator, exit_entropy, arch, cards and sharding, the memory each card needs) and answer with what the run would train with, without training: host work that takes no card. A setting the run would refuse is refused the same way, at submission").default(json!(false)))
        .input(BlobSpec::new("dataset", Media::Bytes, "the training corpus (JSONL)"))
        .input(BlobSpec::new("held_out", Media::Bytes, "the held-out corpus (JSONL)"))
        .output(BlobSpec::new("report", Media::Text, "the report (JSON) when the server has no artifact store to publish a checkpoint to"))
}

/// The scalar settings, exactly the params the spec declares.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Params {
    pub base: String,
    pub data: String,
    pub steps: u32,
    pub batch: u32,
    pub block: u32,
    pub grad_accum: u32,
    pub lr: Option<f32>,
    pub min_lr: Option<f32>,
    pub warmup: Option<u32>,
    pub weight_decay: Option<f32>,
    pub grad_clip: Option<f32>,
    pub eval_every: u32,
    pub eval_batches: u32,
    pub separator: Option<String>,
    pub strict_updates: bool,
    pub seed: Option<u64>,
    pub arch: Option<String>,
    pub install_as: Option<String>,
    pub resume_key: Option<String>,
    pub checkpoint_every: Option<u32>,
    pub allow_cpu: bool,
    pub exit_entropy: Option<f32>,
    pub objectives: Option<String>,
    pub teacher: Option<String>,
    pub optimizer: Option<String>,
    pub schedule: Option<String>,
    pub train_precision: Option<String>,
    pub cards: u32,
    pub job: Option<String>,
    pub sharding: Option<String>,
    pub validate_only: bool,
}

/// A request that passed the spec and every check that needs no file and no device.
#[derive(Debug)]
pub struct Request {
    pub params: Params,
    pub data: DataRefs,
    pub objectives: brain::ObjectiveSpec,
    pub optimizer: Option<brain::OptimizerSpec>,
    pub schedule: Option<brain::Schedule>,
    /// How the run is spread over this server's cards and, with a `job`, over several servers.
    pub spread: crate::parallel::Spread,
    /// The sharding the request names, or its job's plan does; `None` leaves it to [`plan`].
    pub sharding: Option<brain::Sharding>,
}

impl Request {
    /// Reads the validated invocation `inv`: a `data` document naming more than a training and a held-out corpus is
    /// refused by name, as is an evaluation with nothing to evaluate.
    pub fn from_invocation(inv: &Invocation) -> Result<Request, String> {
        let params: Params = serde_json::from_value(inv.params.clone()).map_err(|e| format!("{ACTION}: {e}"))?;
        let data = DataRefs::parse(&params.data)?;
        let unsupported: Vec<&str> = [
            (data.held_out_text.is_some(), "held_out_text"),
            (data.monitor.is_some(), "monitor"),
            (data.start_adapter.is_some(), "start_adapter"),
            (!data.replay.is_empty(), "replay"),
            (!data.weighted_replay.is_empty(), "weighted_replay"),
        ]
        .into_iter()
        .filter_map(|(named, name)| named.then_some(name))
        .collect();
        if !unsupported.is_empty() {
            return Err(format!("{ACTION}: {} are not corpora of pretraining (it takes train and held_out)", unsupported.join(", ")));
        }
        if params.eval_every > 0 && data.held_out.is_none() {
            return Err(format!("{ACTION}: eval_every needs a held_out corpus"));
        }
        if let Some(sep) = &params.separator {
            if sep.is_empty() || sep.len() > MAX_SEPARATOR_BYTES {
                return Err(format!("{ACTION}: separator must be 1 to {MAX_SEPARATOR_BYTES} bytes"));
            }
        }
        if let (Some(lr), Some(min)) = (params.lr, params.min_lr) {
            if min > lr {
                return Err(format!("{ACTION}: min_lr {min} is above lr {lr}"));
            }
        }
        if let Some(name) = &params.install_as {
            check_install_name(name)?;
        }
        check_resume(ACTION, params.resume_key.as_deref(), params.checkpoint_every)?;
        train_precision_of(ACTION, params.train_precision.as_deref())?;
        let spread = crate::parallel::Spread::parse(ACTION, params.cards, params.job.as_deref(), params.seed, true)?;
        let sharding = spread.sharding(ACTION, params.sharding.as_deref())?;
        check_attached(&data, inv)?;
        let objectives = match &params.objectives {
            Some(json) => brain::ObjectiveSpec::parse(json).map_err(|e| format!("{ACTION}: {e}"))?,
            None => brain::ObjectiveSpec::default(),
        };
        match (objectives.needs_teacher(), params.teacher.is_some()) {
            (true, false) => return Err(format!("{ACTION}: a distill or hidden_align objective term needs a teacher")),
            (false, true) => return Err(format!("{ACTION}: a teacher was given but no objective term reads it")),
            _ => {}
        }
        let document = |name: &str, text: &str| serde_json::from_str::<serde_json::Value>(text).map_err(|e| format!("{ACTION}: {name} is not a JSON document: {e}"));
        let optimizer = params.optimizer.as_deref().map(|t| document("optimizer", t).and_then(|v| brain::OptimizerSpec::from_json(&v).map_err(|e| format!("{ACTION}: {e}")))).transpose()?;
        let schedule = params.schedule.as_deref().map(|t| document("schedule", t).and_then(|v| brain::Schedule::from_json(&v).map_err(|e| format!("{ACTION}: {e}")))).transpose()?;
        Ok(Request { params, data, objectives, optimizer, schedule, spread, sharding })
    }

    /// The SDK run over the staged corpora, every setting applied.
    pub fn pretrain(&self, base_dir: &std::path::Path, teacher_dir: Option<&std::path::Path>, staged: &job::Staged, out_dir: &std::path::Path) -> Result<brain::Pretrain, String> {
        let mut run = self.settings(base_dir, teacher_dir)?.placed(true).corpus(&staged.train).out_dir(out_dir);
        if let Some(path) = &staged.held_out {
            run = run.held_out(path);
        }
        Ok(run)
    }

    /// The SDK run with every setting that does not depend on a staged corpus: what admission checks
    /// ([`brain::Pretrain::check`]) and what the run trains with.
    pub fn settings(&self, base_dir: &std::path::Path, teacher_dir: Option<&std::path::Path>) -> Result<brain::Pretrain, String> {
        let p = &self.params;
        let mut run = brain::Pretrain::from_pretrained(utf8(base_dir)?)
            .steps(p.steps)
            .batch(p.batch)
            .block(p.block)
            .grad_accum(p.grad_accum)
            .eval_every(p.eval_every)
            .eval_batches(p.eval_batches)
            .strict_updates(p.strict_updates)
            .objectives(self.objectives.clone());
        if let Some(dir) = teacher_dir {
            run = run.teacher(utf8(dir)?);
        }
        if let Some(precision) = train_precision_of(ACTION, p.train_precision.as_deref())? {
            run = run.train_precision(precision);
        }
        if let Some(arch) = &p.arch {
            run = run.arch(arch.as_str());
        }
        if let Some(v) = p.lr {
            run = run.lr(v);
        }
        if let Some(beta) = p.exit_entropy {
            run = run.exit_entropy(beta);
        }
        if let Some(v) = p.min_lr {
            run = run.min_lr(v);
        }
        if let Some(v) = p.warmup {
            run = run.warmup(v);
        }
        if let Some(v) = p.weight_decay {
            run = run.weight_decay(v);
        }
        if let Some(v) = p.grad_clip {
            run = run.grad_clip(v);
        }
        if let Some(v) = &p.separator {
            run = run.separator(v.as_str());
        }
        if let Some(v) = p.seed {
            run = run.seed(v);
        }
        if let Some(spec) = &self.optimizer {
            run = run.optimizer(spec.clone());
        }
        if let Some(schedule) = &self.schedule {
            run = run.schedule(schedule.clone());
        }
        Ok(run)
    }
}

/// The run of `request` over the base in `base_dir`, every setting checked as the run would ([`brain::Pretrain::check`]),
/// and how it shards over its ranks with what each rank asks of a card of this server
/// ([`brain::Pretrain::sharding_plan`]): what admission charges every claimed card and what the run trains with.
pub fn plan(env: &JobEnv, request: &Request, base_dir: &std::path::Path) -> Result<(brain::PretrainPlan, brain::ShardingPlan), String> {
    let teacher_dir = request.params.teacher.as_deref().map(|t| job::resolve_base(env.models_dir.as_deref(), t)).transpose()?;
    let run = request.settings(base_dir, teacher_dir.as_deref())?;
    let checked = run.check().map_err(|e| format!("{ACTION}: {e}"))?;
    let sharded = run.sharding_plan(request.spread.world(), env.largest_card_bytes, request.sharding).map_err(|e| format!("{ACTION}: {e}"))?;
    Ok((checked, sharded))
}

/// What `validate_only` answers: the settings the run would train with, as the trainer resolved them, and the memory
/// it would reserve on each card.
fn validation_report(p: &Params, plan: &brain::PretrainPlan, sharded: &brain::ShardingPlan) -> serde_json::Value {
    json!({
        "status": "valid",
        "objective": "pretrain",
        "base": p.base,
        "arch": plan.arch,
        "steps": p.steps,
        "batch": p.batch,
        "block": p.block,
        "grad_accum": p.grad_accum,
        "separator": plan.separator,
        "separator_id": plan.separator_id,
        "exit_entropy": plan.exit_entropy,
        "train_precision": p.train_precision.clone().unwrap_or_else(|| "fp32".to_string()),
        "cards": p.cards,
        "sharding": crate::parallel::sharding_name(sharded.sharding),
        "device_bytes": sharded.footprint.device_bytes,
        "footprint": sharded.footprint.reason,
    })
}

/// Runs the `pretrain` job `inv` on `devices`, the cards claimed for it: on the one this thread is scoped to, or as one
/// rank per card of the request's spread ([`crate::parallel::train_as_ranks`]), sharded as [`plan`] says.
pub fn run(env: &JobEnv, inv: &Invocation, devices: &[residency::Device], progress: &mut dyn FnMut(Progress)) -> ActionResult {
    inv.cancel.check()?;
    let request = Request::from_invocation(inv)?;
    let p = &request.params;
    if p.validate_only {
        let base_dir = job::resolve_base(env.models_dir.as_deref(), &p.base)?;
        let (checked, sharded) = plan(env, &request, &base_dir)?;
        let mut outcome = capability::Outcome::new();
        outcome.outputs = validation_report(p, &checked, &sharded);
        return Ok(outcome);
    }
    let resumable = match open_run(env, ACTION, p.resume_key.as_deref(), inv, p.seed, &request.spread.layout(request.sharding))? {
        Some(crate::runs::Opened::Completed(mut result)) => {
            result["resume"] = crate::runs::completed_report(p.resume_key.as_deref().unwrap_or_default());
            let mut outcome = capability::Outcome::new();
            outcome.outputs = result;
            return Ok(outcome);
        }
        Some(crate::runs::Opened::Run(run)) => Some(*run),
        None => None,
    };
    let base_dir = job::resolve_base(env.models_dir.as_deref(), &p.base)?;
    let teacher_dir = p.teacher.as_deref().map(|t| job::resolve_base(env.models_dir.as_deref(), t)).transpose()?;
    let (_, sharded) = plan(env, &request, &base_dir)?;
    let work = Workdir::create(env)?;
    progress(Progress::event(0, p.steps, json!({"type": "stage", "stage": "staging the corpora", "phase": crate::observe::STAGING})));
    let staged = job::stage(&request.data, &inv.blobs, env.store.as_ref(), &work)?;
    inv.cancel.check()?;
    let out_dir = work.path().join("run");
    let mut run = request.pretrain(&base_dir, teacher_dir.as_deref(), &staged, &out_dir)?;
    if let Some(r) = &resumable {
        run = run.seed(r.seed()).resume_state(r.state_path()).checkpoint_every(p.checkpoint_every.unwrap_or(crate::runs::DEFAULT_CHECKPOINT_EVERY));
    }
    progress(Progress::event(0, p.steps, json!({"type": "stage", "stage": "encoding the corpora, loading the base and training", "phase": crate::observe::MODEL_LOAD})));
    let began = Instant::now();
    let frame = |step: &brain::FineTuneProgress| Progress::event(step.step, step.steps, job::step_frame(step, began.elapsed().as_secs_f64()));
    let outcome = if request.spread.ranked() {
        // Every rank draws the same windows: the resumable run's seed, the request's, or one drawn here for all of
        // them. Rank 0 writes where the run does, this server's other ranks each in a directory of their own; a
        // resumable run's state path is the run's for every rank (the trainer keeps each rank's state apart beside it).
        let seed = resumable.as_ref().map(crate::runs::Run::seed).or(p.seed).unwrap_or_else(brain::random_seed);
        let rank = |i: usize, rank: brain::DataParallel, frames: Option<std::sync::mpsc::Sender<Progress>>| {
            let dir = if i == 0 { out_dir.clone() } else { work.path().join(format!("rank-{i}")) };
            let outcome = run.clone().out_dir(dir).seed(seed).data_parallel(rank).run_with(&inv.cancel, |step| {
                if let Some(frames) = &frames {
                    let _ = frames.send(frame(step));
                }
            });
            outcome.map_err(trainer_failure)
        };
        let mut outcomes = crate::parallel::train_as_ranks(&request.spread, ACTION, env, devices, sharded.sharding, rank, progress)?;
        outcomes.swap_remove(0)
    } else {
        run.run_with(&inv.cancel, |step| progress(frame(step))).map_err(trainer_failure)?
    };
    if outcome.status != brain::FineTuneStatus::Completed {
        return Err(capability::failure::CANCELLED.to_string());
    }
    work.ensure_within_quota()?;
    // A server that runs none of a job's rank 0 answers for its ranks only: the server of rank 0 publishes the run.
    if let Some(mut answer) = request.spread.answer_for_ranks("pretrain") {
        if let Some(r) = resumable {
            r.finish(&mut answer, outcome.resumed_at)?;
        }
        let mut result = capability::Outcome::new();
        result.outputs = answer;
        return Ok(result);
    }
    let checkpoint = outcome.checkpoint.clone().ok_or("pretrain: the run completed with no checkpoint")?;
    let report = report(&outcome);
    let mut result = checkpoint_outcome_of(env, &checkpoint, p.install_as.as_deref(), report, resumable.map(|r| (r, outcome.resumed_at)))?;
    if env.store.is_none() {
        let text = result.outputs.to_string();
        result = result.blob("report", Blob::new(Media::Text, text.into_bytes()));
    }
    Ok(result)
}

/// The report of a completed run.
pub(crate) fn report(o: &brain::PretrainOutcome) -> serde_json::Value {
    json!({
        "status": "completed",
        "objective": "pretrain",
        "weights_sha256": o.weights_digest,
        "base_digest": o.base_digest,
        "seed": o.seed,
        "steps": o.steps,
        "steps_completed": o.steps_completed,
        "resumed_at": o.resumed_at,
        "initial_loss": o.initial_loss,
        "final_loss": o.final_loss,
        "evaluations": o.evaluations.iter().map(|(step, train, eval)| json!({"step": step, "train_loss": train, "eval_loss": eval})).collect::<Vec<_>>(),
        "documents": o.documents,
        "tokens": o.tokens,
        "held_out_documents": o.held_out_documents,
        "held_out_tokens": o.held_out_tokens,
        "separator": o.separator,
        "separator_id": o.separator_id,
        "batch": o.batch,
        "block": o.block,
        "lr": o.lr,
        "exit_entropy": o.exit_entropy,
        "objectives": o.objectives,
        "terms": o.terms,
        "corpus_revision": o.corpus_revision,
        "exposure": o.exposure.as_ref().map(|ledger| exposure(&ledger.totals)),
        "optimizer": o.optimizer,
        "schedule": o.schedule,
        "parallel": o.parallel,
    })
}

/// The run's exposure totals and per-domain exposure (`brain::Pretrain`'s ledger without its per-document counts).
fn exposure(e: &model::exposure::Exposure) -> serde_json::Value {
    json!({
        "complete": e.complete,
        "forwarded": e.forwarded_tokens,
        "loss": e.loss_tokens,
        "update": e.update_tokens,
        "discarded": e.discarded_tokens,
        "unique": e.unique_tokens,
        "domains": e.domains.iter().map(|d| json!({"name": d.name, "loss": d.loss_tokens, "trainable": d.trainable_tokens, "epochs": d.epochs, "delivered_share": d.delivered_share, "requested_share": d.requested_share})).collect::<Vec<_>>(),
    })
}
