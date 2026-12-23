// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training services that run a fine-tune beside
// the models being served on the same cards without taking the server down, for
// its clients. If your team needs expertise in scheduling training and serving
// on shared accelerators, you can procure our services by sending an email to
// info@swedishembedded.com.

//! One training job, from a validated invocation to its outcome: the base is
//! resolved in the model store, the datasets are staged into a private
//! directory (copied from the call's blobs, or fetched and verified from the
//! artifact store), [`brain::ChatFineTune`] runs, and the adapter leaves by
//! digest in the artifact store and, when asked, as an output blob.
//!
//! Nothing here chooses a path for a caller: every file the trainer opens is in
//! the job's own directory, and the only names a caller supplies are a model
//! id the model store resolves, digests, and the names of the call's blobs.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use capability::{ActionResult, Blob, Invocation, Media, Outcome, Progress};
use serde_json::{json, Value};

use crate::quota::{Quotas, Staging};
use crate::request::{DataRefs, Objective, Request, Source, ACTION};
use crate::store::{ArtifactStore, StoreError};

/// The most bytes of one dataset or starting adapter a job takes.
pub const MAX_INPUT_BYTES: u64 = 8 << 30;

/// What a job needs from the host it runs on: where the model store and the artifact store are, and
/// where it may keep its own files.
#[derive(Clone, Debug)]
pub struct JobEnv {
    pub store: Option<ArtifactStore>,
    pub models_dir: Option<PathBuf>,
    /// Where each job makes its private directory.
    pub work_root: PathBuf,
    /// What a job may keep in that directory.
    pub quotas: Quotas,
    /// What lets this server take part in a job spread over several servers; `None` takes none.
    pub job_access: Option<JobAccess>,
    /// The memory in bytes of the largest card a run may be placed on; `None` on a host with no accelerator.
    pub largest_card_bytes: Option<u64>,
    /// The serving adapter bank a streaming job publishes each new version to; empty on a server that serves none.
    pub bank: crate::bank::BankSlot,
    /// Where a job hands a checkpoint it installed to be served at once; empty on a server that serves none.
    pub installed: crate::served::InstalledServing,
}

/// What a server was started with to take part in jobs spread over several servers (a request's `job`): the job
/// secret, read from an owner-only file at startup and never taken over the API, and the one address it binds when it
/// holds a job's rank 0 (none: it never coordinates).
#[derive(Clone, Debug)]
pub struct JobAccess {
    pub secret: brain::JobSecret,
    pub coordinator: Option<String>,
}

impl JobAccess {
    /// Whether this server may run `job`'s ranks: it holds the secret the job names, and, for the server of rank 0,
    /// binds the plan's coordinator address.
    pub fn admit(action: &str, access: Option<&JobAccess>, job: &crate::parallel::JobRef) -> Result<(), String> {
        let Some(access) = access else {
            return Err(format!("{action}: job: this server takes no part in jobs spread over several servers (it was started without --train-job-secret)"));
        };
        if !access.secret.has_digest(&job.secret_sha256) {
            return Err(format!("{action}: job: secret_sha256 is not the digest of this server's job secret"));
        }
        if job.first_rank == 0 && access.coordinator.as_deref() != Some(job.plan.coordinator.as_str()) {
            return Err(format!("{action}: job: this server holds the job's rank 0, and the plan's coordinator is not the address it binds as a job coordinator (--train-job-coordinator)"));
        }
        Ok(())
    }
}

/// The directory the jobs of this user make their private directories in: `brain-train-<uid>` under the
/// temporary directory (`TMPDIR`). Windows gives each user a temporary directory of their own, so there it is
/// plain `brain-train`.
pub fn default_work_root() -> PathBuf {
    #[cfg(unix)]
    // SAFETY: `geteuid` has no preconditions.
    let name = format!("brain-train-{}", unsafe { libc::geteuid() });
    #[cfg(not(unix))]
    let name = "brain-train".to_string();
    std::env::temp_dir().join(name)
}

/// A job's private directory, removed when the job ends however it ends (success, failure, cancellation or
/// panic), with the budget of bytes the job may keep in it.
pub struct Workdir {
    path: PathBuf,
    staging: Staging,
}

static JOBS: AtomicU64 = AtomicU64::new(0);

impl Workdir {
    pub fn create(env: &JobEnv) -> Result<Workdir, String> {
        let root = env.work_root.as_path();
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        builder.recursive(true).create(root).map_err(|e| format!("train: cannot make the work directory {}: {e}", root.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            // The root may sit in a directory other users write to: what is there must be this process's own
            // plain directory, not a link or a directory someone else made and can write to.
            let meta = std::fs::symlink_metadata(root).map_err(|e| format!("train: cannot inspect the work directory {}: {e}", root.display()))?;
            // SAFETY: `geteuid` has no preconditions.
            let me = unsafe { libc::geteuid() };
            if !meta.is_dir() || meta.uid() != me || meta.mode() & 0o022 != 0 {
                return Err(format!("train: the work directory {} must be a directory of this user that nobody else can write to", root.display()));
            }
        }
        let dir = root.join(format!("job-{}-{}", std::process::id(), JOBS.fetch_add(1, Ordering::Relaxed)));
        builder.recursive(false).create(&dir).map_err(|e| format!("train: cannot make the job directory {}: {e}", dir.display()))?;
        Ok(Workdir { path: dir, staging: Staging::new(env.quotas.max_job_staging_bytes) })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The budget the datasets staged into this directory are charged to.
    pub fn staging(&self) -> &Staging {
        &self.staging
    }

    /// Refuses a job whose directory (what the trainer wrote as well as what was staged) has outgrown its budget,
    /// before anything of it is published.
    pub fn ensure_within_quota(&self) -> Result<(), String> {
        if tree_bytes(&self.path) > self.staging.limit() {
            return Err(self.staging.over());
        }
        Ok(())
    }
}

impl Drop for Workdir {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.path).ok();
    }
}

/// The datasets of a job as files in its directory.
#[derive(Debug, Default)]
pub struct Staged {
    pub train: PathBuf,
    pub held_out: Option<PathBuf>,
    pub held_out_text: Option<PathBuf>,
    pub monitor: Option<PathBuf>,
    pub start_adapter: Option<PathBuf>,
    pub replay: Vec<PathBuf>,
    pub weighted_replay: Vec<(PathBuf, f32)>,
}

pub(crate) fn store_failure(e: &StoreError) -> String {
    // The operator's log keeps the cause; the caller is told what it may know.
    if let StoreError::Io(_) = e {
        eprintln!("brain train: {e}");
    }
    format!("train: {}", e.client_message())
}

/// Puts the input `source` at the new file `dest`, which the job only reads: an input blob is written, a digest is
/// verified in `store` and linked from it ([`ArtifactStore::link`]). What lands there is charged to `staging`; an input that does not fit is refused
/// before anything of it is kept.
pub fn bring(source: &Source, blobs: &BTreeMap<String, Blob>, store: Option<&ArtifactStore>, staging: &Staging, dest: &Path) -> Result<(), String> {
    match source {
        Source::Blob(name) => {
            let blob = blobs.get(name).ok_or_else(|| format!("train: the input blob \"{name}\" is not attached"))?;
            if blob.bytes.len() as u64 > MAX_INPUT_BYTES {
                return Err(format!("train: the input blob \"{name}\" is larger than {MAX_INPUT_BYTES} bytes"));
            }
            staging.charge(blob.bytes.len() as u64)?;
            std::fs::write(dest, &blob.bytes).map_err(|e| format!("train: staging \"{name}\": {e}"))
        }
        Source::Digest(digest) => {
            let store = store.ok_or_else(|| "train: this server has no artifact store (--artifact-store), so a dataset cannot be named by digest".to_string())?;
            let limit = MAX_INPUT_BYTES.min(staging.remaining());
            // A job only reads its inputs, so a stored artifact is linked into place rather than copied.
            let size = store.link(digest, dest, limit).map_err(|e| match e {
                StoreError::TooLarge { .. } if limit < MAX_INPUT_BYTES => staging.over(),
                other => store_failure(&other),
            })?;
            staging.charge(size)
        }
    }
}

/// Puts every dataset of `data` into `dir` as a file of its own: input blobs are written, digests are
/// verified in `store` and linked from it (copied where a link cannot be made). The files are only read.
pub fn stage(data: &DataRefs, blobs: &BTreeMap<String, Blob>, store: Option<&ArtifactStore>, work: &Workdir) -> Result<Staged, String> {
    let mut count = 0usize;
    let mut stage_one = |source: &Source| -> Result<PathBuf, String> {
        count += 1;
        let dest = work.path().join(format!("input-{count}"));
        bring(source, blobs, store, work.staging(), &dest)?;
        Ok(dest)
    };
    Ok(Staged {
        train: stage_one(&data.train)?,
        held_out: data.held_out.as_ref().map(&mut stage_one).transpose()?,
        held_out_text: data.held_out_text.as_ref().map(&mut stage_one).transpose()?,
        monitor: data.monitor.as_ref().map(&mut stage_one).transpose()?,
        start_adapter: data.start_adapter.as_ref().map(&mut stage_one).transpose()?,
        replay: data.replay.iter().map(&mut stage_one).collect::<Result<_, _>>()?,
        weighted_replay: data.weighted_replay.iter().map(|(s, share)| stage_one(s).map(|p| (p, *share))).collect::<Result<_, _>>()?,
    })
}

/// The directory of `base` in the model store, or why it is not there. `base` must be a plain
/// `<vendor>/<repo>` reference: it is parsed by the one parser that refuses separators, dot segments and
/// adapter suffixes, and resolved against the store, never against the filesystem as given.
pub fn resolve_base(models_dir: Option<&Path>, base: &str) -> Result<PathBuf, String> {
    resolve_model(models_dir, "base", base)
}

/// [`resolve_base`] for the model the request's `field` names (`base`, `distill_teacher`).
pub fn resolve_model(models_dir: Option<&Path>, field: &str, model: &str) -> Result<PathBuf, String> {
    let reference = brain_modelref::ModelRef::parse(model).map_err(|e| format!("train: {field} \"{model}\": {e}"))?;
    if reference.adapter().is_some() {
        return Err(format!("train: {field} \"{model}\" names an adapter; a model is a plain <vendor>/<repo>"));
    }
    let root = models_dir.ok_or_else(|| format!("train: this server has no model store to resolve the {field} in"))?;
    brain_modelstore::Store::new(root).local(&reference).map(|local| local.dir).ok_or_else(|| format!("train: {field} \"{model}\" is not in the model store"))
}

/// The footprints already worked out, by what they depend on, so the door check and the placement ask
/// the checkpoint's headers once.
#[derive(Default)]
pub struct FootprintCache(Mutex<BTreeMap<FootprintKey, Result<brain::TrainFootprint, String>>>);

/// The most footprints kept at once (a server trains a handful of bases).
const MAX_FOOTPRINTS: usize = 64;

/// What a footprint depends on: the base, the training rows one step holds, the architecture and format named, the
/// adapter's rank, the card.
type FootprintKey = (PathBuf, u32, Option<String>, Option<String>, Option<u32>, Option<u64>);

impl FootprintCache {
    pub fn of(&self, base_dir: &Path, request: &Request, card_bytes: Option<u64>) -> Result<brain::TrainFootprint, String> {
        let key = (base_dir.to_path_buf(), step_rows(request), request.params.arch.clone(), request.params.base_format.clone(), request.params.rank, card_bytes);
        if let Some(known) = self.0.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
            return known.clone();
        }
        let computed = lora_footprint(base_dir, request, card_bytes);
        // Only a footprint that was worked out is kept, and only so many: the
        // key carries strings a caller chose, and a refusal is cheap to redo,
        // so neither a stream of invented architectures nor of failures can
        // grow the table without end.
        if computed.is_ok() {
            let mut known = self.0.lock().unwrap_or_else(|e| e.into_inner());
            if known.len() >= MAX_FOOTPRINTS {
                known.clear();
            }
            known.insert(key, computed.clone());
        }
        computed
    }
}

/// The tokens of the training rows one step of `request` holds at once: a preference step holds both candidates of a pair.
fn step_rows(request: &Request) -> u32 {
    request.params.max_block.saturating_mul(request.params.objective.rows_per_step())
}

/// What a LoRA run of `request` over the base in `base_dir` asks of a card of `card_bytes` ([`brain::ChatFineTune::footprint`]):
/// the base resolves, its architecture has a LoRA chat trainer, the base is held in a format that trainer holds. It
/// reads the checkpoint's headers only.
fn lora_footprint(base_dir: &Path, request: &Request, card_bytes: Option<u64>) -> Result<brain::TrainFootprint, String> {
    fine_tune_for_footprint(base_dir, request)?.footprint(step_rows(request), card_bytes).map_err(|e| format!("train: {e}"))
}

/// What a run of `request` asks of a card of this server: a stream that publishes whole weights trains every weight
/// ([`full_footprint`]), every other run an adapter ([`lora_footprint`]).
pub(crate) fn run_footprint(env: &JobEnv, request: &Request, base_dir: &Path) -> Result<brain::TrainFootprint, String> {
    match request.stream.as_ref().is_some_and(|s| matches!(s.publish, crate::stream::Publish::Weights(_))) {
        true => full_footprint(request, base_dir),
        false => lora_footprint(base_dir, request, env.largest_card_bytes),
    }
}

/// The bytes of the files under `dir` (one level of subdirectories deep): what reading a checkpoint costs.
pub(crate) fn tree_bytes(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else { return 0 };
    entries
        .flatten()
        .filter_map(|entry| entry.metadata().ok().map(|m| if m.is_dir() { tree_bytes(&entry.path()) } else { m.len() }))
        .sum()
}

pub(crate) fn utf8(path: &Path) -> Result<&str, String> {
    path.to_str().ok_or_else(|| format!("train: {} is not valid UTF-8", path.display()))
}

fn fine_tune_for_footprint(base_dir: &Path, request: &Request) -> Result<brain::ChatFineTune, String> {
    let mut ft = brain::ChatFineTune::from_pretrained(utf8(base_dir)?);
    if let Some(arch) = &request.params.arch {
        ft = ft.arch(arch.as_str());
    }
    if let Some(format) = &request.params.base_format {
        ft = ft.base_format(format.as_str());
    }
    if let Some(rank) = request.params.rank {
        ft = ft.rank(rank);
    }
    Ok(ft)
}

/// The algorithm a request names, if any.
pub(crate) fn algorithm(params: &crate::request::Params) -> Result<Option<brain::PolicyGradientAlgorithm>, String> {
    params.algorithm.as_deref().map(brain::PolicyGradientAlgorithm::parse).transpose().map_err(|e| format!("train: {e}"))
}

/// The configuration a policy-gradient request trains with: its algorithm's (the trainer's default without one), with
/// every setting the request names over it.
pub(crate) fn policy_gradient_config(params: &crate::request::Params) -> Result<brain::PolicyGradientConfig, String> {
    let mut config = algorithm(params)?.map_or_else(brain::PolicyGradientConfig::default, |a| a.config(params.max_block));
    params.policy_gradient.apply(&mut config).map_err(|e| format!("train: {e}"))?;
    // The aggregation and its constant are two params; an omitted constant is the longest row the run trains.
    config.loss.loss_agg = brain::LossAgg::resolve(params.loss_agg.as_deref(), params.loss_agg_length, Some(params.max_block), config.loss.loss_agg, ("loss_agg", "loss_agg_length", "max_block")).map_err(|e| format!("train: {e}"))?;
    Ok(config)
}

/// [`policy_gradient_config`] of a run over every weight: it has no frozen reference to measure a KL to, so the KL
/// is not logged (`log_kl` is no served setting, and its default is on) and carries no weight unless the request names
/// one (the algorithms' default `kl_beta` is for a run that has a reference); a named `kl_beta` above zero is refused by
/// [`brain::PolicyGradientConfig::validate_direct_weights`], not silently dropped.
pub(crate) fn full_policy_gradient_config(params: &crate::request::Params) -> Result<brain::PolicyGradientConfig, String> {
    let mut config = policy_gradient_config(params)?;
    config.loss.log_kl = false;
    if params.policy_gradient.get("kl_beta").is_none() {
        config.loss.kl_beta = 0.0;
    }
    Ok(config)
}

/// Where a run writes: the trainer's out directory in the job's own directory, and what must outlive the job, the
/// training state of a resumable run and the adapters of its evaluations (which a resumed run publishes beside the
/// ones it writes itself). Without a `resume_key` the evaluations live in the job's directory too.
pub struct RunFiles {
    pub out_dir: PathBuf,
    /// A resumable run's training state, the seed it trains with (kept in its record) and how often it saves.
    pub resumable: Option<(PathBuf, u64, u32)>,
    pub evaluations: PathBuf,
}

impl RunFiles {
    /// Where rank `rank` of a data-parallel run writes: rank 0 where the run does, every other rank in a directory of
    /// its own in the job's directory `work`. A resumable run's state path is the run's for every rank: the trainer
    /// keeps each rank's state apart beside it, in numbered generations the ranks agree on.
    fn for_rank(&self, rank: usize, work: &Path) -> RunFiles {
        if rank == 0 {
            return RunFiles { out_dir: self.out_dir.clone(), resumable: self.resumable.clone(), evaluations: self.evaluations.clone() };
        }
        let out_dir = work.join(format!("rank-{rank}"));
        RunFiles { evaluations: out_dir.join("evaluations"), out_dir, resumable: self.resumable.clone() }
    }

    fn of(run: Option<&crate::runs::Run>, request: &Request, out_dir: PathBuf) -> RunFiles {
        match run {
            Some(run) => RunFiles { resumable: Some((run.state_path(), run.seed(), request.params.checkpoint_every.unwrap_or(crate::runs::DEFAULT_CHECKPOINT_EVERY))), evaluations: run.evaluations_dir(), out_dir },
            None => RunFiles { resumable: None, evaluations: out_dir.join("evaluations"), out_dir },
        }
    }
}

/// The trainer for `request` over the files `staged`, writing where `files` says, on the device this thread is scoped to.
/// `teacher_dir` is the model store directory of the request's `distill_teacher`, when it names one.
pub fn build_fine_tune(request: &Request, base_dir: &Path, teacher_dir: Option<&Path>, staged: &Staged, files: &RunFiles) -> Result<brain::ChatFineTune, String> {
    let mut ft = fine_tune_settings(request, base_dir, teacher_dir, files)?.dataset(&staged.train);
    if let Some(path) = &staged.held_out {
        ft = ft.held_out(path);
    }
    if let Some(path) = &staged.held_out_text {
        ft = ft.held_out_text(path);
    }
    if let Some(path) = &staged.monitor {
        ft = ft.monitor(path);
    }
    if let Some(path) = &staged.start_adapter {
        ft = ft.continue_from(path);
    }
    for path in &staged.replay {
        ft = ft.replay(path);
    }
    for (path, share) in &staged.weighted_replay {
        ft = ft.replay_at(path, *share);
    }
    Ok(ft)
}

/// Every setting of `request`'s fine-tune but what it trains on, writing where `files` says, on the device this thread
/// is scoped to.
pub(crate) fn fine_tune_settings(request: &Request, base_dir: &Path, teacher_dir: Option<&Path>, files: &RunFiles) -> Result<brain::ChatFineTune, String> {
    let p = &request.params;
    let mut ft = brain::ChatFineTune::from_pretrained(utf8(base_dir)?)
        .placed(true)
        .out_dir(&files.out_dir)
        .steps(p.steps)
        .grad_accum(p.grad_accum)
        .strict_updates(p.strict_updates)
        .thinking(p.thinking)
        .pack_answers(p.pack_answers)
        .max_block(p.max_block)
        .eval_every(p.eval_every)
        .patience(p.patience)
        // A monitored run exports its best evaluation whether or not its patience ever runs out.
        .keep_best(p.eval_every > 0);
    if let Some(rows) = p.micro_batch_rows {
        ft = ft.micro_batch_rows(rows);
    }
    if p.objective == Objective::PolicyGradient {
        ft = ft.policy_gradient(policy_gradient_config(p)?);
    }
    if let Some(dir) = teacher_dir {
        ft = ft.distill_teacher(utf8(dir)?);
    }
    if let Some(arch) = &p.arch {
        ft = ft.arch(arch.as_str());
    }
    if let Some(id) = &p.adapter_id {
        ft = ft.adapter_id(id.as_str());
    }
    if let Some(v) = p.rank {
        ft = ft.rank(v);
    }
    if let Some(v) = p.alpha {
        ft = ft.alpha(v);
    }
    match files.resumable {
        Some((ref state, seed, every)) => ft = ft.seed(seed).resume_state(state).checkpoint_every(every),
        None => {
            if let Some(v) = p.seed {
                ft = ft.seed(v);
            }
        }
    }
    if let Some(v) = p.weight_decay {
        ft = ft.weight_decay(v);
    }
    if let Some(v) = p.champion_beta {
        ft = ft.champion_beta(v);
    }
    if let Some(v) = p.lr {
        ft = ft.lr(v);
    }
    if let Some(v) = &p.base_format {
        ft = ft.base_format(v.as_str());
    }
    if let Some(v) = p.replay_share {
        ft = ft.replay_share(v);
    }
    if p.keep_evaluations {
        ft = ft.keep_evaluations(&files.evaluations);
    }
    Ok(ft)
}

/// The trainer of a streamed run over every weight of the base in `base_dir` ([`crate::stream::Publish::Weights`]):
/// the policy gradient of the request's configuration, every setting that needs no staged file.
pub(crate) fn full_tune_settings(request: &Request, base_dir: &Path, files: &RunFiles) -> Result<brain::ChatFullFineTune, String> {
    let p = &request.params;
    let mut ft = brain::ChatFullFineTune::from_pretrained(utf8(base_dir)?)
        .placed(true)
        .out_dir(&files.out_dir)
        .steps(p.steps)
        .strict_updates(p.strict_updates)
        .thinking(p.thinking)
        .max_block(p.max_block)
        .policy_gradient(full_policy_gradient_config(p)?);
    if let Some(rows) = p.micro_batch_rows {
        ft = ft.micro_batch_rows(rows);
    }
    if let Some(arch) = &p.arch {
        ft = ft.arch(arch.as_str());
    }
    match files.resumable {
        Some((ref state, seed, every)) => ft = ft.seed(seed).resume_state(state).checkpoint_every(every),
        None => {
            if let Some(v) = p.seed {
                ft = ft.seed(v);
            }
        }
    }
    if let Some(v) = p.weight_decay {
        ft = ft.weight_decay(v);
    }
    if let Some(v) = p.champion_beta {
        ft = ft.champion_beta(v);
    }
    if let Some(v) = p.lr {
        ft = ft.lr(v);
    }
    if let Some(spec) = &p.train_precision {
        ft = ft.train_precision(brain::TrainPrecision::parse(spec).map_err(|e| format!("train: train_precision: {e}"))?);
    }
    Ok(ft)
}

/// What a streamed run over every weight asks of a card, after the trainer has checked every setting the request names
/// ([`brain::ChatFullFineTune::check`]).
pub(crate) fn full_footprint(request: &Request, base_dir: &Path) -> Result<brain::TrainFootprint, String> {
    let nowhere = RunFiles { out_dir: PathBuf::new(), resumable: None, evaluations: PathBuf::new() };
    let ft = full_tune_settings(request, base_dir, &nowhere)?;
    ft.check().map_err(|e| format!("train: {e}"))?;
    ft.footprint(request.params.max_block).map_err(|e| format!("train: {e}"))
}

/// The pair loss a preference request names: `dpo` when it names none; `gamma` is SimPO's alone.
pub(crate) fn pair_loss(params: &crate::request::Params) -> Result<brain::PairLoss, String> {
    let name = params.loss.as_deref().unwrap_or("dpo");
    if params.gamma.is_some() && name != "simpo" {
        return Err(format!("train: gamma is simpo's target margin; the loss is {name}"));
    }
    brain::PairLoss::parse(name, params.gamma.unwrap_or(brain::DEFAULT_SIMPO_GAMMA)).map_err(|e| format!("train: {e}"))
}

/// The preference trainer for `request` over the files `staged`, writing where `files` says, on the device this thread is
/// scoped to.
pub fn build_preference(request: &Request, base_dir: &Path, staged: &Staged, files: &RunFiles) -> Result<brain::PreferenceFineTune, String> {
    let p = &request.params;
    let mut ft = brain::PreferenceFineTune::from_pretrained(utf8(base_dir)?)
        .placed(true)
        .dataset(&staged.train)
        .out_dir(&files.out_dir)
        .steps(p.steps)
        .grad_accum(p.grad_accum)
        .strict_updates(p.strict_updates)
        .max_block(p.max_block);
    if let Some(arch) = &p.arch {
        ft = ft.arch(arch.as_str());
    }
    if let Some(id) = &p.adapter_id {
        ft = ft.adapter_id(id.as_str());
    }
    if let Some(v) = p.rank {
        ft = ft.rank(v);
    }
    if let Some(v) = p.alpha {
        ft = ft.alpha(v);
    }
    match files.resumable {
        Some((ref state, seed, every)) => ft = ft.seed(seed).resume_state(state).checkpoint_every(every),
        None => {
            if let Some(v) = p.seed {
                ft = ft.seed(v);
            }
        }
    }
    if let Some(v) = p.lr {
        ft = ft.lr(v);
    }
    if let Some(v) = &p.base_format {
        ft = ft.base_format(v.as_str());
    }
    ft = ft.loss(pair_loss(p)?);
    if let Some(v) = p.beta {
        ft = ft.beta(v);
    }
    if let Some(v) = p.nll_weight {
        ft = ft.nll_weight(v);
    }
    if let Some(v) = p.keep_reasoning {
        ft = ft.keep_reasoning(v);
    }
    if let Some(path) = &staged.held_out {
        ft = ft.held_out(path);
    }
    if let Some(path) = &staged.start_adapter {
        ft = ft.continue_from(path);
    }
    Ok(ft)
}

/// The feedback (KTO) trainer for `request` over the files `staged`, writing where `files` says, on the device this
/// thread is scoped to.
pub fn build_feedback(request: &Request, base_dir: &Path, staged: &Staged, files: &RunFiles) -> Result<brain::FeedbackFineTune, String> {
    let p = &request.params;
    let mut ft = brain::FeedbackFineTune::from_pretrained(utf8(base_dir)?).placed(true).dataset(&staged.train).out_dir(&files.out_dir).steps(p.steps).grad_accum(p.grad_accum).strict_updates(p.strict_updates).max_block(p.max_block);
    if let Some(arch) = &p.arch {
        ft = ft.arch(arch.as_str());
    }
    if let Some(id) = &p.adapter_id {
        ft = ft.adapter_id(id.as_str());
    }
    if let Some(v) = p.rank {
        ft = ft.rank(v);
    }
    if let Some(v) = p.alpha {
        ft = ft.alpha(v);
    }
    match files.resumable {
        Some((ref state, seed, every)) => ft = ft.seed(seed).resume_state(state).checkpoint_every(every),
        None => {
            if let Some(v) = p.seed {
                ft = ft.seed(v);
            }
        }
    }
    if let Some(v) = p.lr {
        ft = ft.lr(v);
    }
    if let Some(v) = &p.base_format {
        ft = ft.base_format(v.as_str());
    }
    if let Some(v) = p.beta {
        ft = ft.beta(v);
    }
    if let Some(v) = p.desirable_weight {
        ft = ft.desirable_weight(v);
    }
    if let Some(v) = p.undesirable_weight {
        ft = ft.undesirable_weight(v);
    }
    if let Some(v) = p.keep_reasoning {
        ft = ft.keep_reasoning(v);
    }
    if let Some(path) = &staged.start_adapter {
        ft = ft.continue_from(path);
    }
    Ok(ft)
}

/// The distillation for `request` over the files `staged` (and the teacher's adapter, staged when it names one),
/// writing where `files` says, on the device this thread is scoped to.
pub fn build_distill(request: &Request, base_dir: &Path, staged: &Staged, teacher_adapter: Option<&Path>, files: &RunFiles) -> Result<brain::DistillFineTune, String> {
    let p = &request.params;
    let teacher = match (crate::request::DistillTeacherRef::parse(p.teacher.as_deref())?, teacher_adapter) {
        (crate::request::DistillTeacherRef::Base, _) => brain::DistillTeacher::Base,
        (crate::request::DistillTeacherRef::Start, _) => brain::DistillTeacher::Start,
        (crate::request::DistillTeacherRef::Adapter(_), Some(path)) => brain::DistillTeacher::Adapter(path.to_path_buf()),
        (crate::request::DistillTeacherRef::Adapter(_), None) => return Err("train: the teacher's adapter was not staged".to_string()),
    };
    let mut ft = brain::DistillFineTune::from_pretrained(utf8(base_dir)?).placed(true).dataset(&staged.train).teacher(teacher).out_dir(&files.out_dir).steps(p.steps).grad_accum(p.grad_accum).strict_updates(p.strict_updates).thinking(p.thinking).max_block(p.max_block);
    if let Some(k) = p.top_k {
        ft = ft.top_k(k as usize);
    }
    if let Some(arch) = &p.arch {
        ft = ft.arch(arch.as_str());
    }
    if let Some(id) = &p.adapter_id {
        ft = ft.adapter_id(id.as_str());
    }
    if let Some(v) = p.rank {
        ft = ft.rank(v);
    }
    if let Some(v) = p.alpha {
        ft = ft.alpha(v);
    }
    match files.resumable {
        Some((ref state, seed, every)) => ft = ft.seed(seed).resume_state(state).checkpoint_every(every),
        None => {
            if let Some(v) = p.seed {
                ft = ft.seed(v);
            }
        }
    }
    if let Some(v) = p.lr {
        ft = ft.lr(v);
    }
    if let Some(v) = &p.base_format {
        ft = ft.base_format(v.as_str());
    }
    if let Some(path) = &staged.start_adapter {
        ft = ft.continue_from(path);
    }
    Ok(ft)
}

/// What one step measured ([`brain::StepWork`]) as a frame states it, with its priced `flops` where its trainer prices
/// it ([`brain::FineTuneProgress::flops`]): an unmeasured device memory and an unpriced step are `null`.
fn step_work_json(w: &brain::StepWork, flops: Option<u64>) -> Value {
    json!({
        "flops": flops,
        "prepare_s": w.prepare_secs,
        "forward_s": w.forward_secs,
        "backward_s": w.backward_secs,
        "optimizer_s": w.optimizer_secs,
        "useful_tokens": w.useful_tokens,
        "computed_tokens": w.computed_tokens,
        "supervised_positions": w.supervised_positions,
        "device_peak_bytes": w.device_memory.map(|m| m.peak_live),
    })
}

fn finite(v: f32) -> Value {
    json!(v)
}

/// The frame a step becomes on the wire: the step's loss and rate, and under `pg` what the policy-gradient
/// objective measured in it.
pub fn step_frame(progress: &brain::FineTuneProgress, seconds: f64) -> Value {
    let mut frame = json!({
        "type": "step",
        "step": progress.step,
        "steps": progress.steps,
        "loss": finite(progress.loss),
        "lr": finite(progress.lr),
        "grad_norm": progress.grad_norm.map(finite),
        "seconds": seconds,
        "time": crate::observe::loop_time_json(&progress.time),
        "work": step_work_json(&progress.work, progress.flops),
        "updates": {"attempted": progress.ledger.attempted, "applied": progress.ledger.applied, "skipped_nonfinite": progress.ledger.skipped_nonfinite},
    });
    if let Some(eval) = progress.eval_loss {
        frame["eval_loss"] = finite(eval);
    }
    if let Some(pipeline) = &progress.pipeline {
        frame["pipeline"] = pipeline.to_json();
    }
    // A segment of the experimental PipeTempo arm, named as such, never as a synchronous step's schedule.
    if let Some(tempo) = &progress.tempo {
        frame["pipetempo"] = tempo.to_json();
    }
    let pg: serde_json::Map<String, Value> = progress.metrics.iter().filter_map(|(name, value)| name.strip_prefix("pg_").map(|n| (n.to_string(), finite(*value)))).collect();
    if !pg.is_empty() {
        frame["pg"] = Value::Object(pg);
    }
    if !progress.terms.is_empty() {
        frame["terms"] = json!(progress.terms);
    }
    frame
}

/// What a finished run produced, before anything is published: the files the trainer wrote and the objective's own
/// summary of the run (which rides one frame, a D-Bus datagram that is lost when it does not fit the socket, so it holds
/// totals and short lists, every one bounded by the request: see [`crate::request::MAX_EVALUATIONS`]; the per-step
/// series are the frames the run streamed and the `record` blob).
pub(crate) struct Trained {
    pub(crate) adapter: PathBuf,
    pub(crate) record: Option<PathBuf>,
    /// `sha256:<hex>` of the adapter file, as the adapter's card records it.
    pub(crate) adapter_sha256: String,
    /// The adapter of each evaluation the run kept, by step.
    pub(crate) evaluations: Vec<(u32, PathBuf)>,
    /// The step this job continued a resumable run's saved state at.
    pub(crate) resumed_at: Option<u32>,
    pub(crate) summary: Value,
}

fn preference_score_json(score: Option<brain::PreferenceScore>) -> Value {
    match score {
        Some(s) => json!({"accuracy": s.accuracy, "mean_margin": s.mean_margin, "pairs": s.pairs, "skipped": s.skipped}),
        None => Value::Null,
    }
}

/// A preference run's totals. `records` counts pairs; the scores are the tuned adapter against the run's own reference
/// (the base, or the adapter continued) on the training and the held-out pairs.
fn preference_summary(outcome: &brain::PreferenceFineTuneOutcome) -> Value {
    json!({
        "adapter_sha256": outcome.adapter_digest,
        "base_digest": outcome.base_digest,
        "trained_from": outcome.trained_from,
        "records": outcome.train_pairs,
        "block": outcome.block,
        "seed": outcome.seed,
        "steps": outcome.steps,
        "steps_completed": outcome.steps_completed,
        "resumed_at": outcome.resumed_at,
        "rank": outcome.rank,
        "alpha": outcome.alpha,
        "beta": outcome.beta,
        "loss": outcome.loss.name(),
        "gamma": match outcome.loss { brain::PairLoss::SimPo { gamma } => Some(gamma), _ => None },
        "nll_weight": outcome.nll_weight,
        "initial_loss": outcome.initial_loss,
        "final_loss": outcome.final_loss,
        "train_score": preference_score_json(outcome.train_score),
        "held_out_score": preference_score_json(outcome.held_out_score),
        "held_out_repeats": outcome.held_out_repeats,
        "parallel": outcome.parallel,
    })
}

/// A feedback run's totals: the examples by judgement and, after the run, the mean log-ratio of each against the
/// starting policy.
fn feedback_summary(outcome: &brain::FeedbackFineTuneOutcome) -> Value {
    json!({
        "adapter_sha256": outcome.adapter_digest,
        "base_digest": outcome.base_digest,
        "trained_from": outcome.trained_from,
        "records": outcome.desirable_examples + outcome.undesirable_examples,
        "desirable_examples": outcome.desirable_examples,
        "undesirable_examples": outcome.undesirable_examples,
        "block": outcome.block,
        "seed": outcome.seed,
        "steps": outcome.steps,
        "steps_completed": outcome.steps_completed,
        "resumed_at": outcome.resumed_at,
        "rank": outcome.rank,
        "alpha": outcome.alpha,
        "beta": outcome.beta,
        "desirable_weight": outcome.desirable_weight,
        "undesirable_weight": outcome.undesirable_weight,
        "initial_loss": outcome.initial_loss,
        "final_loss": outcome.final_loss,
        "desirable_logratio": outcome.desirable_logratio,
        "undesirable_logratio": outcome.undesirable_logratio,
    })
}

/// A distillation's totals: the teacher, the records it scored, and the student's cross-entropy to it before and after.
fn distill_summary(outcome: &brain::DistillFineTuneOutcome) -> Value {
    json!({
        "adapter_sha256": outcome.adapter_digest,
        "base_digest": outcome.base_digest,
        "trained_from": outcome.trained_from,
        "teacher": outcome.teacher,
        "teacher_adapter_sha256": outcome.teacher_adapter,
        "top_k": outcome.top_k,
        "records": outcome.examples,
        "block": outcome.block,
        "seed": outcome.seed,
        "steps": outcome.steps,
        "steps_completed": outcome.steps_completed,
        "resumed_at": outcome.resumed_at,
        "rank": outcome.rank,
        "alpha": outcome.alpha,
        "initial_loss": outcome.initial_loss,
        "final_loss": outcome.final_loss,
        "parallel": outcome.parallel,
    })
}

/// Maps the SDK's error to the job's: a full card is a condition the caller can act on, with nothing wrong in the request.
pub(crate) fn trainer_failure(e: brain::Error) -> String {
    use capability::failure::{tag, FailureClass};
    match e {
        brain::Error::DeviceOutOfMemory { .. } | brain::Error::JobFailed(_) => tag(FailureClass::Unavailable, format!("train: {e}")),
        // The trainer's refusals of what the request asked for name the setting: the caller reads them.
        brain::Error::InvalidRequest(_) | brain::Error::MissingArgument(_) => tag(FailureClass::InvalidRequest, format!("train: {e}")),
        brain::Error::Unsupported(_) => tag(FailureClass::UnsupportedCapability, format!("train: {e}")),
        e => format!("train: {e}"),
    }
}

/// A training run's failure, typed until it is answered: a card that refused an allocation is tried again
/// ([`retry_device_oom`]), anything else is the job's answer.
pub(crate) struct RunFailure {
    message: String,
    device_oom: bool,
}

impl From<String> for RunFailure {
    fn from(message: String) -> RunFailure {
        RunFailure { message, device_oom: false }
    }
}

fn run_failure(e: brain::Error) -> RunFailure {
    let device_oom = matches!(e, brain::Error::DeviceOutOfMemory { .. });
    RunFailure { message: trainer_failure(e), device_oom }
}

/// How often a run whose card refused an allocation is tried again, and the back-off before the first retry (doubled
/// before each later one): about a minute in all, enough for serving to shrink its cache or a neighbour to finish.
const DEVICE_OOM_RETRIES: u32 = 5;
const DEVICE_OOM_FIRST_BACKOFF: Duration = Duration::from_secs(2);

/// Runs `attempt` until it succeeds or fails for a reason other than a full card; a full card is waited out (doubling
/// back-off, at most [`DEVICE_OOM_RETRIES`] times, ended early by `cancel`) and tried again. `pause` hears each wait.
pub(crate) fn retry_device_oom<T>(cancel: &capability::CancelToken, mut pause: impl FnMut(u32, Duration, &str), mut attempt: impl FnMut() -> Result<T, RunFailure>) -> Result<T, String> {
    let mut backoff = DEVICE_OOM_FIRST_BACKOFF;
    for retry in 1..=DEVICE_OOM_RETRIES + 1 {
        match attempt() {
            Ok(done) => return Ok(done),
            Err(f) if !f.device_oom || retry > DEVICE_OOM_RETRIES => return Err(f.message),
            Err(f) => {
                pause(retry, backoff, &f.message);
                let until = Instant::now() + backoff;
                while Instant::now() < until {
                    if cancel.is_cancelled() {
                        return Err("cancelled".into());
                    }
                    std::thread::sleep(Duration::from_millis(50).min(until.saturating_duration_since(Instant::now())));
                }
                backoff *= 2;
            }
        }
    }
    unreachable!("the last attempt returns")
}

/// Where a run's datasets, base, teachers and files are: what every rank of it trains from.
pub(crate) struct Inputs<'a> {
    pub(crate) base_dir: &'a Path,
    /// The model store directory of the request's `distill_teacher`, when it names one.
    pub(crate) teacher_dir: Option<&'a Path>,
    /// A distillation's teacher adapter, staged when the request names one by digest.
    pub(crate) teacher_adapter: Option<&'a Path>,
    pub(crate) staged: &'a Staged,
}

/// Trains `request`'s objective once, writing where `files` says, on the device this thread is scoped to: as `rank`
/// (with the seed every rank shares) when it is one rank of a data-parallel run. Every step reaches `on_step`.
fn train_objective(request: &Request, inputs: &Inputs<'_>, files: &RunFiles, rank: Option<(u64, brain::DataParallel)>, cancel: &capability::CancelToken, on_step: &mut dyn FnMut(&brain::FineTuneProgress)) -> Result<Trained, RunFailure> {
    let Inputs { base_dir, teacher_dir, teacher_adapter, staged } = *inputs;
    let completed = |status: brain::FineTuneStatus| if status == brain::FineTuneStatus::Completed { Ok(()) } else { Err("cancelled".to_string()) };
    let adapter = |path: &Option<PathBuf>| path.clone().ok_or_else(|| "train: the run completed with no adapter".to_string());
    match request.params.objective {
        Objective::Preference => {
            let mut ft = build_preference(request, base_dir, staged, files)?;
            if let Some((seed, rank)) = rank {
                ft = ft.seed(seed).data_parallel(rank);
            }
            let outcome = ft.run_with(cancel, on_step).map_err(run_failure)?;
            completed(outcome.status)?;
            Ok(Trained { adapter: adapter(&outcome.adapter)?, record: outcome.record.clone(), adapter_sha256: outcome.adapter_digest.clone().unwrap_or_default(), evaluations: Vec::new(), resumed_at: outcome.resumed_at, summary: preference_summary(&outcome) })
        }
        Objective::Feedback => {
            if rank.is_some() {
                return Err("train: the feedback objective does not train as ranks".to_string().into());
            }
            let outcome = build_feedback(request, base_dir, staged, files)?.run_with(cancel, on_step).map_err(run_failure)?;
            completed(outcome.status)?;
            Ok(Trained { adapter: adapter(&outcome.adapter)?, record: outcome.record.clone(), adapter_sha256: outcome.adapter_digest.clone().unwrap_or_default(), evaluations: Vec::new(), resumed_at: outcome.resumed_at, summary: feedback_summary(&outcome) })
        }
        Objective::Distill => {
            let mut ft = build_distill(request, base_dir, staged, teacher_adapter, files)?;
            if let Some((seed, rank)) = rank {
                ft = ft.seed(seed).data_parallel(rank);
            }
            let outcome = ft.run_with(cancel, on_step).map_err(run_failure)?;
            completed(outcome.status)?;
            Ok(Trained { adapter: adapter(&outcome.adapter)?, record: outcome.record.clone(), adapter_sha256: outcome.adapter_digest.clone().unwrap_or_default(), evaluations: Vec::new(), resumed_at: outcome.resumed_at, summary: distill_summary(&outcome) })
        }
        Objective::Sft | Objective::PolicyGradient => {
            let mut ft = build_fine_tune(request, base_dir, teacher_dir, staged, files)?;
            if let Some((seed, rank)) = rank {
                ft = ft.seed(seed).data_parallel(rank);
            }
            let outcome = ft.run_with(cancel, on_step).map_err(run_failure)?;
            completed(outcome.status)?;
            let evaluations = if request.params.keep_evaluations { outcome.curve.iter().map(|p| (p.step, files.evaluations.join(format!("step-{}.safetensors", p.step)))).collect() } else { Vec::new() };
            Ok(Trained { adapter: adapter(&outcome.adapter)?, record: outcome.record.clone(), adapter_sha256: outcome.adapter_digest.clone().unwrap_or_default(), evaluations, resumed_at: outcome.resumed_at, summary: outcome.report() })
        }
    }
}

/// [`train_objective`] as this server's ranks of the request's spread ([`crate::parallel::train_as_ranks`]): every
/// rank trains the same request with the same seed on its own card and shard of the records, and every step's
/// gradients are reduced over the group, so every rank ends with the same adapter (checked). The first rank streams
/// the steps and its outcome is the run's; the ranks share the run's cancellation and stop after the same step.
#[allow(clippy::too_many_arguments)]
fn train_ranks(request: &Request, env: &JobEnv, inputs: &Inputs<'_>, files: &RunFiles, work: &Workdir, devices: &[residency::Device], cancel: &capability::CancelToken, began: Instant, progress: &mut dyn FnMut(Progress)) -> Result<Trained, String> {
    // Every rank must draw the same batch order and initialisation: the resumable run's seed, the request's, or one
    // drawn here for all of them.
    let seed = files.resumable.as_ref().map(|(_, seed, _)| *seed).or(request.params.seed).unwrap_or_else(brain::random_seed);
    let rank_files: Vec<RunFiles> = (0..devices.len()).map(|r| files.for_rank(r, work.path())).collect();
    let train_rank = |i: usize, rank: brain::DataParallel, frames: Option<std::sync::mpsc::Sender<Progress>>| -> Result<Trained, String> {
        let mut on_step = |step: &brain::FineTuneProgress| {
            if let Some(frames) = &frames {
                let _ = frames.send(Progress::event(step.step, step.steps, step_frame(step, began.elapsed().as_secs_f64())));
            }
        };
        train_objective(request, inputs, &rank_files[i], Some((seed, rank)), cancel, &mut on_step).map_err(|f| f.message)
    };
    let mut ranks_trained = crate::parallel::train_as_ranks(&request.spread, ACTION, env, devices, brain::Sharding::Replicated, train_rank, progress)?;
    let first = ranks_trained.swap_remove(0);
    if let Some(other) = ranks_trained.iter().find(|t| t.adapter_sha256 != first.adapter_sha256) {
        return Err(format!("train: the ranks ended with different adapters ({} and {}); the run is not published", first.adapter_sha256, other.adapter_sha256));
    }
    Ok(first)
}

/// Runs the job `inv` on the device this thread is scoped to, reporting each step as a frame. With a `resume_key`
/// the run is resumable ([`crate::runs`]): its training state and evaluation adapters live in the run's directory of
/// the artifact store, and a completed run answers with the result it recorded.
/// On several cards (`devices`, one per rank of [`Request`]'s `cards`) the run trains data-parallel, one rank per card.
pub fn run(env: &JobEnv, inv: &Invocation, devices: &[residency::Device], progress: &mut dyn FnMut(Progress)) -> ActionResult {
    let request = Request::from_invocation(inv)?;
    let p = &request.params;
    if p.validate_only {
        return validate(env, inv, &request);
    }
    let run = match crate::consolidate::open_run(env, ACTION, p.resume_key.as_deref(), inv, p.seed, &request.spread.layout(Some(brain::Sharding::Replicated)))? {
        Some(crate::runs::Opened::Completed(mut outputs)) => {
            outputs["resume"] = crate::runs::completed_report(p.resume_key.as_deref().unwrap_or_default());
            return recorded(env, &request, outputs);
        }
        Some(crate::runs::Opened::Run(run)) => Some(*run),
        None => None,
    };
    let base_dir = resolve_base(env.models_dir.as_deref(), &p.base)?;
    let teacher_dir = p.distill_teacher.as_deref().map(|teacher| resolve_model(env.models_dir.as_deref(), "distill_teacher", teacher)).transpose()?;
    let steps = p.steps;
    let work = Workdir::create(env)?;
    progress(Progress::event(0, steps, json!({"type": "stage", "stage": "staging the datasets", "phase": crate::observe::STAGING})));
    let staged = match (&request.data, &request.stream) {
        (Some(data), _) => stage(data, &inv.blobs, env.store.as_ref(), &work)?,
        (None, Some(stream)) => crate::stream::stage(stream, &inv.blobs, env.store.as_ref(), &work)?,
        (None, None) => unreachable!("a request names data or a stream"),
    };
    if inv.cancel.is_cancelled() {
        return Err("cancelled".into());
    }
    let files = RunFiles::of(run.as_ref(), &request, work.path().join("run"));
    progress(Progress::event(0, steps, json!({"type": "stage", "stage": "loading the base and training", "phase": crate::observe::MODEL_LOAD})));
    // A distillation's teacher adapter, when the request names one by digest, is fetched into the job's directory like
    // a dataset.
    let teacher_adapter = match (p.objective, crate::request::DistillTeacherRef::parse(p.teacher.as_deref())?) {
        (Objective::Distill, crate::request::DistillTeacherRef::Adapter(digest)) => {
            let path = work.path().join("teacher.safetensors");
            bring(&Source::Digest(digest), &inv.blobs, env.store.as_ref(), work.staging(), &path)?;
            Some(path)
        }
        _ => None,
    };
    let inputs = Inputs { base_dir: &base_dir, teacher_dir: teacher_dir.as_deref(), teacher_adapter: teacher_adapter.as_deref(), staged: &staged };
    let began = Instant::now();
    let mut uncommitted = Vec::new();
    // A stream that publishes whole weights trains every weight of the base and leaves a checkpoint, not an adapter.
    if request.stream.as_ref().is_some_and(|s| matches!(s.publish, crate::stream::Publish::Weights(_))) {
        let streamed = crate::stream::train_full(env, &request, &inputs, &files, inv, run.as_ref().map_or(1, crate::runs::Run::epoch), began, progress)?;
        work.ensure_within_quota()?;
        let checkpoint = streamed.outcome.checkpoint.clone().ok_or("train: the run completed with no checkpoint")?;
        let mut report = streamed.outcome.report();
        report["algorithm"] = json!(p.algorithm);
        if !streamed.uncommitted.is_empty() {
            progress(Progress::event(0, 0, json!({"type": "committed", "step": streamed.outcome.steps_completed, "groups": streamed.uncommitted})));
        }
        let mut result = crate::consolidate::checkpoint_outcome_of(env, &checkpoint, None, report, run.map(|r| (r, streamed.outcome.resumed_at)))?;
        // A server with no artifact store has nowhere to publish a checkpoint: the report is what it can answer with.
        if env.store.is_none() {
            let text = result.outputs.to_string();
            result = result.blob("report", Blob::new(Media::Text, text.into_bytes()));
        }
        return Ok(result);
    }
    let trained = if request.stream.is_some() {
        let streamed = crate::stream::train(env, &request, &inputs, &files, inv, run.as_ref().map_or(1, crate::runs::Run::epoch), began, progress)?;
        uncommitted = streamed.uncommitted;
        streamed.trained
    } else if request.spread.ranked() {
        train_ranks(&request, env, &inputs, &files, &work, devices, &inv.cancel, began, progress)?
    } else {
        // A card that refuses an allocation mid-run (serving grew, a neighbour took memory) is waited out and the run
        // tried again from its last saved state, so the run saves one every DEFAULT_CHECKPOINT_EVERY steps in the job's
        // directory when it has no resumable state of its own. A seed is drawn here so every attempt is the same run.
        let files = match files.resumable {
            Some(_) => files,
            None => RunFiles { resumable: Some((files.out_dir.join("oom-retry.state"), p.seed.unwrap_or_else(brain::random_seed), crate::runs::DEFAULT_CHECKPOINT_EVERY)), ..files },
        };
        // The waits and the steps report through the one progress sink, never at once.
        let sink = std::cell::RefCell::new(&mut *progress);
        let pause = |retry: u32, wait: Duration, why: &str| (sink.borrow_mut())(Progress::event(0, steps, json!({"type": "stage", "stage": format!("the card ran out of memory; retry {retry} of {DEVICE_OOM_RETRIES} in {} s from the last saved step ({why})", wait.as_secs()), "phase": crate::observe::WAITING_FOR_CARD})));
        // Each retry builds its trainer again from the last saved state: a model load of its own.
        let attempts = std::cell::Cell::new(0u32);
        let attempt = || {
            if attempts.replace(attempts.get() + 1) > 0 {
                (sink.borrow_mut())(Progress::event(0, steps, json!({"type": "stage", "stage": "loading the base and training from the last saved step", "phase": crate::observe::MODEL_LOAD})));
            }
            train_objective(&request, &inputs, &files, None, &inv.cancel, &mut |step| (sink.borrow_mut())(Progress::event(step.step, step.steps, step_frame(step, began.elapsed().as_secs_f64()))))
        };
        retry_device_oom(&inv.cancel, pause, attempt)?
    };
    work.ensure_within_quota()?;
    // A server that runs none of a job's rank 0 answers for its ranks only: the server of rank 0 publishes the run.
    if let Some(mut answer) = request.spread.answer_for_ranks(p.objective.name()) {
        answer["adapter_sha256"] = json!(trained.adapter_sha256);
        // Its part of the job is done: a resubmission answers this without joining the job again.
        if let Some(run) = run {
            run.finish(&mut answer, trained.resumed_at)?;
        }
        let mut result = Outcome::new();
        result.outputs = answer;
        return Ok(result);
    }
    let mut result = Outcome::new();
    let mut digest = None;
    if let Some(store) = &env.store {
        let (published, _) = store.publish(&trained.adapter).map_err(|e| store_failure(&e))?;
        digest = Some(published);
    }
    // The training record holds every step's statistics, which is bulk: it goes to the store beside the adapter.
    let mut record_digest = None;
    if let (Some(store), Some(record)) = (&env.store, &trained.record) {
        record_digest = Some(store.publish(record).map_err(|e| store_failure(&e))?.0);
    }
    let mut evaluations = Vec::new();
    if let Some(store) = &env.store {
        for (step, path) in &trained.evaluations {
            let (published, _) = store.publish(path).map_err(|e| store_failure(&e))?;
            evaluations.push(json!({"step": step, "digest": published.hex()}));
        }
    }
    let mut outputs = trained.summary;
    if let Some(fields) = outputs.as_object_mut() {
        fields.insert("status".into(), json!("completed"));
        fields.insert("objective".into(), json!(p.objective.name()));
        if p.objective == Objective::PolicyGradient {
            fields.insert("algorithm".into(), json!(p.algorithm));
        }
        fields.insert("adapter_digest".into(), json!(digest.map(|d| d.hex())));
        fields.insert("record_digest".into(), json!(record_digest.map(|d| d.hex())));
        fields.insert("evaluations".into(), json!(evaluations));
    }
    if let Some(run) = run {
        // Everything the result names is published: the run is complete, and a resubmission answers with this.
        run.finish(&mut outputs, trained.resumed_at)?;
    }
    // A completed stream: what it trained since its last saved state is in the published adapter and the result.
    if !uncommitted.is_empty() {
        progress(Progress::event(0, 0, json!({"type": "committed", "step": outputs["steps_completed"], "groups": uncommitted})));
    }
    result.outputs = outputs;
    if p.return_adapter {
        let bytes = std::fs::read(&trained.adapter).map_err(|e| format!("train: reading the adapter: {e}"))?;
        result = result.blob("adapter", Blob::new(Media::Bytes, bytes).with_meta(json!({"sha256": trained.adapter_sha256, "blake3": digest.map(|d| d.hex())})));
    }
    // Taken by blob when the caller takes everything by blob (or the server has no store to publish it to).
    if let (Some(record), true) = (&trained.record, p.return_adapter || record_digest.is_none()) {
        result = result.blob("record", Blob::new(Media::Text, std::fs::read(record).map_err(|e| format!("train: reading the training record: {e}"))?));
    }
    Ok(result)
}

/// The most characters of a refused record's message a `validate_only` refusal quotes: a record can be as large as its
/// dataset.
const MAX_QUOTED_ERROR_CHARS: usize = 512;

/// What `validate_only` answers for `request`: every check the run makes before its first step, made without a card and
/// without training. The settings were checked at admission (the request, the base and its trainer, the memory on a
/// card); here every dataset is staged as the run stages it and read as its trainer reads it
/// ([`brain::dataset_report::check_dataset`]), and a dataset the run would refuse is refused by its first refused record
/// or over-long example. A stream has no dataset to read.
fn validate(env: &JobEnv, inv: &Invocation, request: &Request) -> ActionResult {
    let p = &request.params;
    let base_dir = resolve_base(env.models_dir.as_deref(), &p.base)?;
    let footprint = run_footprint(env, request, &base_dir)?;
    let mut datasets = serde_json::Map::new();
    if let Some(data) = &request.data {
        let work = Workdir::create(env)?;
        let staged = stage(data, &inv.blobs, env.store.as_ref(), &work)?;
        let truncated = match p.objective {
            Objective::PolicyGradient => policy_gradient_config(p)?.truncated,
            _ => brain::TruncatedRollouts::default(),
        };
        let mut read = vec![("train".to_string(), &staged.train)];
        read.extend(staged.held_out.iter().map(|path| ("held_out".to_string(), path)));
        read.extend(staged.monitor.iter().map(|path| ("monitor".to_string(), path)));
        read.extend(staged.replay.iter().enumerate().map(|(i, path)| (format!("replay[{i}]"), path)));
        read.extend(staged.weighted_replay.iter().enumerate().map(|(i, (path, _))| (format!("weighted_replay[{i}]"), path)));
        for (name, path) in read {
            inv.cancel.check()?;
            datasets.insert(name.clone(), check_staged(&base_dir, path, request, truncated, &name, &inv.cancel)?);
        }
    }
    // A continued adapter keeps its own rank, and a run over every weight trains none.
    let fresh_adapter = request.data.as_ref().is_some_and(|d| d.start_adapter.is_none()) || request.stream.as_ref().is_some_and(|s| matches!(s.publish, crate::stream::Publish::Adapter(_)) && s.start_adapter.is_none());
    let mut outcome = Outcome::new();
    outcome.outputs = json!({
        "status": "valid",
        "objective": p.objective.name(),
        "algorithm": p.algorithm,
        "base": p.base,
        "steps": p.steps,
        "grad_accum": p.grad_accum,
        "max_block": p.max_block,
        "rank": fresh_adapter.then(|| p.rank.unwrap_or(brain::DEFAULT_LORA_RANK)),
        "cards": p.cards,
        "base_tier": footprint.base_tier,
        "device_bytes": footprint.device_bytes,
        "footprint": format!("{}: {}", footprint.reason, footprint.breakdown),
        "datasets": datasets,
    });
    Ok(outcome)
}

/// The dataset `name` of `request`, staged at `path`, read as the run's trainer reads it: its counts, or the refusal of
/// the first record the trainer refuses or the first example longer than the run's row.
fn check_staged(base_dir: &Path, path: &Path, request: &Request, truncated: brain::TruncatedRollouts, name: &str, cancel: &capability::CancelToken) -> Result<Value, String> {
    use brain::dataset_report::{check_dataset, supervised_kind, DatasetCheck, DatasetKind};
    let p = &request.params;
    let kind = match p.objective {
        Objective::Preference => DatasetKind::Preference,
        Objective::Feedback => DatasetKind::Feedback,
        Objective::Sft | Objective::PolicyGradient | Objective::Distill => supervised_kind(path).map_err(trainer_failure)?,
    };
    let check = DatasetCheck { kind, thinking: p.thinking, pack_answers: p.pack_answers, max_block: p.max_block, list_records: None, truncated };
    let report = check_dataset(base_dir, path, &check, &mut || !cancel.is_cancelled()).map_err(|e| match e {
        brain::Error::Cancelled => capability::failure::CANCELLED.to_string(),
        e => trainer_failure(e),
    })?;
    // What the run would refuse in the caller's own data: a refusal the caller reads and acts on.
    let refused = |why: String| capability::failure::tag(capability::failure::FailureClass::InvalidRequest, format!("train: data.{name}: {why}"));
    if let Some(first) = report.invalid.first() {
        let error: String = first.error.chars().take(MAX_QUOTED_ERROR_CHARS).collect();
        return Err(refused(format!("line {}: {error} ({} records refused in all; check_dataset lists every one)", first.line, report.invalid_total)));
    }
    if let Some(line) = report.over_max_block_lines.first() {
        return Err(refused(format!("{} examples are longer than max_block {} tokens, the first on line {line}; raise max_block or shorten them (check_dataset lists each record's length)", report.over_max_block, p.max_block)));
    }
    if name == "train" && report.examples == 0 {
        return Err(refused("the dataset holds no example to train on".to_string()));
    }
    Ok(json!({
        "records": report.records,
        "examples": report.examples,
        "max_tokens": report.tokens.max,
        "supervised_tokens": report.supervised_tokens.total,
        "examples_without_supervision": report.examples_without_supervision,
    }))
}

/// The answer to a resubmitted run that completed: its recorded result, with the adapter and the training record
/// fetched back from the store (verified against their digests) when the request asks for them as blobs.
fn recorded(env: &JobEnv, request: &Request, outputs: Value) -> ActionResult {
    let mut result = Outcome::new();
    if request.params.return_adapter {
        let store = env.store.as_ref().ok_or("train: a completed run is answered from the artifact store, and this server has none")?;
        let work = Workdir::create(env)?;
        let fetch = |field: &str| -> Result<Vec<u8>, String> {
            let digest = outputs[field].as_str().map(crate::store::Digest::parse).transpose().map_err(|e| format!("train: the recorded {field}: {e}"))?.ok_or_else(|| format!("train: the recorded result names no {field}"))?;
            let path = work.path().join(field);
            store.fetch(&digest, &path, MAX_INPUT_BYTES).map_err(|e| store_failure(&e))?;
            std::fs::read(&path).map_err(|e| format!("train: reading the recorded {field}: {e}"))
        };
        let adapter = fetch("adapter_digest")?;
        result = result.blob("adapter", Blob::new(Media::Bytes, adapter).with_meta(json!({"sha256": outputs["adapter_sha256"], "blake3": outputs["adapter_digest"]})));
        result = result.blob("record", Blob::new(Media::Text, fetch("record_digest")?));
    }
    result.outputs = outputs;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use capability::Media;

    fn env_with(root: &Path, max_job_staging_bytes: u64, store: Option<ArtifactStore>) -> JobEnv {
        JobEnv { store, models_dir: None, work_root: root.to_path_buf(), quotas: Quotas { max_job_staging_bytes, ..Quotas::default() }, job_access: None, largest_card_bytes: None, bank: Default::default(), installed: Default::default() }
    }

    fn blobs(sizes: &[(&str, usize)]) -> BTreeMap<String, Blob> {
        sizes.iter().map(|(name, n)| ((*name).to_string(), Blob::new(Media::Bytes, vec![7u8; *n]))).collect()
    }

    #[test]
    fn staged_inputs_are_charged_and_the_one_that_does_not_fit_is_refused_unwritten() {
        let root = tempfile::tempdir().unwrap();
        let work = Workdir::create(&env_with(&root.path().join("w"), 10, None)).unwrap();
        let inputs = blobs(&[("a", 6), ("b", 6)]);
        let (a, b) = (work.path().join("a"), work.path().join("b"));
        bring(&Source::Blob("a".into()), &inputs, None, work.staging(), &a).unwrap();
        let error = bring(&Source::Blob("b".into()), &inputs, None, work.staging(), &b).unwrap_err();
        assert!(error.contains("staging space"), "{error}");
        assert!(a.exists() && !b.exists(), "the refused input left nothing behind");
    }

    #[test]
    fn a_digest_larger_than_the_staging_room_is_refused_and_leaves_no_copy() {
        let root = tempfile::tempdir().unwrap();
        let artifacts = tempfile::tempdir().unwrap();
        let store = ArtifactStore::open(artifacts.path()).unwrap();
        let digest = store.publish_bytes(&[3u8; 64]).unwrap();
        let work = Workdir::create(&env_with(&root.path().join("w"), 32, Some(store.clone()))).unwrap();
        let dest = work.path().join("input");
        let error = bring(&Source::Digest(digest), &BTreeMap::new(), Some(&store), work.staging(), &dest).unwrap_err();
        assert!(error.contains("staging space"), "{error}");
        assert!(!dest.exists());
    }

    #[test]
    fn what_a_trainer_wrote_past_the_budget_is_caught_before_publishing_and_removed_with_the_directory() {
        let root = tempfile::tempdir().unwrap();
        let work = Workdir::create(&env_with(&root.path().join("w"), 100, None)).unwrap();
        std::fs::create_dir(work.path().join("run")).unwrap();
        std::fs::write(work.path().join("run").join("checkpoint"), [0u8; 100]).unwrap();
        work.ensure_within_quota().unwrap();
        std::fs::write(work.path().join("run").join("extra"), [0u8; 1]).unwrap();
        assert!(work.ensure_within_quota().unwrap_err().contains("staging space"));
        let dir = work.path().to_path_buf();
        drop(work);
        assert!(!dir.exists(), "the partial staging is removed when the job ends");
    }
}

#[cfg(test)]
mod failure_tests {
    use super::trainer_failure;
    use capability::failure::{FailureClass, ReplyError};

    #[test]
    fn a_refused_request_stays_readable_and_an_internal_failure_stays_hidden() {
        let refused = trainer_failure(brain::Error::InvalidRequest("ChatFineTune: selecting on the monitoring loss needs eval_every > 0".into()));
        let reply = ReplyError::of(&refused);
        assert_eq!(reply, ReplyError::Classified(FailureClass::InvalidRequest, "train: ChatFineTune: selecting on the monitoring loss needs eval_every > 0".into()));
        assert!(!reply.hides_detail());
        let missing = ReplyError::of(&trainer_failure(brain::Error::MissingArgument("a data-parallel rank needs the seed".into())));
        assert!(matches!(missing, ReplyError::Classified(FailureClass::InvalidRequest, _)));
        let internal = ReplyError::of(&trainer_failure(brain::Error::Backend("training: /models/x: read failed".into())));
        assert!(internal.hides_detail(), "{internal:?}");
    }
}

