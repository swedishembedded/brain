// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training services that consolidate what a
// model learned into its own weights without handing a checkpoint around by
// path, for its clients. If your team needs expertise in full-parameter
// fine-tuning and adapter merging as a service on shared accelerators, you can
// procure our services by sending an email to info@swedishembedded.com.

//! The two jobs that produce a checkpoint instead of an adapter: `full_train`
//! (every weight of a chat model trains, [`brain::ChatFullFineTune`]) and
//! `merge` (a LoRA adapter folded into the weights it targets,
//! [`brain::merge_adapter`]).
//!
//! A checkpoint is a directory, and an artifact of the store is one file, so a
//! checkpoint leaves as a **manifest**: each of its files is published to the
//! artifact store by blake3 digest, and the manifest (a small JSON document
//! listing `name`, `digest` and `bytes` of each) is published too; its digest,
//! `checkpoint_digest`, names the checkpoint. Optionally the checkpoint is also
//! installed in the server's model store as `local/<install_as>`, where a later
//! job names it as its `base` and the server can serve it. Nothing here takes a
//! path from a caller: the names are a model id, digests, the names of the
//! call's blobs, and one plain model-store name.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use capability::{ActionResult, ActionSpec, Blob, BlobSpec, Invocation, Media, Outcome, ParamSpec, ParamType, Progress};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::job::{self, bring, store_failure, trainer_failure, utf8, JobEnv, Workdir};
use crate::request::{check_attached, DataRefs, Source};
use crate::store::{ArtifactStore, Digest};

/// The full-parameter action's name.
pub const FULL_ACTION: &str = "full_train";
/// The adapter-merge action's name.
pub const MERGE_ACTION: &str = "merge";
/// The longest model-store name `install_as` may take.
pub const MAX_INSTALL_NAME_LEN: usize = 100;
/// The most files a checkpoint directory may hold and still be published: a model is a handful of files, an ensemble
/// of timeline models a few per member.
pub const MAX_CHECKPOINT_FILES: usize = 1024;
/// How many directories deep a checkpoint's files may sit (a model, or an ensemble's members beside it).
pub const MAX_CHECKPOINT_DEPTH: usize = 3;
/// The format named in a checkpoint manifest.
pub const MANIFEST_FORMAT: &str = "brain-checkpoint-manifest-v1";

static INSTALLS: AtomicU64 = AtomicU64::new(0);

/// `resume_key`: the run is resumable under this key (see [`crate::runs`]).
pub(crate) fn resume_key_param() -> ParamSpec {
    ParamSpec::new("resume_key", ParamType::Str, "make the job resumable under this key (1 to 128 letters, digits, `.`, `_`, `-`): submitted again after the job or the server died it continues from its last saved training state, and once completed it answers with its recorded result without recomputing; needs an artifact store")
}

/// `allow_cpu`: a training run may execute on the CPU backend when the server would put it there.
pub(crate) fn allow_cpu_param() -> ParamSpec {
    ParamSpec::new("allow_cpu", ParamType::Bool, "train on the CPU backend when that is where the run would execute (no card on the server, or none with room): off, such a run is refused, since a card trains orders of magnitude faster; a server started on the CPU (`--device cpu`) trains there regardless").default(json!(false))
}

/// `exit_entropy`: the weight of the exit-distribution entropy in the objective of an architecture with exit gates.
pub(crate) fn exit_entropy_param(default_text: &str) -> ParamSpec {
    ParamSpec::new("exit_entropy", ParamType::Float, &format!("an architecture with exit gates (ouro): the weight beta of the exit-distribution entropy in the objective, loss - beta * H(p) over the supervised positions, which keeps the exit mass from collapsing onto one depth (default {default_text}; 0 turns it off); refused for an architecture without exit gates")).min(0.0).max(10.0)
}

/// `checkpoint_every`: how often a resumable run saves its training state.
/// `train_precision`, in the grammar of [`brain::TrainPrecision::parse`]: what every full-parameter action takes.
pub(crate) fn train_precision_param() -> ParamSpec {
    ParamSpec::new("train_precision", ParamType::Str, "what each trainable parameter, its gradient and its optimiser state are stored as, `key=value,...` (e.g. `state=int8,sr=on`); the default is fp32 everywhere. `weights=bf16,projected=RANK,refresh=STEPS` forms the weight gradients in bases of RANK input directions refit every STEPS optimizer steps, for the architectures whose trainer runs it. An unknown key or value is refused before anything loads")
}

/// `action`'s `train_precision`, parsed; `None` when the request names none (fp32 everywhere).
pub(crate) fn train_precision_of(action: &str, spec: Option<&str>) -> Result<Option<brain::TrainPrecision>, String> {
    spec.map(|spec| brain::TrainPrecision::parse(spec).map_err(|e| format!("{action}: train_precision: {e}"))).transpose()
}

pub(crate) fn checkpoint_every_param() -> ParamSpec {
    ParamSpec::new("checkpoint_every", ParamType::Int, "with resume_key: save the exact training state every this many steps (default 25), so a job that dies loses at most this many").min(1.0).max(capability::bounds::TRAIN_COUNT).step(1.0)
}

/// The resumption settings of a request, checked: `checkpoint_every` belongs to a `resume_key`, a key is well formed.
pub(crate) fn check_resume(action: &str, key: Option<&str>, every: Option<u32>) -> Result<(), String> {
    match (key, every) {
        (None, Some(_)) => Err(format!("{action}: checkpoint_every belongs to a resumable run; name a resume_key")),
        (Some(key), _) => crate::runs::check_key(key).map_err(|e| format!("{action}: {e}")),
        (None, None) => Ok(()),
    }
}

/// The run of a request's `resume_key`, opened (or `None` without a key): what `inv`'s job resumes, or the result a
/// completed run recorded. `layout` is how the request spreads the run, which a resumed run must keep.
pub(crate) fn open_run(env: &JobEnv, action: &str, key: Option<&str>, inv: &Invocation, seed: Option<u64>, layout: &crate::runs::Layout) -> Result<Option<crate::runs::Opened>, String> {
    let Some(key) = key else { return Ok(None) };
    let store = env.store.as_ref().ok_or_else(|| format!("{action}: resume_key keeps the run's record in the artifact store, and this server has none (--artifact-store)"))?;
    crate::runs::open(store, action, key, &crate::runs::identity(action, inv), seed, layout).map(Some).map_err(|e| format!("{action}: {e}"))
}

/// [`open_run`] for an action whose ranks continue a run resharded onto another layout
/// ([`crate::runs::open_resharding`], [`crate::runs::Run::reshard`]).
pub(crate) fn open_run_resharding(env: &JobEnv, action: &str, key: Option<&str>, inv: &Invocation, seed: Option<u64>, layout: &crate::runs::Layout) -> Result<Option<crate::runs::Opened>, String> {
    let Some(key) = key else { return Ok(None) };
    let store = env.store.as_ref().ok_or_else(|| format!("{action}: resume_key keeps the run's record in the artifact store, and this server has none (--artifact-store)"))?;
    let (identity, across_layouts) = (crate::runs::identity(action, inv), crate::runs::identity_across_layouts(action, inv));
    crate::runs::open_resharding(store, action, key, &identity, &across_layouts, seed, layout).map(Some).map_err(|e| format!("{action}: {e}"))
}

fn install_param() -> ParamSpec {
    ParamSpec::new("install_as", ParamType::Str, "also install the checkpoint in the server's model store as `local/<this name>` (letters, digits, `.`, `_`, `-`; it must not exist yet), where a later job names it as its base and the running server serves it at once (the result's `served`)")
}

/// What `full_train` is.
pub fn full_spec() -> ActionSpec {
    let optional_f = |name: &str, help: &str, min: f64, max: f64| ParamSpec::new(name, ParamType::Float, help).min(min).max(max);
    let blob = |name: &str, help: &str| BlobSpec::new(name, Media::Bytes, help);
    let mut spec = ActionSpec::new(FULL_ACTION, "fine-tune every weight of a chat model on a chat dataset: the checkpoint leaves by manifest digest in the artifact store (and optionally into the model store)")
        .training()
        .streaming()
        .cancellable()
        .param(ParamSpec::new("base", ParamType::Str, "the base model, `<vendor>/<repo>` in the server's model store").required())
        .param(ParamSpec::new("data", ParamType::Str, "JSON document naming the datasets: {\"train\": SRC, \"replay\"?: [SRC], \"weighted_replay\"?: [{SRC fields, \"share\"}]} where SRC is {\"digest\": \"<blake3 hex>\"} or {\"blob\": \"<input name>\"}").required())
        .param(ParamSpec::new("steps", ParamType::Int, "optimiser steps").default(json!(100)).min(1.0).max(1_000_000.0).step(1.0))
        .param(optional_f("lr", "peak learning rate (default 1e-5)", 0.0, 1.0))
        .param(optional_f("weight_decay", "AdamW weight decay (default 0)", 0.0, 1.0))
        .param(ParamSpec::new("grad_accum", ParamType::Int, "records averaged into one optimiser step").default(json!(1)).min(1.0).max(4096.0).step(1.0))
        .param(ParamSpec::new("strict_updates", ParamType::Bool, "abort at the first optimiser step whose loss or gradient is not finite (off: such a step is skipped)").default(json!(false)))
        .param(ParamSpec::new("seed", ParamType::Int, "seed of the batch order (random when omitted; the report carries the one used)").min(0.0))
        .param(crate::parallel::cards_param("one rank of the run, sharded as `sharding` says", "every full fine-tune; a resumable run resumes on the cards and sharding it began on, or, resubmitted with another count of two or more ranks and the same `sharding` named (replicated or optimizer), continues as a deliberate reshard from the state its earlier layout committed"))
        .param(crate::parallel::job_param("its sharding is the run's", ""))
        .param(crate::parallel::sharding_param())
        .param(ParamSpec::new("max_block", ParamType::Int, "the longest training row in tokens: the memory reserved for the run is sized to it, and a longer record is refused by name").default(json!(8192)).min(64.0).max(1_048_576.0).step(1.0))
        .param(ParamSpec::new("thinking", ParamType::Bool, "train the model to reason before it answers (off: trained for no-think mode)").default(json!(true)))
        .param(ParamSpec::new("arch", ParamType::Str, "the base's architecture when its directory carries no config.json to tell it by"))
        .param(optional_f("replay_share", "the share of draws that come from the replay sets in all, in (0, 1)", 0.0, 1.0))
        .param(train_precision_param())
        .param(install_param())
        .param(resume_key_param())
        .param(checkpoint_every_param())
        .param(allow_cpu_param())
        .param(exit_entropy_param(&brain::FINE_TUNE_EXIT_ENTROPY.to_string()))
        .param(ParamSpec::new("head_skipping", ParamType::Bool, "skip the LM-head chunks that hold no supervised token (a chat record's prompt rows) in the forward and the backward: the loss and gradients are the unskipped ones up to the order of the head's weight-gradient sum, and each step frame's work states what was not computed. Part of the run's identity when on; an architecture whose model cannot skip (anything but qwen3 and qwen35) is refused by name").default(json!(false)))
        .param(ParamSpec::new("validate_only", ParamType::Bool, "check the request against the base and its architecture's trainer (train_precision, lr, weight_decay, grad_accum, exit_entropy, head_skipping, arch, the memory the run needs) and answer with what the run would train with, without training: host work that takes no card. A setting the run would refuse is refused the same way, at submission").default(json!(false)))
        .input(blob("dataset", "the training records (`generic-messages-v2` JSONL, or raw-text `{\"text\": ...}` records: each a document followed by a separator token with every token supervised and no chat template, one kind of record to a dataset)"));
    for name in crate::request::REPLAY_BLOBS {
        spec = spec.input(blob(name, "a replay dataset"));
    }
    spec.output(BlobSpec::new("report", Media::Text, "the report (JSON) when the server has no artifact store to publish a checkpoint to"))
}

/// What `merge` is.
pub fn merge_spec() -> ActionSpec {
    ActionSpec::new(MERGE_ACTION, "fold a LoRA adapter into the weights of its base: the merged checkpoint leaves by manifest digest in the artifact store (and optionally into the model store)")
        .cancellable()
        .training()
        .param(ParamSpec::new("base", ParamType::Str, "the base model the adapter was trained on, `<vendor>/<repo>` in the server's model store").required())
        .param(ParamSpec::new("adapter_digest", ParamType::Str, "the adapter, as a blake3 digest of the server's artifact store (or attach it as the input blob `adapter`; exactly one of the two)"))
        .param(install_param())
        .input(BlobSpec::new("adapter", Media::Bytes, "the adapter (safetensors) to fold in, instead of `adapter_digest`"))
}

/// The scalar settings of `full_train`, exactly the params its spec declares.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FullParams {
    pub base: String,
    pub data: String,
    pub steps: u32,
    pub lr: Option<f32>,
    pub weight_decay: Option<f32>,
    pub grad_accum: u32,
    pub strict_updates: bool,
    pub seed: Option<u64>,
    pub cards: u32,
    pub job: Option<String>,
    pub sharding: Option<String>,
    pub max_block: u32,
    pub thinking: bool,
    pub arch: Option<String>,
    pub replay_share: Option<f32>,
    pub train_precision: Option<String>,
    pub install_as: Option<String>,
    pub resume_key: Option<String>,
    pub checkpoint_every: Option<u32>,
    pub allow_cpu: bool,
    pub exit_entropy: Option<f32>,
    pub head_skipping: bool,
    pub validate_only: bool,
}

/// A `full_train` request that passed the spec and every check that needs no file and no device.
#[derive(Debug)]
pub struct FullRequest {
    pub params: FullParams,
    pub data: DataRefs,
    /// How the run is spread over this server's cards and, with a `job`, over several servers.
    pub spread: crate::parallel::Spread,
    /// The sharding the request names, or its job's plan does; `None` leaves it to [`full_plan`].
    pub sharding: Option<brain::Sharding>,
}

impl FullRequest {
    /// Reads the validated invocation `inv`: a dataset document that names what a full fine-tune has no use for
    /// (held-out sets, a monitor, a starting adapter) is refused by name.
    pub fn from_invocation(inv: &Invocation) -> Result<FullRequest, String> {
        let params: FullParams = serde_json::from_value(inv.params.clone()).map_err(|e| format!("full_train: {e}"))?;
        let data = DataRefs::parse(&params.data)?;
        let unsupported: Vec<&str> = [
            (data.held_out.is_some(), "held_out"),
            (data.held_out_text.is_some(), "held_out_text"),
            (data.monitor.is_some(), "monitor"),
            (data.start_adapter.is_some(), "start_adapter"),
        ]
        .into_iter()
        .filter_map(|(named, name)| named.then_some(name))
        .collect();
        if !unsupported.is_empty() {
            return Err(format!("full_train: {} are not datasets of a full fine-tune (it takes train, replay and weighted_replay)", unsupported.join(", ")));
        }
        if let Some(name) = &params.install_as {
            check_install_name(name)?;
        }
        train_precision_of(FULL_ACTION, params.train_precision.as_deref())?;
        check_resume(FULL_ACTION, params.resume_key.as_deref(), params.checkpoint_every)?;
        let spread = crate::parallel::Spread::parse(FULL_ACTION, params.cards, params.job.as_deref(), params.seed, true)?;
        let sharding = spread.sharding(FULL_ACTION, params.sharding.as_deref())?;
        check_attached(&data, inv)?;
        Ok(FullRequest { params, data, spread, sharding })
    }
}

/// The scalar settings of `merge`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MergeParams {
    pub base: String,
    pub adapter_digest: Option<String>,
    pub install_as: Option<String>,
}

/// A `merge` request that passed the spec and every check that needs no file and no device.
#[derive(Debug)]
pub struct MergeRequest {
    pub params: MergeParams,
    pub adapter: Source,
}

impl MergeRequest {
    /// Reads the validated invocation `inv`: the adapter is the input blob `adapter` or `adapter_digest`, exactly one.
    pub fn from_invocation(inv: &Invocation) -> Result<MergeRequest, String> {
        let params: MergeParams = serde_json::from_value(inv.params.clone()).map_err(|e| format!("merge: {e}"))?;
        let attached = inv.blobs.contains_key("adapter");
        let adapter = match (&params.adapter_digest, attached) {
            (Some(digest), false) => Source::Digest(Digest::parse(digest).map_err(|e| format!("merge: adapter_digest: {e}"))?),
            (None, true) => Source::Blob("adapter".to_string()),
            _ => return Err("merge: name the adapter exactly once: as the input blob `adapter` or as `adapter_digest`".to_string()),
        };
        if let Some(extra) = inv.blobs.keys().find(|k| k.as_str() != "adapter") {
            return Err(format!("merge: the input blob \"{extra}\" is not an input of this action"));
        }
        if let Some(name) = &params.install_as {
            check_install_name(name)?;
        }
        Ok(MergeRequest { params, adapter })
    }
}

/// `install_as` is one plain model-store name under the reserved `local` vendor: it parses as a model reference
/// there (the one parser that refuses separators and dot segments) and is no adapter.
pub(crate) fn check_install_name(name: &str) -> Result<(), String> {
    let plain = !name.is_empty() && name.len() <= MAX_INSTALL_NAME_LEN && !name.starts_with('.') && name.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c));
    let parsed = brain_modelref::ModelRef::parse(&format!("local/{name}")).ok().filter(|r| r.adapter().is_none() && r.vendor() == "local" && r.repo() == name);
    if plain && parsed.is_some() {
        Ok(())
    } else {
        Err(format!("install_as: \"{name}\" is not a model-store name (1 to {MAX_INSTALL_NAME_LEN} letters, digits, `.`, `_`, `-`, not starting with a dot)"))
    }
}

/// The files of the checkpoint directory `dir`, by path relative to it (`/`-separated): regular files, at most
/// [`MAX_CHECKPOINT_DEPTH`] directories deep, at most [`MAX_CHECKPOINT_FILES`] of them. Anything else (a link, a device)
/// refuses the checkpoint.
pub(crate) fn checkpoint_files(dir: &Path) -> Result<Vec<(String, PathBuf)>, String> {
    fn walk(root: &Path, at: &Path, depth: usize, files: &mut Vec<(String, PathBuf)>) -> Result<(), String> {
        for entry in std::fs::read_dir(at).map_err(|e| format!("train: reading the checkpoint: {e}"))? {
            let entry = entry.map_err(|e| format!("train: reading the checkpoint: {e}"))?;
            let meta = std::fs::symlink_metadata(entry.path()).map_err(|e| format!("train: reading the checkpoint: {e}"))?;
            let relative = entry.path().strip_prefix(root).map_or_else(|_| entry.file_name().to_string_lossy().into_owned(), |r| r.to_string_lossy().replace('\\', "/"));
            if meta.is_file() {
                files.push((relative, entry.path()));
            } else if meta.is_dir() && depth < MAX_CHECKPOINT_DEPTH {
                walk(root, &entry.path(), depth + 1, files)?;
            } else {
                return Err(format!("train: the checkpoint holds \"{relative}\", which is not a plain file or a directory within {MAX_CHECKPOINT_DEPTH} levels"));
            }
            if files.len() > MAX_CHECKPOINT_FILES {
                return Err(format!("train: the checkpoint holds more than {MAX_CHECKPOINT_FILES} files"));
            }
        }
        Ok(())
    }
    let mut files = Vec::new();
    walk(dir, dir, 0, &mut files)?;
    files.sort();
    Ok(files)
}

/// One file of a checkpoint manifest: its path in the checkpoint, its digest and its length.
pub(crate) struct ManifestEntry {
    pub(crate) name: String,
    pub(crate) digest: Digest,
    pub(crate) bytes: u64,
}

/// The manifest document listing `entries`, in the order given (by name, as [`checkpoint_files`] lists them). Its
/// bytes, and so the digest that names the checkpoint, depend on the files alone.
pub(crate) fn manifest_document(entries: &[ManifestEntry]) -> Value {
    let listed: Vec<Value> = entries.iter().map(|e| json!({"name": e.name, "digest": e.digest.hex(), "bytes": e.bytes})).collect();
    json!({"format": MANIFEST_FORMAT, "files": listed})
}

/// The digest the manifest of `entries` is published under: what names a checkpoint by content.
pub(crate) fn manifest_digest_of(entries: &[ManifestEntry]) -> Digest {
    crate::store::digest_of(manifest_document(entries).to_string().as_bytes())
}

/// The manifest digest of the checkpoint directory `dir`, every file hashed as publishing it would: the name a
/// checkpoint has by content without being published (a base of the model store, a checkpoint installed by a server
/// with no artifact store). A directory a job published or installed has the digest the job reported.
pub(crate) fn manifest_digest(dir: &Path) -> Result<Digest, String> {
    let entries = checkpoint_files(dir)?
        .into_iter()
        .map(|(name, path)| {
            let (digest, bytes) = crate::store::digest_of_file(&path).map_err(|e| format!("train: reading the checkpoint file \"{name}\": {e}"))?;
            Ok(ManifestEntry { name, digest, bytes })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(manifest_digest_of(&entries))
}

/// Publishes every file of `dir` and then the manifest naming them; the manifest's digest names the checkpoint.
pub(crate) fn publish_checkpoint(store: &ArtifactStore, dir: &Path) -> Result<(Digest, Value), String> {
    let mut entries = Vec::new();
    for (name, path) in checkpoint_files(dir)? {
        let (digest, bytes) = store.publish(&path).map_err(|e| store_failure(&e))?;
        entries.push(ManifestEntry { name, digest, bytes });
    }
    let manifest = manifest_document(&entries);
    let digest = store.publish_bytes(manifest.to_string().as_bytes()).map_err(|e| store_failure(&e))?;
    Ok((digest, manifest))
}

/// Installs the checkpoint `dir` as `local/<name>` in the model store `models_dir`. The model store never gains a
/// half-written model and never loses one: the files go to a hidden directory beside the target, which is renamed
/// into place, and a name that is taken is refused.
///
/// With `accept_identical`, a target holding exactly the checkpoint's files, byte for byte, is that installation and
/// is accepted: a resumed run's own, from a job that installed and died before it could record completing, or an
/// `install_checkpoint` of the same checkpoint again. Anything else under the name is refused.
pub(crate) fn install(models_dir: &Path, name: &str, dir: &Path, accept_identical: bool) -> Result<String, String> {
    let vendor_dir = models_dir.join("local");
    let target = vendor_dir.join(name);
    std::fs::create_dir_all(&vendor_dir).map_err(|e| format!("train: cannot make the model store's local directory: {e}"))?;
    if std::fs::symlink_metadata(&target).is_ok() {
        if accept_identical && same_files(dir, &target)? {
            return Ok(format!("local/{name}"));
        }
        return Err(format!("train: install_as: local/{name} is already in the model store"));
    }
    let partial = vendor_dir.join(format!(".installing-{}-{}", std::process::id(), INSTALLS.fetch_add(1, Ordering::Relaxed)));
    let result = (|| {
        std::fs::create_dir(&partial).map_err(|e| format!("train: cannot stage the installation: {e}"))?;
        for (file, path) in checkpoint_files(dir)? {
            let to = partial.join(&file);
            if let Some(parent) = to.parent() {
                std::fs::create_dir_all(parent).map_err(|e| format!("train: installing \"{file}\": {e}"))?;
            }
            std::fs::hard_link(&path, &to).or_else(|_| std::fs::copy(&path, &to).map(drop)).map_err(|e| format!("train: installing \"{file}\": {e}"))?;
        }
        std::fs::rename(&partial, &target).map_err(|e| format!("train: install_as: local/{name} could not be put in place: {e}"))
    })();
    if result.is_err() {
        std::fs::remove_dir_all(&partial).ok();
    }
    result.map(|()| format!("local/{name}"))
}

/// Whether the checkpoint directories `a` and `b` hold the same files with the same bytes: the same manifest digest.
fn same_files(a: &Path, b: &Path) -> Result<bool, String> {
    let (fa, fb) = (checkpoint_files(a)?, checkpoint_files(b)?);
    if fa.iter().map(|(n, _)| n).ne(fb.iter().map(|(n, _)| n)) {
        return Ok(false);
    }
    Ok(manifest_digest(a)? == manifest_digest(b)?)
}

/// What a finished checkpoint job returns: its report, with the checkpoint's manifest digest and where it was installed.
pub(crate) fn checkpoint_outcome(env: &JobEnv, dir: &Path, install_as: Option<&str>, report: Value) -> ActionResult {
    checkpoint_outcome_of(env, dir, install_as, report, None)
}

/// [`checkpoint_outcome`] of a resumable run: its report carries the `resume` object, an installation it left before
/// dying is accepted, and its record is marked completed with the result once everything is published.
pub(crate) fn checkpoint_outcome_of(env: &JobEnv, dir: &Path, install_as: Option<&str>, mut report: Value, run: Option<(crate::runs::Run, Option<u32>)>) -> ActionResult {
    let resumed = run.as_ref().is_some_and(|(r, _)| r.resumed);
    if let Some((run, at)) = &run {
        report["resume"] = run.report(*at);
    }
    let mut result = Outcome::new();
    let mut published = None;
    if let Some(store) = &env.store {
        let (digest, manifest) = publish_checkpoint(store, dir)?;
        report["checkpoint_digest"] = json!(digest.hex());
        report["files"] = manifest["files"].clone();
        published = Some(digest);
    }
    if let Some(name) = install_as {
        let models_dir = env.models_dir.as_deref().ok_or("train: this server has no model store to install into")?;
        let installed = install(models_dir, name, dir, resumed)?;
        // The installation holds exactly the checkpoint's files, so its manifest digest is the published one.
        let installed_digest = match published {
            Some(digest) => digest,
            None => manifest_digest(dir)?,
        };
        report["installed_manifest_digest"] = json!(installed_digest.hex());
        report["served"] = json!(env.installed.serve(&installed));
        report["installed_as"] = json!(installed);
    }
    if let Some((run, _)) = run {
        run.complete(&report)?;
    }
    result.outputs = report;
    Ok(result)
}

/// The full-parameter trainer of `p` over the base in `base_dir`, with every setting the request names that does not
/// depend on a staged file: what admission checks ([`brain::ChatFullFineTune::check`]) and what the run trains with.
pub(crate) fn full_fine_tune(base_dir: &Path, p: &FullParams) -> Result<brain::ChatFullFineTune, String> {
    let mut ft = brain::ChatFullFineTune::from_pretrained(utf8(base_dir)?).steps(p.steps).grad_accum(p.grad_accum).strict_updates(p.strict_updates).thinking(p.thinking).max_block(p.max_block).head_skipping(p.head_skipping);
    if let Some(arch) = &p.arch {
        ft = ft.arch(arch.as_str());
    }
    if let Some(beta) = p.exit_entropy {
        ft = ft.exit_entropy(beta);
    }
    if let Some(v) = p.lr {
        ft = ft.lr(v);
    }
    if let Some(v) = p.weight_decay {
        ft = ft.weight_decay(v);
    }
    if let Some(v) = p.replay_share {
        ft = ft.replay_share(v);
    }
    if let Some(precision) = train_precision_of(FULL_ACTION, p.train_precision.as_deref())? {
        ft = ft.train_precision(precision);
    }
    Ok(ft)
}

/// The trainer of `request` over the base in `base_dir`, every setting checked as the run would ([`brain::ChatFullFineTune::check`]),
/// and how it shards over its ranks with what each rank asks of a card of this server
/// ([`brain::ChatFullFineTune::sharding_plan`]): what admission charges every claimed card and what the run trains with.
pub(crate) fn full_plan(env: &JobEnv, request: &FullRequest, base_dir: &Path) -> Result<(brain::ChatFullFineTunePlan, brain::ShardingPlan), String> {
    let p = &request.params;
    let ft = full_fine_tune(base_dir, p)?;
    let checked = ft.check().map_err(|e| format!("full_train: {e}"))?;
    let sharded = ft.sharding_plan(p.max_block, request.spread.world(), env.largest_card_bytes, request.sharding).map_err(|e| format!("full_train: {e}"))?;
    Ok((checked, sharded))
}

/// What `validate_only` answers: the settings the run would train with, as the trainer resolved them, and the memory
/// it would reserve on each card.
fn validation_report(p: &FullParams, plan: &brain::ChatFullFineTunePlan, sharded: &brain::ShardingPlan) -> Value {
    let footprint = &sharded.footprint;
    json!({
        "status": "valid",
        "objective": "full_sft",
        "base": p.base,
        "arch": plan.arch,
        "steps": p.steps,
        "grad_accum": p.grad_accum,
        "max_block": plan.block,
        "lr": plan.lr,
        "weight_decay": plan.weight_decay,
        "exit_entropy": plan.exit_entropy,
        "head_skipping": p.head_skipping,
        "train_precision": p.train_precision.clone().unwrap_or_else(|| "fp32".to_string()),
        "cards": p.cards,
        "sharding": crate::parallel::sharding_name(sharded.sharding),
        "device_bytes": footprint.device_bytes,
        "footprint": footprint.reason,
    })
}

/// Runs the `full_train` job `inv` on `devices`, the cards claimed for it: on the one this thread is scoped to, or
/// as one rank per card of the request's spread ([`crate::parallel::train_as_ranks`]), sharded as [`full_plan`] says.
pub fn run_full(env: &JobEnv, inv: &Invocation, devices: &[residency::Device], progress: &mut dyn FnMut(Progress)) -> ActionResult {
    inv.cancel.check()?;
    let request = FullRequest::from_invocation(inv)?;
    let p = &request.params;
    if p.validate_only {
        let base_dir = job::resolve_base(env.models_dir.as_deref(), &p.base)?;
        let (checked, sharded) = full_plan(env, &request, &base_dir)?;
        let mut outcome = Outcome::new();
        outcome.outputs = validation_report(p, &checked, &sharded);
        return Ok(outcome);
    }
    let run = match open_run_resharding(env, FULL_ACTION, p.resume_key.as_deref(), inv, p.seed, &request.spread.layout(request.sharding))? {
        Some(crate::runs::Opened::Completed(mut result)) => {
            result["resume"] = crate::runs::completed_report(p.resume_key.as_deref().unwrap_or_default());
            let mut outcome = Outcome::new();
            outcome.outputs = result;
            return Ok(outcome);
        }
        Some(crate::runs::Opened::Run(run)) => Some(*run),
        None => None,
    };
    let base_dir = job::resolve_base(env.models_dir.as_deref(), &p.base)?;
    let (_, sharded) = full_plan(env, &request, &base_dir)?;
    // Before any training: the checkpoint is reported with the base it came from.
    let base_manifest = manifest_digest(&base_dir)?;
    let work = Workdir::create(env)?;
    progress(Progress::event(0, p.steps, json!({"type": "stage", "stage": "staging the datasets", "phase": crate::observe::STAGING})));
    let staged = job::stage(&request.data, &inv.blobs, env.store.as_ref(), &work)?;
    if inv.cancel.is_cancelled() {
        return Err("cancelled".into());
    }
    let out_dir = work.path().join("run");
    let mut ft = full_fine_tune(&base_dir, p)?.placed(true).dataset(&staged.train).out_dir(&out_dir);
    match &run {
        Some(run) => ft = ft.seed(run.seed()).resume_state(run.state_path()).checkpoint_every(p.checkpoint_every.unwrap_or(crate::runs::DEFAULT_CHECKPOINT_EVERY)),
        None => {
            if let Some(v) = p.seed {
                ft = ft.seed(v);
            }
        }
    }
    for path in &staged.replay {
        ft = ft.replay(path);
    }
    for (path, share) in &staged.weighted_replay {
        ft = ft.replay_at(path, *share);
    }
    progress(Progress::event(0, p.steps, json!({"type": "stage", "stage": "loading the base and training", "phase": crate::observe::MODEL_LOAD})));
    let began = Instant::now();
    let frame = |step: &brain::FineTuneProgress| Progress::event(step.step, step.steps, job::step_frame(step, began.elapsed().as_secs_f64()));
    let outcome = if request.spread.ranked() {
        // Every rank draws the same batch order: the resumable run's seed, the request's, or one drawn here for all of
        // them. Rank 0 of the group writes where the run does; this server's other ranks each in a directory of their
        // own. A resumable run's state path is the run's for every rank: the trainer keeps each rank's state apart
        // beside it, in numbered generations the ranks agree on.
        let seed = run.as_ref().map(crate::runs::Run::seed).or(p.seed).unwrap_or_else(brain::random_seed);
        let rank = |i: usize, rank: brain::DataParallel, frames: Option<std::sync::mpsc::Sender<Progress>>| {
            // A run resharded onto this layout continues the previous layout's committed state (and its job plan).
            let rank = match &run {
                Some(run) => run.reshard_rank(rank).map_err(trainer_failure)?,
                None => rank,
            };
            let dir = if i == 0 { out_dir.clone() } else { work.path().join(format!("rank-{i}")) };
            let outcome = ft.clone().out_dir(dir).seed(seed).data_parallel(rank).run_with(&inv.cancel, |step| {
                if let Some(frames) = &frames {
                    let _ = frames.send(frame(step));
                }
            });
            outcome.map_err(trainer_failure)
        };
        let mut outcomes = crate::parallel::train_as_ranks(&request.spread, FULL_ACTION, env, devices, sharded.sharding, rank, progress)?;
        outcomes.swap_remove(0)
    } else {
        ft.run_with(&inv.cancel, |step| progress(frame(step))).map_err(trainer_failure)?
    };
    if outcome.status != brain::FineTuneStatus::Completed {
        return Err("cancelled".into());
    }
    work.ensure_within_quota()?;
    // A server that runs none of a job's rank 0 answers for its ranks only: the server of rank 0 publishes the run.
    if let Some(mut answer) = request.spread.answer_for_ranks("full_sft") {
        // Its part of the job is done: a resubmission answers this without joining the job again.
        if let Some(run) = run {
            run.finish(&mut answer, outcome.resumed_at)?;
        }
        let mut result = Outcome::new();
        result.outputs = answer;
        return Ok(result);
    }
    let checkpoint = outcome.checkpoint.clone().ok_or("train: the run completed with no checkpoint")?;
    let mut report = outcome.report();
    report["base_manifest_digest"] = json!(base_manifest.hex());
    let resumed_at = outcome.resumed_at;
    let mut result = checkpoint_outcome_of(env, &checkpoint, p.install_as.as_deref(), report, run.map(|r| (r, resumed_at)))?;
    // A server with no artifact store has nowhere to publish a checkpoint; it can only install one.
    if env.store.is_none() {
        let text = result.outputs.to_string();
        result = result.blob("report", Blob::new(Media::Text, text.into_bytes()));
    }
    Ok(result)
}

/// Runs the `merge` job `inv`. Folding is host work: it takes no card.
pub fn run_merge(env: &JobEnv, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
    inv.cancel.check()?;
    let request = MergeRequest::from_invocation(inv)?;
    let p = &request.params;
    let base_dir = job::resolve_base(env.models_dir.as_deref(), &p.base)?;
    let base_manifest = manifest_digest(&base_dir)?;
    let work = Workdir::create(env)?;
    let adapter = work.path().join("adapter.safetensors");
    bring(&request.adapter, &inv.blobs, env.store.as_ref(), work.staging(), &adapter)?;
    if inv.cancel.is_cancelled() {
        return Err("cancelled".into());
    }
    let out_dir = work.path().join("merged");
    let merged = brain::merge_adapter(utf8(&base_dir)?, &adapter, &out_dir, &mut inv.keep_going(progress, 0, "tensor")).map_err(|e| match e {
        brain::Error::Cancelled => capability::failure::CANCELLED.to_string(),
        e => trainer_failure(e),
    })?;
    let report = json!({"status": "completed", "objective": "merge", "weights_sha256": merged.weights_digest, "base_manifest_digest": base_manifest.hex()});
    work.ensure_within_quota()?;
    checkpoint_outcome(env, &merged.dir, p.install_as.as_deref(), report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validated(spec: &ActionSpec, params: Value, blobs: &[&str]) -> Result<Invocation, String> {
        let mut inv = Invocation::new();
        inv.params = params;
        for name in blobs {
            inv.blobs.insert((*name).to_string(), Blob::new(Media::Bytes, b"{}".to_vec()));
        }
        spec.validate_served(inv)
    }

    fn digest(n: u8) -> String {
        format!("{n:02x}").repeat(32)
    }

    #[test]
    fn a_full_fine_tune_takes_train_and_replay_and_refuses_the_datasets_it_has_no_use_for() {
        let data = json!({"train": {"digest": digest(1)}, "replay": [{"digest": digest(2)}]}).to_string();
        let ok = validated(&full_spec(), json!({"base": "a/b", "data": data, "install_as": "tuned-1"}), &[]).and_then(|i| FullRequest::from_invocation(&i)).unwrap();
        assert_eq!((ok.params.steps, ok.params.max_block, ok.params.install_as.as_deref()), (100, 8192, Some("tuned-1")));
        for field in ["held_out", "held_out_text", "monitor", "start_adapter"] {
            let doc = json!({"train": {"digest": digest(1)}, field: {"digest": digest(2)}}).to_string();
            let e = validated(&full_spec(), json!({"base": "a/b", "data": doc}), &[]).and_then(|i| FullRequest::from_invocation(&i)).unwrap_err();
            assert!(e.contains(field) && e.contains("full fine-tune"), "{field}: {e}");
        }
        for unknown in ["path", "out", "save", "weights", "objective", "rank"] {
            let e = validated(&full_spec(), json!({"base": "a/b", "data": data, unknown: "x"}), &[]).unwrap_err();
            assert!(e.contains("unknown param"), "{unknown}: {e}");
        }
    }

    #[test]
    fn a_merge_names_its_adapter_exactly_once_and_takes_no_other_input() {
        let spec = merge_spec();
        let by_digest = validated(&spec, json!({"base": "a/b", "adapter_digest": digest(1)}), &[]).and_then(|i| MergeRequest::from_invocation(&i)).unwrap();
        assert_eq!(by_digest.adapter, Source::Digest(Digest::parse(&digest(1)).unwrap()));
        let by_blob = validated(&spec, json!({"base": "a/b"}), &["adapter"]).and_then(|i| MergeRequest::from_invocation(&i)).unwrap();
        assert_eq!(by_blob.adapter, Source::Blob("adapter".into()));
        for (params, blobs) in [(json!({"base": "a/b"}), vec![]), (json!({"base": "a/b", "adapter_digest": digest(1)}), vec!["adapter"]), (json!({"base": "a/b", "adapter_digest": "../../etc/passwd"}), vec![])] {
            assert!(validated(&spec, params.clone(), &blobs).and_then(|i| MergeRequest::from_invocation(&i)).is_err(), "{params}");
        }
    }

    #[test]
    fn an_install_name_is_one_plain_model_store_name() {
        for good in ["tuned", "tuned-1", "a.b_c", &"a".repeat(MAX_INSTALL_NAME_LEN)] {
            assert!(check_install_name(good).is_ok(), "{good}");
        }
        for bad in ["", ".", "..", ".hidden", "a/b", "../x", "a b", "a:b:c:d", "/etc", "x\n", &"a".repeat(MAX_INSTALL_NAME_LEN + 1)] {
            assert!(check_install_name(bad).is_err(), "{bad:?}");
        }
    }
}
