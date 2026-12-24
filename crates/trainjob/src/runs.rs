// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training services whose jobs survive the
// death of the job or the server and continue where they stopped, for its
// clients. If your team needs expertise in resumable, idempotent training on
// shared accelerators, you can procure our services by sending an email to
// info@swedishembedded.com.

//! Resumable jobs: the contract of a `resume_key`.
//!
//! A training job (`init_model`, `pretrain`, `full_train`, and the adapter job `train` of every objective) that names
//! a `resume_key` keeps a durable **run record** in the artifact store's directory, `<store>/.runs/<blake3(key)>/`:
//!
//! * `run.json`: `{"format": "brain-train-run-v1", "key", "action", "identity", "seed", "status": "running" |
//!   "completed", "result"}`, written atomically (a temporary file in the same directory, synced, renamed, the
//!   directory synced), so a crash leaves the previous record or the new one, never half of either;
//! * `state.safetensors` (and `state.offdevice/` for a model with off-device state): the fit loop's exact training
//!   state (weights, AdamW moments, schedule position, data order, generator), itself written atomically, every
//!   `checkpoint_every` steps and when the job is cancelled; removed once the checkpoint or adapter is exported;
//! * `evaluations/`: an adapter run's adapter of each evaluation (`keep_evaluations`), kept here so a resumed run
//!   publishes the ones written before it stopped; removed once published;
//! * `milestones/`: a pretraining run's checkpoint of each milestone (`checkpoint_at`), kept here for the same reason
//!   and removed once the run's result is recorded;
//! * `lock`: held (`flock`) while a job of the key runs, released by the kernel however the process ends.
//!
//! **Identity.** The run's identity is the blake3 digest of its action, every param but `resume_key` and
//! `checkpoint_every` (digests of artifact inputs included) and the blake3 digest of every attached input blob. A
//! key whose record names another identity is refused: one key is one run. An omitted `seed` is drawn once and kept
//! in the record, so a resubmission continues with the same seed. The record also keeps the run's [`Layout`] (its
//! ranks and sharding), so a resubmission on another layout is refused with both layouts' numbers: each rank's state
//! is its own shard of the stream and of the optimizer, and resumes only on the layout that saved it.
//!
//! **Resharding** ([`open_resharding`], `pretrain`, `full_train`): a resubmission that differs from the record only in
//! its `cards` and `job`, from two or more ranks to two or more, at the same `sharding` the request names (replicated
//! or a sharded optimizer, not sharded parameters), where every rank this server now runs continues a previous rank
//! this server ran (`model::jobfault::reshard_source`: the ranks split into contiguous blocks), continues the run as a
//! deliberate reshard. On one server that is any change of its card count; a server of a multi-server `job` keeps its
//! share of the job's ranks (two servers of one rank each to two of two ranks each), and since it holds only its own
//! previous ranks' state, only a replicated run reshards there. The record keeps the job plan its ranks were launched
//! with ([`Layout::plan`]) and hands the previous one to the trainer's ranks with the previous state. The record takes the new
//! layout and request identity, the run keeps its state at a new path (`state-r<N>.safetensors`), and the trainer reads
//! the newest generation the layout that last committed one holds as one logical state and continues it at the new
//! world size ([`Run::reshard`], `brain::DataParallel::reshard_from`) until the new layout commits a generation of its
//! own. A layout that committed nothing hands on the state it was continuing, and a resubmission on the world that
//! committed it resumes that state plainly, so no committed state is left behind. Every other change of layout is
//! refused as above.
//!
//! **Resubmitting** a key: a `completed` record answers with the result it recorded (`resume.state: "completed"`)
//! once every artifact it names is verified to be in the store, and recomputes nothing; a `running` record continues
//! from its training state (`resume.state: "continued"`, `resumed_at` the step) or, when the run had saved none yet,
//! starts it again; a key whose job is still running is refused. A record or a state that cannot be read, or a
//! state of a different run, is refused loudly and never silently restarted: the caller chooses a new key.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use capability::Invocation;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::store::{digest_of, ArtifactStore, Digest};

/// The longest `resume_key` accepted.
pub const MAX_KEY_LEN: usize = 128;
/// The format of a run record.
pub const RECORD_FORMAT: &str = "brain-train-run-v1";
/// The directory of the run records inside the artifact store's directory.
pub const RUNS_DIR: &str = ".runs";
/// How often a resumable run saves its state unless it names `checkpoint_every`.
pub const DEFAULT_CHECKPOINT_EVERY: u32 = 25;

/// The params of a request that configure resumption rather than the run: not part of its identity.
const RESUME_PARAMS: [&str; 2] = ["resume_key", "checkpoint_every"];

/// `key` is 1 to [`MAX_KEY_LEN`] letters, digits, `.`, `_` and `-`, not starting with a dot.
pub fn check_key(key: &str) -> Result<(), String> {
    if key.is_empty() || key.len() > MAX_KEY_LEN || key.starts_with('.') || !key.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c)) {
        return Err(format!("resume_key must be 1 to {MAX_KEY_LEN} letters, digits, `.`, `_` and `-`, not starting with a dot"));
    }
    Ok(())
}

/// The identity of the run `inv` of `action` asks for (see the module doc).
pub fn identity(action: &str, inv: &Invocation) -> Digest {
    let mut params = inv.params.clone();
    if let Some(map) = params.as_object_mut() {
        for name in RESUME_PARAMS {
            map.remove(name);
        }
    }
    let blobs: serde_json::Map<String, Value> = inv.blobs.iter().map(|(name, blob)| (name.clone(), json!(digest_of(&blob.bytes).hex()))).collect();
    // serde_json's map is ordered by key, so the same request always serializes to the same bytes.
    digest_of(json!({"action": action, "params": params, "blobs": blobs}).to_string().as_bytes())
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Running,
    Completed,
}

/// How a run is spread over ranks: what a resumed run must keep (see the module doc).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layout {
    /// Ranks of the whole group, every server's (1 for a run on one card).
    pub world_size: usize,
    /// The ranks this server runs, `[first, end)`.
    pub ranks: [usize; 2],
    /// What the ranks shard, as the request names it (or its job plan does); `None` where the server chooses.
    pub sharding: Option<String>,
    /// The identity of the job plan the ranks were launched with (`brain::JobPlan::identity`), for this server's part of
    /// a multi-server `job`; absent for a run on this server's cards alone, and from a record written before it was kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<String>,
}

impl Layout {
    /// A run on one card, not data-parallel.
    pub fn single() -> Layout {
        Layout { world_size: 1, ranks: [0, 1], sharding: None, plan: None }
    }
}

impl std::fmt::Display for Layout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} rank(s), ranks {}..{} on this server, sharding {}", self.world_size, self.ranks[0], self.ranks[1], self.sharding.as_deref().unwrap_or("chosen by the server"))
    }
}

/// `run.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Record {
    pub format: String,
    pub key: String,
    pub action: String,
    pub identity: String,
    pub seed: Option<u64>,
    pub status: Status,
    pub result: Option<Value>,
    /// The layout the run began on; absent from a record written before layouts were kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layout: Option<Layout>,
    /// How many jobs have run the key: 1 for the first, one more for each that continued it. A client that sees it
    /// change knows a job of its run ended and another took over from the last saved state (0 in a record written
    /// before epochs were kept).
    #[serde(default)]
    pub epoch: u64,
    /// The identity of the run less the params that only lay it out (`cards`): what a resubmission on another layout
    /// is compared by when it reshards the run ([`open_resharding`]); absent from a record written without it, whose
    /// layout is then never changed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub across_layouts: Option<String>,
    /// The run's current state path ([`Run::state_path`]): `0` is `state.safetensors`, `N` is `state-r<N>.safetensors`.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub state: u32,
    /// The state paths the run has issued past the first, one for each reshard: every one of them is removed when the
    /// run completes.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub reshards: u32,
    /// The layout whose newest committed generation the current one continues until it commits one of its own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resharded_from: Option<ReshardedFrom>,
}

/// The state path, world and job plan of the layout a resharded run continues ([`Record::resharded_from`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReshardedFrom {
    pub state: u32,
    pub world: usize,
    /// The identity of the plan that layout's ranks were launched with ([`Layout::plan`]); absent for cards alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<String>,
}

/// What a resharded run's ranks continue ([`Run::reshard`]): the previous layout's state path, its world size and the
/// job plan its ranks were launched with (`None` for ranks on one server's cards alone).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreviousLayout {
    pub state: PathBuf,
    pub world: usize,
    pub plan: Option<String>,
}

fn is_zero(n: &u32) -> bool {
    *n == 0
}

/// The state path of index `state` in the run directory `dir` (see [`Record::state`]).
fn state_path_in(dir: &Path, state: u32) -> PathBuf {
    match state {
        0 => dir.join("state.safetensors"),
        n => dir.join(format!("state-r{n}.safetensors")),
    }
}

/// Whether the run's ranks committed a generation into the generations beside `state` (a job manifest,
/// `commit-<step>.json`, written by rank 0 once every rank's state of the step is durable).
fn committed_generation(state: &Path) -> bool {
    let mut name = state.file_name().map(std::ffi::OsStr::to_os_string).unwrap_or_default();
    name.push(".job");
    std::fs::read_dir(state.with_file_name(name)).is_ok_and(|entries| entries.flatten().any(|e| e.file_name().to_string_lossy().starts_with("commit-")))
}

/// The params of a request that lay the run out on this server, which a reshard may change: not part of the identity
/// a reshard compares ([`Record::across_layouts`]).
const LAYOUT_PARAMS: [&str; 2] = ["cards", "job"];

/// The identity of the run `inv` of `action` asks for, less the params that only lay it out ([`LAYOUT_PARAMS`]).
pub fn identity_across_layouts(action: &str, inv: &Invocation) -> Digest {
    let mut inv = inv.clone();
    if let Some(map) = inv.params.as_object_mut() {
        for name in LAYOUT_PARAMS {
            map.remove(name);
        }
    }
    identity(action, &inv)
}

/// Whether a run that began on `began` continues on `layout` as a deliberate reshard: each two or more ranks of
/// another world size, the same sharding named by the request (one the server chose could differ between the worlds),
/// which is not of the parameters (a reshard reads replicated or optimizer-sharded state), and every rank this server
/// now runs continuing a previous rank it ran ([`model::jobfault::reshard_source`]). A sharded optimizer's state is
/// read from every previous rank, so a sharded run reshards only on a server that ran all of them.
fn reshardable(began: &Layout, layout: &Layout) -> bool {
    let ranked = |l: &Layout| l.world_size >= 2 && l.ranks[0] < l.ranks[1] && l.ranks[1] <= l.world_size;
    let Some(sharding) = began.sharding.as_deref().filter(|s| *s != "parameters") else { return false };
    if !(ranked(began) && ranked(layout) && began.world_size != layout.world_size && Some(sharding) == layout.sharding.as_deref()) {
        return false;
    }
    let held = |previous: usize| (began.ranks[0]..began.ranks[1]).contains(&previous);
    let continues_its_own = (layout.ranks[0]..layout.ranks[1]).all(|r| held(model::jobfault::reshard_source(r, layout.world_size, began.world_size)));
    let holds_every_rank = began.ranks == [0, began.world_size];
    continues_its_own && (sharding == "replicated" || holds_every_rank)
}

/// A run of a key this job holds the lock of.
pub struct Run {
    dir: PathBuf,
    record: Record,
    /// Held for the job's lifetime: the lock is the open file.
    _lock: File,
    /// The run had a record before this job: a resumption.
    pub resumed: bool,
}

/// What opening a key found.
pub enum Opened {
    /// A run to train, fresh or continued (boxed: a run's record is far larger than a result's handle).
    Run(Box<Run>),
    /// The key's run completed: its recorded result.
    Completed(Value),
}

fn refuse(key: &str, why: impl std::fmt::Display) -> String {
    format!("resume_key {key:?}: {why}")
}

/// Writes `bytes` to `path` atomically and durably.
fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let dir = path.parent().ok_or_else(|| std::io::Error::other("no directory"))?;
    let tmp = dir.join(format!(".{}.tmp-{}", path.file_name().and_then(|n| n.to_str()).unwrap_or("record"), std::process::id()));
    {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)?;
    File::open(dir)?.sync_all()
}

#[cfg(unix)]
fn lock_exclusive(file: &File) -> bool {
    use std::os::unix::io::AsRawFd;
    // SAFETY: `flock` on a descriptor this process owns; it touches no memory.
    unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) == 0 }
}

#[cfg(not(unix))]
fn lock_exclusive(_file: &File) -> bool {
    true
}

/// Opens the run of `key` for the request whose identity is `identity`, laid out as `layout`, creating its record
/// when there is none.
pub fn open(store: &ArtifactStore, action: &str, key: &str, identity: &Digest, seed: Option<u64>, layout: &Layout) -> Result<Opened, String> {
    open_with(store, action, key, identity, None, seed, layout)
}

/// [`open`] for an action whose trainer continues a run at another world size ([`Run::reshard`]): `across_layouts` is
/// the request's identity less the params that only lay it out ([`identity_across_layouts`]), which a resubmission
/// on another layout must share with the record to reshard it (see the module doc).
pub fn open_resharding(store: &ArtifactStore, action: &str, key: &str, identity: &Digest, across_layouts: &Digest, seed: Option<u64>, layout: &Layout) -> Result<Opened, String> {
    open_with(store, action, key, identity, Some(across_layouts), seed, layout)
}

fn open_with(store: &ArtifactStore, action: &str, key: &str, identity: &Digest, across_layouts: Option<&Digest>, seed: Option<u64>, layout: &Layout) -> Result<Opened, String> {
    check_key(key)?;
    let dir = store.root().join(RUNS_DIR).join(digest_of(key.as_bytes()).hex());
    std::fs::create_dir_all(&dir).map_err(|e| refuse(key, format!("cannot make its run directory: {e}")))?;
    let lock = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(dir.join("lock")).map_err(|e| refuse(key, format!("cannot open its lock: {e}")))?;
    if !lock_exclusive(&lock) {
        return Err(refuse(key, "a job of this key is running; wait for it to end or cancel it"));
    }
    let path = dir.join("run.json");
    let existing = match std::fs::read(&path) {
        Ok(bytes) => Some(serde_json::from_slice::<Record>(&bytes).map_err(|e| refuse(key, format!("its run record cannot be read ({e}); choose a new key")))?),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(refuse(key, format!("its run record cannot be read: {e}"))),
    };
    match existing {
        Some(record) => {
            if record.format != RECORD_FORMAT || record.key != key {
                return Err(refuse(key, "its run record is not one this server wrote for the key; choose a new key"));
            }
            let mut record = record;
            if let Some(began) = record.layout.clone().filter(|began| record.action == action && began != layout) {
                let same_run = across_layouts.is_some_and(|d| record.across_layouts.as_deref() == Some(d.hex().as_str()));
                if !(same_run && record.status == Status::Running && reshardable(&began, layout)) {
                    return Err(refuse(key, format!("its run began on {began}, and this request asks {layout}: a run resumes only on the layout it began on (each rank's saved state is its own shard), or reshards from two or more ranks to another count at the same sharding when every rank this server runs continues a rank it ran (a sharded optimizer only on a server that ran every rank); submit it on that layout, or under a new key")));
                }
                // A deliberate reshard: the run continues at the new world size from the state the layout that last
                // committed one holds. A layout that committed nothing (a reshard that failed before its first commit)
                // hands on the state it was continuing, so no committed state is ever left behind.
                let last = match record.resharded_from.clone() {
                    Some(previous) if !committed_generation(&state_path_in(&dir, record.state)) => previous,
                    _ => ReshardedFrom { state: record.state, world: began.world_size, plan: began.plan.clone() },
                };
                if last.world == layout.world_size {
                    // Back on the world that committed it: a plain resume of that state.
                    record.state = last.state;
                    record.resharded_from = None;
                } else {
                    record.reshards += 1;
                    record.state = record.reshards;
                    record.resharded_from = Some(last);
                }
                record.layout = Some(layout.clone());
                record.identity = identity.hex();
            }
            if record.action != action || record.identity != identity.hex() {
                return Err(refuse(key, format!("names another run (a {} job with other inputs or settings); one key is one run", record.action)));
            }
            if record.status == Status::Completed {
                let result = record.result.clone().ok_or_else(|| refuse(key, "its record is completed with no result"))?;
                verify_published(store, key, &result)?;
                return Ok(Opened::Completed(result));
            }
            record.epoch += 1;
            write_atomic(&path, &serde_json::to_vec_pretty(&record).map_err(|e| e.to_string())?).map_err(|e| refuse(key, format!("cannot write its run record: {e}")))?;
            Ok(Opened::Run(Box::new(Run { dir, record, _lock: lock, resumed: true })))
        }
        None => {
            let record = Record {
                format: RECORD_FORMAT.to_string(),
                key: key.to_string(),
                action: action.to_string(),
                identity: identity.hex(),
                seed: seed.or_else(|| Some(brain::random_seed())),
                status: Status::Running,
                result: None,
                layout: Some(layout.clone()),
                epoch: 1,
                across_layouts: across_layouts.map(Digest::hex),
                state: 0,
                reshards: 0,
                resharded_from: None,
            };
            write_atomic(&path, &serde_json::to_vec_pretty(&record).map_err(|e| e.to_string())?).map_err(|e| refuse(key, format!("cannot write its run record: {e}")))?;
            Ok(Opened::Run(Box::new(Run { dir, record, _lock: lock, resumed: false })))
        }
    }
}

/// Every artifact a recorded result names is still in the store.
fn verify_published(store: &ArtifactStore, key: &str, result: &Value) -> Result<(), String> {
    // A checkpoint names its manifest and files; an adapter run names the adapter, its training record and the
    // adapters of its evaluations.
    let single = ["checkpoint_digest", "adapter_digest", "record_digest"].into_iter().filter_map(|field| result[field].as_str());
    let listed = ["files", "evaluations"].into_iter().flat_map(|list| result[list].as_array().into_iter().flatten().filter_map(|f| f["digest"].as_str()));
    let digests = single.chain(listed);
    for hex in digests {
        let digest = Digest::parse(hex).map_err(|e| refuse(key, format!("its record names {hex:?}: {e}")))?;
        if !store.contains(&digest) {
            return Err(refuse(key, format!("its run completed, and the artifact {hex} it published is no longer in the artifact store; choose a new key to train it again")));
        }
    }
    Ok(())
}

impl Run {
    /// Where the fit loop keeps this run's exact training state: `state.safetensors`, or `state-r<N>.safetensors`
    /// after a reshard (a world's generations are never started over by another world's).
    pub fn state_path(&self) -> PathBuf {
        state_path_in(&self.dir, self.record.state)
    }

    /// The previous layout's state path, world size and job plan when the run was resharded onto its current layout:
    /// what the trainer's ranks continue (`brain::DataParallel::reshard_from`) until this layout commits a generation of
    /// its own.
    pub fn reshard(&self) -> Option<PreviousLayout> {
        self.record.resharded_from.as_ref().map(|from| PreviousLayout { state: state_path_in(&self.dir, from.state), world: from.world, plan: from.plan.clone() })
    }

    /// The ranks of this server as [`Self::reshard`] hands them on: each in-process or launched rank continuing the
    /// previous layout, given the previous job plan when there was one (parsed back from the identity the record kept).
    pub fn reshard_rank(&self, rank: brain::DataParallel) -> brain::Result<brain::DataParallel> {
        let Some(previous) = self.reshard() else { return Ok(rank) };
        let plan = previous.plan.as_deref().map(serde_json::from_str::<brain::JobPlan>).transpose().map_err(|e| brain::Error::InvalidRequest(refuse(&self.record.key, format!("its record names a previous job plan that cannot be read ({e})"))))?;
        rank.reshard_from(&previous.state, previous.world, plan.as_ref())
    }

    /// Where a pretraining run keeps the checkpoint of each milestone (`checkpoint_at`) until it is published, so a
    /// resumed run publishes the ones written before it stopped.
    pub fn milestones_dir(&self) -> PathBuf {
        self.dir.join("milestones")
    }

    /// Where an adapter run keeps the adapter of each evaluation until it is published.
    pub fn evaluations_dir(&self) -> PathBuf {
        self.dir.join("evaluations")
    }

    /// How many jobs have run the key, this one included (see [`Record::epoch`]).
    pub fn epoch(&self) -> u64 {
        self.record.epoch
    }

    /// The seed the run trains with: the request's, or the one drawn when the run began.
    pub fn seed(&self) -> u64 {
        self.record.seed.expect("a record always carries its seed")
    }

    /// Records the run completed with `result` (atomically) and removes what is left of its training state.
    pub fn complete(mut self, result: &Value) -> Result<(), String> {
        self.record.status = Status::Completed;
        self.record.result = Some(result.clone());
        let path = self.dir.join("run.json");
        write_atomic(&path, &serde_json::to_vec_pretty(&self.record).map_err(|e| e.to_string())?).map_err(|e| refuse(&self.record.key, format!("cannot write its run record: {e}")))?;
        for issued in 0..=self.record.reshards {
            let state = state_path_in(&self.dir, issued);
            std::fs::remove_file(&state).ok();
            std::fs::remove_dir_all(state.with_extension("offdevice")).ok();
            // A run on several cards keeps each rank's state in numbered generations beside the state path.
            std::fs::remove_dir_all(state.with_extension("safetensors.job")).ok();
        }
        std::fs::remove_dir_all(self.evaluations_dir()).ok();
        Ok(())
    }

    /// Records the run completed with `outputs`, which gain the report's `resume` object first: what every answer of a
    /// resumable run (a server's of its ranks of a job too) is recorded as, so a resubmission answers it again.
    pub fn finish(self, outputs: &mut Value, resumed_at: Option<u32>) -> Result<(), String> {
        outputs["resume"] = self.report(resumed_at);
        self.complete(outputs)
    }

    /// The `resume` object of the report.
    pub fn report(&self, resumed_at: Option<u32>) -> Value {
        let state = match (self.resumed, resumed_at) {
            (_, Some(_)) => "continued",
            (true, None) => "restarted",
            (false, None) => "fresh",
        };
        json!({"key": self.record.key, "state": state, "resumed_at": resumed_at})
    }
}

/// The `resume` object of a result answered from a completed record.
pub fn completed_report(key: &str) -> Value {
    json!({"key": key, "state": "completed", "resumed_at": null})
}

#[cfg(test)]
mod tests {
    use super::*;
    use capability::{Blob, Media};

    fn store() -> (tempfile::TempDir, ArtifactStore) {
        let dir = tempfile::tempdir().unwrap();
        let store = ArtifactStore::open(dir.path()).unwrap();
        (dir, store)
    }

    fn inv(params: Value, blob: &[u8]) -> Invocation {
        let mut inv = Invocation::new();
        inv.params = params;
        inv.blobs.insert("dataset".into(), Blob::new(Media::Bytes, blob.to_vec()));
        inv
    }

    /// The identity is the request's, resumption settings aside: a blob's bytes and every other param count.
    #[test]
    fn the_identity_is_the_request_less_its_resumption_settings() {
        let a = identity("pretrain", &inv(json!({"steps": 3, "resume_key": "k", "checkpoint_every": 2}), b"x"));
        assert_eq!(a, identity("pretrain", &inv(json!({"steps": 3, "resume_key": "other", "checkpoint_every": 9}), b"x")));
        assert_ne!(a, identity("pretrain", &inv(json!({"steps": 4}), b"x")));
        assert_ne!(a, identity("pretrain", &inv(json!({"steps": 3}), b"y")));
        assert_ne!(a, identity("full_train", &inv(json!({"steps": 3}), b"x")));
    }

    /// One key is one run; a running key is locked; a completed one answers its result while its artifacts exist; an
    /// unreadable record is refused, never replaced.
    #[test]
    fn a_key_is_one_run_locked_while_it_runs_and_answered_once_complete() {
        let (_dir, store) = store();
        let one = Layout::single();
        let id = digest_of(b"run-a");
        let Opened::Run(run) = open(&store, "pretrain", "k-1", &id, None, &one).unwrap() else { panic!("a fresh run") };
        assert!(!run.resumed);
        let seed = run.seed();
        assert!(open(&store, "pretrain", "k-1", &id, None, &one).err().unwrap().contains("is running"), "the lock is held");
        drop(run);
        let Opened::Run(run) = open(&store, "pretrain", "k-1", &id, Some(5), &one).unwrap() else { panic!("a resumed run") };
        assert!(run.resumed);
        assert_eq!(run.seed(), seed, "the seed drawn when the run began is kept");
        let other = digest_of(b"run-b");
        drop(run);
        assert!(open(&store, "pretrain", "k-1", &other, None, &one).err().unwrap().contains("names another run"));
        assert!(open(&store, "full_train", "k-1", &id, None, &one).err().unwrap().contains("names another run"));
        let artifact = store.publish_bytes(b"checkpoint").unwrap();
        let Opened::Run(run) = open(&store, "pretrain", "k-1", &id, None, &one).unwrap() else { panic!() };
        run.complete(&json!({"status": "completed", "checkpoint_digest": artifact.hex()})).unwrap();
        let Opened::Completed(result) = open(&store, "pretrain", "k-1", &id, None, &one).unwrap() else { panic!("completed") };
        assert_eq!(result["checkpoint_digest"], artifact.hex());
        std::fs::remove_file(store.root().join(artifact.hex())).unwrap();
        assert!(open(&store, "pretrain", "k-1", &id, None, &one).err().unwrap().contains("no longer in the artifact store"));
        let record = store.root().join(RUNS_DIR).join(digest_of(b"k-2").hex());
        std::fs::create_dir_all(&record).unwrap();
        std::fs::write(record.join("run.json"), b"{\"format\": 1").unwrap();
        assert!(open(&store, "pretrain", "k-2", &id, None, &one).err().unwrap().contains("cannot be read"));
        assert_eq!(std::fs::read(record.join("run.json")).unwrap(), b"{\"format\": 1", "a corrupt record is never overwritten");
        for bad in ["", "a/b", "..", "a b", &"k".repeat(MAX_KEY_LEN + 1)] {
            assert!(open(&store, "pretrain", bad, &id, None, &one).is_err(), "{bad:?}");
        }
    }

    /// A run resumes only on the layout it began on: another one is refused with both layouts' numbers, before the
    /// identity (which holds the layout's params too) is compared.
    #[test]
    fn a_run_is_refused_on_another_layout_with_both_layouts() {
        let (_dir, store) = store();
        let id = digest_of(b"run-a");
        let two = Layout { world_size: 2, ranks: [0, 2], sharding: Some("gradients".into()), plan: None };
        drop(open(&store, "full_train", "k", &id, Some(7), &two).unwrap());
        let four = Layout { world_size: 4, ranks: [0, 4], sharding: Some("gradients".into()), plan: None };
        let refused = open(&store, "full_train", "k", &digest_of(b"run-a on 4"), Some(7), &four).err().unwrap();
        assert!(refused.contains("began on 2 rank(s), ranks 0..2 on this server, sharding gradients") && refused.contains("asks 4 rank(s), ranks 0..4"), "{refused}");
        let replicated = Layout { sharding: Some("replicated".into()), ..two.clone() };
        assert!(open(&store, "full_train", "k", &digest_of(b"replicated"), Some(7), &replicated).err().unwrap().contains("sharding replicated"));
        assert!(matches!(open(&store, "full_train", "k", &id, Some(7), &two), Ok(Opened::Run(_))), "the same layout resumes");
    }

    /// A resharding action continues its run on another count of this server's cards at the same sharding: the record
    /// takes the new layout, the run its own state path, and the previous layout's path and world are handed to the
    /// trainer until the run completes; a reshard with other settings, from a record written without the layout-free
    /// identity, or to a parameter-sharded or one-rank layout is refused.
    #[test]
    fn a_resharding_run_continues_on_another_count_of_cards_from_the_state_it_committed() {
        let (_dir, store) = store();
        let replicated = |world: usize| Layout { world_size: world, ranks: [0, world], sharding: Some("replicated".into()), plan: None };
        let from = |state: &Path, world: usize| Some(PreviousLayout { state: state.to_path_buf(), world, plan: None });
        let (on2, on3, across) = (digest_of(b"run on 2"), digest_of(b"run on 3"), digest_of(b"run"));
        let Opened::Run(run) = open_resharding(&store, "pretrain", "k", &on2, &across, Some(7), &replicated(2)).unwrap() else { panic!("a fresh run") };
        let first = run.state_path();
        assert_eq!((first.file_name().unwrap(), run.reshard()), (std::ffi::OsStr::new("state.safetensors"), None));
        drop(run);
        assert!(open_resharding(&store, "pretrain", "k", &on3, &digest_of(b"other run"), Some(7), &replicated(3)).err().unwrap().contains("began on 2"), "other settings");
        assert!(open_resharding(&store, "pretrain", "k", &on3, &across, Some(7), &replicated(1)).err().unwrap().contains("began on 2"), "one rank keeps no generations");
        let sharded = Layout { sharding: Some("parameters".into()), ..replicated(3) };
        assert!(open_resharding(&store, "pretrain", "k", &on3, &across, Some(7), &sharded).err().unwrap().contains("began on 2"));
        assert!(open(&store, "pretrain", "k", &on3, Some(7), &replicated(3)).err().unwrap().contains("began on 2"), "an action that does not reshard");
        let Opened::Run(run) = open_resharding(&store, "pretrain", "k", &on3, &across, Some(7), &replicated(3)).unwrap() else { panic!("the resharded run") };
        assert_eq!((run.state_path().file_name().unwrap(), run.reshard()), (std::ffi::OsStr::new("state-r1.safetensors"), from(&first, 2)));
        assert_eq!(run.seed(), 7);
        drop(run);
        let Opened::Run(run) = open_resharding(&store, "pretrain", "k", &on3, &across, Some(7), &replicated(3)).unwrap() else { panic!("resubmitted on the new layout") };
        assert_eq!(run.reshard(), from(&first, 2), "the previous layout is handed on until the run completes");
        drop(run);
        // Three ranks committed nothing: a reshard onto four continues the two ranks' state, and one back onto two is a
        // plain resume of it, never a start over.
        let on4 = digest_of(b"run on 4");
        let Opened::Run(run) = open_resharding(&store, "pretrain", "k", &on4, &across, Some(7), &replicated(4)).unwrap() else { panic!("onto four") };
        assert_eq!((run.state_path().file_name().unwrap(), run.reshard()), (std::ffi::OsStr::new("state-r2.safetensors"), from(&first, 2)));
        drop(run);
        let Opened::Run(run) = open_resharding(&store, "pretrain", "k", &on2, &across, Some(7), &replicated(2)).unwrap() else { panic!("back onto two") };
        assert_eq!((run.state_path(), run.reshard()), (first.clone(), None));
        drop(run);
        // Once a layout commits a generation, a reshard continues that layout's state.
        let Opened::Run(run) = open_resharding(&store, "pretrain", "k", &on3, &across, Some(7), &replicated(3)).unwrap() else { panic!("onto three again") };
        let three = run.state_path();
        assert_eq!(three.file_name().unwrap(), std::ffi::OsStr::new("state-r3.safetensors"));
        let generations = three.with_extension("safetensors.job");
        std::fs::create_dir_all(&generations).unwrap();
        std::fs::write(generations.join("commit-00000004.json"), b"{}").unwrap();
        drop(run);
        let Opened::Run(run) = open_resharding(&store, "pretrain", "k", &on4, &across, Some(7), &replicated(4)).unwrap() else { panic!("onto four from three") };
        assert_eq!(run.reshard(), from(&three, 3), "the layout that committed is the one continued");
        run.complete(&json!({"status": "completed"})).unwrap();
        assert!(!generations.exists() && !first.exists(), "every layout's state is removed once the run completes");
        let legacy = Record { across_layouts: None, ..serde_json::from_slice(&std::fs::read(store.root().join(RUNS_DIR).join(digest_of(b"k").hex()).join("run.json")).unwrap()).unwrap() };
        assert!(serde_json::to_value(&legacy).unwrap().get("across_layouts").is_none(), "absent when unknown, as in a record written before it");
    }

    /// B-034: a server's part of a multi-server `job` changes size as a reshard when every rank it now runs continues
    /// a previous rank it ran (two servers of one rank each to two of two ranks each: this server's ranks 0, 1 continue
    /// its rank 0, the other server's 2, 3 its rank 1). The record keeps the plan each layout was launched with and
    /// hands the previous plan to the ranks; a layout whose ranks would continue another server's ranks, and a sharded
    /// optimizer this server held only part of, are refused.
    #[test]
    fn a_multi_server_job_changes_size_keeping_the_previous_plan_identity() {
        let (_dir, store) = store();
        let job = |world: usize, ranks: [usize; 2], sharding: &str| Layout { world_size: world, ranks, sharding: Some(sharding.into()), plan: Some(format!("{{\"job\":\"j\",\"world_size\":{world}}}")) };
        let (on2, on4, across) = (digest_of(b"job of 2"), digest_of(b"job of 4"), digest_of(b"job"));
        for (key, began, now) in [("first", [0, 1], [0, 2]), ("second", [1, 2], [2, 4])] {
            let Opened::Run(run) = open_resharding(&store, "pretrain", key, &on2, &across, Some(7), &job(2, began, "replicated")).unwrap() else { panic!("a fresh run") };
            let first = run.state_path();
            drop(run);
            let Opened::Run(run) = open_resharding(&store, "pretrain", key, &on4, &across, Some(7), &job(4, now, "replicated")).unwrap() else { panic!("{key}: the job of four reshards") };
            assert_eq!(run.reshard(), Some(PreviousLayout { state: first, world: 2, plan: job(2, began, "replicated").plan }), "{key}: the previous plan is handed on");
            drop(run);
            let record: Record = serde_json::from_slice(&std::fs::read(store.root().join(RUNS_DIR).join(digest_of(key.as_bytes()).hex()).join("run.json")).unwrap()).unwrap();
            assert_eq!((record.layout, record.resharded_from.and_then(|f| f.plan)), (Some(job(4, now, "replicated")), job(2, began, "replicated").plan), "{key}: the record keeps both plans");
        }
        // The second server running ranks 0, 1 of four would continue the first server's rank 0.
        drop(open_resharding(&store, "pretrain", "crossed", &on2, &across, Some(7), &job(2, [1, 2], "replicated")).unwrap());
        assert!(open_resharding(&store, "pretrain", "crossed", &on4, &across, Some(7), &job(4, [0, 2], "replicated")).err().unwrap().contains("began on 2"));
        // A sharded optimizer is read from every previous rank, and this server held one of two.
        drop(open_resharding(&store, "pretrain", "sharded", &on2, &across, Some(7), &job(2, [0, 1], "optimizer")).unwrap());
        assert!(open_resharding(&store, "pretrain", "sharded", &on4, &across, Some(7), &job(4, [0, 2], "optimizer")).err().unwrap().contains("began on 2"));
    }
}
