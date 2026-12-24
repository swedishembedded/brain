// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The shared handler state: the executor every request submits to, the guarding
//! key, this surface's provider dialect, and the in-flight job registry.
//!
//! Cloned per request by axum (all fields are cheap `Arc`/`Copy`/`String` clones).
//! The [`JobRegistry`] mirrors `crates/dbus`: armed [`capability::CancelToken`]s
//! keyed by a request id, live from submission until the reply fires. Actively
//! used — `bridge::CancelGuard` fires a registered token when a streaming SSE
//! response is dropped (client disconnect), and the admit-deadline race
//! (`bridge::submit`/`stream_inner`) cancels on a 429/saturated shed.

use std::sync::Arc;
use std::time::Duration;

use capability::CancelToken;
use residency::{DeviceInventory, Executor, ModelSupplier};
use uuid::Uuid;

use crate::auth::{Authenticator, Principal, StaticKey};
use crate::trace::{CallerExt, StageLog, StageRecord};
use crate::capabilities::AsyncJobs;
use crate::hooks::RequestHooks;
use crate::surface::Provider;
use crate::video::VideoJobs;

/// Default admission deadline — see `residency::admission`'s doc (shared with
/// `crates/dbus` so both transports gate identically).
pub use residency::admission::{DEFAULT_ADMIT_DEADLINE, DEFAULT_COLD_BUILD_ADMIT_DEADLINE};

/// Armed cancel tokens for in-flight requests, keyed by a per-request UUID —
/// `residency::jobs::JobRegistry`, the SAME shared type `crates/dbus`'s
/// `Manager` uses (keyed by `u64` there instead).
pub type JobRegistry = residency::jobs::JobRegistry<Uuid>;

/// What a server says it is, for `GET /v1/capabilities`'s `server` object: the engine build that serves (its version
/// and, when the build knew them, the commit and whether its tree was dirty), the compute backend and the
/// training-record contract its trainer holds records to. A fact the embedder did not give is absent from the
/// report, never filled in.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct ServerIdentity {
    pub engine: EngineBuild,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub training_records: Option<RecordContract>,
}

/// The engine build of a [`ServerIdentity`].
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct EngineBuild {
    pub version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub commit: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dirty: Option<bool>,
}

impl Default for EngineBuild {
    /// This crate's version, with no commit known.
    fn default() -> EngineBuild {
        EngineBuild { version: env!("CARGO_PKG_VERSION").to_string(), commit: None, dirty: None }
    }
}

/// The training-record contract of a [`ServerIdentity`]: its name, version and the digest of its example set.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct RecordContract {
    pub contract: String,
    pub version: u32,
    pub digest: String,
}

/// Everything a request handler needs. Clone is cheap.
#[derive(Clone)]
pub struct AppState {
    pub exec: Executor,
    pub jobs: JobRegistry,
    /// The background jobs started through `/v1/jobs`.
    pub async_jobs: Arc<AsyncJobs>,
    /// The video jobs started through `/videos`, and their spool.
    pub videos: Arc<VideoJobs>,
    /// Who may call this surface. [`StaticKey`] unless an embedder replaced it.
    pub authenticator: Arc<dyn Authenticator>,
    /// What the embedder wants a say in on every call; `None` for a surface
    /// that serves everything it is asked.
    pub hooks: Option<Arc<dyn RequestHooks>>,
    /// Who the request being handled is from. Set per request by
    /// [`AppState::scoped`]; `None` on the router's own copy.
    pub caller: Option<Principal>,
    /// The trace the request being handled belongs to, with the server's own span ([`crate::trace`]). Set per
    /// request by [`AppState::scoped`]; `None` on the router's own copy.
    pub trace: Option<capability::trace_context::TraceContext>,
    /// The stage records the requests of this surface leave, newest last and bounded ([`crate::trace`]).
    pub stages: Arc<StageLog>,
    pub provider: Provider,
    /// Bounded wait for a request to be ADMITTED (work started on a lane) before it
    /// is shed with a 429. Overridable so tests can use a short deadline.
    pub admit_deadline: Duration,
    /// Bounded wait applied INSTEAD of `admit_deadline` once a request has been
    /// queued past it AND `residency::admission::model_is_cold_building` says its
    /// own model is already running (its first cold activation, almost always) —
    /// see that function's doc. Genuine cross-model contention still sheds at
    /// `admit_deadline`.
    pub cold_build_admit_deadline: Duration,
    /// How long a streamed response may go unread while its generation waits on
    /// a full queue before the generation is cancelled and the stream ends with
    /// a timeout error event ([`crate::bridge`]'s stall policy).
    pub stream_stall: Duration,
    /// Classifies/fetches a `model` string that isn't already resident (transparent
    /// auto-fetch). `None` — the default, and every test's `AppState::new` — means
    /// an unresolved model is a plain 404 with zero I/O, exactly today's behavior.
    /// Set only by `run_apis` (a live `brain serve`), via [`AppState::with_supplier`].
    pub supplier: Option<Arc<dyn ModelSupplier>>,
    /// Whether this surface runs training actions ([`capability::ActionSpec::training`]).
    /// Off unless the operator started the server with `--training`: a client
    /// that can call the API must not be able to occupy the cards with a
    /// training run on that alone.
    pub training: bool,
    /// What the host knows of its devices beyond what the executor budgets ([`DeviceInventory`]); `None` reports
    /// the budgets alone.
    pub devices: Option<Arc<dyn DeviceInventory>>,
    /// What the server says it is ([`ServerIdentity`]).
    pub server: Arc<ServerIdentity>,
    /// Requests the router lets in at once before it sheds with 503: every decode slot of the models registered
    /// when the state was made, and as many again waiting for one ([`residency::admission::edge_concurrency`]).
    pub edge_concurrency: usize,
}

impl AppState {
    pub fn new(exec: Executor, key: impl Into<String>, provider: Provider) -> AppState {
        AppState {
            jobs: JobRegistry::new(),
            async_jobs: Arc::default(),
            videos: Arc::default(),
            authenticator: Arc::new(StaticKey::new(key)),
            hooks: None,
            caller: None,
            trace: None,
            stages: Arc::default(),
            provider,
            admit_deadline: DEFAULT_ADMIT_DEADLINE,
            cold_build_admit_deadline: DEFAULT_COLD_BUILD_ADMIT_DEADLINE,
            stream_stall: crate::bridge::DEFAULT_STREAM_STALL,
            supplier: None,
            training: false,
            devices: None,
            server: Arc::default(),
            edge_concurrency: residency::admission::edge_concurrency(exec.decode_slots()),
            exec,
        }
    }

    /// Replace the surface's static key with the embedder's own way of telling
    /// callers apart (builder-style).
    pub fn with_authenticator(mut self, authenticator: Arc<dyn Authenticator>) -> AppState {
        self.authenticator = authenticator;
        self
    }

    /// Let this surface run training actions (builder-style); see [`Self::training`].
    pub fn with_training(mut self, training: bool) -> AppState {
        self.training = training;
        self
    }

    /// Give the embedder a say in every call, and a record of its cost
    /// (builder-style).
    pub fn with_hooks(mut self, hooks: Arc<dyn RequestHooks>) -> AppState {
        self.hooks = Some(hooks);
        self
    }

    /// This state as one request sees it: the same shared parts, plus who the
    /// authentication middleware let in and the trace the request belongs to. Cheap -- every field is an `Arc` or a
    /// small value.
    pub fn scoped(&self, caller: CallerExt) -> AppState {
        AppState { caller: caller.caller, trace: caller.trace, ..self.clone() }
    }

    /// The supplier this request may make fetch a model: the surface's, unless
    /// the request is from a named caller below [`crate::Role::Admin`]. Fetching
    /// downloads gigabytes and fills the store, which is the operator's to
    /// allow, not every client's. Every fetch path asks here, never
    /// `self.supplier` itself.
    pub fn supplier_for_caller(&self) -> Option<Arc<dyn ModelSupplier>> {
        let below_admin = crate::auth::Caller::of(self.caller.as_ref()).is_some_and(|c| c.role < crate::Role::Admin);
        // Fetching decides what this server downloads and runs, so it is an administrator's; serving what is already
        // in the store is every caller's.
        self.supplier.clone().filter(|s| !below_admin || !s.fetches())
    }

    /// What separates this request's caller from every other: its job scope
    /// ([`crate::Authenticator::scope`]), empty for an unnamed caller. Stamped
    /// on every invocation this surface dispatches (`Invocation::scope`).
    pub fn scope(&self) -> String {
        self.caller.as_ref().map(|p| self.authenticator.scope(p)).unwrap_or_default()
    }

    /// Whether the hooks list `model` on this surface.
    pub fn lists(&self, model: &str) -> bool {
        self.hooks.as_ref().is_none_or(|hooks| hooks.listed(model))
    }

    /// Keep video jobs' clips in `spool`, at most `bytes` of them
    /// (builder-style). The default is a private directory under the system's
    /// temporary directory and [`crate::video::DEFAULT_SPOOL_BYTES`].
    pub fn with_video_spool(mut self, spool: std::path::PathBuf, bytes: u64) -> AppState {
        self.videos = Arc::new(VideoJobs::new(spool, bytes));
        self
    }

    /// Keep video jobs and their clips in `dir` across restarts, at most
    /// `bytes` of clips (builder-style): [`VideoJobs::durable`].
    pub fn with_durable_video_jobs(self, dir: std::path::PathBuf, bytes: u64) -> Result<AppState, String> {
        let jobs = VideoJobs::durable(dir, bytes, self.provider)?;
        Ok(self.with_video_jobs(Arc::new(jobs)))
    }

    /// Serve `/videos` from `jobs`, a store other surfaces of the same dialect
    /// may share (builder-style).
    pub fn with_video_jobs(mut self, jobs: Arc<VideoJobs>) -> AppState {
        self.videos = jobs;
        self
    }

    /// Override the admission deadline (builder-style). Used by tests to force fast
    /// shedding without slow real-time waits.
    pub fn with_admit_deadline(mut self, deadline: Duration) -> AppState {
        self.admit_deadline = deadline;
        self
    }

    /// Override the cold-build admission deadline (builder-style) — see the field's
    /// doc. Used by tests to force fast shedding without slow real-time waits.
    pub fn with_cold_build_admit_deadline(mut self, deadline: Duration) -> AppState {
        self.cold_build_admit_deadline = deadline;
        self
    }

    /// Override the stall deadline of a streamed response (builder-style); see
    /// [`Self::stream_stall`].
    pub fn with_stream_stall(mut self, stall: Duration) -> AppState {
        self.stream_stall = stall;
        self
    }

    /// Both admission deadlines as the value the admission race takes.
    pub fn deadlines(&self) -> residency::admission::Deadlines {
        residency::admission::Deadlines { admit: self.admit_deadline, cold_build: self.cold_build_admit_deadline }
    }

    /// Describe the devices beyond their budgets (builder-style); see [`Self::devices`].
    pub fn with_devices(mut self, devices: Option<Arc<dyn DeviceInventory>>) -> AppState {
        self.devices = devices;
        self
    }

    /// Say what the server is (builder-style); see [`ServerIdentity`].
    pub fn with_server(mut self, server: Arc<ServerIdentity>) -> AppState {
        self.server = server;
        self
    }

    /// Attach a model supplier (builder-style) so an unresolved model auto-fetches
    /// instead of 404ing. `None` restores today's no-auto-fetch behavior.
    pub fn with_supplier(mut self, supplier: Option<Arc<dyn ModelSupplier>>) -> AppState {
        self.supplier = supplier;
        self
    }

    /// Arm and register a fresh cancel token under a new request id. The handler
    /// puts the token in its [`capability::Invocation`] and removes the entry
    /// (via [`AppState::finish`]) when the reply fires.
    pub fn register(&self) -> (Uuid, CancelToken) {
        let id = Uuid::new_v4();
        let token = CancelToken::armed();
        self.jobs.insert(id, token.clone());
        (id, token)
    }

    /// Drop a finished request's cancel token.
    pub fn finish(&self, id: &Uuid) {
        self.jobs.remove(id);
    }

    /// The stage records this surface's requests have left, oldest first (bounded; see [`crate::trace`]).
    pub fn stage_records(&self) -> Vec<StageRecord> {
        self.stages.snapshot()
    }

    /// Requests currently in flight.
    pub fn active(&self) -> usize {
        self.jobs.len()
    }
}
