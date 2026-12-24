// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The [`Executor`] - brain's general model-execution layer. Every path (the CLI,
//! the event runtime, the D-Bus surface) submits [`Job`]s here instead of calling
//! models directly, so scheduling, residency, and batching are shared and uniform.
//!
//! Design: a **dispatcher** thread owns the [`ResidencyManager`] and the pending
//! queue (so the manager needs no lock), and **per-device lanes** run the actual
//! inference. Each round the dispatcher drains new jobs + completions, then - for
//! every device NOT currently busy - asks the [`crate::scheduler`] policy for the
//! best runnable group (balancing batch size against queue age), claims it (promote
//! / evict via the manager, pinned so it can't be swapped mid-run), and hands the
//! hot instance to that device's lane. Lanes run concurrently, so models on
//! different GPUs (or the CPU) execute in parallel; jobs contending for one device
//! serialize on it (the GPU is the bottleneck anyway). Each device has two lanes, one
//! for serving and one for workloads ([`crate::ResidentModel::transient`]), and still
//! one group computing at a time: a workload that lends its device while it waits
//! ([`capability::lease`]) lets serving run there on the serving lane, and gets the
//! device back once that serving has finished. Replies and progress go
//! back through each job's callbacks - no async runtime dependency here.

use std::collections::{HashMap, HashSet};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use capability::{ActionResult, Invocation, Manifest, Progress};
use gpu_supervisor::Health;

use crate::adapter::{AdapterIdentity, ServedAdapters};
use crate::contract::{Class, DeadlineSource, Decision, HoldChange, Holds, Waiting};
use crate::fairshare::{token_budget, Shares};
use crate::affinity::{choose_replica, PrefixDirectory, ReplicaView, RequestSize};
use crate::manager::{Abandoned, ClaimError, Claimed, ClaimedMulti, InstanceHandle};
use crate::scheduler::{choose_next, Group, Policy};
use crate::supervised::{device_label, Probe, Supervision};
use crate::{Device, InstanceKey, MultiDeviceResidentModel, ResidencyManager, ResidentModel};

/// One unit of work. `on_progress`/`reply`/`on_admit` are callbacks (no async
/// dependency here). Build with [`Job::new`] + the `.on_*`/`.reply` setters so new
/// optional signals don't churn every construction site.
pub struct Job {
    pub model: String,
    pub action: String,
    pub inv: Invocation,
    pub on_progress: Box<dyn FnMut(Progress) + Send>,
    pub reply: Box<dyn FnOnce(ActionResult) + Send>,
    /// Fired exactly once, at the moment the dispatcher CLAIMS this job onto a lane
    /// (work is about to start) - the admission signal an HTTP layer gates on.
    pub on_admit: Option<Box<dyn FnOnce() + Send>>,
    /// The latest moment this job may still be admitted, when its caller has
    /// one; the operator's queue deadline applies when it is later or absent
    /// ([`crate::contract::Contract::deadline`]).
    pub deadline: Option<Instant>,
}

impl Job {
    /// A job with no-op callbacks; attach them with `.on_progress`/`.reply`/`.on_admit`.
    pub fn new(model: impl Into<String>, action: impl Into<String>, inv: Invocation) -> Job {
        Job { model: model.into(), action: action.into(), inv, on_progress: Box::new(|_| {}), reply: Box::new(|_| {}), on_admit: None, deadline: None }
    }
    pub fn on_progress(mut self, f: impl FnMut(Progress) + Send + 'static) -> Job {
        self.on_progress = Box::new(f);
        self
    }
    pub fn reply(mut self, f: impl FnOnce(ActionResult) + Send + 'static) -> Job {
        self.reply = Box::new(f);
        self
    }
    pub fn on_admit(mut self, f: impl FnOnce() + Send + 'static) -> Job {
        self.on_admit = Some(Box::new(f));
        self
    }
    /// Answer this job with a timeout if it has not been admitted by `at`.
    pub fn deadline(mut self, at: Instant) -> Job {
        self.deadline = Some(at);
        self
    }
}

/// A job's streaming sink and its one-shot reply.
type ProgressSink = Box<dyn FnMut(Progress) + Send>;
type ReplyFn = Box<dyn FnOnce(ActionResult) + Send>;

struct Pending {
    /// Monotonic id assigned at submit, stable for the job's whole life (queued →
    /// running). Surfaced by [`Executor::in_flight`] so a live view can track a job.
    id: u64,
    model: String,
    action: String,
    inv: Invocation,
    key: InstanceKey,
    enqueued: Instant,
    on_progress: Box<dyn FnMut(Progress) + Send>,
    reply: Box<dyn FnOnce(ActionResult) + Send>,
    on_admit: Option<Box<dyn FnOnce() + Send>>,
    /// The group this job is waiting to join has already asked whether it can
    /// ever run ([`crate::model::JobFeed::screen`]).
    screened: bool,
    /// The latest moment it may still be admitted ([`crate::contract`]).
    deadline: Instant,
    deadline_source: DeadlineSource,
    /// Which promise it is owed: a request, or a workload's guaranteed slot.
    class: Class,
}

impl Pending {
    /// This job as the admission contract sees it.
    fn waiting(&self) -> Waiting {
        Waiting { id: self.id, class: self.class, enqueued: self.enqueued, deadline: self.deadline, source: self.deadline_source }
    }
}

/// One job the executor currently holds - either still in the pending `queue`
/// (`phase == "queued"`), claimed onto a device lane but still deferred-
/// activating/promoting (`phase == "building"`), or claimed AND running on an
/// already-adopted instance (`phase == "running"`). A live snapshot from
/// [`Executor::in_flight`]; `id` is the stable submit-order id and `since_ms`
/// is the elapsed time since the job was enqueued.
#[derive(Clone, Debug)]
pub struct InFlightJob {
    pub id: u64,
    pub model: String,
    pub action: String,
    /// `"queued"`, `"building"`, or `"running"` - see this struct's doc.
    /// Group-granular - a whole same-key group is admitted together, so all
    /// of its jobs flip together; `"building"` -> `"running"` flips the
    /// instant [`Msg::Built`] arrives (activate/promote finished), which can
    /// be seconds to well over a minute after admission for a real cold model.
    pub phase: String,
    pub since_ms: u64,
}

/// A job the dispatcher has handed to a lane, as its group keeps it until the
/// lane's `Done`: the fields [`InFlightJob`] needs, so the `Pending` itself can
/// go to the lane.
struct RunningJob {
    id: u64,
    model: String,
    action: String,
    enqueued: Instant,
}

impl RunningJob {
    fn of(p: &Pending) -> RunningJob {
        RunningJob { id: p.id, model: p.model.clone(), action: p.action.clone(), enqueued: p.enqueued }
    }
}

/// A group a lane runs, from its claim in `assign` to its lane's `Done`: the
/// dispatcher's one record of it, by instance key, so a group's end is one
/// removal.
struct RunningGroup {
    /// The devices it occupies.
    devices: Vec<Device>,
    /// From the claim until the lane's [`Msg::Built`]: its instance is still
    /// being built or promoted (see [`InFlightJob::phase`]).
    building: bool,
    /// A workload's group: its devices are held from serving unless lent ([`Stats::serving_held`]).
    workload: bool,
    /// Where it takes late jobs of its instance, when its model declared a batch limit.
    late: Option<LateJoins>,
    /// The jobs it runs: those it was claimed with and the late ones it took.
    jobs: Vec<RunningJob>,
}

/// The running groups, by instance key.
type Groups = HashMap<InstanceKey, RunningGroup>;

/// Live scheduler counters - proof that batching and eviction happen, and the
/// numbers to profile with. Cumulative unless noted.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub builds: u64,
    pub evictions: u64,
    pub batches: u64,
    pub jobs: u64,
    pub max_batch: usize,
    pub resident: usize,
    /// Resident MULTI-DEVICE instances (parallel to `resident`, which only
    /// counts single-device ones - an instance is never counted in both).
    pub resident_multi: usize,
    pub queue_peak: usize,
    /// Deepest observed number of DEVICES occupied at once - for a pure
    /// single-device workload this is identical to "lanes running at once"
    /// (the reading this field used to have exclusively); a multi-device
    /// group occupies every device it spans, so it can raise this count while
    /// only one lane is actually executing.
    pub max_parallel: usize,
    /// Cumulative count of jobs admitted onto a lane (claimed a device, `on_admit`
    /// fired) - as distinct from `jobs`, which only counts a job once ITS group's
    /// `Done` arrives. `admitted` moves the instant a job starts running;
    /// `jobs`/`batches` are the batching-shape counters `Done` already needed.
    pub admitted: u64,
    /// Every device this server computes models on runs a workload that has not lent it ([`capability::lease`]): no
    /// request can run here until the workload ends or lends its card, so a router keeps requests away
    /// (knowledge #611). Refreshed with `metrics`.
    pub serving_held: bool,
    /// LIVE queued-job count (unlike `queue_peak`, a high-water mark that never
    /// resets) - the number a dashboard/braintop panel actually wants to watch
    /// change in real time. `InFlightJob::since_ms` is per-request; this is the
    /// aggregate depth.
    pub queue_depth: usize,
    /// Model-specific observability metrics (`Instance::metrics`), refreshed by
    /// the dispatcher after every `assign()` pass. Empty for any instance that
    /// doesn't override `metrics()` - most models.
    pub metrics: HashMap<InstanceKey, Vec<(String, serde_json::Value)>>,
    /// Jobs queued and running per instance, for every instance with work (a replica of a model appears under its
    /// own key). Refreshed with `metrics`.
    pub load: HashMap<InstanceKey, InstanceLoad>,
    /// Models this server cannot serve right now, with the reason: their last claim was
    /// refused for memory the device no longer has (see [`ClaimError::Starved`]) or
    /// for exceeding every device. Empty means every model that was asked for is
    /// servable. An entry is logged when it appears and again when it clears, and
    /// goes when a later claim for the key succeeds.
    pub unservable: HashMap<InstanceKey, String>,
    /// Jobs answered because they were not admitted by their queue deadline
    /// ([`crate::contract`]).
    pub expired: u64,
}

/// The work one instance holds: jobs waiting for it and jobs running on it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InstanceLoad {
    pub queued: usize,
    pub running: usize,
}

/// A message to the dispatcher: a new job, a lane adopting a freshly built
/// instance, or a lane finishing a group (`failed` = the deferred activate
/// errored OR the group panicked mid-run; the lane already replied to the
/// jobs, the manager must unwind the claim).
enum Msg {
    Submit(Box<Job>),
    /// Register a newly-available model with the manager, so a `Submit`
    /// enqueued after this one (FIFO on this same channel) can find it.
    /// [`Executor::register`] updates the public manifest snapshot
    /// synchronously before sending this, so `manifests()` reflects the
    /// registration immediately even though scheduling eligibility lands
    /// here, one hop later, on the dispatcher thread.
    Register(Arc<dyn ResidentModel>),
    /// [`Msg::Register`]'s multi-device sibling - see
    /// [`Executor::register_multi`].
    RegisterMulti(Arc<dyn MultiDeviceResidentModel>),
    /// Retire a single-device model: it resolves for no new job and is
    /// dropped once no queued or running job names it - see
    /// [`Executor::unregister`].
    Unregister(String),
    Built { key: InstanceKey, handle: InstanceHandle },
    /// [`Msg::Built`]'s multi-device sibling. A SEPARATE variant (rather than
    /// reusing `Built`) purely so `ResidencyManager::adopt_multi` runs instead
    /// of `adopt` - the audit log then says "built ... (multi-device)", not a
    /// false single-device event.
    BuiltMulti { key: InstanceKey, handle: InstanceHandle },
    Done { key: InstanceKey, device: Device, batch: usize, failed: bool },
    /// [`Msg::Done`]'s multi-device sibling - `devices` is every device the
    /// group occupied (in the same order `estimate_multi` named them), all of
    /// which must be freed from `busy` here.
    DoneMulti { key: InstanceKey, devices: Vec<Device>, batch: usize, failed: bool },
    /// A lane finished the health probe the dispatcher sent it; the device is
    /// free again (whatever the probe found is already in the registry).
    Probed { device: Device },
    /// A running workload lends its `devices` while it waits ([`capability::lease`]).
    Lend { devices: Vec<Device> },
    /// The workload wants its lent `devices` back; `grant` is answered once nothing else runs on them.
    Reclaim { devices: Vec<Device>, grant: Sender<()> },
    /// An abandoned instance (see [`drop_elsewhere`]) finished dropping; its
    /// memory is given back.
    Dropped { key: InstanceKey, charges: Vec<(Device, u64)> },
    /// Ask the dispatcher what starting one job would require and disturb
    /// (see [`Executor::plan`]). Answered on the dispatcher thread because
    /// that thread owns the manager, so a plan is consistent with the
    /// residency it describes rather than racing it.
    Plan { model: String, action: String, inv: Box<Invocation>, reply: Sender<Result<crate::RunPlan, crate::PlanError>> },
    /// A stats query: the dispatcher (the sole owner of the [`ResidencyManager`])
    /// replies with a residency + budget snapshot. Mirrors how [`Stats`] is
    /// exposed, but read straight from the manager rather than the counters.
    Report(Sender<crate::ResidencyReport>),
    /// What an observer reads of the cards and the instances' lives - see [`Executor::observe`].
    Observe(Sender<crate::observe::Observation>),
    /// An in-flight query: the dispatcher replies with one [`InFlightJob`] per job
    /// currently queued OR running. Handled like [`Msg::Report`] - read from the
    /// dispatcher's own live queue + running set, so it is scheduling-consistent.
    InFlight(Sender<Vec<InFlightJob>>),
    /// Demote a resident multi-device instance - see [`Executor::evict_multi`].
    EvictMulti { key: InstanceKey, reply: Sender<bool> },
    /// Demote a resident single-device instance - see [`Executor::evict`].
    Evict { key: InstanceKey, reply: Sender<bool> },
    /// Stop the dispatcher - see [`Executor::shutdown`]'s doc for why this
    /// has to be an explicit message rather than relying on `rx.recv()`
    /// erroring once every sender is dropped: every lane thread holds its
    /// OWN clone of this same channel's sender (`done`, used to send
    /// [`Msg::Done`]/[`Msg::DoneMulti`] back), so dropping only the
    /// [`Executor`] handle's clone never actually closes the channel - the
    /// dispatcher and every lane would wait on each other forever.
    Shutdown,
}

/// What a [`RunReq`] runs - either a single-device claim (today's shape,
/// unchanged) or a multi-device one spanning several devices at once. Kept as
/// an enum (not two `Option` fields) so a `RunReq` can never claim to be both
/// or neither.
enum RunTarget {
    Single { work: Claimed, device: Device },
    Multi { work: ClaimedMulti, devices: Vec<Device> },
}

/// What a device lane is asked to do. A probe occupies the lane like a run,
/// so a device never runs a probe beside other work.
enum LaneMsg {
    Run(RunReq),
    Probe(Device),
}

/// A group of same-key jobs handed to a device lane to run. `target` is
/// either a hot handle or a deferred build the LANE performs - activation
/// (weight load, NPU graph compile) can take seconds or hang, and on the
/// dispatcher thread that froze every model on the server; on the lane it can
/// only stall its own device (or, for a multi-device target, its own HOME
/// lane - see `assign`'s doc on how that is chosen).
struct RunReq {
    target: RunTarget,
    action: String,
    jobs: Vec<Pending>,
    key: InstanceKey,
    /// Where the dispatcher hands this group jobs that arrive while it runs.
    inbox: Arc<Inbox>,
}

/// The channel between the dispatcher and a RUNNING group for late jobs of the
/// same instance: the dispatcher moves queued jobs in (up to `room`), the lane
/// takes them between the instance's steps. `open` is flipped off by the lane
/// under the same lock the dispatcher pushes under, so a job is either taken by
/// the group or left in the queue for the next one - never stranded.
struct Inbox {
    /// Whether the dispatcher ever feeds this group (the model declared a batch
    /// limit); fixed at creation, so a group that never does skips the inbox.
    admits_late_jobs: bool,
    state: Mutex<InboxState>,
    /// Where an in-process device wait past `--gpu-wait-s` in a job's result
    /// is recorded, when the executor is supervised.
    wedge: Option<WedgeWatch>,
}

/// Quarantines a group's cards on the first job result that reports an
/// in-process device wait past `--gpu-wait-s`, even when the model turned the
/// wedge into an error instead of panicking. The fault is recorded before that
/// job's caller is answered, so whatever the caller asks next already sees the
/// card out of placement.
struct WedgeWatch {
    health: Arc<Health<Device>>,
    devices: Vec<Device>,
    /// One fault per group, however many of its jobs report the wedge.
    noted: std::sync::atomic::AtomicBool,
}

struct InboxState {
    open: bool,
    /// Further jobs the group can hold right now (the model's `batch_limit`
    /// minus what it is running).
    room: usize,
    jobs: Vec<Pending>,
    /// Reply slots of every late job taken, so a panic in the group can still
    /// answer them (see [`park_reply`]).
    late_slots: Vec<ReplySlot>,
    /// Jobs taken so far, for the group's `Done` accounting.
    taken: usize,
    /// The instance's metrics as the running group last published them ([`crate::model::JobFeed::publish`]): what
    /// the dispatcher reports for an instance it cannot lock because the group holds it.
    published: Option<Vec<(String, serde_json::Value)>>,
    /// The token budget each caller holds in the group's running jobs: what [`crate::fairshare`] orders the next
    /// starts by.
    shares: Shares,
}

impl Inbox {
    fn new(open: bool, room: usize, health: Option<&Arc<Health<Device>>>, devices: &[Device]) -> Arc<Inbox> {
        let wedge = health.map(|h| WedgeWatch { health: h.clone(), devices: devices.to_vec(), noted: std::sync::atomic::AtomicBool::new(false) });
        Arc::new(Inbox { admits_late_jobs: open, state: Mutex::new(InboxState { open, room, jobs: Vec::new(), late_slots: Vec::new(), taken: 0, published: None, shares: Shares::default() }), wedge })
    }

    /// Called with each job's result before its caller is answered: the
    /// group's first in-process wait timeout quarantines its cards.
    fn note_result(&self, result: &ActionResult) {
        let (Some(w), Err(e)) = (&self.wedge, result) else { return };
        if backend_api::hardware::is_wait_timeout(e) && !w.noted.swap(true, std::sync::atomic::Ordering::AcqRel) {
            note_in_process_wedge(&w.health, &w.devices, e);
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, InboxState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// How a running group takes late jobs: those of `action` for its instance, through `inbox`.
struct LateJoins {
    action: String,
    inbox: Arc<Inbox>,
}

/// Cheap-to-clone submission handle (many front-ends can submit concurrently).
#[derive(Clone)]
pub struct Executor {
    tx: Sender<Msg>,
    manifests: Arc<RwLock<Arc<Vec<Manifest>>>>,
    /// The adapter attached to each model right now; see [`crate::adapter`].
    adapters: Arc<ServedAdapters>,
    /// The registered single-device models, so a front end can ask one whether it would take a job
    /// ([`Self::check_job`]) without a round trip to the dispatcher.
    models: Arc<RwLock<HashMap<String, Arc<dyn ResidentModel>>>>,
    /// The registered multi-device models, kept apart from `models` (whose sums size the edge) for what a front end
    /// asks of any served model: its slot group ([`Self::slot_group`]).
    multi_models: Arc<RwLock<HashMap<String, Arc<dyn MultiDeviceResidentModel>>>>,
    stats: Arc<Mutex<Stats>>,
    /// The dispatcher thread's handle plus one per lane, spawned in
    /// [`Self::start`] - see [`Self::shutdown`]'s doc for why a real,
    /// deterministic join (not a fixed sleep) needs these kept.
    join_handles: Arc<Mutex<Option<Vec<std::thread::JoinHandle<()>>>>>,
    /// The model fetches in flight, one per model, shared by every caller of
    /// [`Self::ensure_model`].
    pub(crate) fetches: Arc<crate::supply::Fetches>,
    /// What each model answered and the workload jobs, for [`Self::served`] and [`Self::workloads`].
    observers: Observers,
}

/// The records the dispatcher keeps for an observer as it answers jobs ([`crate::observe`]).
#[derive(Clone, Default)]
struct Observers {
    served: Arc<crate::observe::ServedCounters>,
    workloads: Arc<crate::observe::Workloads>,
}

impl Executor {
    /// Build over a set of resident models + a policy, and start the dispatcher +
    /// one lane thread per device (GPUs + CPU).
    pub fn start(models: Vec<Arc<dyn ResidentModel>>, budgets: crate::budget::Budgets, policy: Policy) -> Executor {
        Executor::start_with_probe(models, budgets, policy, None)
    }

    /// [`Self::start`] with a live **capacity probe**: a closure the dispatcher
    /// calls on its idle tick to re-measure how much of each accelerator is
    /// actually free, returning `(device, free bytes)`.
    ///
    /// Without one, a daemon's budgets are frozen at the figures it started
    /// with. Every byte another process on the same machine takes or releases
    /// is invisible: the scheduler cheerfully places a model onto a card a
    /// neighbour has filled (and aborts inside the driver), and never notices
    /// when that neighbour exits, because nothing in the system produces an
    /// event for a foreign free. The operator's requirement - "a gpu may be
    /// running other jobs that consume vram from time to time ... it should
    /// always recover again once vram becomes available again" - cannot be met
    /// by in-process accounting alone; something has to go and look.
    ///
    /// `crates/cli` supplies the one production implementation (`nvidia-smi`
    /// through `crate::capacity`). `None` keeps the historical frozen-budget
    /// behaviour, which is what every unit test wants.
    pub fn start_with_probe(
        models: Vec<Arc<dyn ResidentModel>>,
        budgets: crate::budget::Budgets,
        policy: Policy,
        capacity: Option<CapacityProbe>,
    ) -> Executor {
        Executor::start_supervised(models, budgets, policy, capacity, None)
    }

    /// [`Self::start_with_probe`] with device health ([`Supervision`]): no
    /// work is placed on a device whose breaker is open, work that only a
    /// quarantined device could ever host is refused once its breaker has
    /// tripped, each quarantined device is probed on its own lane when its
    /// probe is due, and a lane whose group faulted its device (a supervised
    /// worker that wedged or crashed, or an in-process driver call that
    /// exceeded `--gpu-wait-s`) unwinds the claim. `None` is the behaviour of
    /// [`Self::start_with_probe`]: every device is always taken as healthy.
    pub fn start_supervised(
        models: Vec<Arc<dyn ResidentModel>>,
        budgets: crate::budget::Budgets,
        policy: Policy,
        capacity: Option<CapacityProbe>,
        supervision: Option<Supervision>,
    ) -> Executor {
        let manifests: Vec<Manifest> = models.iter().map(|m| m.manifest()).collect();
        let adapters = Arc::new(ServedAdapters::default());
        for m in &models {
            adapters.seed(&m.manifest().model, m.adapter_identity());
        }
        let devices: Vec<Device> = budgets.devices().collect();
        let known: HashMap<String, Arc<dyn ResidentModel>> = models.iter().map(|m| (m.manifest().model, m.clone())).collect();
        let mut mgr = ResidencyManager::new(budgets);
        for m in models {
            crate::log::info(&format!("model registered: {}", m.manifest().model));
            mgr.register(m);
        }
        let stats = Arc::new(Mutex::new(Stats::default()));
        let (tx, rx) = channel::<Msg>();

        // Two lanes per device, one for serving and one for workloads; each returns completions to the dispatcher via
        // `tx`. A workload runs on a thread of its own so that the device it lends while it waits
        // ([`capability::lease`]) can serve on the serving lane meanwhile; `busy` still lets one group compute on a
        // device at a time.
        let mut lanes: HashMap<Device, Sender<LaneMsg>> = HashMap::new();
        let mut workload_lanes: HashMap<Device, Sender<LaneMsg>> = HashMap::new();
        let mut join_handles = Vec::new();
        for d in devices {
            for (name, map) in [("lane", &mut lanes), ("workload-lane", &mut workload_lanes)] {
                let (ltx, lrx) = channel::<LaneMsg>();
                let done = tx.clone();
                let lane_supervision = supervision.clone();
                let h = std::thread::Builder::new()
                    .name(format!("brain-{name}-{d:?}"))
                    .spawn(move || lane_loop(lrx, done, lane_supervision))
                    .expect("spawn lane");
                join_handles.push(h);
                map.insert(d, ltx);
            }
        }

        let manifests = Arc::new(RwLock::new(Arc::new(manifests)));
        let observers = Observers::default();
        let dispatcher = Dispatcher::new(mgr, policy, Lanes { serving: lanes, workloads: workload_lanes }, tx.clone(), stats.clone(), supervision.map(|s| s.health), manifests.clone(), observers.clone());
        let h = std::thread::Builder::new()
            .name("brain-dispatcher".into())
            .spawn(move || dispatch_loop(rx, dispatcher, capacity))
            .expect("spawn dispatcher");
        join_handles.push(h);

        Executor {
            tx,
            manifests,
            adapters,
            models: Arc::new(RwLock::new(known)),
            multi_models: Arc::default(),
            stats,
            join_handles: Arc::new(Mutex::new(Some(join_handles))),
            fetches: Arc::default(),
            observers,
        }
    }

    /// Block until every background thread this `Executor` started (the
    /// dispatcher plus one lane per device) has ACTUALLY finished - not a
    /// fixed sleep, a real join.
    ///
    /// This exists because plain `drop(exec)` starts a teardown cascade
    /// (dispatch thread exits -> its `lanes` map drops -> each lane's
    /// channel closes -> lane thread notices and exits, dropping whatever
    /// `Gpu`/`Instance` it was holding) with no built-in signal for "now
    /// it's actually done" - a caller that tears down a process (or a test)
    /// right after `drop` without waiting can race a lane thread still
    /// mid-teardown on a live Vulkan device, observed as an exit-time
    /// SIGSEGV in this sandbox (`crates/omni/tests/int8_thinker_executor.rs`,
    /// whose own doc has the full investigation).
    ///
    /// Sends [`Msg::Shutdown`] rather than just dropping `self` and waiting
    /// for the dispatcher's `rx.recv()` to error: every lane thread holds
    /// its OWN clone of that same `Msg` channel's sender (`done`, used to
    /// report [`Msg::Done`]/[`Msg::DoneMulti`] back), so dropping only this
    /// `Executor` handle's clone never actually closes the channel on its
    /// own - the dispatcher would then wait forever for a `rx.recv()` error
    /// that can only happen after the lanes exit, and the lanes only exit
    /// once the dispatcher drops their channel on its way out, a real
    /// deadlock (caught in this sandbox: the first version of this method
    /// tried the drop-and-wait shape and hung the whole test binary).
    /// `Shutdown` breaks that cycle by telling the dispatcher to exit
    /// directly, which is what then drops `lanes` and unblocks every lane.
    ///
    /// `join`ing every spawned thread's handle afterward is a real guarantee
    /// (Rust: every one of that thread's stack-local `Drop` calls has
    /// already run by the time `JoinHandle::join` returns), not a heuristic
    /// delay - replaces `int8_thinker_executor.rs`'s old `settle_teardown`
    /// sleep. Idempotent: a second call (or a call on a clone after another
    /// clone already shut down) finds the handles already taken and returns
    /// immediately.
    pub fn shutdown(&self) {
        let _ = self.tx.send(Msg::Shutdown);
        let taken = self.join_handles.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(handles) = taken {
            for h in handles {
                let _ = h.join();
            }
        }
    }

    pub fn submit(&self, job: Job) {
        let _ = self.tx.send(Msg::Submit(Box::new(job)));
    }

    /// Register a model discovered after `start` -- the seam a supplier
    /// (e.g. a just-completed model-store fetch) uses to make a new model
    /// servable without restarting the process. Updates the public
    /// [`manifests`](Self::manifests) snapshot synchronously (so a caller
    /// that just registered a model sees it immediately in a listing), then
    /// hands the model to the dispatcher over the SAME channel `submit`
    /// uses -- FIFO ordering guarantees a `Submit` enqueued after this call
    /// returns sees the registration, so a caller may register-then-submit
    /// with no extra synchronization.
    pub fn register(&self, model: Arc<dyn ResidentModel>) {
        let manifest = model.manifest();
        let manifest_name = manifest.model.clone();
        self.adapters.seed(&manifest.model, model.adapter_identity());
        {
            // Copy-on-write: readers hold cheap Arc snapshots, so a (rare)
            // registration rebuilds the Vec once instead of every reader
            // deep-cloning the whole catalog per call.
            let mut g = self.manifests.write().unwrap();
            let mut v = (**g).clone();
            v.push(manifest);
            *g = Arc::new(v);
        }
        self.models.write().unwrap().insert(manifest_name, model.clone());
        let _ = self.tx.send(Msg::Register(model));
    }

    /// [`Self::register`], but a no-op if `model.manifest().model`'s name is
    /// already registered - atomically: the presence check and the insert
    /// happen under the SAME `manifests` write-lock acquisition, unlike a
    /// caller doing `!exec.manifests().iter().any(...)` then `exec.register()`
    /// as two separate steps (a check-then-act race a supplier's own
    /// single-flight gate does not close: that gate only serializes callers
    /// that overlap IN TIME - a straggler that lands after the leader already
    /// tore its gate down starts a fresh, unguarded episode). Returns `true`
    /// if this call actually registered the model, `false` if it was already
    /// present (in which case `model` is dropped, unused).
    pub fn register_if_absent(&self, model: Arc<dyn ResidentModel>) -> bool {
        let manifest = model.manifest();
        let name = manifest.model.clone();
        {
            let mut g = self.manifests.write().unwrap();
            if g.iter().any(|m| m.model == name) {
                return false;
            }
            let mut v = (**g).clone();
            v.push(manifest);
            *g = Arc::new(v);
            self.adapters.seed(&name, model.adapter_identity());
        }
        self.models.write().unwrap().insert(name, model.clone());
        let _ = self.tx.send(Msg::Register(model));
        true
    }

    /// Withdraw a model registered with [`Self::register`]: it disappears from
    /// [`Self::manifests`] and [`Self::served_adapter`] at once, so no front
    /// end lists it or accepts a new request for it, and is dropped by the
    /// dispatcher once no queued or running job names it. A job submitted
    /// before the call still runs to completion; one submitted after it is
    /// answered "no model". Dropping the model is how it gives back anything
    /// it leased from shared state, so that happens only after its last job.
    ///
    /// Registering the same name again before the drop revives it. An unknown
    /// name is a no-op.
    pub fn unregister(&self, model: &str) {
        {
            let mut g = self.manifests.write().unwrap();
            if g.iter().any(|m| m.model == model) {
                let v: Vec<Manifest> = g.iter().filter(|m| m.model != model).cloned().collect();
                *g = Arc::new(v);
            }
        }
        self.adapters.set(model, None);
        self.models.write().unwrap().remove(model);
        self.multi_models.write().unwrap().remove(model);
        let _ = self.tx.send(Msg::Unregister(model.to_string()));
    }

    /// The sequences the registered single-device models carry at once: each one's
    /// [`ResidentModel::batch_limit`] (1 when it declares none) on each of its
    /// [`ResidentModel::replicas`]. What a transport sizes its edge ceiling from
    /// ([`crate::admission::edge_concurrency`]).
    pub fn decode_slots(&self) -> usize {
        self.models.read().unwrap().values().map(|m| model_slots(m.as_ref())).sum()
    }

    /// The sequences of `model` this server decodes at once now, for any registered model (single- or
    /// multi-device): on each of its replicas, the width its scheduler admits now (the [`ADMITTED_WIDTH`] metric
    /// its built instance last reported, knowledge #610) or, for a replica not built or not reporting, its batch
    /// ([`ResidentModel::batch_limit`], 1 when it declares none). An adapter answers for its base's instances. `None` for
    /// a model not registered.
    ///
    /// [`ADMITTED_WIDTH`]: crate::ADMITTED_WIDTH
    pub fn model_decode_slots(&self, model: &str) -> Option<usize> {
        let m = self.registered(model)?;
        let batch = m.batch_limit().unwrap_or(1).max(1);
        let replicas = m.replicas().max(1);
        let group = m.instance_key(GENERATE_ACTION, &Invocation::new()).model;
        let widths: Vec<usize> = {
            let stats = self.stats.lock().unwrap_or_else(|e| e.into_inner());
            stats
                .metrics
                .iter()
                .filter(|(k, _)| k.model == group)
                .filter_map(|(_, metrics)| metrics.iter().find(|(n, _)| n == crate::ADMITTED_WIDTH).and_then(|(_, v)| v.as_u64()))
                .map(|w| (w as usize).min(batch))
                .take(replicas)
                .collect()
        };
        Some(widths.iter().sum::<usize>() + batch * (replicas - widths.len()))
    }

    /// The registered model `model`, under either registry.
    fn registered(&self, model: &str) -> Option<Arc<dyn ResidentModel>> {
        let single = self.models.read().unwrap().get(model).cloned();
        single.or_else(|| self.multi_models.read().unwrap().get(model).map(|m| m.clone() as Arc<dyn ResidentModel>))
    }

    /// Whether `model` is a workload ([`ResidentModel::transient`]): a job such as a fine-tune that holds a device
    /// while it runs and nothing after, listed with the workload jobs ([`Self::workloads`]) rather than as a served
    /// model.
    pub fn is_workload(&self, model: &str) -> bool {
        self.models.read().unwrap().get(model).is_some_and(|m| m.transient())
    }

    /// The model whose instances serve `model`'s requests ([`ResidentModel::instance_key`] for a generation): the
    /// model itself, or for an adapter served in its base's bank, the base. Models of one slot group share one
    /// instance, its batch and its residency, so a front end counts their load together. `None` for a model not
    /// registered.
    pub fn slot_group(&self, model: &str) -> Option<String> {
        self.registered(model).map(|m| m.instance_key(GENERATE_ACTION, &Invocation::new()).model)
    }

    /// Whether the registered model `model` would accept the job `(action, inv)`
    /// ([`ResidentModel::check_job`]), asked without queueing it: what a front end checks before it accepts a
    /// call, so a request that can never run is refused to its caller at once (HTTP 400, a bus error) instead
    /// of being accepted and failed later. A model that is not registered here (unknown, or multi-device)
    /// accepts, and the caller's own "no model" handling stays the only outcome.
    pub fn check_job(&self, model: &str, action: &str, inv: &Invocation) -> Result<(), String> {
        let found = self.models.read().unwrap().get(model).cloned();
        match found {
            Some(m) => m.check_job(action, inv),
            None => Ok(()),
        }
    }

    /// [`Self::register`]'s multi-device sibling - registers a
    /// [`MultiDeviceResidentModel`] (e.g. a checkpoint layer-sharded across
    /// several GPUs, too large for any one of them alone). Register a model
    /// ONLY this way, never also via [`Self::register`]: a model whose plain
    /// [`ResidentModel::estimate`] reports a zero/placeholder cost (as a
    /// multi-device-only model's does, by necessity - it has no meaningful
    /// single-device footprint) would otherwise be reachable through the
    /// ordinary single-device claim path too, where a zero cost is placed on
    /// the CPU lane and its `activate` - which such a model correctly hard-
    /// errors on, since it can only run via `activate_multi` - fails every
    /// time. Keeping it out of the single-device registry makes that path
    /// structurally unreachable rather than relying on every caller to know
    /// not to take it.
    pub fn register_multi(&self, model: Arc<dyn MultiDeviceResidentModel>) {
        let manifest = model.manifest();
        let name = manifest.model.clone();
        self.adapters.seed(&manifest.model, model.adapter_identity());
        {
            // Copy-on-write -- see `register`'s identical dance and its doc.
            let mut g = self.manifests.write().unwrap();
            let mut v = (**g).clone();
            v.push(manifest);
            *g = Arc::new(v);
        }
        self.multi_models.write().unwrap().insert(name, model.clone());
        let _ = self.tx.send(Msg::RegisterMulti(model));
    }

    /// Demote (drop) a resident multi-device instance, freeing its memory on
    /// every device it occupies. Returns `false` (refuses, evicts nothing)
    /// while a job is actively running against it, or if it isn't resident at
    /// all - see [`crate::manager::ResidencyManager::evict_multi`]'s doc for
    /// why pinned refuses rather than evicting out from under a running lane.
    /// Round-trips through the dispatcher like [`Self::residency`]/
    /// [`Self::in_flight`]; returns `false` if the dispatcher is gone.
    pub fn evict_multi(&self, key: InstanceKey) -> bool {
        let (tx, rx) = channel();
        if self.tx.send(Msg::EvictMulti { key, reply: tx }).is_err() {
            return false;
        }
        rx.recv().unwrap_or(false)
    }

    /// Demote (drop) a resident single-device instance. Returns `false`
    /// (refuses, evicts nothing) while a job is actively running against it,
    /// or if it isn't resident at all - see
    /// [`crate::manager::ResidencyManager::evict`]'s doc. Round-trips
    /// through the dispatcher like [`Self::evict_multi`]; returns `false` if
    /// the dispatcher is gone.
    ///
    /// The self-improve continuous-training hot-swap path (roadmap P4/P5):
    /// a resident LLM served at a fixed model-card id (e.g. `resident_llm::
    /// QwenResident`) whose backing checkpoint/adapter file changes on disk
    /// needs the CURRENTLY resident instance gone so the next claim rebuilds
    /// (`activate`) against the new file - bump whatever the caller uses to
    /// name the new adapter version, then call this. A running request is
    /// never interrupted (pinned refuses); the swap takes effect for the
    /// NEXT request against that key.
    pub fn evict(&self, key: InstanceKey) -> bool {
        let (tx, rx) = channel();
        if self.tx.send(Msg::Evict { key, reply: tx }).is_err() {
            return false;
        }
        rx.recv().unwrap_or(false)
    }

    /// Submit and block for the result (the CLI's synchronous path).
    pub fn run_blocking(&self, model: &str, action: &str, inv: Invocation, on_progress: impl FnMut(Progress) + Send + 'static) -> ActionResult {
        let (rtx, rrx) = channel();
        self.submit(Job::new(model, action, inv).on_progress(on_progress).reply(move |r| {
            let _ = rtx.send(r);
        }));
        rrx.recv().unwrap_or_else(|_| Err("executor worker gone".into()))
    }

    pub fn stats(&self) -> Stats {
        self.stats.lock().unwrap().clone()
    }

    /// A live residency + budget snapshot (which model is Hot on which device, at
    /// what memory cost, plus every device's budget). Round-trips a query through
    /// the dispatcher - the only thread that owns the [`ResidencyManager`] - so it
    /// is always consistent with scheduling. Returns an empty report if the
    /// dispatcher is gone. Mirrors [`stats`](Self::stats).
    /// **What would happen if this job started?** - required memory, where
    /// it already is, which device it would go to, exactly which residents
    /// would be evicted to make room, every device it could run on, and the
    /// bytes that would cross into device memory.
    ///
    /// Round-trips through the dispatcher, the one thread that owns the
    /// manager, so the answer is consistent with the residency it describes
    /// instead of racing it. Reserves nothing: see [`crate::runplan`]'s own
    /// doc on why a plan is a prediction, not a reservation.
    ///
    /// # Errors
    ///
    /// [`crate::PlanError`] when no such model is registered here, or when
    /// the model cannot derive an instance key for these parameters. An
    /// executor that has already shut down reports the same
    /// `UnknownModel` - from the caller's side the model is, in fact, no
    /// longer servable here.
    pub fn plan(&self, model: &str, action: &str, inv: Invocation) -> Result<crate::RunPlan, crate::PlanError> {
        let (tx, rx) = channel();
        let msg = Msg::Plan {
            model: model.to_string(),
            action: action.to_string(),
            inv: Box::new(inv),
            reply: tx,
        };
        let gone = || Err(crate::PlanError::UnknownModel { model: model.to_string() });
        if self.tx.send(msg).is_err() {
            return gone();
        }
        rx.recv().unwrap_or_else(|_| gone())
    }

    pub fn residency(&self) -> crate::ResidencyReport {
        let (tx, rx) = channel();
        if self.tx.send(Msg::Report(tx)).is_err() {
            return crate::ResidencyReport::default();
        }
        rx.recv().unwrap_or_default()
    }

    /// What an observer reads of the server now ([`crate::observe`]): every card's memory as the manager accounts it
    /// (with its workload reservation and whether a workload holds it from serving) and every serving instance's
    /// life (resident, building, warm or evicted, with its last build and eviction). Round-trips through the
    /// dispatcher like [`Self::residency`], so it is consistent with scheduling; empty once the dispatcher is gone.
    pub fn observe(&self) -> crate::observe::Observation {
        let (tx, rx) = channel();
        if self.tx.send(Msg::Observe(tx)).is_err() {
            return crate::observe::Observation::default();
        }
        rx.recv().unwrap_or_default()
    }

    /// What each registered model has answered since the executor started, by the model name its jobs gave: results
    /// with their prompt and completion tokens, cancellations, and errors by failure class. No dispatcher round trip.
    pub fn served(&self) -> HashMap<String, crate::observe::ModelServed> {
        self.observers.served.snapshot()
    }

    /// The workload jobs (fine-tunes and the like) not ended, and the last few that ended, in submit order: their
    /// state, times and the report each job publishes about itself ([`capability::report`]). No dispatcher round
    /// trip.
    pub fn workloads(&self) -> Vec<crate::observe::WorkloadJob> {
        self.observers.workloads.snapshot()
    }

    /// A live list of every job the executor currently holds - queued or running -
    /// each with a stable submit-order `id`, model/action, coarse phase, and elapsed
    /// time since it was enqueued. Round-trips a query through the dispatcher (the
    /// only thread that owns the queue + running set) so it is consistent with
    /// scheduling. Returns an empty vec if the dispatcher is gone. Mirrors
    /// [`residency`](Self::residency).
    pub fn in_flight(&self) -> Vec<InFlightJob> {
        let (tx, rx) = channel();
        if self.tx.send(Msg::InFlight(tx)).is_err() {
            return Vec::new();
        }
        rx.recv().unwrap_or_default()
    }

    /// A snapshot of every currently-registered manifest, in registration
    /// order. An `Arc` snapshot (not a reference) because the underlying set
    /// can grow after `start` via [`register`](Self::register) -- and an Arc
    /// (not an owned Vec) because this used to DEEP-clone the whole catalog
    /// (every `ActionSpec`, param and help string) on every call, on every
    /// HTTP request path that resolves a model id. Registration is
    /// copy-on-write, so this clone is one refcount bump.
    pub fn manifests(&self) -> Arc<Vec<Manifest>> {
        self.manifests.read().unwrap().clone()
    }

    /// Record which adapter is attached to `model` (`None`: none is). Called by
    /// whoever attaches or swaps an adapter, so [`Self::served_adapter`] never
    /// names one that is no longer in front of the model.
    pub fn set_served_adapter(&self, model: &str, adapter: Option<AdapterIdentity>) {
        self.adapters.set(model, adapter);
    }

    /// The adapter currently attached to `model`, when one is known.
    pub fn served_adapter(&self, model: &str) -> Option<AdapterIdentity> {
        self.adapters.get(model)
    }

    /// The base weights `model` serves ([`ResidentModel::weights_identity`]), asked of the registered model now; all
    /// unknown for a model that is not registered.
    pub fn weights_identity(&self, model: &str) -> crate::WeightsIdentity {
        self.registered(model).map(|m| m.weights_identity()).unwrap_or_default()
    }
}

// ---------------------------------------------------------------- dispatcher

/// A live measurement of how much of each accelerator is free RIGHT NOW,
/// including bytes held by processes other than this one. See
/// [`Executor::start_with_probe`].
pub type CapacityProbe = Arc<dyn Fn() -> Vec<(Device, u64)> + Send + Sync>;

/// How often the dispatcher wakes up on its own.
///
/// The loop used to block on `rx.recv()` with no timer at all, so the ONLY
/// thing that ever re-ran scheduling was a message - in practice a job
/// finishing. A group that could not be placed therefore waited for an event
/// that, if the machine was idle, was never going to come; and a card freed by
/// a foreign process produced no message and so no recovery. This tick is what
/// makes "it should always recover again once vram becomes available again"
/// true for causes originating outside this process.
const IDLE_TICK: std::time::Duration = std::time::Duration::from_secs(2);

/// Each device's two lane threads ([`Executor::start_supervised`]).
struct Lanes {
    serving: HashMap<Device, Sender<LaneMsg>>,
    workloads: HashMap<Device, Sender<LaneMsg>>,
}

/// A workload's request for its lent devices back: `grant` is answered once none of them runs anything.
struct Reclaim {
    devices: Vec<Device>,
    grant: Sender<()>,
}

/// The [`capability::lease::Lender`] of a workload's job: lending and reclaiming are messages to the dispatcher,
/// which owns which device runs what.
struct LaneLender {
    dispatcher: Mutex<Sender<Msg>>,
    devices: Vec<Device>,
}

impl capability::lease::Lender for LaneLender {
    fn lend(&self) {
        let _ = self.dispatcher.lock().unwrap_or_else(|e| e.into_inner()).send(Msg::Lend { devices: self.devices.clone() });
    }

    fn reclaim(&self) {
        let (grant, granted) = channel();
        let sent = self.dispatcher.lock().unwrap_or_else(|e| e.into_inner()).send(Msg::Reclaim { devices: self.devices.clone(), grant });
        // A dispatcher that has gone (the executor shut down) grants nothing; the job ends with the server.
        if sent.is_ok() {
            let _ = granted.recv();
        }
    }
}

/// What the dispatcher thread owns: the residency manager, the lanes, and the
/// scheduling state every message and every round acts on. Nothing else
/// touches it, so none of it is locked (except `stats`, which front ends read).
struct Dispatcher {
    mgr: ResidencyManager,
    policy: Policy,
    /// The serving lane of each device (probes run there too).
    lanes: HashMap<Device, Sender<LaneMsg>>,
    /// The workload lane of each device: a workload's group runs there, so its device can serve while it is lent.
    workload_lanes: HashMap<Device, Sender<LaneMsg>>,
    /// Devices a running workload lent while it waits ([`capability::lease`]): not `busy`, so serving may run there;
    /// no other workload may, its lane is the lender's.
    lent: HashSet<Device>,
    /// Workloads asking for their lent devices back, granted once nothing runs on them; until then nothing new
    /// starts there and running serving groups there take no late jobs.
    reclaims: Vec<Reclaim>,
    /// The dispatcher's own inbox, for the threads that drop abandoned instances.
    done: Sender<Msg>,
    stats: Arc<Mutex<Stats>>,
    /// Device health, when the executor runs supervised.
    health: Option<Arc<Health<Device>>>,
    queue: Vec<Pending>,
    /// The groups a lane is running, by instance key.
    groups: Groups,
    /// Devices a lane is occupied on (a group or a probe).
    busy: HashSet<Device>,
    /// What was routed to each replica of the models that run several: the dispatcher's record of their prefix caches.
    replica_routes: ReplicaRoutes,
    /// Devices held for workloads that have waited their guaranteed time ([`crate::contract`]).
    holds: Holds,
    /// Monotonic job-id source; each submitted job gets the next value.
    next_id: u64,
    /// The executor's manifest list, refreshed when a model re-sizes its defaulted plan
    /// ([`ResidencyManager::take_replanned`]): the context it advertises changes with it.
    manifests: Arc<RwLock<Arc<Vec<Manifest>>>>,
    observers: Observers,
}

impl Dispatcher {
    #[allow(clippy::too_many_arguments)]
    fn new(mgr: ResidencyManager, policy: Policy, lanes: Lanes, done: Sender<Msg>, stats: Arc<Mutex<Stats>>, health: Option<Arc<Health<Device>>>, manifests: Arc<RwLock<Arc<Vec<Manifest>>>>, observers: Observers) -> Dispatcher {
        Dispatcher {
            manifests,
            observers,
            mgr,
            policy,
            lanes: lanes.serving,
            workload_lanes: lanes.workloads,
            lent: HashSet::new(),
            reclaims: Vec::new(),
            done,
            stats,
            health,
            queue: Vec::new(),
            groups: HashMap::new(),
            busy: HashSet::new(),
            replica_routes: ReplicaRoutes::default(),
            holds: Holds::default(),
            next_id: 0,
        }
    }

    /// The admission contract's share of a round, before anything is assigned:
    /// answer every job whose queue deadline has passed, in the queue or in a
    /// running group's inbox, and hold devices for each workload that has
    /// waited its guaranteed time (releasing the hold of any that left).
    fn enforce_contract(&mut self, now: Instant) {
        let contract = self.policy.admission;
        let Dispatcher { queue, mgr, stats, groups, holds, health, .. } = self;
        // A job that waited for memory its card holds now says so: the deadline is when it gave up, the shortage is why.
        let refusal = |p: &Pending, holds: &Holds| match contract.decide(&p.waiting(), now, holds) {
            Decision::Refuse(why) => {
                let short = stats.lock().ok().and_then(|s| s.unservable.get(&p.key).cloned());
                Some(match short {
                    Some(short) => format!("{}; it waited for memory: {short}", why.message(&p.model, &p.action)),
                    None => why.message(&p.model, &p.action),
                })
            }
            _ => None,
        };
        let mut expired: Vec<(Pending, String)> = Vec::new();
        let mut i = 0;
        while i < queue.len() {
            match refusal(&queue[i], holds) {
                Some(why) => expired.push((queue.remove(i), why)),
                None => i += 1,
            }
        }
        // A job in an inbox has not been taken by its group: it holds no slot,
        // so it is answered at its deadline like one in the queue. It was
        // counted admitted when it moved in, so it leaves that count again.
        let mut from_inboxes = 0u64;
        for RunningGroup { late, jobs, .. } in groups.values_mut() {
            let Some(late) = late else { continue };
            let mut st = late.inbox.lock();
            let mut j = 0;
            while j < st.jobs.len() {
                match refusal(&st.jobs[j], holds) {
                    Some(why) => {
                        let p = st.jobs.remove(j);
                        jobs.retain(|r| r.id != p.id);
                        from_inboxes += 1;
                        expired.push((p, why));
                    }
                    None => j += 1,
                }
            }
        }
        if !expired.is_empty() {
            if let Ok(mut s) = stats.lock() {
                s.expired += expired.len() as u64;
                s.admitted = s.admitted.saturating_sub(from_inboxes);
                s.queue_depth = queue.len();
            }
            for (p, why) in expired {
                crate::log::warn(&why);
                (p.reply)(Err(why));
            }
        }
        let quarantined: HashSet<Device> = health.as_deref().map(|h| h.quarantined().into_iter().collect()).unwrap_or_default();
        let waiting: Vec<Waiting> = queue.iter().map(Pending::waiting).collect();
        let changes = holds.reconcile(&contract, &waiting, now, |id| {
            queue.iter().find(|p| p.id == id).map(|p| mgr.fit_devices(&p.key, &p.model, &quarantined)).unwrap_or_default()
        });
        for change in changes {
            note_hold(&change, queue);
        }
    }

    /// When the next round must run even if no message arrives: the nearest
    /// queue deadline, or the moment a workload is owed its slot.
    fn next_wake(&self, now: Instant) -> Option<Instant> {
        let mut waiting: Vec<Waiting> = self.queue.iter().map(Pending::waiting).collect();
        for late in self.groups.values().filter_map(|g| g.late.as_ref()) {
            waiting.extend(late.inbox.lock().jobs.iter().map(Pending::waiting));
        }
        self.policy.admission.next_change(&waiting, now)
    }
}

/// Log a hold taken or released, naming the workload it is for.
fn note_hold(change: &HoldChange, queue: &[Pending]) {
    match change {
        HoldChange::Taken { job, devices } => {
            let what = queue.iter().find(|p| p.id == *job).map_or_else(|| format!("job {job}"), |p| format!("{}/{} (job {job})", p.model, p.action));
            let cards: Vec<String> = devices.iter().map(|d| crate::plan::device_name(*d)).collect();
            crate::log::info(&format!("{what} has waited its guaranteed time: serving admission on {} is held for it until it starts", cards.join(", ")));
        }
        HoldChange::Released { job } => crate::log::info(&format!("the devices held for job {job} are released")),
    }
}

fn dispatch_loop(rx: Receiver<Msg>, mut d: Dispatcher, capacity: Option<CapacityProbe>) {
    // Best-effort observability refreshes on a TICK, not per message: rebuilding
    // a fresh HashMap of cloned keys/metrics under the stats lock after EVERY
    // dispatcher round was pure overhead on the scheduling thread (the D-Bus
    // stats stream itself only samples at ~2 Hz).
    const METRICS_REFRESH: std::time::Duration = crate::model::METRICS_PUBLISH_INTERVAL;
    let mut last_metrics: Option<Instant> = None;
    /// How often the machine's real free VRAM is re-measured. Slower than
    /// [`IDLE_TICK`] because the probe is a subprocess, and fast enough that a
    /// neighbouring job's exit is noticed within seconds.
    const CAPACITY_REFRESH: std::time::Duration = std::time::Duration::from_secs(5);
    let mut last_capacity: Option<Instant> = None;

    loop {
        // Block for at least one message; a closed channel (every sender gone,
        // i.e. every Executor handle dropped) is real shutdown, not a panic --
        // stays outside the catch_unwind below so `return` here works normally.
        // A timeout, not a plain block: see `IDLE_TICK`. A tick carries no
        // message - it re-probes capacity and re-runs `assign`, which is
        // exactly what a group stalled on `NoCapacity` needs.
        let mut msgs = Vec::new();
        let now = Instant::now();
        let wait = d.next_wake(now).map_or(IDLE_TICK, |t| t.saturating_duration_since(now).min(IDLE_TICK));
        match rx.recv_timeout(wait) {
            Ok(msg) => msgs.push(msg),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            // A closed channel (every sender gone, i.e. every Executor handle
            // dropped) is real shutdown, not a panic.
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
        }
        while let Ok(msg) = rx.try_recv() {
            msgs.push(msg);
        }
        // Shutdown takes priority over anything else drained alongside it -
        // an executor going away has nothing left to usefully do with a
        // trailing Submit/Report/etc. `return` here drops `lanes` (closing
        // every lane's channel, which is what makes each lane thread notice
        // and exit) - see `Msg::Shutdown`'s doc for why this explicit
        // message, not relying on `rx.recv()` erroring, is the only thing
        // that reliably unblocks this.
        if msgs.iter().any(|m| matches!(m, Msg::Shutdown)) {
            return;
        }
        // EACH message gets its OWN catch_unwind, for the SAME reason
        // `lane_loop` isolates each lane: a dropped `InstanceHandle` (e.g.
        // `ResidencyManager::build_failed` unwinding a failed claim) runs that
        // model's real Drop impl right here, on the dispatcher thread - and a
        // GPU backend whose device was already lost (a real, observed wgpu
        // `Device is lost` fault) can panic again from INSIDE that Drop, deep
        // in a third-party crate this code never calls directly. Without
        // this, that second panic kills the ONE thread that owns the entire
        // `ResidencyManager` and lane routing - every other model on the
        // server stops being scheduled forever, not just the one that hit the
        // fault. `build_failed`/`evict` release the budget and resident-slot
        // bookkeeping BEFORE the risky drop (see their own bodies), so a panic
        // here still leaves `queue`/`mgr`'s accounting consistent even though
        // the triggering message's own tail (e.g. its audit-log line) may not
        // have run. Per-message, not one catch_unwind around the whole batch:
        // an EARLIER message's panic must never stop a LATER already-drained
        // message (e.g. an unrelated model's own Submit) from still being
        // queued this round.
        for msg in msgs {
            if let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                d.on_msg(msg);
            })) {
                eprintln!("[residency] dispatcher: panic processing a message: {} -- continuing", panic_message(p.as_ref()));
            }
        }
        // MUST run even if a message above panicked -- otherwise anything
        // that message's on_msg call had already queued (e.g. a DIFFERENT
        // model's Submit, drained into `msgs` before the panicking one) would
        // never get claimed: nothing else wakes this thread once `rx.recv()`
        // goes back to blocking, since no MORE messages are coming just
        // because scheduling stalled. Own catch_unwind too: `assign`'s
        // eviction fallback can ALSO drop a Hot instance.
        shed_cancelled(&mut d.queue, &d.stats);
        if let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| d.enforce_contract(Instant::now()))) {
            eprintln!("[residency] dispatcher: panic enforcing the admission contract: {} -- continuing", panic_message(p.as_ref()));
        }
        if let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| d.grant_reclaims())) {
            eprintln!("[residency] dispatcher: panic granting a lent device back: {} -- continuing", panic_message(p.as_ref()));
        }
        let reclaiming = d.reclaiming();
        refill_open_groups(&mut d.queue, &mut d.groups, &d.stats, &d.policy.admission, &d.holds, &reclaiming);
        if let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| d.assign())) {
            eprintln!("[residency] dispatcher: panic during assign: {} -- continuing", panic_message(p.as_ref()));
        }
        // After `assign`: a device that is quarantined takes no work, so its
        // lane is idle unless a group claimed before the fault is still
        // winding down there (then it is busy and the probe waits).
        if let Some(health) = &d.health {
            start_probes(health, &d.lanes, &mut d.busy);
        }
        // After `assign`, so a job it just claimed is in its group and a
        // retired model it names is kept until that job's group is done.
        if let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let Dispatcher { mgr, queue, groups, .. } = &mut d;
            mgr.sweep_retired(|model| queue.iter().any(|j| j.model == model) || groups.values().flat_map(|g| &g.jobs).any(|j| j.model == model));
        })) {
            eprintln!("[residency] dispatcher: panic retiring a model: {} -- continuing", panic_message(p.as_ref()));
        }
        // Re-measure the machine on a cadence, never per message: the probe
        // shells out to `nvidia-smi`, and the dispatcher thread is the one
        // thread the whole server's scheduling runs on.
        if let Some(probe) = &capacity {
            if last_capacity.is_none_or(|t: Instant| t.elapsed() >= CAPACITY_REFRESH) {
                let free = probe();
                if let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    d.mgr.refresh_accelerator_capacity(&free);
                })) {
                    eprintln!("[residency] dispatcher: panic refreshing capacity: {} -- continuing", panic_message(p.as_ref()));
                }
                last_capacity = Some(Instant::now());
            }
        }
        if last_metrics.is_none_or(|t| t.elapsed() >= METRICS_REFRESH) {
            // A running group holds its instance: what it last published stands for it.
            let published: HashMap<InstanceKey, Vec<(String, serde_json::Value)>> = d.groups.iter().filter_map(|(k, g)| g.late.as_ref()?.inbox.lock().published.clone().map(|m| (k.clone(), m))).collect();
            let metrics = d.mgr.all_metrics(&published);
            let serving_held = d.serving_held();
            if let Ok(mut s) = d.stats.lock() {
                s.metrics = metrics;
                s.serving_held = serving_held;
                s.load = instance_loads(&d.queue, &d.groups);
            }
            last_metrics = Some(Instant::now());
        }
    }
}

impl Dispatcher {
    /// Whether every device this server computes models on runs a workload that has not lent it
    /// ([`Stats::serving_held`]). A server with no such device is never held.
    fn serving_held(&self) -> bool {
        let budgets = self.mgr.budgets();
        let mut computing = budgets.devices().filter(|&d| d != Device::Cpu || budgets.cpu_computes()).peekable();
        let held = held_for_workloads(&self.groups, &self.lent);
        computing.peek().is_some() && computing.all(|d| held.contains(&d))
    }

    /// Apply one message to the dispatcher's state.
    fn on_msg(&mut self, msg: Msg) {
        let Dispatcher { queue, mgr, policy, groups, busy, stats, replica_routes, next_id, done, lent, reclaims, observers, .. } = self;
        match msg {
            Msg::Submit(mut job) => match mgr.instance_key_for(&job.model, &job.action, &job.inv) {
                Some(key) => {
                    // Every answer to a job for a registered model is counted for an observer, a refusal at the door
                    // too (an unknown model's is not: its name is the caller's, unbounded).
                    let (served, model, cancel, reply) = (observers.served.clone(), job.model.clone(), job.inv.cancel.clone(), job.reply);
                    job.reply = Box::new(move |result| {
                        served.count(&model, &result, cancel.is_cancelled());
                        reply(result)
                    });
                    if let Err(refusal) = mgr.check_job(&job.model, &job.action, &job.inv) {
                        (job.reply)(Err(refusal));
                        return;
                    }
                    mgr.stamp(&job.model, &mut job.inv);
                    let key = replica_routes.route(mgr, &job.model, &job.inv, key, queue, groups);
                    let id = *next_id;
                    *next_id += 1;
                    if mgr.is_transient(&job.model) {
                        watch_workload(&observers.workloads, id, &mut job);
                    }
                    let enqueued = Instant::now();
                    let (deadline, deadline_source) = policy.admission.deadline(enqueued, job.deadline);
                    let class = if mgr.is_transient(&job.model) { Class::Workload } else { Class::Serving };
                    queue.push(Pending {
                        id,
                        model: job.model,
                        action: job.action,
                        inv: job.inv,
                        key,
                        enqueued,
                        on_progress: job.on_progress,
                        reply: job.reply,
                        on_admit: job.on_admit,
                        screened: false,
                        deadline,
                        deadline_source,
                        class,
                    });
                    let mut s = stats.lock().unwrap();
                    s.queue_peak = s.queue_peak.max(queue.len());
                    s.queue_depth = queue.len();
                }
                None => (job.reply)(Err(format!("no model '{}'", job.model))),
            },
            Msg::Register(model) => {
                crate::log::info(&format!("model registered: {}", model.manifest().model));
                mgr.register(model);
            }
            Msg::Unregister(model) => {
                crate::log::info(&format!("model unregistered: {model}"));
                mgr.retire(&model);
            }
            Msg::RegisterMulti(model) => {
                crate::log::info(&format!("model registered (multi-device): {}", model.manifest().model));
                mgr.register_multi(model);
            }
            Msg::Built { key, handle } => {
                // `mgr.adopt` itself logs "built {key}" (via `ResidencyManager::event`).
                mgr.adopt(&key, handle);
                // Deferred activate()/promote() finished -- this group is no longer
                // "building" (see InFlightJob::phase's doc), even though it may keep
                // running for a while yet.
                if let Some(group) = groups.get_mut(&key) {
                    group.building = false;
                }
            }
            Msg::BuiltMulti { key, handle } => {
                // `mgr.adopt_multi` itself logs "built {key} (multi-device)".
                mgr.adopt_multi(&key, handle);
                // See Msg::Built's identical building-flip, above.
                if let Some(group) = groups.get_mut(&key) {
                    group.building = false;
                }
            }
            Msg::Plan { model, action, inv, reply } => {
                let _ = reply.send(mgr.plan(&model, &action, &inv));
            }
            Msg::Report(tx) => {
                let _ = tx.send(mgr.report());
            }
            Msg::Observe(tx) => {
                let held = held_for_workloads(groups, lent);
                let _ = tx.send(crate::observe::Observation { cards: mgr.cards(&held), lives: mgr.lives() });
            }
            Msg::InFlight(tx) => {
                let now = Instant::now();
                let mut jobs: Vec<InFlightJob> = Vec::with_capacity(queue.len() + groups.values().map(|g| g.jobs.len()).sum::<usize>());
                for p in queue.iter() {
                    jobs.push(InFlightJob {
                        id: p.id,
                        model: p.model.clone(),
                        action: p.action.clone(),
                        phase: "queued".to_string(),
                        since_ms: now.saturating_duration_since(p.enqueued).as_millis() as u64,
                    });
                }
                for group in groups.values() {
                    for r in &group.jobs {
                        jobs.push(InFlightJob {
                            id: r.id,
                            model: r.model.clone(),
                            action: r.action.clone(),
                            phase: if group.building { "building" } else { "running" }.to_string(),
                            since_ms: now.saturating_duration_since(r.enqueued).as_millis() as u64,
                        });
                    }
                }
                jobs.sort_by_key(|j| j.id); // stable, submit-order
                let _ = tx.send(jobs);
            }
            Msg::Done { key, device, batch, failed } => {
                // Free the dispatcher's OWN bookkeeping (`busy`/`running`) BEFORE
                // the `mgr` call below: `release` can still drop an instance
                // here (a transient model's), and a drop can panic a SECOND time
                // (a lost GPU device's backend panicking again from inside its
                // own Drop - see dispatch_loop's per-message catch_unwind). If
                // that panic cut this handler off here instead, `device` would
                // stay marked busy FOREVER (nothing else ever clears it),
                // silently wedging every future claim on it - not a hang in this
                // one model, a dead device. A failed group's instance, the one
                // most likely to panic or block in its teardown, is never
                // dropped on this thread (`drop_elsewhere`).
                groups.remove(&key);
                busy.remove(&device);
                if failed {
                    crate::log::warn(&format!("model activation/run failed: {key} on {device:?}"));
                    // Unwind the slot; the instance, which faulted or
                    // panicked, is dropped elsewhere and its budget comes
                    // back with `Msg::Dropped`. Jobs already failed.
                    if let Some(abandoned) = mgr.unwind_failed(&key) {
                        drop_elsewhere(abandoned, done);
                    }
                } else {
                    mgr.release(&key);
                }
                let mut s = stats.lock().unwrap();
                s.batches += 1;
                s.jobs += batch as u64;
                s.max_batch = s.max_batch.max(batch);
                s.builds = mgr.builds;
                s.evictions = mgr.evictions;
                s.resident = mgr.resident_count();
            }
            Msg::DoneMulti { key, devices, batch, failed } => {
                // See `Msg::Done`'s identical reordering + doc, above.
                groups.remove(&key);
                for &d in &devices {
                    busy.remove(&d);
                }
                if failed {
                    crate::log::warn(&format!("model activation/run failed (multi-device): {key} on {devices:?}"));
                    // As for `Msg::Done`, on EVERY device the group held.
                    if let Some(abandoned) = mgr.unwind_failed_multi(&key) {
                        drop_elsewhere(abandoned, done);
                    }
                } else {
                    mgr.release_multi(&key);
                }
                let mut s = stats.lock().unwrap();
                s.batches += 1;
                s.jobs += batch as u64;
                s.max_batch = s.max_batch.max(batch);
                s.builds = mgr.builds;
                s.evictions = mgr.evictions;
                s.resident = mgr.resident_count();
                s.resident_multi = mgr.resident_multi_count();
            }
            Msg::Probed { device } => {
                busy.remove(&device);
            }
            Msg::Lend { devices } => {
                for device in devices {
                    if busy.remove(&device) {
                        lent.insert(device);
                    }
                }
            }
            Msg::Reclaim { devices, grant } => reclaims.push(Reclaim { devices, grant }),
            Msg::Dropped { key, charges } => {
                mgr.release_abandoned(&key, &charges);
            }
            Msg::EvictMulti { key, reply } => {
                let ok = mgr.evict_multi(&key);
                if let Ok(mut s) = stats.lock() {
                    s.evictions = mgr.evictions;
                    s.resident_multi = mgr.resident_multi_count();
                }
                let _ = reply.send(ok);
            }
            Msg::Evict { key, reply } => {
                let ok = mgr.evict(&key);
                if let Ok(mut s) = stats.lock() {
                    s.evictions = mgr.evictions;
                    s.resident = mgr.resident_count();
                }
                let _ = reply.send(ok);
            }
            // Unreachable: dispatch_loop checks the drained batch for this
            // variant and returns before ever calling on_msg - see
            // Msg::Shutdown's doc. Still matched (not `_`) so a future Msg
            // variant added here fails exhaustiveness instead of silently
            // falling through the wildcard.
            Msg::Shutdown => {}
        }
    }
}

/// Jobs queued and running per instance key.
fn instance_loads(queue: &[Pending], groups: &Groups) -> HashMap<InstanceKey, InstanceLoad> {
    let mut loads: HashMap<InstanceKey, InstanceLoad> = HashMap::new();
    for p in queue {
        loads.entry(p.key.clone()).or_default().queued += 1;
    }
    for (key, group) in groups.iter().filter(|(_, g)| !g.jobs.is_empty()) {
        loads.entry(key.clone()).or_default().running += group.jobs.len();
    }
    loads
}

/// The devices running workload groups hold from serving: all of theirs not lent ([`Stats::serving_held`]).
fn held_for_workloads(groups: &Groups, lent: &HashSet<Device>) -> HashSet<Device> {
    groups.values().filter(|g| g.workload).flat_map(|g| &g.devices).filter(|d| !lent.contains(d)).copied().collect()
}

/// The record the dispatcher keeps to route a job to one replica of a model that runs several: what it routed to each, by
/// the model's base instance key (a base model and its adapters share one set of instances, so one record).
#[derive(Default)]
struct ReplicaRoutes {
    directories: HashMap<InstanceKey, Vec<PrefixDirectory>>,
}

impl ReplicaRoutes {
    /// The instance key `key`'s job runs on. A model with one replica keeps `key`. A model that declares no routing
    /// ([`ResidentModel::replica_routing`]) gets its jobs spread by load ([`least_loaded_replica`]); one that does fills
    /// its replicas in turn and follows its prefix caches ([`choose_replica`]).
    fn route(&mut self, mgr: &ResidencyManager, model: &str, inv: &Invocation, key: InstanceKey, queue: &[Pending], groups: &Groups) -> InstanceKey {
        let replicas = mgr.replicas(model);
        if replicas <= 1 {
            return key;
        }
        let base = key.base();
        let loads = instance_loads(queue, groups);
        let load_of = |k: &InstanceKey| loads.get(k).map_or(0, |l| l.queued + l.running);
        let Some(routing) = mgr.replica_routing(model) else {
            return least_loaded_replica(replicas, key, &load_of, &|k| mgr.replica_can_run(k, model));
        };
        let chain = mgr.prefix_chain(model, inv);
        let directories = self.directories.entry(base.clone()).or_insert_with(|| (0..replicas).map(|_| PrefixDirectory::new(routing.cached_prompts)).collect());
        let views: Vec<ReplicaView> = (0..replicas)
            .map(|i| {
                let k = base.replica(i);
                let load = load_of(&k);
                let active = load > 0 || mgr.is_resident(&k);
                // A replica that is not built holds no cache: whatever was routed to it before is gone with it.
                if !active {
                    directories[i].clear();
                }
                ReplicaView { load, slots: routing.slots, queued: 0, kv_free: None, active, can_run: mgr.replica_can_run(&k, model), matched: directories[i].matched(&chain) }
            })
            .collect();
        let chosen = choose_replica(&views, RequestSize { prompt: chain.units(), output: 0 });
        directories[chosen].record(&chain);
        base.replica(chosen)
    }
}

/// The replica of a build with the fewest jobs queued or running (the lowest index on a tie): a model
/// that can run `replicas` instances at once gets its jobs spread over them, so spare capacity is used
/// without the model, or the caller, choosing.
///
/// Only replicas that can run now are candidates (`can_run`): one whose card is held by another process is routed around until the capacity
/// probe sees the card free, and a model with no replica that can run takes them all (its jobs then fail with the budget's reason).
fn least_loaded_replica(replicas: usize, key: InstanceKey, load: &dyn Fn(&InstanceKey) -> usize, can_run: &dyn Fn(&InstanceKey) -> bool) -> InstanceKey {
    let base = key.base();
    let all: Vec<InstanceKey> = (0..replicas).map(|i| base.replica(i)).collect();
    let live: Vec<InstanceKey> = all.iter().filter(|k| can_run(k)).cloned().collect();
    let candidates = if live.is_empty() { all } else { live };
    candidates.into_iter().min_by_key(|k| load(k)).unwrap_or(base)
}

/// Record (`Some(reason)`) or clear (`None`) that `key` cannot be served, logging only
/// the transitions so a model that stays unservable is announced once, not on every
/// request that it fails.
/// Record the workload job `id` for an observer: its invocation carries an armed report the job publishes to, its
/// admission and its answer are recorded.
fn watch_workload(workloads: &Arc<crate::observe::Workloads>, id: u64, job: &mut Job) {
    if !job.inv.report.is_armed() {
        job.inv.report = capability::report::JobReport::armed();
    }
    workloads.submitted(id, &job.model, &job.action, job.inv.report.clone());
    let (admitted, admit) = (workloads.clone(), job.on_admit.take());
    job.on_admit = Some(Box::new(move || {
        admitted.started(id);
        if let Some(admit) = admit {
            admit();
        }
    }));
    let (ended, cancel, reply) = (workloads.clone(), job.inv.cancel.clone(), std::mem::replace(&mut job.reply, Box::new(|_| {})));
    job.reply = Box::new(move |result| {
        ended.ended(id, &result, cancel.is_cancelled());
        reply(result)
    });
}

fn note_unservable(stats: &Arc<Mutex<Stats>>, key: &InstanceKey, reason: Option<&str>) {
    let Ok(mut s) = stats.lock() else { return };
    match reason {
        Some(why) => {
            if s.unservable.insert(key.clone(), why.to_string()).as_deref() != Some(why) {
                eprintln!("[residency] UNSERVABLE {key}: {why}");
            }
        }
        None => {
            if s.unservable.remove(key).is_some() {
                eprintln!("[residency] {key} is servable again");
            }
        }
    }
}

impl Dispatcher {
    /// Give each workload asking for its lent devices back the ones nothing runs on any more: they are busy again,
    /// its own. Runs before [`Self::assign`], so a device a reclaim waits for goes to the workload, not to new work.
    fn grant_reclaims(&mut self) {
        let Dispatcher { busy, lent, reclaims, .. } = self;
        reclaims.retain(|reclaim| {
            if reclaim.devices.iter().any(|d| busy.contains(d)) {
                return true;
            }
            for &d in &reclaim.devices {
                lent.remove(&d);
                busy.insert(d);
            }
            let _ = reclaim.grant.send(());
            false
        });
    }

    /// The devices a workload asks back and has not got yet.
    fn reclaiming(&self) -> HashSet<Device> {
        self.reclaims.iter().flat_map(|r| r.devices.iter().copied()).collect()
    }

    /// Assign as many runnable groups as there are free device lanes.
    fn assign(&mut self) {
        let reclaiming = self.reclaiming();
        let Dispatcher { queue, mgr, policy, lanes, workload_lanes, lent, done, groups, busy, stats, health: supervised, holds, manifests, .. } = self;
        let health = supervised.as_deref();
        let contract = policy.admission;
        // Quarantined devices are excluded exactly like busy ones, so a group is
        // placed on a healthy device when one can take it; what no healthy device
        // could ever take is refused once the quarantine is a long one.
        let quarantined: HashSet<Device> = health.map(|h| h.quarantined().into_iter().collect()).unwrap_or_default();
        if let Some(h) = health.filter(|_| !quarantined.is_empty()) {
            move_off_quarantined(queue, mgr, groups, &quarantined, h, done);
            refuse_quarantined(queue, mgr, groups, &quarantined, h);
        }
        // Groups whose claim came back `NoCapacity` THIS round. They are skipped
        // for the rest of it, and reconsidered on the next one (a lane finishing,
        // or the dispatcher's own idle tick).
        //
        // This used to `break` out of the entire assign loop instead, which meant
        // one group that could not be placed stopped every OTHER group from being
        // assigned - including ones on completely idle lanes, and including
        // stateless CPU models that needed no card at all. `choose_next`
        // force-picks the oldest overdue group, so the same group was picked
        // again on the next round, and the next: the head of the queue blocked
        // the whole server for as long as it was unplaceable.
        let mut stalled: HashSet<InstanceKey> = HashSet::new();
        loop {
            // Groups whose key is not already running AND that can be placed on some
            // non-busy device (the scheduler policy then picks among them).
            let now = Instant::now();
            // A device a workload asks back takes nothing new.
            let exclude: HashSet<Device> = busy.iter().chain(&quarantined).chain(&reclaiming).copied().collect();
            let rows = group_rows(queue, now, groups);
            // The contract's word on each group: where it may be claimed (a
            // serving group avoids the devices held for a workload), or not at
            // all this round (a deadline that passed since the round began is
            // answered at the next one, which is due at once).
            // A lent device runs serving only: its workload lane is the lender's.
            let excludes: Vec<Option<HashSet<Device>>> = rows
                .iter()
                .map(|r| {
                    let exclude: HashSet<Device> = match mgr.is_transient(&r.model) {
                        true => exclude.iter().chain(lent.iter()).copied().collect(),
                        false => exclude.clone(),
                    };
                    match contract.decide(&r.oldest, now, holds) {
                        Decision::Admit => Some(exclude),
                        Decision::Elsewhere { avoid } => Some(exclude.into_iter().chain(avoid).collect()),
                        Decision::Shrink | Decision::Refuse(_) => None,
                    }
                })
                .collect();
            // Multi-device groups need `placeable_multi` (checks EVERY named device),
            // never plain `placeable` - a model registered ONLY via `register_multi`
            // is never in `self.models` at all, so `placeable` would always return
            // `false` for it and its jobs would sit in the queue forever, silently.
            let placeable: Vec<Group> = rows
                .iter()
                .zip(&excludes)
                .filter(|(r, _)| !stalled.contains(&r.key))
                .filter_map(|(r, ex)| ex.as_ref().map(|ex| (r, ex)))
                .filter(|(r, ex)| match (mgr.is_multi(&r.model), mgr.spans_cards(&r.key, &r.model)) {
                    (true, _) => mgr.placeable_multi(&r.key, &r.model, ex),
                    (false, true) => mgr.placeable_cards(&r.key, &r.model, ex),
                    (false, false) => mgr.placeable(&r.key, &r.model, ex),
                })
                .map(|(r, _)| r.summary.clone())
                .collect();
            let (gid, batch) = match choose_next(&placeable, policy) {
                Some(x) => x,
                None => break, // nothing runnable right now
            };
            // choose_next returns the group's `id` FIELD - which group_rows numbered
            // as its index into `rows` - never an index into the filtered
            // `placeable` slice. (Indexing `placeable[gid]` here panicked the
            // dispatcher with index-out-of-bounds the moment any group was filtered
            // out as unplaceable, killing scheduling for the whole server.)
            let chosen = gid; // == the row index in `rows`
            let (key, model, action) = (rows[chosen].key.clone(), rows[chosen].model.clone(), rows[chosen].action.clone());
            let exclude = excludes[chosen].clone().unwrap_or(exclude);
            // A model that batches wider than the policy's default says so; give
            // it everything queued up to its own limit.
            let batch = match mgr.batch_limit(&model) {
                Some(limit) => rows[chosen].summary.size.min(limit.max(1)),
                None => batch,
            };

            // Claim (promote/evict, pin) on non-busy device(s). Multi-device models
            // (registered via `register_multi`, never also via `register` - see
            // `Executor::register_multi`'s doc) go through `claim_multi` instead of
            // `claim`; both `ClaimError` variants mean the same thing either way, so
            // the handling below is shared.
            let first = queue.iter().find(|p| p.key == key && p.action == action).map(|p| p.inv.clone());
            let inv = match first {
                Some(i) => i,
                None => break,
            };
            // A workload on several cards ([`ResidentModel::cards`]) runs as a multi-device group on the cards the
            // manager chose.
            let claim_result = if mgr.is_multi(&model) {
                mgr.claim_multi(&model, &action, &inv, key.replica_index(), &exclude).map(|(w, d, k)| (ClaimOutcome::Multi(w, d), k))
            } else if mgr.spans_cards(&key, &model) {
                mgr.claim_cards(&model, &action, &inv, key.replica_index(), &exclude).map(|(w, d, k)| (ClaimOutcome::Multi(w, d), k))
            } else {
                mgr.claim(&model, &action, &inv, key.replica_index(), &exclude).map(|(w, d, k)| (ClaimOutcome::Single(w, d), k))
            };
            if !mgr.take_replanned().is_empty() {
                // A re-sized plan changes what the model advertises (its context): every listing is answered anew,
                // the adapters that restate the model's manifest included.
                let mut listed = manifests.write().unwrap_or_else(|e| e.into_inner());
                let fresh: Vec<Manifest> = listed.iter().map(|m| mgr.manifest_of(&m.model).unwrap_or_else(|| m.clone())).collect();
                *listed = Arc::new(fresh);
            }
            let (outcome, ckey) = match claim_result {
                Ok(x) => {
                    note_unservable(stats, &key, None);
                    x
                }
                Err(ClaimError::NoCapacity(_)) => {
                    // Transient: wait for a lane to free a device. Skip THIS group
                    // for the rest of the round and keep assigning the others.
                    stalled.insert(key.clone());
                    continue;
                }
                Err(ClaimError::Starved(e)) => {
                    // The card could hold it but its memory is held now (another process, memory not yet returned):
                    // also transient. The jobs wait, answered by their deadline at the latest and with this reason
                    // (`enforce_contract`); the model is listed unservable meanwhile, so a router sends its requests
                    // elsewhere, and every capacity measurement retries it.
                    note_unservable(stats, &key, Some(&e));
                    stalled.insert(key.clone());
                    continue;
                }
                Err(refused @ (ClaimError::TooLarge(_) | ClaimError::Activate(_))) => {
                    let too_large = matches!(refused, ClaimError::TooLarge(_));
                    let e = refused.to_string();
                    if too_large {
                        note_unservable(stats, &key, Some(&e));
                    }
                    // Both permanent for this group: FAIL its queued jobs now and
                    // keep scheduling the others. (The old code broke out of the
                    // whole round here - the jobs waited forever and every other
                    // group starved behind them.) TooLarge specifically will
                    // never resolve itself by waiting (no eviction, however
                    // aggressive, could ever make room), so it must not be
                    // treated as `NoCapacity`'s "wait for a lane to free a device".
                    let msg = format!("{model}/{action}: {e}");
                    let msg = match too_large {
                        // A size refusal names the model and sizes only: a client can act on it (a smaller model, a freer card), so
                        // it carries a class a transport shows instead of its generic refusal.
                        true => format!("{model}/{action}: {}", capability::failure::tag(capability::failure::FailureClass::FailedToLoad, &e)),
                        false => msg,
                    };
                    let mut i = 0;
                    while i < queue.len() {
                        if queue[i].key == key && queue[i].action == action {
                            let p = queue.remove(i);
                            holds.release(p.id);
                            (p.reply)(Err(msg.clone()));
                        } else {
                            i += 1;
                        }
                    }
                    continue;
                }
            };

            // The HOME lane a multi-device group runs its ONE lane loop on: the
            // first device `estimate_multi` named (`pick_devices` preserves
            // declaration order). `busy` still gets every device the group
            // occupies below - the home lane only decides which thread runs
            // `run_group`, not which devices are considered occupied.
            let home: Device = match &outcome {
                ClaimOutcome::Single(_, device) => *device,
                ClaimOutcome::Multi(_, devices) => devices[0],
            };
            // Structurally shouldn't happen (`pick_device`/`pick_devices` only ever
            // name budgeted devices, and `Executor::start` spawns one lane per
            // budgeted device) - but a missing lane must fail this group's jobs
            // cleanly, never panic the one thread every model depends on.
            let workload = mgr.is_transient(&model);
            let lane = if workload { &*workload_lanes } else { &*lanes };
            if !lane.contains_key(&home) {
                match outcome {
                    // A hot instance just ends its claim; a build or a promotion that
                    // will never run is unwound (the warm instance goes with it).
                    ClaimOutcome::Single(Claimed::Hot(_), _) => mgr.release(&ckey),
                    ClaimOutcome::Single(Claimed::Build(_) | Claimed::Promote(_), _) => mgr.build_failed(&ckey),
                    ClaimOutcome::Multi(ClaimedMulti::Hot(_), _) => mgr.release_multi(&ckey),
                    ClaimOutcome::Multi(ClaimedMulti::Build(_) | ClaimedMulti::Cards(_), _) => mgr.build_failed_multi(&ckey),
                }
                let msg = format!("{model}/{action}: no lane for device {home:?}");
                let mut i = 0;
                while i < queue.len() {
                    if queue[i].key == key && queue[i].action == action {
                        let p = queue.remove(i);
                        holds.release(p.id);
                        (p.reply)(Err(msg.clone()));
                    } else {
                        i += 1;
                    }
                }
                continue;
            }

            let group_devices: Vec<Device> = match &outcome {
                ClaimOutcome::Single(_, device) => vec![*device],
                ClaimOutcome::Multi(_, devices) => devices.clone(),
            };
            let target = match outcome {
                ClaimOutcome::Single(work, device) => {
                    busy.insert(device);
                    RunTarget::Single { work, device }
                }
                ClaimOutcome::Multi(work, devices) => {
                    for &d in &devices {
                        busy.insert(d);
                    }
                    RunTarget::Multi { work, devices }
                }
            };

            // Pull the group's oldest `batch` jobs.
            let mut idxs: Vec<usize> = queue.iter().enumerate().filter(|(_, p)| p.key == ckey && p.action == action).map(|(i, _)| i).collect();
            idxs.sort_by_key(|&i| queue[i].enqueued);
            // A group starts empty-handed, so the first jobs are the fair choice among its callers' oldest.
            let first = Shares::default().pick(idxs.iter().map(|&i| (queue[i].inv.scope.as_str(), token_budget(&queue[i].inv))), batch);
            let mut idxs: Vec<usize> = first.into_iter().map(|at| idxs[at]).collect();
            let order: Vec<usize> = idxs.clone();
            idxs.sort_unstable_by(|a, b| b.cmp(a));
            let mut taken: HashMap<usize, Pending> = idxs.into_iter().map(|i| (i, queue.remove(i))).collect();
            let mut jobs: Vec<Pending> = order.into_iter().filter_map(|i| taken.remove(&i)).collect();

            // The group is now CLAIMED onto a lane - work is about to start. Fire each
            // job's admission signal exactly once (an HTTP layer gates streaming on it).
            // A workload that held devices holds its slot now: the hold ends.
            // A workload's jobs may lend the group's devices while they wait.
            let lender: Option<Arc<dyn capability::lease::Lender>> = workload.then(|| Arc::new(LaneLender { dispatcher: Mutex::new(done.clone()), devices: group_devices.clone() }) as Arc<dyn capability::lease::Lender>);
            for j in jobs.iter_mut() {
                if let Some(lender) = &lender {
                    j.inv.lease = capability::lease::DeviceLease::armed(Arc::clone(lender));
                }
                if holds.release(j.id) {
                    note_hold(&HoldChange::Released { job: j.id }, &[]);
                }
                if let Some(f) = j.on_admit.take() {
                    f();
                }
            }

            // The group keeps these jobs so the in-flight query keeps reporting them
            // (they've left `queue`) until its `Done`. `building` starts true for
            // anything but an already-hot handle -- a deferred Build/Promote
            // (single-device) or Build (multi-device) still has to run
            // activate()/promote()/activate_multi() on the lane before Msg::Built/
            // BuiltMulti flips it to false (see on_msg's Msg::Built/BuiltMulti arms).
            let building = !matches!(target, RunTarget::Single { work: Claimed::Hot(_), .. } | RunTarget::Multi { work: ClaimedMulti::Hot(_), .. });
            if building {
                let cards = match &target {
                    RunTarget::Single { device, .. } => format!("{device:?}"),
                    RunTarget::Multi { devices, .. } => devices.iter().map(|d| format!("{d:?}")).collect::<Vec<_>>().join("+"),
                };
                crate::log::info(&format!("model activating: {ckey} on {cards}"));
            }
            let running_jobs: Vec<RunningJob> = jobs.iter().map(RunningJob::of).collect();

            // Sync residency counters immediately - a claim may have built/evicted, and
            // that must be visible before the lane's Done (which lags the actual run).
            if let Ok(mut s) = stats.lock() {
                s.builds = mgr.builds;
                s.evictions = mgr.evictions;
                s.resident = mgr.resident_count();
                s.resident_multi = mgr.resident_multi_count();
                s.max_parallel = s.max_parallel.max(busy.len());
                s.admitted += jobs.len() as u64;
                s.queue_depth = queue.len();
            }
            // A model that declared a batch limit takes late jobs into this group
            // up to that limit (an instance that cannot admit them mid-run closes
            // the inbox at once and the lane runs whatever slipped in).
            let limit = mgr.batch_limit(&model);
            let inbox = Inbox::new(limit.is_some(), limit.map_or(0, |l| l.saturating_sub(jobs.len())), supervised.as_ref(), &group_devices);
            let late = limit.is_some().then(|| LateJoins { action: action.clone(), inbox: inbox.clone() });
            groups.insert(ckey.clone(), RunningGroup { devices: group_devices, building, workload, late, jobs: running_jobs });
            // Hand to the home lane (which builds the instance first when cold).
            let _ = lane[&home].send(LaneMsg::Run(RunReq { target, action, jobs, key: ckey, inbox }));
        }
    }
}

/// Abandon the idle residents that queued jobs need on a device whose breaker
/// tripped, when a healthy device could hold them: the claim that follows
/// builds a fresh instance there. Before a trip the restart probe is due at
/// once, so such jobs wait the moment it takes instead of paying a rebuild.
/// The old instance is dropped off this thread ([`drop_elsewhere`]): its
/// teardown goes through the driver that stopped answering.
fn move_off_quarantined(queue: &[Pending], mgr: &mut ResidencyManager, running: &Groups, quarantined: &HashSet<Device>, health: &Health<Device>, done: &Sender<Msg>) {
    let mut seen: HashSet<&InstanceKey> = HashSet::new();
    for p in queue {
        if running.contains_key(&p.key) || !seen.insert(&p.key) {
            continue;
        }
        let Some(device) = mgr.resident_device(&p.key) else { continue };
        if !quarantined.contains(&device) || !health.status(&device).tripped || !mgr.fits_outside(&p.key, &p.model, quarantined) {
            continue;
        }
        crate::log::warn(&format!("moving {} off quarantined {device:?}: its instance is abandoned and rebuilt on a healthy device", p.key));
        if let Some(abandoned) = mgr.abandon_resident(&p.key) {
            drop_elsewhere(abandoned, done);
        }
    }
}

/// Drop an abandoned instance on a thread of its own, then report the drop
/// so its memory is given back. A teardown that wedges in its driver holds
/// only that thread (and keeps the memory charged), never the dispatcher; a
/// panicking one is caught and still reported.
fn drop_elsewhere(abandoned: Abandoned, done: &Sender<Msg>) {
    let Abandoned { key, charges, instance } = abandoned;
    let report = (key.clone(), charges.clone());
    let sender = done.clone();
    let spawned = std::thread::Builder::new().name("brain-drop".into()).spawn(move || {
        if let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(instance))) {
            eprintln!("[residency] panic while dropping abandoned {key}: {}", panic_message(p.as_ref()));
        }
        let _ = sender.send(Msg::Dropped { key, charges });
    });
    // Without a thread the closure, and the instance with it, was dropped by
    // the failed spawn itself; its memory is free now.
    if let Err(e) = spawned {
        let (key, charges) = report;
        eprintln!("[residency] could not start a thread to drop {key} ({e}); dropped it in place");
        let _ = done.send(Msg::Dropped { key, charges });
    }
}

/// Fail the queued jobs that only a quarantined device could run, once that
/// quarantine is a long one (its breaker tripped). Before a trip the restart
/// probe is due at once, so such jobs wait the moment it takes instead. A job
/// whose instance is still resident on a quarantined device (no healthy one
/// could hold it, so [`move_off_quarantined`] kept it) needs that device. A multi-device
/// model has one placement (the devices it is built across), so its jobs are
/// refused once any device of it is quarantined with a tripped breaker.
fn refuse_quarantined(queue: &mut Vec<Pending>, mgr: &ResidencyManager, running: &Groups, quarantined: &HashSet<Device>, health: &Health<Device>) {
    let tripped = |d: &Device| health.status(d).tripped;
    let mut refused: HashSet<InstanceKey> = HashSet::new();
    for p in queue.iter() {
        if running.contains_key(&p.key) || refused.contains(&p.key) {
            continue;
        }
        let refuse = if mgr.is_multi(&p.model) {
            mgr.multi_placement(&p.key, &p.model).iter().any(|d| quarantined.contains(d) && tripped(d))
        } else {
            match mgr.resident_device(&p.key) {
                Some(d) => quarantined.contains(&d) && tripped(&d),
                None => !mgr.fits_outside(&p.key, &p.model, quarantined) && quarantined.iter().all(tripped),
            }
        };
        if refuse {
            refused.insert(p.key.clone());
        }
    }
    if refused.is_empty() {
        return;
    }
    let mut why: Vec<String> = quarantined
        .iter()
        .map(|d| format!("{} is quarantined until a health probe passes (last fault: {})", device_label(*d), health.status(d).cause.unwrap_or_default()))
        .collect();
    why.sort();
    let why = why.join("; ");
    let (gone, kept): (Vec<Pending>, Vec<Pending>) = std::mem::take(queue).into_iter().partition(|p| refused.contains(&p.key));
    *queue = kept;
    for p in gone {
        (p.reply)(Err(format!("{}/{}: no healthy device can run it: {why}", p.model, p.action)));
    }
}

/// Send each quarantined device whose probe is due a probe on its own lane,
/// marking the device busy until the lane reports [`Msg::Probed`].
fn start_probes(health: &Health<Device>, lanes: &HashMap<Device, Sender<LaneMsg>>, busy: &mut HashSet<Device>) {
    let now = Instant::now();
    for device in health.due(now) {
        let Some(lane) = lanes.get(&device) else { continue };
        if busy.contains(&device) || !health.begin_probe(&device, now) {
            continue;
        }
        busy.insert(device);
        if lane.send(LaneMsg::Probe(device)).is_err() {
            busy.remove(&device);
        }
    }
}

/// How many jobs beyond its free slots a running group may hold in its inbox, waiting.
const INBOX_LOOKAHEAD: usize = 32;

/// Answers and removes every queued job whose caller has cancelled it. It has not started, so there is
/// nothing to wind down, and claiming a device for it would evict residents to make room for nobody (a
/// fine-tune whose client hung up while it waited for a card is the case that matters).
fn shed_cancelled(queue: &mut Vec<Pending>, stats: &Arc<Mutex<Stats>>) {
    if !queue.iter().any(|p| p.inv.cancel.is_cancelled()) {
        return;
    }
    let (gone, kept): (Vec<Pending>, Vec<Pending>) = std::mem::take(queue).into_iter().partition(|p| p.inv.cancel.is_cancelled());
    *queue = kept;
    for pending in gone {
        (pending.reply)(Err("cancelled".to_string()));
    }
    if let Ok(mut s) = stats.lock() {
        s.queue_depth = queue.len();
    }
}

/// Move queued jobs into the running groups that accept them: for every open
/// group, the oldest queued jobs of its instance and action, up to its room.
///
/// A group stops taking late jobs the moment a job of ANOTHER instance that is not running is
/// waiting (one that is running, such as a sibling replica on its own card, needs no device this group holds, and is
/// fed by its own group; blocking on it would starve both groups for as long as each had jobs queued): the device would otherwise be held by a busy model for as long as
/// its own traffic keeps coming, and the scheduler's age and fairness policy
/// would never get to pick the waiting model. The group then drains and the
/// policy chooses the next one.
fn refill_open_groups(queue: &mut Vec<Pending>, groups: &mut Groups, stats: &Arc<Mutex<Stats>>, contract: &crate::contract::Contract, holds: &Holds, reclaiming: &HashSet<Device>) {
    // A job of an instance no group runs, waiting: it needs a device some group holds.
    let other_waiting = |key: &InstanceKey| queue.iter().find(|p| &p.key != key && !groups.contains_key(&p.key)).map(|p| format!("{} ({}) of instance {}", p.model, p.action, p.key));
    let taking: Vec<InstanceKey> = groups
        .iter()
        .filter_map(|(key, group)| {
            let late = group.late.as_ref()?;
            if !queue.iter().any(|p| &p.key == key && p.action == late.action) {
                return None;
            }
            if contract.late_joins(&group.devices, holds) == Decision::Shrink {
                crate::log::debug(&format!("group {key} takes no late job: its device is held for a workload"));
                return None;
            }
            if group.devices.iter().any(|d| reclaiming.contains(d)) {
                crate::log::debug(&format!("group {key} takes no late job: the workload that lent its device wants it back"));
                return None;
            }
            if let Some(other) = other_waiting(key) {
                crate::log::debug(&format!("group {key} takes no late job: {other} is waiting"));
                return None;
            }
            Some(key.clone())
        })
        .collect();
    for key in taking {
        let Some(RunningGroup { late: Some(late), jobs: running_jobs, .. }) = groups.get_mut(&key) else { continue };
        let mut state = late.inbox.lock();
        // The inbox holds the jobs the group can start now (`room`) and a few
        // more that wait in it for a slot: the group looks at those to turn away
        // what can never run ([`crate::model::JobFeed::screen`]), which it could not
        // do for jobs still in the dispatcher's queue.
        if !state.open {
            crate::log::debug(&format!("group {key} takes no late job: its inbox is closed"));
            continue;
        }
        // The jobs that start next are chosen among the inbox's waiting jobs and the queue's together, by what each
        // caller already holds ([`crate::fairshare`]): a caller that arrived after a flood still reaches a slot
        // ahead of the flood's tail. A waiting job the choice leaves out goes back to the queue, where it keeps its
        // place in line and its deadline; it holds no slot in the inbox.
        let mut pool: Vec<(bool, Pending)> = std::mem::take(&mut state.jobs).into_iter().map(|p| (true, p)).collect();
        let mut idxs: Vec<usize> = queue.iter().enumerate().filter(|(_, p)| p.key == key && p.action == late.action).map(|(i, _)| i).collect();
        idxs.sort_unstable_by(|a, b| b.cmp(a));
        pool.extend(idxs.into_iter().map(|i| (false, queue.remove(i))));
        pool.sort_by_key(|(_, p)| p.enqueued);
        let capacity = state.room + INBOX_LOOKAHEAD;
        let order = state.shares.pick(pool.iter().map(|(_, p)| (p.inv.scope.as_str(), token_budget(&p.inv))), capacity);
        let mut slots: Vec<Option<(bool, Pending)>> = pool.into_iter().map(Some).collect();
        let chosen: Vec<(bool, Pending)> = order.into_iter().filter_map(|i| slots[i].take()).collect();
        let mut admitted = 0i64;
        for (_, p) in chosen.iter().filter(|(was_waiting, _)| !was_waiting) {
            running_jobs.push(RunningJob::of(p));
            admitted += 1;
        }
        for (was_waiting, p) in slots.into_iter().flatten() {
            if was_waiting {
                running_jobs.retain(|r| r.id != p.id);
                admitted -= 1;
            }
            queue.push(p);
        }
        if let Ok(mut s) = stats.lock() {
            s.admitted = s.admitted.saturating_add_signed(admitted);
            s.queue_depth = queue.len();
        }
        state.jobs.extend(chosen.into_iter().map(|(_, p)| p));
    }
}

/// The two shapes [`ResidencyManager::claim`]/[`ResidencyManager::claim_multi`]
/// can hand back, unified so `assign`'s post-claim tail (pull jobs, fire
/// `on_admit`, track `running_jobs`, sync stats, pick the lane) runs ONCE
/// instead of being duplicated per shape.
enum ClaimOutcome {
    Single(Claimed, Device),
    Multi(ClaimedMulti, Vec<Device>),
}

struct GroupRow {
    key: InstanceKey,
    model: String,
    action: String,
    summary: Group,
    /// The group's oldest job, as the admission contract sees it: its jobs
    /// share a model, so they share a class.
    oldest: Waiting,
}

fn group_rows(queue: &[Pending], now: Instant, running: &Groups) -> Vec<GroupRow> {
    let mut rows: Vec<GroupRow> = Vec::new();
    for p in queue {
        if running.contains_key(&p.key) {
            continue; // its instance is busy in a lane; wait for it to free
        }
        let age = now.saturating_duration_since(p.enqueued).as_millis() as u64;
        match rows.iter_mut().find(|r| r.key == p.key && r.action == p.action) {
            Some(r) => {
                r.summary.size += 1;
                r.summary.oldest_age_ms = r.summary.oldest_age_ms.max(age);
                if p.enqueued < r.oldest.enqueued {
                    r.oldest = p.waiting();
                }
            }
            None => {
                let id = rows.len();
                rows.push(GroupRow { key: p.key.clone(), model: p.model.clone(), action: p.action.clone(), summary: Group { id, oldest_age_ms: age, size: 1 }, oldest: p.waiting() });
            }
        }
    }
    // Re-number summary ids to be dense indices into `rows` (choose_next returns id).
    for (i, r) in rows.iter_mut().enumerate() {
        r.summary.id = i;
    }
    rows
}

// ---------------------------------------------------------------- lane

/// What a [`lane_loop`] iteration ran, carried alongside the handle out of
/// the big match below purely so the FINAL `Done`/`DoneMulti` send (after
/// `run_group`, or after a panic - see [`park_reply`]) knows which shape to
/// send without re-deriving it from anything guessable (e.g.
/// `devices.len() == 1`, which a genuine single-device multi-device instance
/// would make ambiguous).
enum Ran {
    Single(Device),
    Multi(Vec<Device>),
}

/// A job's reply callback, parked where BOTH the normal completion path and the
/// lane's panic handler can reach it - whichever runs first takes it, so the
/// reply fires exactly once either way.
type ReplySlot = Arc<Mutex<Option<Box<dyn FnOnce(ActionResult) + Send>>>>;

/// Move `p`'s reply into a shared slot and leave behind a wrapper that takes
/// from the slot. The normal path is unchanged (the wrapper delivers the reply);
/// after a panic the lane drains whatever slots are still full with an error.
fn park_reply(p: &mut Pending) -> ReplySlot {
    let slot: ReplySlot = Arc::new(Mutex::new(Some(std::mem::replace(&mut p.reply, Box::new(|_| {})))));
    let s = slot.clone();
    p.reply = Box::new(move |r| {
        if let Some(f) = s.lock().unwrap_or_else(|e| e.into_inner()).take() {
            f(r);
        }
    });
    slot
}

/// A caught panic in words: its payload ([`gpu_core::panic_payload::describe`]) and, when the process records panic
/// locations and the unwind went through the hook, where it was raised.
fn panic_message(p: &(dyn std::any::Any + Send)) -> String {
    let what = gpu_core::panic_payload::describe(p);
    match gpu_core::panic_payload::take_location() {
        Some(at) => format!("{what} (at {at})"),
        None => what,
    }
}

fn lane_loop(rx: Receiver<LaneMsg>, done: Sender<Msg>, supervision: Option<Supervision>) {
    let health = supervision.as_ref().map(|s| s.health.clone());
    while let Ok(msg) = rx.recv() {
        let mut req = match msg {
            LaneMsg::Run(req) => req,
            LaneMsg::Probe(device) => {
                if let Some(s) = &supervision {
                    probe(s, device);
                }
                let _ = done.send(Msg::Probed { device });
                continue;
            }
        };
        let batch = req.jobs.len();
        let key = req.key.clone();
        let inbox = req.inbox.clone();
        // Salvage which `Done`/`DoneMulti` shape this group needs BEFORE `req`
        // moves into the `catch_unwind` closure below, so a panic can still
        // report on the right device(s) - matches `run_req`'s own `Ran` return
        // on the non-panic path.
        let ran_shape = match &req.target {
            RunTarget::Single { device, .. } => Ran::Single(*device),
            RunTarget::Multi { devices, .. } => Ran::Multi(devices.clone()),
        };
        let devices: Vec<Device> = match &ran_shape {
            Ran::Single(d) => vec![*d],
            Ran::Multi(ds) => ds.clone(),
        };
        // A fault recorded against one of the group's devices while it ran
        // means its instance is gone (a killed worker) or suspect (a wedged
        // in-process call): the claim is unwound, never reused.
        let faults_before: Vec<u64> = health.as_ref().map(|h| devices.iter().map(|d| h.faults(d)).collect()).unwrap_or_default();
        // A lane runs model code - activate(), promote(), run_batch() - that
        // CAN panic in practice (a bug reachable only with real weights, a
        // driver fault). Without isolation a panic killed this thread with no
        // `Msg::Done`: the dispatcher never cleared `busy`/`running`, so the
        // device was never scheduled again and the model never ran again,
        // silently. Park each job's reply first so the unwind path can still
        // deliver an error to every waiter (never silence), then treat the
        // panic exactly like a failed activate: `failed: true` makes the
        // dispatcher unwind the claim (budget + slot + instance), so the key
        // is rebuilt fresh on its next claim instead of reusing an instance
        // whose internal state (and mutex) the panic may have poisoned.
        let slots: Vec<ReplySlot> = req.jobs.iter_mut().map(park_reply).collect();
        // Jobs of a group whose instance could not be built: answered AFTER the
        // `Done` below, so by the time a caller sees the error the dispatcher
        // has already unwound the claim (budget, slot, instance) and anything
        // the caller asks next sees that.
        let mut failed_jobs: Option<(Vec<Pending>, String)> = None;
        let (failed, ran) = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_req(req, &done, &mut failed_jobs))) {
            Ok(outcome) => outcome,
            Err(p) => {
                let what = panic_message(p.as_ref());
                eprintln!("[residency] lane: panic while running {key}: {what}");
                if let Some(h) = &health {
                    note_in_process_wedge(h, &devices, &what);
                }
                let msg = format!("{key}: panicked while running: {what}");
                // Close the inbox first so no job is stranded in it, then answer
                // the group's own jobs and every late job it took or was given.
                let mut late: Vec<ReplySlot> = {
                    let mut st = inbox.lock();
                    st.open = false;
                    let mut late = std::mem::take(&mut st.late_slots);
                    late.extend(st.jobs.iter_mut().map(park_reply));
                    for p in st.jobs.drain(..) {
                        (p.reply)(Err(msg.clone()));
                    }
                    late
                };
                for slot in slots.iter().chain(late.iter_mut().map(|s| &*s)) {
                    if let Some(reply) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
                        reply(Err(msg.clone()));
                    }
                }
                (true, ran_shape)
            }
        };
        // Closing here (the dispatcher forgets the group on `Done`) makes sure a
        // group that ended without closing its inbox - an activation failure -
        // takes nothing more.
        let late_jobs = if inbox.admits_late_jobs {
            let mut st = inbox.lock();
            st.open = false;
            // A job that arrived while the instance was being built shares the
            // build's fate: it is told why the group ended, not only that it did.
            let why = match &failed_jobs {
                Some((_, build_error)) => build_error.clone(),
                None => format!("{key}: the group ended before this job could join it"),
            };
            for p in st.jobs.drain(..) {
                (p.reply)(Err(why.clone()));
            }
            st.taken
        } else {
            0
        };
        let batch = batch + late_jobs;
        // A build that ran past the wait is recorded here, before `Done` and
        // the replies after it; a job that did is recorded by its inbox
        // before that job's reply ([`WedgeWatch`]).
        if let (Some(h), Some((_, msg))) = (&health, &failed_jobs) {
            note_in_process_wedge(h, &devices, msg);
        }
        let faulted = health.as_ref().is_some_and(|h| devices.iter().zip(&faults_before).any(|(d, &n)| h.faults(d) > n));
        let failed = failed || faulted;
        let done_msg = match ran {
            Ran::Single(device) => Msg::Done { key, device, batch, failed },
            Ran::Multi(devices) => Msg::DoneMulti { key, devices, batch, failed },
        };
        let _ = done.send(done_msg);
        if let Some((jobs, msg)) = failed_jobs {
            for p in jobs {
                (p.reply)(Err(msg.clone()));
            }
        }
    }
}

/// Probe `device` in a fresh worker; the result goes to the registry, which
/// closes the breaker or keeps it open. Runs on the device's own lane, so the
/// probe never shares the device with other work.
fn probe(supervision: &Supervision, device: Device) {
    let health = &supervision.health;
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match &supervision.probe {
        Probe::Worker { command, deadline } => health.run_probe(&device, command, &format!("probe {}", device_label(device)), *deadline),
        Probe::Elapsed => health.pass_probe(&device),
    }));
    match outcome {
        Ok(Ok(())) => {}
        Ok(Err(why)) => crate::log::warn(&format!("health probe of {device:?} failed: {why}")),
        // The probe never got to record its result; it must not leave the breaker half-open.
        Err(p) => health.record_fault(&device, Instant::now(), &format!("health probe of {device:?} panicked: {}", panic_message(p.as_ref()))),
    }
}

/// Quarantine `devices` when `failure` is an in-process driver call that ran
/// past `--gpu-wait-s` (`backend_api::hardware::bounded` and its siblings).
/// That thread cannot be reclaimed from here, but the card stays out of
/// placement until a probe in a fresh worker shows it works.
fn note_in_process_wedge(health: &Health<Device>, devices: &[Device], failure: &str) {
    if backend_api::hardware::is_wait_timeout(failure) {
        for d in devices {
            health.record_fault(d, Instant::now(), failure);
        }
    }
}

/// One [`RunReq`]'s body: activate/promote as needed (single- or multi-device),
/// then run the group. Returns whether the claim failed (the dispatcher must
/// unwind it) alongside the [`Ran`] shape (needed for the `Done`/`DoneMulti`
/// choice on EVERY path, including a failed activate - `lane_loop`'s
/// `ran_shape` fallback exists only for the panic path, which never reaches
/// here). Runs under `lane_loop`'s `catch_unwind`; the `Done`/`DoneMulti` send
/// stays OUTSIDE, in `lane_loop` itself, so it is delivered on every path
/// including a panic.
fn run_req(req: RunReq, done: &Sender<Msg>, failed_jobs: &mut Option<(Vec<Pending>, String)>) -> (bool, Ran) {
    let RunReq { target, action, jobs, key, inbox } = req;
    let (handle, ran): (InstanceHandle, Ran) = match target {
        RunTarget::Single { work: Claimed::Hot(h), device } => (h, Ran::Single(device)),
        // Deferred activation happens HERE, on the device's own lane: a slow
        // or wedged build stalls this device only, never the dispatcher.
        RunTarget::Single { work: Claimed::Build(m), device } => match timed_build(&key, &format!("{device:?}"), || m.activate(&key, device)) {
            Ok(inst) => {
                let h: InstanceHandle = Arc::new(Mutex::new(inst));
                let _ = done.send(Msg::Built { key: key.clone(), handle: h.clone() });
                (h, Ran::Single(device))
            }
            Err(e) => {
                // Activation failed: every job in the group gets the error
                // (never silence), and the dispatcher unwinds the claim.
                let msg = format!("activate {key}: {e}");
                inbox.lock().open = false;
                *failed_jobs = Some((jobs, msg));
                return (true, Ran::Single(device));
            }
        },
        // Deferred promotion, same reasoning as `Build`'s deferred
        // activate: rebuilding a demoted instance's device buffers can
        // be slow, so it happens on this device's own lane, never the
        // dispatcher thread. The existing `Instance` is reused in place.
        RunTarget::Single { work: Claimed::Promote(h), device } => {
            let result = h.lock().unwrap().promote(device);
            match result {
                Ok(()) => {
                    let _ = done.send(Msg::Built { key: key.clone(), handle: h.clone() });
                    (h, Ran::Single(device))
                }
                Err(e) => {
                    let msg = format!("promote {key}: {e}");
                    *failed_jobs = Some((jobs, msg));
                    return (true, Ran::Single(device));
                }
            }
        }
        RunTarget::Multi { work: ClaimedMulti::Hot(h), devices } => (h, Ran::Multi(devices)),
        // Same deferred-to-the-lane discipline as the single-device case
        // above, and more load-bearing here: a multi-device weight stream
        // (tens of GiB across several GPUs) is exactly the "can take
        // seconds" case that rule exists for.
        RunTarget::Multi { work: ClaimedMulti::Build(m), devices } => match timed_build(&key, &devices.iter().map(|d| format!("{d:?}")).collect::<Vec<_>>().join("+"), || m.activate_multi(&key, &devices)) {
            Ok(inst) => {
                let h: InstanceHandle = Arc::new(Mutex::new(inst));
                let _ = done.send(Msg::BuiltMulti { key: key.clone(), handle: h.clone() });
                (h, Ran::Multi(devices))
            }
            Err(e) => {
                let msg = format!("activate_multi {key}: {e}");
                *failed_jobs = Some((jobs, msg));
                return (true, Ran::Multi(devices));
            }
        },
        // A workload on the cards the manager chose: built here like any multi-device instance.
        RunTarget::Multi { work: ClaimedMulti::Cards(m), devices } => match timed_build(&key, &devices.iter().map(|d| format!("{d:?}")).collect::<Vec<_>>().join("+"), || m.activate_cards(&key, &devices)) {
            Ok(inst) => {
                let h: InstanceHandle = Arc::new(Mutex::new(inst));
                let _ = done.send(Msg::BuiltMulti { key: key.clone(), handle: h.clone() });
                (h, Ran::Multi(devices))
            }
            Err(e) => {
                let msg = format!("activate {key}: {e}");
                *failed_jobs = Some((jobs, msg));
                return (true, Ran::Multi(devices));
            }
        },
    };
    // `run_group` is one implementation shared by both shapes above - a
    // multi-device instance is just an `Instance` whose forward happens to
    // span devices internally; nothing here needs to know that.
    run_group(&handle, &action, jobs, &inbox);
    (false, ran)
}

/// Build an instance and say so on stderr: which instance (a replica is named by its key), on which cards, and how
/// long the build took. A server that builds replicas on demand makes the first request that needs one wait for it,
/// so the operator needs the cost where they read the log, not only at `-vv`.
fn timed_build<T>(key: &InstanceKey, cards: &str, build: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    let started = Instant::now();
    let built = build();
    if built.is_ok() {
        eprintln!("brain: built {key} on {cards} in {:.1} s", started.elapsed().as_secs_f64());
    }
    built
}

fn run_group(handle: &InstanceHandle, action: &str, jobs: Vec<Pending>, inbox: &Arc<Inbox>) {
    let invs: Vec<Invocation> = jobs.iter().map(|p| p.inv.clone()).collect();
    // Shared between the progress route and the feed: both address a job by its
    // index in the group, and late jobs append.
    let sinks: Arc<Mutex<Vec<ProgressSink>>> = Arc::new(Mutex::new(Vec::with_capacity(jobs.len())));
    let mut replies: Vec<Option<ReplyFn>> = Vec::with_capacity(jobs.len());
    // The group's own first jobs hold budget from the start.
    let held: Vec<(String, u64)> = jobs.iter().map(|p| (p.inv.scope.clone(), token_budget(&p.inv))).collect();
    {
        let mut st = inbox.lock();
        for (caller, budget) in &held {
            st.shares.start(caller, *budget);
        }
    }
    for p in jobs {
        sinks.lock().unwrap_or_else(|e| e.into_inner()).push(p.on_progress);
        replies.push(Some(p.reply));
    }
    let mut inst = handle.lock().unwrap();
    // Route each progress update to ITS job's sink only (by group index), so
    // per-sequence token streams don't cross.
    let route_sinks = sinks.clone();
    let mut route = move |i: usize, pr: Progress| {
        if let Some(s) = route_sinks.lock().unwrap_or_else(|e| e.into_inner()).get_mut(i) {
            s(pr);
        }
    };
    let mut feed = GroupFeed { inbox: inbox.clone(), sinks: sinks.clone(), replies, held };
    if inst.run_open(action, &invs, &mut route, &mut feed) {
        // Every result went out through the feed as its job finished; a job the
        // instance never finished must not wait forever for an answer.
        for r in feed.replies.drain(..).flatten() {
            r(Err("the model ended the group without finishing this job".to_string()));
        }
        return;
    }
    // A model that only batches a closed group: close the inbox, and run
    // whatever slipped in before the close together with the group's own jobs.
    let late: Vec<Pending> = {
        let mut st = inbox.lock();
        st.open = false;
        st.taken += st.jobs.len();
        let mut jobs = std::mem::take(&mut st.jobs);
        st.late_slots.extend(jobs.iter_mut().map(park_reply));
        jobs
    };
    let mut invs = invs;
    for p in late {
        sinks.lock().unwrap_or_else(|e| e.into_inner()).push(p.on_progress);
        feed.replies.push(Some(p.reply));
        invs.push(p.inv);
    }
    let results = inst.run_batch(action, &invs, &mut route);
    if results.len() == feed.replies.len() {
        for (r, o) in feed.replies.drain(..).zip(results) {
            inbox.note_result(&o);
            if let Some(r) = r {
                r(o);
            }
        }
    } else {
        let err = format!("model returned {} results for {} jobs", results.len(), feed.replies.len());
        for r in feed.replies.drain(..).flatten() {
            r(Err(err.clone()));
        }
    }
}

/// [`JobFeed`] over a group's [`Inbox`]: the lane's side of late admission.
struct GroupFeed {
    inbox: Arc<Inbox>,
    sinks: Arc<Mutex<Vec<ProgressSink>>>,
    /// One reply per job in group order; taken when the job finishes.
    replies: Vec<Option<ReplyFn>>,
    /// Each job's caller and token budget in group order, returned to the group's shares when the job finishes.
    held: Vec<(String, u64)>,
}

impl crate::model::JobFeed for GroupFeed {
    fn take(&mut self, max: usize) -> Vec<Invocation> {
        let mut st = self.inbox.lock();
        let n = max.min(st.jobs.len());
        // The jobs that start now are the fair choice among those waiting, not the first n.
        let order = st.shares.pick(st.jobs.iter().map(|p| (p.inv.scope.as_str(), token_budget(&p.inv))), n);
        let mut waiting: Vec<Option<Pending>> = std::mem::take(&mut st.jobs).into_iter().map(Some).collect();
        let mut taken: Vec<Pending> = order.into_iter().filter_map(|i| waiting[i].take()).collect();
        st.jobs = waiting.into_iter().flatten().collect();
        for p in &taken {
            st.shares.start(&p.inv.scope, token_budget(&p.inv));
        }
        self.held.extend(taken.iter().map(|p| (p.inv.scope.clone(), token_budget(&p.inv))));
        st.taken += n;
        st.room = st.room.saturating_sub(n);
        let slots: Vec<ReplySlot> = taken.iter_mut().map(park_reply).collect();
        st.late_slots.extend(slots);
        drop(st);
        let mut invs = Vec::with_capacity(n);
        let mut sinks = self.sinks.lock().unwrap_or_else(|e| e.into_inner());
        for mut p in taken {
            // The job is on the group now: that is what admission means to its caller.
            if let Some(f) = p.on_admit.take() {
                f();
            }
            sinks.push(p.on_progress);
            self.replies.push(Some(p.reply));
            invs.push(p.inv);
        }
        invs
    }

    /// Copies, so a check runs outside the inbox lock: checking a prompt means
    /// tokenizing it, and the dispatcher pushes under that lock.
    fn unscreened(&mut self) -> Vec<(u64, Invocation)> {
        let mut st = self.inbox.lock();
        st.jobs.iter_mut().filter(|p| !p.screened).map(|p| {
            p.screened = true;
            (p.id, p.inv.clone())
        }).collect()
    }

    fn refuse(&mut self, ticket: u64, why: String) {
        let refused = {
            let mut st = self.inbox.lock();
            let at = st.jobs.iter().position(|p| p.id == ticket);
            let refused = at.map(|at| st.jobs.remove(at));
            st.taken += usize::from(refused.is_some());
            refused
        };
        if let Some(mut p) = refused {
            if let Some(f) = p.on_admit.take() {
                f();
            }
            (p.reply)(Err(why));
        }
    }

    fn finish(&mut self, index: usize, result: ActionResult) {
        self.inbox.note_result(&result);
        if let Some(reply) = self.replies.get_mut(index).and_then(Option::take) {
            reply(result);
            if let Some((caller, budget)) = self.held.get(index) {
                self.inbox.lock().shares.end(caller, *budget);
            }
        }
        // The sink may own the sender of a streaming response, which ends only
        // when every sender is gone: holding it until the group ends would hold
        // every finished stream open until the longest request finishes.
        if let Some(sink) = self.sinks.lock().unwrap_or_else(|e| e.into_inner()).get_mut(index) {
            *sink = Box::new(|_| {});
        }
        self.inbox.lock().room += 1;
    }

    fn close(&mut self) -> bool {
        let mut st = self.inbox.lock();
        if !st.jobs.is_empty() {
            return false;
        }
        st.open = false;
        true
    }

    fn publish(&mut self, metrics: Vec<(String, serde_json::Value)>) {
        self.inbox.lock().published = Some(metrics);
    }
}

/// The action a text model serves a generation under: the one a front end asks a model's instance key for.
const GENERATE_ACTION: &str = "generate";

/// A model's decode slots: its batch (1 when it declares none) on each of its replicas.
fn model_slots(model: &dyn ResidentModel) -> usize {
    model.batch_limit().unwrap_or(1).max(1) * model.replicas().max(1)
}

#[cfg(test)]
mod tests {

    /// `Executor::plan` must answer through the live dispatcher, not a
    /// snapshot: a plan taken while something is resident has to know about
    /// it, or it would promise a free card that is not free.
    #[test]
    fn plan_through_the_executor_sees_what_is_actually_resident() {
        let mut budgets = crate::budget::Budgets::new();
        budgets.set(Device::Cpu, 8 << 30, 0);
        let exec = Executor::start(
            vec![Arc::new(PlanFake { name: "p".into(), ram: 2 << 30 })],
            budgets,
            Policy::default(),
        );

        let before = exec.plan("p", "run", Invocation::new()).expect("registered");
        assert!(before.runnable());
        assert_eq!(before.resident_on, None, "nothing loaded yet");

        let _ = exec.run_blocking("p", "run", Invocation::new(), |_| {});

        let after = exec.plan("p", "run", Invocation::new()).expect("registered");
        assert!(
            after.resident_on.is_some(),
            "after a real run the plan must see the instance it left hot: {after:?}"
        );
        assert_eq!(after.estimated_transfer, 0, "already resident, nothing to move");
        exec.shutdown();
    }

    /// An unregistered model is an error rather than an empty plan, through
    /// the executor exactly as through the manager.
    #[test]
    fn plan_through_the_executor_refuses_an_unregistered_model() {
        let exec = Executor::start(Vec::new(), crate::budget::Budgets::new(), Policy::default());
        let err = exec.plan("nope", "run", Invocation::new()).unwrap_err();
        assert_eq!(err, crate::PlanError::UnknownModel { model: "nope".to_string() });
        exec.shutdown();
    }

    /// A job its model refuses at the door is answered with the reason at once: no device is claimed, nothing
    /// is built, and what is resident is left alone. A workload that is accepted gives its reservation back
    /// when it ends.
    #[test]
    fn a_workload_refuses_at_the_door_and_gives_its_reservation_back() {
        struct Gate {
            built: Arc<std::sync::atomic::AtomicU32>,
        }
        struct GateInst;
        impl ResidentModel for Gate {
            fn manifest(&self) -> Manifest {
                Manifest::new("gate", "a workload", vec![capability::ActionSpec::new("run", "run")])
            }
            fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
                InstanceKey::new("gate", "default")
            }
            fn estimate(&self, _k: &InstanceKey) -> MemCost {
                MemCost::new(0, 6 << 30)
            }
            fn check_job(&self, _action: &str, inv: &Invocation) -> Result<(), String> {
                match inv.get_str("base") {
                    Some(base) if base == "known" => Ok(()),
                    _ => Err("the base is not in the model store".to_string()),
                }
            }
            fn transient(&self) -> bool {
                true
            }
            fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
                self.built.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(Box::new(GateInst))
            }
        }
        impl Instance for GateInst {
            fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
                Ok(capability::Outcome::new())
            }
        }
        let built = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let mut budgets = crate::budget::Budgets::new();
        budgets.set(Device::Cpu, 8 << 30, 0);
        let exec = Executor::start(vec![Arc::new(Gate { built: built.clone() })], budgets, Policy::default());

        let refused = exec.run_blocking("gate", "run", Invocation::new().set("base", serde_json::json!("other")), |_| {});
        assert_eq!(refused.unwrap_err(), "the base is not in the model store");
        assert_eq!(built.load(std::sync::atomic::Ordering::SeqCst), 0, "a refused job builds nothing");

        // Two accepted jobs of 6 GB each on an 8 GB host: the second fits only because the first gave its bytes back.
        for _ in 0..2 {
            exec.run_blocking("gate", "run", Invocation::new().set("base", serde_json::json!("known")), |_| {}).expect("an accepted job");
        }
        assert_eq!(built.load(std::sync::atomic::Ordering::SeqCst), 2, "each run of a workload builds its own instance");
        // A run replies before the dispatcher has processed its end, so wait (bounded) for the reservation to come back.
        let deadline = Instant::now() + std::time::Duration::from_secs(10);
        while !exec.residency().placements.is_empty() {
            assert!(Instant::now() < deadline, "a finished workload is still resident");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        exec.shutdown();
    }

    /// A job that is cancelled while it waits for a device is answered at once and never claims one: it would
    /// evict residents for a caller that is gone.
    #[test]
    fn a_job_cancelled_while_queued_is_answered_without_claiming_a_device() {
        use std::sync::atomic::{AtomicU32, Ordering};
        struct Holder(Arc<Mutex<std::sync::mpsc::Receiver<()>>>);
        struct HolderInst(Arc<Mutex<std::sync::mpsc::Receiver<()>>>);
        impl ResidentModel for Holder {
            fn manifest(&self) -> Manifest {
                Manifest::new("holder", "holds the device", vec![capability::ActionSpec::new("run", "run")])
            }
            fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
                InstanceKey::new("holder", "default")
            }
            fn estimate(&self, _k: &InstanceKey) -> MemCost {
                MemCost::new(0, 1 << 20)
            }
            fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
                Ok(Box::new(HolderInst(Arc::clone(&self.0))))
            }
        }
        impl Instance for HolderInst {
            fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
                let _ = self.0.lock().unwrap().recv_timeout(std::time::Duration::from_secs(30));
                Ok(capability::Outcome::new())
            }
        }
        struct Late(Arc<AtomicU32>);
        struct LateInst;
        impl ResidentModel for Late {
            fn manifest(&self) -> Manifest {
                Manifest::new("late", "waits its turn", vec![capability::ActionSpec::new("run", "run")])
            }
            fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
                InstanceKey::new("late", "default")
            }
            fn estimate(&self, _k: &InstanceKey) -> MemCost {
                MemCost::new(0, 1 << 20)
            }
            fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok(Box::new(LateInst))
            }
        }
        impl Instance for LateInst {
            fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
                Ok(capability::Outcome::new())
            }
        }
        let (release, gate) = std::sync::mpsc::channel();
        let built = Arc::new(AtomicU32::new(0));
        let mut budgets = crate::budget::Budgets::new();
        budgets.set(Device::Cpu, 8 << 30, 0);
        let exec = Executor::start(vec![Arc::new(Holder(Arc::new(Mutex::new(gate)))), Arc::new(Late(built.clone()))], budgets, Policy::default());
        let holding = {
            let exec = exec.clone();
            std::thread::spawn(move || exec.run_blocking("holder", "run", Invocation::new(), |_| {}))
        };
        while exec.in_flight().iter().all(|j| j.model != "holder" || j.phase != "running") {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let mut inv = Invocation::new();
        inv.cancel = capability::CancelToken::armed();
        let token = inv.cancel.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        exec.submit(Job::new("late", "run", inv).reply(move |r| {
            let _ = tx.send(r);
        }));
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert!(rx.try_recv().is_err(), "the device is held: the job waits");
        token.cancel();
        let answer = rx.recv_timeout(std::time::Duration::from_secs(5)).expect("a cancelled job is answered while the device is still held");
        assert_eq!(answer.unwrap_err(), "cancelled");
        assert_eq!(built.load(Ordering::SeqCst), 0, "and it never claimed or built anything");
        release.send(()).unwrap();
        holding.join().unwrap().unwrap();
        exec.shutdown();
    }

    /// A CPU-resident model whose bytes never cross a bus.
    struct PlanFake {
        name: String,
        ram: u64,
    }
    struct PlanInst;
    impl ResidentModel for PlanFake {
        fn manifest(&self) -> Manifest {
            Manifest::new(&self.name, "fake", vec![capability::ActionSpec::new("run", "run")])
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
            InstanceKey::new(&self.name, "default")
        }
        fn estimate(&self, _k: &InstanceKey) -> crate::MemCost {
            crate::MemCost::new(0, self.ram)
        }
        fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn crate::Instance>, String> {
            Ok(Box::new(PlanInst))
        }
    }
    impl crate::Instance for PlanInst {
        fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
            Ok(capability::Outcome::new())
        }
    }
    use super::*;
    use crate::budget::Budgets;
    use crate::{Instance, MemCost, MultiDeviceCost};
    use capability::{ActionResult, ActionSpec, Blob, Manifest, Media, Outcome};
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::time::Duration;

    const GB: u64 = 1 << 30;

    struct Slow {
        name: String,
        vram: u64,
        ms: u64,
        builds: Arc<AtomicU32>,
    }
    struct SlowInst {
        ms: u64,
    }
    impl ResidentModel for Slow {
        fn manifest(&self) -> Manifest {
            Manifest::new(&self.name, "slow", vec![ActionSpec::new("run", "run")])
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
            InstanceKey::new(&self.name, "default")
        }
        fn estimate(&self, _k: &InstanceKey) -> MemCost {
            MemCost::new(self.vram, 0)
        }
        fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
            self.builds.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(SlowInst { ms: self.ms }))
        }
    }
    impl Instance for SlowInst {
        fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
            std::thread::sleep(Duration::from_millis(self.ms));
            Ok(Outcome::new().blob("out", Blob::new(Media::Bytes, vec![1])))
        }
    }

    fn submit_wait(exec: &Executor, models: &[&str]) -> Duration {
        let (tx, rx) = channel();
        for m in models {
            let tx = tx.clone();
            exec.submit(Job::new(*m, "run", Invocation::new()).reply(move |r| { let _ = tx.send(r); }));
        }
        drop(tx);
        let t = Instant::now();
        for _ in models {
            rx.recv().unwrap().unwrap();
        }
        t.elapsed()
    }

    #[test]
    fn two_models_on_two_gpus_run_in_parallel() {
        let builds = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        let models: Vec<Arc<dyn ResidentModel>> = vec![
            Arc::new(Slow { name: "a".into(), vram: 10 * GB, ms: 120, builds: builds.clone() }),
            Arc::new(Slow { name: "b".into(), vram: 10 * GB, ms: 120, builds: builds.clone() }),
        ];
        let exec = Executor::start(models, budgets, Policy::default());
        // a and b live on different GPUs, so they run concurrently: one request's
        // wall time, not two.
        let elapsed = submit_wait(&exec, &["a", "b"]);
        assert!(elapsed < Duration::from_millis(210), "expected the two to overlap, took {elapsed:?}");
        assert!(exec.stats().max_parallel >= 2, "expected 2 lanes at once, stats={:?}", exec.stats());
    }

    /// Jobs are routed to a replica that can run: with the second replica's card held, everything goes to the first; with no replica
    /// able to run, the lowest-numbered takes the job (and fails with the budget's own reason).
    #[test]
    fn jobs_avoid_a_replica_that_cannot_run() {
        let key = InstanceKey::new("rep", "default");
        let idle = |_: &InstanceKey| 0;
        let only_first = |k: &InstanceKey| k.replica_index() == 0;
        assert_eq!(least_loaded_replica(2, key.clone(), &idle, &only_first).replica_index(), 0);
        assert_eq!(least_loaded_replica(2, key.clone(), &idle, &|_| true).replica_index(), 0, "a tie goes to the lowest index");
        assert_eq!(least_loaded_replica(2, key.clone(), &idle, &|_| false).replica_index(), 0, "none can run: the first, so the refusal is the budget's");
        let second_only = |k: &InstanceKey| k.replica_index() == 1;
        assert_eq!(least_loaded_replica(2, key.clone(), &idle, &second_only).replica_index(), 1, "the first is held: the second takes it");
        let first_busy = |k: &InstanceKey| usize::from(k.replica_index() == 0);
        assert_eq!(least_loaded_replica(2, key, &first_busy, &|_| true).replica_index(), 1, "the fewest jobs");
    }

    /// A model that can run two replicas at once gets its concurrent jobs spread over both: each
    /// replica is its own instance on its own card, so the two overlap instead of queueing.
    #[test]
    fn jobs_of_a_replicated_model_spread_over_its_replicas() {
        struct Replicated {
            builds: Arc<Mutex<Vec<usize>>>,
        }
        struct ReplicaInst;
        impl ResidentModel for Replicated {
            fn manifest(&self) -> Manifest {
                Manifest::new("rep", "replicated", vec![ActionSpec::new("run", "run")])
            }
            fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
                InstanceKey::new("rep", "default")
            }
            fn replicas(&self) -> usize {
                2
            }
            fn estimate(&self, _k: &InstanceKey) -> MemCost {
                MemCost::new(14 * GB, 0)
            }
            fn activate(&self, k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
                self.builds.lock().unwrap().push(k.replica_index());
                Ok(Box::new(ReplicaInst))
            }
        }
        impl Instance for ReplicaInst {
            fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
                std::thread::sleep(Duration::from_millis(150));
                Ok(Outcome::new().blob("out", Blob::new(Media::Bytes, vec![1])))
            }
        }
        let builds = Arc::new(Mutex::new(Vec::new()));
        let mut budgets = Budgets::new();
        // One replica fills a card (14 of 16 usable), so the second must take the other one.
        budgets.set(Device::Gpu(0), 16 * GB, 0).set(Device::Gpu(1), 16 * GB, 0);
        let exec = Executor::start(vec![Arc::new(Replicated { builds: builds.clone() })], budgets, Policy::default());
        let elapsed = submit_wait(&exec, &["rep", "rep"]);
        let mut built = builds.lock().unwrap().clone();
        built.sort_unstable();
        assert_eq!(built, vec![0, 1], "both replicas are built, one per job");
        assert!(elapsed < Duration::from_millis(280), "the two jobs ran one after the other ({elapsed:?}), not on two replicas");
    }

    /// **A job that joins a group whose build fails is told the build error.** It arrived in the group's inbox while the
    /// instance was being built, so it shares the build's fate, and its caller learns why rather than only that the group
    /// ended.
    #[test]
    fn a_late_job_of_a_failed_build_gets_the_build_error() {
        struct Failing(Arc<Mutex<std::sync::mpsc::Receiver<()>>>);
        impl ResidentModel for Failing {
            fn manifest(&self) -> Manifest {
                Manifest::new("failing", "a build that fails", vec![ActionSpec::new("run", "run")])
            }
            fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
                InstanceKey::new("failing", "default")
            }
            fn estimate(&self, _k: &InstanceKey) -> MemCost {
                MemCost::new(GB, 0)
            }
            fn batch_limit(&self) -> Option<usize> {
                Some(4)
            }
            fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
                let _ = self.0.lock().unwrap().recv();
                Err("the checkpoint has no weights".to_string())
            }
        }
        let (release, gate) = channel();
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 16 * GB, 0);
        let exec = Executor::start(vec![Arc::new(Failing(Arc::new(Mutex::new(gate))))], budgets, Policy::default());
        let (tx, rx) = channel();
        for _ in 0..2 {
            let tx = tx.clone();
            exec.submit(Job::new("failing", "run", Invocation::new()).reply(move |r| tx.send(r).unwrap()));
            // The second job reaches the group's inbox while the first one's build waits on the gate.
            std::thread::sleep(Duration::from_millis(50));
        }
        release.send(()).unwrap();
        for _ in 0..2 {
            let err = rx.recv_timeout(Duration::from_secs(10)).expect("both jobs are answered").unwrap_err();
            assert!(err.contains("the checkpoint has no weights"), "{err}");
        }
    }

    /// The decode slots an executor carries are every registered model's batch times its replicas (a model that
    /// declares no batch runs one job at a time): what the transports size their edge from.
    #[test]
    fn decode_slots_count_every_models_batch_on_every_replica() {
        struct Slots(&'static str, Option<usize>, usize);
        impl ResidentModel for Slots {
            fn manifest(&self) -> Manifest {
                Manifest::new(self.0, "slots", vec![ActionSpec::new("run", "run")])
            }
            fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
                InstanceKey::new(self.0, "default")
            }
            fn replicas(&self) -> usize {
                self.2
            }
            fn estimate(&self, _k: &InstanceKey) -> MemCost {
                MemCost::new(GB, 0)
            }
            fn batch_limit(&self) -> Option<usize> {
                self.1
            }
            fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
                Err("never built".into())
            }
        }
        let exec = Executor::start(vec![Arc::new(Slots("wide", Some(256), 1)), Arc::new(Slots("pair", Some(8), 2))], Budgets::new(), Policy::default());
        assert_eq!(exec.decode_slots(), 256 + 16);
        assert_eq!((exec.model_decode_slots("wide"), exec.model_decode_slots("pair"), exec.model_decode_slots("none")), (Some(256), Some(16), None));
        exec.register(Arc::new(Slots("single", None, 1)));
        assert_eq!(exec.decode_slots(), 256 + 16 + 1, "a model registered later counts too");
        exec.unregister("wide");
        assert_eq!(exec.decode_slots(), 16 + 1);
        exec.shutdown();
    }

    /// **Replicas of a continuously batching model decode concurrently.** `n` requests streaming in over two replicas finish in
    /// about the time `n / 2` take on one: a replica's running group keeps taking its own late jobs while the other replica's
    /// jobs wait in the queue (they wait for that replica's group, not for this one's card).
    #[test]
    fn replicas_of_a_batching_model_decode_in_parallel() {
        use crate::model::JobFeed;
        const SLOTS: usize = 8;
        const STEPS: u32 = 20;
        struct Open {
            replicas: usize,
        }
        struct OpenInst;
        impl ResidentModel for Open {
            fn manifest(&self) -> Manifest {
                Manifest::new("open", "continuous", vec![ActionSpec::new("run", "run")])
            }
            fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
                InstanceKey::new("open", "default")
            }
            fn replicas(&self) -> usize {
                self.replicas
            }
            fn estimate(&self, _k: &InstanceKey) -> MemCost {
                MemCost::new(14 * GB, 0)
            }
            fn batch_limit(&self) -> Option<usize> {
                Some(SLOTS)
            }
            fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
                // Loading weights takes long enough for the rest of the requests to arrive.
                std::thread::sleep(Duration::from_millis(100));
                Ok(Box::new(OpenInst))
            }
        }
        impl Instance for OpenInst {
            fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
                Ok(Outcome::new())
            }
            // Every step costs the same however many requests it carries: a decode step is bound by the weights.
            fn run_open(&mut self, _a: &str, invs: &[Invocation], _p: &mut dyn FnMut(usize, Progress), feed: &mut dyn JobFeed) -> bool {
                let mut active: Vec<(usize, u32)> = (0..invs.len()).map(|i| (i, STEPS)).collect();
                let mut next = invs.len();
                loop {
                    for _ in feed.take(SLOTS.saturating_sub(active.len())) {
                        active.push((next, STEPS));
                        next += 1;
                    }
                    if active.is_empty() {
                        if feed.close() {
                            return true;
                        }
                        continue;
                    }
                    std::thread::sleep(Duration::from_millis(20));
                    for a in active.iter_mut() {
                        a.1 -= 1;
                    }
                    let (done, rest): (Vec<_>, Vec<_>) = active.into_iter().partition(|a| a.1 == 0);
                    active = rest;
                    for (i, _) in done {
                        feed.finish(i, Ok(Outcome::new()));
                    }
                }
            }
        }
        // Wall time for a first wave of one request per replica, then (once their groups run) `late` more all at once: the
        // later wave reaches the dispatcher in one round, with jobs queued for every replica at the same time.
        let wall = |replicas: usize, late: usize| {
            let mut budgets = Budgets::new();
            budgets.set(Device::Gpu(0), 16 * GB, 0).set(Device::Gpu(1), 16 * GB, 0);
            let exec = Executor::start(vec![Arc::new(Open { replicas })], budgets, Policy::default());
            let (tx, rx) = channel();
            let submit = || {
                let tx = tx.clone();
                exec.submit(Job::new("open", "run", Invocation::new()).reply(move |r| tx.send(r).unwrap()));
            };
            let t = Instant::now();
            (0..replicas).for_each(|_| submit());
            std::thread::sleep(Duration::from_millis(150));
            (0..late).for_each(|_| submit());
            for _ in 0..replicas + late {
                rx.recv_timeout(Duration::from_secs(30)).expect("every request is answered").unwrap();
            }
            t.elapsed()
        };
        let one = wall(1, SLOTS - 1);
        let two = wall(2, 2 * (SLOTS - 1));
        assert!(two < one.mul_f64(1.25), "16 requests on two replicas took {two:?}, 8 on one took {one:?}: the replicas did not overlap");
    }

    /// **Two replicas of `B` slots serve `2B` requests at once.** A multi-device model with a replica per card, filling its
    /// replicas in turn and routing by prefix, runs 16 identical-prompt requests on two 8-slot replicas as 16 concurrent
    /// decodes, not as two waves of 8.
    #[test]
    fn two_replicas_of_b_slots_run_2b_requests_at_once() {
        use crate::model::JobFeed;
        const SLOTS: usize = 8;
        struct Rep {
            running: Arc<AtomicU32>,
            peak: Arc<AtomicU32>,
        }
        struct RepInst {
            running: Arc<AtomicU32>,
            peak: Arc<AtomicU32>,
        }
        impl ResidentModel for Rep {
            fn manifest(&self) -> Manifest {
                Manifest::new("mrep", "replicated multi", vec![ActionSpec::new("run", "run")])
            }
            fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
                InstanceKey::new("mrep", "default")
            }
            fn replicas(&self) -> usize {
                2
            }
            fn replica_routing(&self) -> Option<crate::affinity::ReplicaRouting> {
                Some(crate::affinity::ReplicaRouting { slots: SLOTS, cached_prompts: SLOTS })
            }
            fn prefix_chain(&self, _inv: &Invocation) -> crate::affinity::PrefixChain {
                crate::affinity::PrefixChain::rooted(b"the same system prompt")
            }
            fn batch_limit(&self) -> Option<usize> {
                Some(SLOTS)
            }
            fn estimate(&self, _k: &InstanceKey) -> MemCost {
                MemCost::new(0, 0)
            }
            fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
                Err("registered as multi-device".into())
            }
        }
        impl MultiDeviceResidentModel for Rep {
            fn estimate_multi(&self, k: &InstanceKey) -> MultiDeviceCost {
                MultiDeviceCost::new(vec![(Device::Gpu(k.replica_index() as u32), 14 * GB)], 0)
            }
            fn activate_multi(&self, _k: &InstanceKey, _d: &[Device]) -> Result<Box<dyn Instance>, String> {
                Ok(Box::new(RepInst { running: self.running.clone(), peak: self.peak.clone() }))
            }
        }
        impl Instance for RepInst {
            fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
                Ok(Outcome::new())
            }
            fn run_open(&mut self, _a: &str, invs: &[Invocation], _p: &mut dyn FnMut(usize, Progress), feed: &mut dyn JobFeed) -> bool {
                let mut active: Vec<(usize, u32)> = (0..invs.len()).map(|i| (i, 10)).collect();
                let mut next = invs.len();
                self.running.fetch_add(active.len() as u32, Ordering::SeqCst);
                loop {
                    for _ in feed.take(SLOTS.saturating_sub(active.len())) {
                        active.push((next, 10));
                        next += 1;
                        self.running.fetch_add(1, Ordering::SeqCst);
                    }
                    self.peak.fetch_max(self.running.load(Ordering::SeqCst), Ordering::SeqCst);
                    if active.is_empty() {
                        if feed.close() {
                            return true;
                        }
                        continue;
                    }
                    std::thread::sleep(Duration::from_millis(20));
                    for a in active.iter_mut() {
                        a.1 -= 1;
                    }
                    let (done, rest): (Vec<_>, Vec<_>) = active.into_iter().partition(|a| a.1 == 0);
                    active = rest;
                    for (i, _) in done {
                        self.running.fetch_sub(1, Ordering::SeqCst);
                        feed.finish(i, Ok(Outcome::new()));
                    }
                }
            }
        }
        let (running, peak) = (Arc::new(AtomicU32::new(0)), Arc::new(AtomicU32::new(0)));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 16 * GB, 0).set(Device::Gpu(1), 16 * GB, 0);
        let exec = Executor::start(vec![], budgets, Policy::default());
        exec.register_multi(Arc::new(Rep { running, peak: peak.clone() }));
        let (tx, rx) = channel();
        for _ in 0..2 * SLOTS {
            let tx = tx.clone();
            exec.submit(Job::new("mrep", "run", Invocation::new()).reply(move |r| tx.send(r).unwrap()));
        }
        for _ in 0..2 * SLOTS {
            rx.recv_timeout(Duration::from_secs(30)).expect("every request is answered").unwrap();
        }
        assert_eq!(peak.load(Ordering::SeqCst) as usize, 2 * SLOTS, "requests in flight at once across both replicas");
    }

    /// A model of three replicas, one per card, that fills its replicas in turn (two requests each) and follows its prefix
    /// caches. A request is `prompt`, split at `|` into segments; the instances hold each request until released.
    struct Routed {
        built: Mutex<Sender<usize>>,
        gate: Arc<(Mutex<bool>, std::sync::Condvar)>,
    }
    struct RoutedInst {
        gate: Arc<(Mutex<bool>, std::sync::Condvar)>,
    }
    impl ResidentModel for Routed {
        fn manifest(&self) -> Manifest {
            Manifest::new("routed", "routed", vec![ActionSpec::new("run", "run")])
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
            InstanceKey::new("routed", "default")
        }
        fn replicas(&self) -> usize {
            3
        }
        fn replica_routing(&self) -> Option<crate::affinity::ReplicaRouting> {
            Some(crate::affinity::ReplicaRouting { slots: 2, cached_prompts: 8 })
        }
        fn prefix_chain(&self, inv: &Invocation) -> crate::affinity::PrefixChain {
            let mut chain = crate::affinity::PrefixChain::default();
            for segment in inv.get_str("prompt").unwrap_or_default().split('|') {
                chain.push(segment.as_bytes());
            }
            chain
        }
        fn estimate(&self, _k: &InstanceKey) -> MemCost {
            MemCost::new(14 * GB, 0)
        }
        fn activate(&self, k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
            // The bench that never listens drops its receiver; a build is still a build.
            let _ = self.built.lock().unwrap().send(k.replica_index());
            Ok(Box::new(RoutedInst { gate: self.gate.clone() }))
        }
    }
    impl Instance for RoutedInst {
        fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
            let (open, cv) = &*self.gate;
            let _held = cv.wait_while(open.lock().unwrap(), |open| !*open).unwrap();
            Ok(Outcome::new())
        }
    }

    /// **Replicas are built on demand.** A model that fills its replicas in turn builds the second card's instance only when
    /// the first one's slots are taken, and the third only when both are.
    #[test]
    fn a_replica_is_built_only_when_the_active_ones_are_full() {
        let (built_tx, built_rx) = channel();
        let gate = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let mut budgets = Budgets::new();
        for i in 0..3 {
            budgets.set(Device::Gpu(i), 16 * GB, 0);
        }
        let exec = Executor::start(vec![Arc::new(Routed { built: Mutex::new(built_tx), gate: gate.clone() })], budgets, Policy::default());
        let (done_tx, done_rx) = channel();
        let submit = |prompt: &str| {
            let done = done_tx.clone();
            exec.submit(Job::new("routed", "run", Invocation::new().set("prompt", serde_json::json!(prompt))).reply(move |r| done.send(r).unwrap()));
        };
        let wait = Duration::from_secs(10);
        submit("a");
        submit("b");
        assert_eq!(built_rx.recv_timeout(wait).unwrap(), 0);
        assert!(built_rx.recv_timeout(Duration::from_millis(300)).is_err(), "two requests fit the two slots of replica 0: nothing else is built");
        submit("c");
        assert_eq!(built_rx.recv_timeout(wait).unwrap(), 1, "the third request needs a second replica");
        submit("d");
        submit("e");
        assert_eq!(built_rx.recv_timeout(wait).unwrap(), 2, "the fifth request needs a third");
        // Each replica is its own instance with its own load, which the stats report.
        let loads = || exec.stats().load.iter().map(|(k, l)| (k.replica_index(), l.queued + l.running)).collect::<std::collections::BTreeMap<_, _>>();
        let t = Instant::now();
        while loads().values().sum::<usize>() < 5 && t.elapsed() < wait {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(loads(), [(0, 2), (1, 2), (2, 1)].into_iter().collect());
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        for _ in 0..5 {
            done_rx.recv_timeout(wait).unwrap().unwrap();
        }
    }

    /// A routing test bench: the dispatcher's own routing over a manager holding [`Routed`], with the queue the dispatcher
    /// would hold.
    struct Bench {
        mgr: ResidencyManager,
        routes: ReplicaRoutes,
        queue: Vec<Pending>,
        key: InstanceKey,
    }

    impl Bench {
        fn new() -> Bench {
            let mut budgets = Budgets::new();
            for i in 0..3 {
                budgets.set(Device::Gpu(i), 16 * GB, 0);
            }
            let mut mgr = ResidencyManager::new(budgets);
            let (built, _) = channel();
            mgr.register(Arc::new(Routed { built: Mutex::new(built), gate: Arc::new((Mutex::new(true), std::sync::Condvar::new())) }));
            Bench { mgr, routes: ReplicaRoutes::default(), queue: Vec::new(), key: InstanceKey::new("routed", "default") }
        }

        /// Route a request and queue it on the replica chosen, as the dispatcher does.
        fn submit(&mut self, prompt: &str) -> usize {
            let inv = Invocation::new().set("prompt", serde_json::json!(prompt));
            let key = self.routes.route(&self.mgr, "routed", &inv, self.key.clone(), &self.queue, &Groups::new());
            self.queue_on(key.replica_index());
            key.replica_index()
        }

        fn queue_on(&mut self, replica: usize) {
            self.queue.push(Pending {
                id: self.queue.len() as u64,
                model: "routed".into(),
                action: "run".into(),
                inv: Invocation::new(),
                key: self.key.replica(replica),
                enqueued: Instant::now(),
                on_progress: Box::new(|_| {}),
                reply: Box::new(|_| {}),
                on_admit: None,
                screened: false,
                deadline: Instant::now() + crate::contract::DEFAULT_QUEUE_DEADLINE,
                deadline_source: DeadlineSource::Operator,
                class: Class::Serving,
            });
        }

        /// The requests on `replica` finish.
        fn finish(&mut self, replica: usize) {
            let key = self.key.replica(replica);
            self.queue.retain(|p| p.key != key);
        }

        /// Build `replica` and leave it idle, as a request that ran there would.
        fn build(&mut self, replica: usize) {
            let claim = self.mgr.claim("routed", "run", &Invocation::new(), replica, &HashSet::new()).unwrap_or_else(|e| panic!("no room for the replica: {e}"));
            let (Claimed::Build(model), key) = (claim.0, claim.2) else { panic!("built already") };
            let inst = model.activate(&key, claim.1).unwrap();
            self.mgr.adopt(&key, Arc::new(Mutex::new(inst)));
            self.mgr.release(&key);
        }
    }

    fn conversation(system: &str, turn: usize) -> String {
        std::iter::once(system.to_string()).chain((0..=turn).map(|t| format!("message {t}"))).collect::<Vec<_>>().join("|")
    }

    /// **A conversation returns to the replica that holds its history, however busy that replica is, while it has a slot.**
    #[test]
    fn a_request_goes_to_the_replica_holding_its_prefix_not_the_least_loaded() {
        let system = "s".repeat(4096);
        let mut bench = Bench::new();
        assert_eq!(bench.submit(&conversation(&system, 0)), 0, "the first request: replica 0");
        // Replica 0 fills, so another conversation lands on replica 1.
        bench.queue_on(0);
        let other = "o".repeat(4096);
        assert_eq!(bench.submit(&conversation(&other, 0)), 1);
        bench.build(0);
        // Replica 0 has one request again; replica 1 two. The least loaded is replica 0 either way, so a request
        // that continues the conversation on replica 1 is the one that tells affinity from balance.
        bench.finish(0);
        bench.queue_on(0);
        assert_eq!(bench.submit(&conversation(&other, 1)), 1, "turn two of the conversation held by replica 1, though replica 0 is less loaded");
        assert_eq!(bench.submit(&conversation(&"n".repeat(4096), 0)), 0, "a new conversation goes to the least loaded");
    }

    /// A system prompt every conversation shares must not pin them all to one card: a replica with no free slot is passed over
    /// and the request builds its own copy of the shared prefix elsewhere.
    #[test]
    fn a_shared_prefix_does_not_pin_every_conversation_to_one_replica() {
        let system = "s".repeat(4096);
        let mut bench = Bench::new();
        assert_eq!(bench.submit(&format!("{system}|first")), 0);
        assert_eq!(bench.submit(&format!("{system}|second")), 0, "a free slot on the replica holding the system prompt");
        assert_eq!(bench.submit(&format!("{system}|third")), 1, "replica 0 is full");
        assert_eq!(bench.submit(&format!("{system}|fourth")), 1, "replica 1 now holds the shared prefix too");
    }

    /// **An idle extra replica that the manager releases under memory pressure is forgotten.** What was routed to it is gone with
    /// its cache, so the next turn of that conversation goes where a prefill is cheapest, not to a replica that must be rebuilt.
    #[test]
    fn a_released_replica_no_longer_attracts_its_conversations() {
        let system = "s".repeat(4096);
        let mut bench = Bench::new();
        bench.build(0);
        assert_eq!(bench.submit("a"), 0);
        assert_eq!(bench.submit("b"), 0);
        assert_eq!(bench.submit(&conversation(&system, 0)), 1, "replica 0 is full: replica 1 takes the conversation");
        bench.build(1);
        bench.queue.clear();
        assert_eq!(bench.submit(&conversation(&system, 1)), 1, "idle but built: its cache holds the conversation");
        bench.queue.clear();
        // Another model needs the card: the manager releases the idle replica.
        assert!(bench.mgr.evict(&bench.key.replica(1)));
        assert_eq!(bench.submit(&conversation(&system, 2)), 0, "replica 1 is gone, and so is what it held");
    }

    /// Regression test for a real deadlock in an earlier version of
    /// `Executor::shutdown`: it dropped the `Executor` handle's own `tx`
    /// clone and then waited for the dispatcher's `rx.recv()` to error out
    /// -- but every lane thread ALSO holds a clone of that same sender
    /// (`done`, used to report `Msg::Done` back), so dropping only the
    /// `Executor`'s clone never actually closed the channel: the dispatcher
    /// waited forever for lanes to exit, and the lanes waited forever for
    /// the dispatcher to drop their own channel first. `shutdown` now sends
    /// an explicit `Msg::Shutdown` instead of relying on that never-firing
    /// auto-close -- this test would hang (and eventually be killed by the
    /// test harness's timeout) if that regressed.
    #[test]
    fn shutdown_returns_promptly_and_is_idempotent() {
        let builds = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0);
        let models: Vec<Arc<dyn ResidentModel>> = vec![Arc::new(Slow { name: "a".into(), vram: GB, ms: 10, builds })];
        let exec = Executor::start(models, budgets, Policy::default());
        submit_wait(&exec, &["a"]); // real GPU-lane work before teardown, like a_second_generate_reuses_the_hot_sharded_instance

        let t = Instant::now();
        exec.shutdown();
        assert!(t.elapsed() < Duration::from_secs(5), "shutdown took {:?} -- looks hung, not just slow", t.elapsed());

        // Idempotent: a second call must not hang or panic either (the
        // handles are already taken, so this is a no-op join of nothing).
        exec.shutdown();

        // The dispatcher is genuinely gone: a submit after shutdown must not
        // panic (Executor::submit already swallows a closed-channel send
        // error), and must never receive a reply.
        let (tx, rx) = channel();
        exec.submit(Job::new("a", "run", Invocation::new()).reply(move |r| {
            let _ = tx.send(r);
        }));
        assert!(rx.recv_timeout(Duration::from_millis(200)).is_err(), "a submit after shutdown must never be scheduled");
    }

    #[test]
    fn same_model_batches_and_evicts() {
        let builds = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 2 * GB); // 22 usable
        let models: Vec<Arc<dyn ResidentModel>> = vec![
            Arc::new(Slow { name: "a".into(), vram: 20 * GB, ms: 30, builds: builds.clone() }),
            Arc::new(Slow { name: "b".into(), vram: 20 * GB, ms: 30, builds: builds.clone() }),
        ];
        let exec = Executor::start(models, budgets, Policy::default());
        // 12 jobs to `a`: while the first runs the rest queue and batch on one build.
        submit_wait(&exec, &["a"; 12]);
        let s = exec.stats();
        assert!(s.max_batch >= 2, "expected batching, max_batch={}", s.max_batch);
        // `b` (20 GB) can't fit beside `a` (20 GB) on the 22 GB card → `a` evicted.
        submit_wait(&exec, &["b"]);
        let s = exec.stats();
        assert!(s.evictions >= 1, "expected an eviction, stats={s:?}");
        assert_eq!(s.resident, 1);
    }

    /// A model that can decode more requests per call than the scheduler
    /// policy's default cap (a continuous-batching LLM with 64 slots) says so,
    /// and the dispatcher hands it that many queued jobs in ONE call instead
    /// of the policy's `max_batch`.
    #[test]
    fn a_model_declaring_a_wider_batch_than_the_policy_receives_it() {
        struct Wide;
        struct WideInst;
        static WIDEST: AtomicU32 = AtomicU32::new(0);
        impl ResidentModel for Wide {
            fn manifest(&self) -> Manifest {
                Manifest::new("wide", "wide", vec![ActionSpec::new("run", "run")])
            }
            fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
                InstanceKey::new("wide", "default")
            }
            fn estimate(&self, _k: &InstanceKey) -> MemCost {
                MemCost::new(GB, 0)
            }
            fn batch_limit(&self) -> Option<usize> {
                Some(32)
            }
            fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
                Ok(Box::new(WideInst))
            }
        }
        impl Instance for WideInst {
            fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
                std::thread::sleep(Duration::from_millis(100));
                Ok(Outcome::new().blob("out", Blob::new(Media::Bytes, vec![1])))
            }
            fn run_batch(&mut self, a: &str, invs: &[Invocation], p: &mut dyn FnMut(usize, Progress)) -> Vec<ActionResult> {
                WIDEST.fetch_max(invs.len() as u32, Ordering::SeqCst);
                invs.iter().enumerate().map(|(i, inv)| self.run(a, inv, &mut |pr| p(i, pr))).collect()
            }
        }
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0);
        let models: Vec<Arc<dyn ResidentModel>> = vec![Arc::new(Wide)];
        let exec = Executor::start(models, budgets, Policy::default());
        // The first job occupies the instance while the other 19 queue up.
        submit_wait(&exec, &["wide"; 20]);
        assert!(WIDEST.load(Ordering::SeqCst) > Policy::default().max_batch as u32, "the model's own batch limit must override the policy cap, widest group was {}", WIDEST.load(Ordering::SeqCst));
    }

    /// A model that runs its group OPEN takes jobs that arrive while the group
    /// is already running, between its steps, and answers each job when it is
    /// done: one group, no waiting for the first request to finish.
    #[test]
    fn a_job_arriving_while_an_open_group_runs_joins_it_between_steps() {
        use crate::model::JobFeed;
        struct Open;
        struct OpenInst;
        static JOINED_WHILE_FIRST_RAN: AtomicU32 = AtomicU32::new(0);
        impl ResidentModel for Open {
            fn manifest(&self) -> Manifest {
                Manifest::new("open", "continuous", vec![ActionSpec::new("run", "run")])
            }
            fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
                InstanceKey::new("open", "default")
            }
            fn estimate(&self, _k: &InstanceKey) -> MemCost {
                MemCost::new(GB, 0)
            }
            fn batch_limit(&self) -> Option<usize> {
                Some(8)
            }
            fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
                Ok(Box::new(OpenInst))
            }
        }
        impl Instance for OpenInst {
            fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
                Ok(Outcome::new())
            }
            fn run_open(&mut self, _a: &str, invs: &[Invocation], _p: &mut dyn FnMut(usize, Progress), feed: &mut dyn JobFeed) -> bool {
                // Each job needs 5 steps of 30 ms; jobs join between steps.
                let mut active: Vec<(usize, u32)> = (0..invs.len()).map(|i| (i, 5)).collect();
                let mut next = invs.len();
                loop {
                    for _ in feed.take(8usize.saturating_sub(active.len())) {
                        if active.iter().any(|&(i, _)| i == 0) {
                            JOINED_WHILE_FIRST_RAN.fetch_add(1, Ordering::SeqCst);
                        }
                        active.push((next, 5));
                        next += 1;
                    }
                    if active.is_empty() {
                        if feed.close() {
                            return true;
                        }
                        continue;
                    }
                    std::thread::sleep(Duration::from_millis(30));
                    for a in active.iter_mut() {
                        a.1 -= 1;
                    }
                    let (done, rest): (Vec<_>, Vec<_>) = active.into_iter().partition(|a| a.1 == 0);
                    active = rest;
                    for (i, _) in done {
                        feed.finish(i, Ok(Outcome::new()));
                    }
                }
            }
        }
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0);
        let models: Vec<Arc<dyn ResidentModel>> = vec![Arc::new(Open)];
        let exec = Executor::start(models, budgets, Policy::default());
        let (tx, rx) = channel();
        let send = |tag: &'static str| {
            let tx = tx.clone();
            exec.submit(Job::new("open", "run", Invocation::new()).reply(move |r| {
                r.unwrap();
                let _ = tx.send((tag, Instant::now()));
            }));
        };
        send("first");
        std::thread::sleep(Duration::from_millis(60));
        send("second");
        let mut done = std::collections::HashMap::new();
        for _ in 0..2 {
            let (tag, at) = rx.recv_timeout(Duration::from_secs(10)).expect("both jobs are answered");
            done.insert(tag, at);
        }
        assert_eq!(JOINED_WHILE_FIRST_RAN.load(Ordering::SeqCst), 1, "the second job must join the running group");
        assert!(done["first"] < done["second"], "each job is answered when it finishes, the first before the later one");
        // `Done` follows the last reply a moment later.
        let t = Instant::now();
        while exec.stats().batches == 0 && t.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(exec.stats().batches, 1, "one group served both jobs");
    }

    /// A caller with one job is not queued behind another's flood: when the group's one slot frees, the job that
    /// starts is the quiet caller's, though six of the loud caller's jobs arrived before it.
    #[test]
    fn a_quiet_caller_starts_ahead_of_a_loud_callers_queue() {
        use crate::model::JobFeed;
        static STARTED: Mutex<Vec<String>> = Mutex::new(Vec::new());
        struct OneSlot;
        struct OneSlotInst;
        impl ResidentModel for OneSlot {
            fn manifest(&self) -> Manifest {
                Manifest::new("one-slot", "one decode slot", vec![ActionSpec::new("run", "run")])
            }
            fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
                InstanceKey::new("one-slot", "default")
            }
            fn estimate(&self, _k: &InstanceKey) -> MemCost {
                MemCost::new(GB, 0)
            }
            fn batch_limit(&self) -> Option<usize> {
                Some(1)
            }
            fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
                Ok(Box::new(OneSlotInst))
            }
        }
        impl Instance for OneSlotInst {
            fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
                Ok(Outcome::new())
            }
            fn run_open(&mut self, _a: &str, invs: &[Invocation], _p: &mut dyn FnMut(usize, Progress), feed: &mut dyn JobFeed) -> bool {
                let tag = |inv: &Invocation| inv.params["tag"].as_str().unwrap_or_default().to_string();
                let mut running: Option<usize> = None;
                let mut next = 0;
                if let Some(first) = invs.first() {
                    STARTED.lock().unwrap().push(tag(first));
                    running = Some(0);
                    next = 1;
                }
                loop {
                    if running.is_none() {
                        for inv in feed.take(1) {
                            STARTED.lock().unwrap().push(tag(&inv));
                            running = Some(next);
                            next += 1;
                        }
                    }
                    match running.take() {
                        Some(i) => {
                            std::thread::sleep(Duration::from_millis(80));
                            feed.finish(i, Ok(Outcome::new()));
                        }
                        None if feed.close() => return true,
                        None => {}
                    }
                }
            }
        }
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0);
        let exec = Executor::start(vec![Arc::new(OneSlot)], budgets, Policy::default());
        let (tx, rx) = channel();
        let send = |caller: &str, tag: &str| {
            let tx = tx.clone();
            let mut inv = Invocation::new().set("tag", serde_json::json!(tag));
            inv.scope = caller.to_string();
            exec.submit(Job::new("one-slot", "run", inv).reply(move |r| {
                r.unwrap();
                let _ = tx.send(());
            }));
        };
        send("loud", "loud-0");
        std::thread::sleep(Duration::from_millis(40));
        for n in 1..=6 {
            send("loud", &format!("loud-{n}"));
        }
        send("quiet", "quiet-0");
        for _ in 0..8 {
            rx.recv_timeout(Duration::from_secs(10)).expect("every job is answered");
        }
        let order = STARTED.lock().unwrap().clone();
        assert_eq!(order[0], "loud-0");
        assert_eq!(order[1], "quiet-0", "the quiet caller's job starts when the slot frees, not after the loud caller's six: {order:?}");
    }

    /// A streaming caller's response ends when its channel closes, and the
    /// channel's sender is the job's progress sink: a job that finished while
    /// the group kept running must let go of its sink at once, or every
    /// stream in the group ends only when the longest request does.
    #[test]
    fn a_finished_job_releases_its_progress_sink_while_the_group_runs_on() {
        use crate::model::JobFeed;
        struct Lockstep;
        struct LockstepInst;
        impl ResidentModel for Lockstep {
            fn manifest(&self) -> Manifest {
                Manifest::new("lockstep", "continuous", vec![ActionSpec::new("run", "run")])
            }
            fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
                InstanceKey::new("lockstep", "default")
            }
            fn estimate(&self, _k: &InstanceKey) -> MemCost {
                MemCost::new(GB, 0)
            }
            fn batch_limit(&self) -> Option<usize> {
                Some(8)
            }
            fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
                Ok(Box::new(LockstepInst))
            }
        }
        impl Instance for LockstepInst {
            fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
                Ok(Outcome::new())
            }
            fn run_open(&mut self, _a: &str, invs: &[Invocation], _p: &mut dyn FnMut(usize, Progress), feed: &mut dyn JobFeed) -> bool {
                // Job 0 needs 30 steps of 20 ms, every later job 3.
                let mut active: Vec<(usize, u32)> = (0..invs.len()).map(|i| (i, if i == 0 { 30 } else { 3 })).collect();
                let mut next = invs.len();
                loop {
                    for _ in feed.take(8usize.saturating_sub(active.len())) {
                        active.push((next, 3));
                        next += 1;
                    }
                    if active.is_empty() {
                        if feed.close() {
                            return true;
                        }
                        continue;
                    }
                    std::thread::sleep(Duration::from_millis(20));
                    for a in active.iter_mut() {
                        a.1 -= 1;
                    }
                    let (done, rest): (Vec<_>, Vec<_>) = active.into_iter().partition(|a| a.1 == 0);
                    active = rest;
                    for (i, _) in done {
                        feed.finish(i, Ok(Outcome::new()));
                    }
                }
            }
        }
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0);
        let models: Vec<Arc<dyn ResidentModel>> = vec![Arc::new(Lockstep)];
        let exec = Executor::start(models, budgets, Policy::default());
        let (long_done_tx, long_done_rx) = channel();
        exec.submit(Job::new("lockstep", "run", Invocation::new()).reply(move |_| {
            let _ = long_done_tx.send(());
        }));
        std::thread::sleep(Duration::from_millis(60));
        // The short job's stream: the receiver sees the channel close when the
        // sink (holding the only sender) is dropped.
        let (sink_tx, sink_rx) = channel::<()>();
        exec.submit(Job::new("lockstep", "run", Invocation::new()).on_progress(move |_| {
            let _ = &sink_tx;
        }));
        assert!(
            matches!(sink_rx.recv_timeout(Duration::from_millis(400)), Err(std::sync::mpsc::RecvTimeoutError::Disconnected)),
            "the short job's sink was still alive after it finished (the long job runs ~600 ms)"
        );
        assert!(long_done_rx.try_recv().is_err(), "the long job is still running when the short stream closed");
        long_done_rx.recv_timeout(Duration::from_secs(10)).expect("the long job finishes");
    }

    /// A job that can never run is answered while the group is full: the group sees the jobs
    /// waiting behind it and turns away the one it cannot serve, at once, with the job's own
    /// admission signal fired (so a streaming caller's response is not held for a slot). The
    /// job that can run keeps waiting for its slot.
    #[test]
    fn a_job_the_full_group_cannot_serve_is_refused_without_waiting_for_a_slot() {
        use crate::model::JobFeed;
        struct Full;
        struct FullInst;
        impl ResidentModel for Full {
            fn manifest(&self) -> Manifest {
                Manifest::new("full", "one slot", vec![ActionSpec::new("run", "run")])
            }
            fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
                InstanceKey::new("full", "default")
            }
            fn estimate(&self, _k: &InstanceKey) -> MemCost {
                MemCost::new(GB, 0)
            }
            fn batch_limit(&self) -> Option<usize> {
                Some(1)
            }
            fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
                Ok(Box::new(FullInst))
            }
        }
        impl Instance for FullInst {
            fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
                Ok(Outcome::new())
            }
            fn run_open(&mut self, _a: &str, invs: &[Invocation], _p: &mut dyn FnMut(usize, Progress), feed: &mut dyn JobFeed) -> bool {
                // One slot; every job needs 20 steps of 30 ms (600 ms).
                let mut active: Vec<(usize, u32)> = (0..invs.len()).map(|i| (i, 20)).collect();
                let mut next = invs.len();
                loop {
                    feed.screen(&mut |inv| inv.get_str("refuse"));
                    for _ in feed.take(1usize.saturating_sub(active.len())) {
                        active.push((next, 20));
                        next += 1;
                    }
                    if active.is_empty() {
                        if feed.close() {
                            return true;
                        }
                        continue;
                    }
                    std::thread::sleep(Duration::from_millis(30));
                    for a in active.iter_mut() {
                        a.1 -= 1;
                    }
                    let (done, rest): (Vec<_>, Vec<_>) = active.into_iter().partition(|a| a.1 == 0);
                    active = rest;
                    for (i, _) in done {
                        feed.finish(i, Ok(Outcome::new()));
                    }
                }
            }
        }
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0);
        let models: Vec<Arc<dyn ResidentModel>> = vec![Arc::new(Full)];
        let exec = Executor::start(models, budgets, Policy::default());
        let (tx, rx) = channel();
        let (admit_tx, admit_rx) = channel();
        let send = |tag: &'static str, inv: Invocation, admit: Option<std::sync::mpsc::Sender<Instant>>| {
            let tx = tx.clone();
            let mut job = Job::new("full", "run", inv).reply(move |r| {
                let _ = tx.send((tag, r.is_ok(), Instant::now()));
            });
            if let Some(admit) = admit {
                job = job.on_admit(move || {
                    let _ = admit.send(Instant::now());
                });
            }
            exec.submit(job);
        };
        send("running", Invocation::new(), None);
        std::thread::sleep(Duration::from_millis(100));
        let submitted = Instant::now();
        send("too long", Invocation::new().set("refuse", serde_json::json!("needs 99 tokens, engine capacity is 24")), Some(admit_tx));
        send("fits", Invocation::new(), None);
        let mut got = std::collections::HashMap::new();
        for _ in 0..3 {
            let (tag, ok, at) = rx.recv_timeout(Duration::from_secs(10)).expect("all three jobs are answered");
            got.insert(tag, (ok, at));
        }
        assert!(!got["too long"].0, "the job the group cannot serve gets the error");
        assert!(got["too long"].1.duration_since(submitted) < Duration::from_millis(300), "it is refused at once, not after the 600 ms the running job needs");
        assert!(admit_rx.try_recv().is_ok(), "its admission signal fired, so a streaming caller's response is not held");
        assert!(got["running"].0 && got["fits"].0);
        assert!(got["running"].1 < got["fits"].1, "the job that fits waits for its slot");
    }

    #[test]
    fn stateless_zero_cost_model_is_schedulable_on_a_gpu_only_budget() {
        // Regression: a zero-cost instance (MemCost::default(), e.g. a stateless
        // ProviderResident like `demo`) must be placeable even when only GPU
        // budgets exist - this is exactly how the D-Bus roundtrip test wires up.
        let builds = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0);
        let models: Vec<Arc<dyn ResidentModel>> = vec![Arc::new(Slow { name: "free".into(), vram: 0, ms: 1, builds })];
        let exec = Executor::start(models, budgets, Policy::default());
        assert!(exec.run_blocking("free", "run", Invocation::new(), |_| {}).is_ok());
    }

    #[test]
    fn unknown_model_replies_error() {
        let exec = Executor::start(vec![], Budgets::new(), Policy::default());
        assert!(exec.run_blocking("nope", "x", Invocation::new(), |_| {}).is_err());
    }

    /// A model whose activation always fails.
    struct BadActivate;
    impl ResidentModel for BadActivate {
        fn manifest(&self) -> Manifest {
            Manifest::new("bad", "always fails to activate", vec![ActionSpec::new("run", "run")])
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
            InstanceKey::new("bad", "default")
        }
        fn estimate(&self, _k: &InstanceKey) -> MemCost {
            MemCost::new(GB, 0)
        }
        fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
            Err("checkpoint not found: /nope.safetensors".into())
        }
    }

    /// REGRESSION (2026-07-30 wedge): an activation failure must (1) reply the
    /// error to every queued job of the group - never silence - and (2) leave the
    /// scheduler fully alive for other models. The old code broke out of the
    /// assign round on any claim error: the jobs waited forever and every later
    /// Run on ANY model queued behind them.
    #[test]
    fn activation_failure_replies_errors_and_does_not_wedge_the_executor() {
        let builds = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0);
        let models: Vec<Arc<dyn ResidentModel>> = vec![
            Arc::new(BadActivate),
            Arc::new(Slow { name: "good".into(), vram: GB, ms: 5, builds: builds.clone() }),
        ];
        let exec = Executor::start(models, budgets, Policy::default());

        // several queued jobs on the failing model: ALL get the error
        let (tx, rx) = channel();
        for _ in 0..3 {
            let tx = tx.clone();
            exec.submit(Job::new("bad", "run", Invocation::new()).reply(move |r| { let _ = tx.send(r); }));
        }
        for _ in 0..3 {
            let r = rx.recv_timeout(Duration::from_secs(5)).expect("reply must arrive, not hang");
            let e = r.expect_err("activation failure must surface");
            assert!(e.contains("checkpoint not found"), "err: {e}");
        }
        // the executor is still alive: a good model runs fine afterwards
        let ok = exec.run_blocking("good", "run", Invocation::new(), |_| {});
        assert!(ok.is_ok(), "executor wedged after activation failure: {ok:?}");
        // and the failed claim's budget was unwound (nothing resident from `bad`)
        assert_eq!(exec.stats().resident, 1, "only the good instance is resident");
        // budget really freed: `bad` can be retried and fails cleanly again
        assert!(exec.run_blocking("bad", "run", Invocation::new(), |_| {}).is_err());
    }

    /// A model whose activate() or run() PANICS (not Err) - the shape a truncated
    /// checkpoint used to produce inside a lane before mmap validation existed,
    /// and the shape any latent model bug still can.
    struct Panicky {
        name: String,
        panic_in_activate: bool,
    }
    struct PanickyInst;
    impl ResidentModel for Panicky {
        fn manifest(&self) -> Manifest {
            Manifest::new(&self.name, "panics", vec![ActionSpec::new("run", "run")])
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
            InstanceKey::new(&self.name, "default")
        }
        fn estimate(&self, _k: &InstanceKey) -> MemCost {
            MemCost::new(GB, 0)
        }
        fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
            if self.panic_in_activate {
                panic!("simulated activation panic (e.g. corrupt checkpoint)");
            }
            Ok(Box::new(PanickyInst))
        }
    }
    impl Instance for PanickyInst {
        fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
            panic!("simulated run_batch panic");
        }
    }

    /// SPEC (audit F1): a panic in a lane - during activate() or run_batch() -
    /// must (1) reply an error to every job of the group, never hang the
    /// waiters, and (2) deliver Msg::Done so the dispatcher clears busy/running
    /// and the DEVICE AND MODEL both stay schedulable. Before panic isolation
    /// the lane thread died silently and the device + model were wedged forever.
    #[test]
    fn a_panicking_lane_replies_errors_and_the_device_recovers() {
        for panic_in_activate in [true, false] {
            let builds = Arc::new(AtomicU32::new(0));
            let mut budgets = Budgets::new();
            budgets.set(Device::Gpu(0), 24 * GB, 0); // ONE device: a wedge would block everything
            let models: Vec<Arc<dyn ResidentModel>> = vec![
                Arc::new(Panicky { name: "boom".into(), panic_in_activate }),
                Arc::new(Slow { name: "good".into(), vram: GB, ms: 1, builds: builds.clone() }),
            ];
            let exec = Executor::start(models, budgets, Policy::default());

            // Every queued job on the panicking model gets an error reply, not a hang.
            let (tx, rx) = channel();
            for _ in 0..3 {
                let tx = tx.clone();
                exec.submit(Job::new("boom", "run", Invocation::new()).reply(move |r| {
                    let _ = tx.send(r);
                }));
            }
            for _ in 0..3 {
                let r = rx.recv_timeout(Duration::from_secs(5)).expect("reply must arrive, not hang (panic_in_activate={panic_in_activate})");
                let e = r.expect_err("a panicked group must surface an error");
                assert!(e.contains("panic"), "err: {e}");
            }

            // The ONLY device recovered: another model runs on it afterwards.
            let ok = exec.run_blocking("good", "run", Invocation::new(), |_| {});
            assert!(ok.is_ok(), "device wedged after a lane panic (panic_in_activate={panic_in_activate}): {ok:?}");
            // The claim was unwound (nothing from `boom` left resident or charged).
            assert_eq!(exec.stats().resident, 1, "only the good instance may be resident");
            // And the panicking model itself stays schedulable - it fails again
            // cleanly (fresh build each time) instead of being silently dead.
            assert!(exec.run_blocking("boom", "run", Invocation::new(), |_| {}).is_err());
            assert!(exec.run_blocking("good", "run", Invocation::new(), |_| {}).is_ok());
        }
    }

    /// A model whose `run` unwinds with a payload that is not a string: a full
    /// card's [`gpu_core::DeviceOutOfMemory`] escaping a step that does not catch
    /// it, or a value thrown with `panic_any`.
    type MakePayload = fn() -> Box<dyn std::any::Any + Send>;
    struct ThrowsPayload {
        payload: MakePayload,
    }
    struct ThrowsPayloadInst(MakePayload);
    impl ResidentModel for ThrowsPayload {
        fn manifest(&self) -> Manifest {
            Manifest::new("thrower", "throws", vec![ActionSpec::new("run", "run")])
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
            InstanceKey::new("thrower", "default")
        }
        fn estimate(&self, _k: &InstanceKey) -> MemCost {
            MemCost::new(GB, 0)
        }
        fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
            Ok(Box::new(ThrowsPayloadInst(self.payload)))
        }
    }
    impl Instance for ThrowsPayloadInst {
        fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
            std::panic::resume_unwind((self.0)())
        }
    }

    /// SPEC: a lane panic whose payload is not a string still says what it was.
    /// On 2026-11-26 a 27B server logged `panicked while running: non-string
    /// panic payload` four times and nothing else: the one fact the operator
    /// needed (a full card? which value?) was thrown away at the catch site.
    #[test]
    fn a_lane_panic_with_a_non_string_payload_names_what_it_was() {
        let cases: [(MakePayload, &str); 3] = [
            (|| Box::new(gpu_core::DeviceOutOfMemory { bytes: 4096, what: "kv pool".into(), detail: "CUDA_ERROR_OUT_OF_MEMORY".into() }), "device out of memory allocating 4096 bytes for kv pool"),
            // A payload caught from one thread and thrown again boxed once more.
            (|| Box::new(Box::new("inner message") as Box<dyn std::any::Any + Send>), "inner message"),
            (|| Box::new(7u32), "payload of a type"),
        ];
        for (payload, expected) in cases {
            let mut budgets = Budgets::new();
            budgets.set(Device::Gpu(0), 24 * GB, 0);
            let exec = Executor::start(vec![Arc::new(ThrowsPayload { payload }) as Arc<dyn ResidentModel>], budgets, Policy::default());
            let e = exec.run_blocking("thrower", "run", Invocation::new(), |_| {}).expect_err("a panicked run is an error");
            assert!(e.contains("panicked while running") && e.contains(expected), "expected {expected:?} in: {e}");
            assert!(!e.contains("non-string panic payload"), "the payload is described, not dropped: {e}");
        }
    }

    /// An `Instance` whose `run` panics (e.g. "device lost" mid-run - the real
    /// fault this regression is named for) AND whose `Drop` ALSO panics -
    /// modeling a third-party GPU backend's own internal teardown panicking a
    /// SECOND time when it discovers the device is already lost (observed
    /// verbatim: `wgpu-core`'s device-poll-on-drop hits the same fault its
    /// caller already panicked on). This second panic fires while
    /// `ResidencyManager::build_failed` drops the removed `InstanceHandle` --
    /// on the DISPATCHER thread, not a lane.
    struct DropPanics;
    impl Instance for DropPanics {
        fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
            panic!("simulated run panic (e.g. device lost mid-run)");
        }
    }
    impl Drop for DropPanics {
        fn drop(&mut self) {
            panic!("simulated drop panic (e.g. wgpu-core's own poll-on-drop hitting an already-lost device)");
        }
    }
    struct DropPanicsModel;
    impl ResidentModel for DropPanicsModel {
        fn manifest(&self) -> Manifest {
            Manifest::new("boom", "drop-panics", vec![ActionSpec::new("run", "run")])
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
            InstanceKey::new("boom", "default")
        }
        fn estimate(&self, _k: &InstanceKey) -> MemCost {
            MemCost::new(GB, 0)
        }
        fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
            Ok(Box::new(DropPanics))
        }
    }

    /// SPEC: a panic while DROPPING a failed claim's instance -- runs on the
    /// DISPATCHER thread (inside `on_msg`'s `Msg::Done` handling, via
    /// `ResidencyManager::build_failed`'s `instances.remove`), not a lane --
    /// must not kill the dispatcher. Before this fix it did: the dispatcher
    /// thread owns the whole `ResidencyManager` and every lane's routing, so
    /// its death silently wedges EVERY OTHER model on the server, not just the
    /// one that hit the fault (the exact failure mode `a_panicking_lane_
    /// replies_errors_and_the_device_recovers` already covers for a LANE
    /// panic; this is its dispatcher-thread sibling).
    #[test]
    fn a_panic_while_dropping_a_failed_instance_does_not_wedge_the_dispatcher() {
        let builds = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0); // ONE device, same as the lane-panic test
        let models: Vec<Arc<dyn ResidentModel>> = vec![Arc::new(DropPanicsModel), Arc::new(Slow { name: "good".into(), vram: GB, ms: 1, builds })];
        let exec = Executor::start(models, budgets, Policy::default());

        // "boom" fails (its run() panics, then its Drop panics AGAIN while the
        // claim unwinds, on the thread the failed instance is dropped on, so
        // its memory must still come back) -- the caller must still
        // get a reply, not hang. `run_blocking`'s own recv is unbounded, so
        // this call itself would hang forever pre-fix -- exactly the failure
        // this regression exists to catch. Bounded via a plain submit +
        // recv_timeout (matching `a_panicking_lane_...`'s own pattern) so a
        // real wedge fails the test instead of hanging the whole suite.
        let (tx, rx) = channel();
        exec.submit(Job::new("boom", "run", Invocation::new()).reply(move |r| {
            let _ = tx.send(r);
        }));
        let err = rx.recv_timeout(Duration::from_secs(5)).expect("boom must reply, not hang");
        assert!(err.is_err(), "a run()-panicking instance must reply an error");

        // The real assertion: the DISPATCHER survived dropping it. A
        // completely unrelated model, submitted after, must still get
        // scheduled and run -- bounded the same way, for the same reason.
        let (tx2, rx2) = channel();
        exec.submit(Job::new("good", "run", Invocation::new()).reply(move |r| {
            let _ = tx2.send(r);
        }));
        let ok = rx2.recv_timeout(Duration::from_secs(5)).expect("dispatcher wedged after a panic while dropping a failed instance -- 'good' never replied");
        assert!(ok.is_ok(), "an unrelated model must still run after the dispatcher survives a drop panic: {ok:?}");
    }

    /// The residency accessor (`Executor::residency`) round-trips a query through
    /// the dispatcher and reports every placed instance + every device budget. After
    /// a run the instance stays resident (released, not evicted), so it must appear
    /// in the report with its device, tier, and memory cost, and its bytes must be
    /// accounted against the placed device's budget.
    #[test]
    fn residency_accessor_reports_placed_instances_and_budgets() {
        let builds = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 2 * GB).set(Device::Cpu, 8 * GB, 0);
        let models: Vec<Arc<dyn ResidentModel>> = vec![Arc::new(Slow { name: "a".into(), vram: 10 * GB, ms: 3, builds })];
        let exec = Executor::start(models, budgets, Policy::default());
        exec.run_blocking("a", "run", Invocation::new(), |_| {}).unwrap();

        let report = exec.residency();
        // The placed instance is reported on GPU 0 at its 10 GB cost, Hot.
        let p = report.placements.iter().find(|p| p.key.model == "a").expect("instance 'a' resident");
        assert_eq!(p.device, Device::Gpu(0));
        assert_eq!(p.tier, crate::Tier::Hot);
        assert_eq!(p.mem, 10 * GB);
        // Budgets cover every device, deterministically ordered (CPU first), with the
        // 10 GB accounted against GPU 0's `used`.
        assert_eq!(report.budgets.first().map(|b| b.device), Some(Device::Cpu));
        let gpu = report.budgets.iter().find(|b| b.device == Device::Gpu(0)).expect("gpu budget");
        assert_eq!(gpu.total, 24 * GB);
        assert_eq!(gpu.reserved, 2 * GB);
        assert!(gpu.used >= 10 * GB, "used={} should include the resident instance", gpu.used);
    }

    /// A model whose activation is SLOW (weight load / NPU graph compile).
    struct SlowActivate {
        ms: u64,
    }
    impl ResidentModel for SlowActivate {
        fn manifest(&self) -> Manifest {
            Manifest::new("slowboot", "slow activation", vec![ActionSpec::new("run", "run")])
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
            InstanceKey::new("slowboot", "default")
        }
        fn estimate(&self, _k: &InstanceKey) -> MemCost {
            MemCost::new(GB, 0)
        }
        fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
            std::thread::sleep(Duration::from_millis(self.ms));
            Ok(Box::new(SlowInst { ms: 1 }))
        }
    }

    /// REGRESSION: a ZERO-cost (stateless) model must be schedulable. demo/
    /// imageops have MemCost::default() == 0/0/0; the old pick_device had no
    /// branch for that, so their jobs were unplaceable and hung forever.
    #[test]
    fn zero_cost_stateless_model_is_schedulable() {
        struct Free;
        struct FreeInst;
        impl ResidentModel for Free {
            fn manifest(&self) -> Manifest {
                Manifest::new("free", "stateless", vec![ActionSpec::new("run", "run")])
            }
            fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
                InstanceKey::new("free", "stateless")
            }
            fn estimate(&self, _k: &InstanceKey) -> MemCost {
                MemCost::default() // 0 vram / 0 ram / 0 npu - the demo case
            }
            fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
                Ok(Box::new(FreeInst))
            }
        }
        impl Instance for FreeInst {
            fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
                Ok(Outcome::new().blob("out", Blob::new(Media::Bytes, vec![7])))
            }
        }
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Cpu, 8 * GB, 0);
        let exec = Executor::start(vec![Arc::new(Free)], budgets, Policy::default());
        let r = exec.run_blocking("free", "run", Invocation::new(), |_| {});
        assert!(r.is_ok(), "stateless model must run, got {r:?}");
    }

    /// REGRESSION (dispatcher panic, 2026-07-30): `choose_next` returns a group
    /// **id** (an index into `rows`), not an index into the FILTERED `placeable`
    /// slice. With one group unplaceable (here: `b` only fits the busy GPU 0),
    /// the old `placeable[gid]` was out of bounds - the dispatcher died and every
    /// later call on any model got "executor worker gone".
    #[test]
    fn filtered_unplaceable_group_does_not_kill_the_dispatcher() {
        let builds = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 8 * GB, 0);
        let models: Vec<Arc<dyn ResidentModel>> = vec![
            Arc::new(Slow { name: "a".into(), vram: 10 * GB, ms: 250, builds: builds.clone() }),
            Arc::new(Slow { name: "b".into(), vram: 20 * GB, ms: 5, builds: builds.clone() }),
            Arc::new(Slow { name: "c".into(), vram: 4 * GB, ms: 5, builds: builds.clone() }),
        ];
        let exec = Executor::start(models, budgets, Policy::default());
        let (tx, rx) = channel();
        // a occupies GPU 0; while it runs, b (only fits the busy GPU 0) is
        // unplaceable and filtered; c (fits GPU 1) must still be scheduled.
        for m in ["a", "b", "c"] {
            let tx = tx.clone();
            exec.submit(Job::new(m, "run", Invocation::new()).reply(move |r| { let _ = tx.send(r); }));
        }
        for _ in 0..3 {
            rx.recv_timeout(Duration::from_secs(5))
                .expect("all three must complete (dispatcher alive)")
                .unwrap();
        }
    }

    /// A model larger than every device's budget is refused at once, and the refusal carries a class and a reason a client can
    /// act on (it names the model and sizes, no path), instead of the generic "failed to process" an unclassed error becomes.
    #[test]
    fn a_model_larger_than_every_budget_is_refused_with_a_classed_reason() {
        let builds = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Cpu, 8 * GB, 0);
        let models: Vec<Arc<dyn ResidentModel>> = vec![Arc::new(Slow { name: "huge".into(), vram: 200 * GB, ms: 5, builds })];
        let exec = Executor::start(models, budgets, Policy::default());
        let err = exec.run_blocking("huge", "run", Invocation::new(), |_| {}).expect_err("a model that fits nowhere cannot run");
        let (class, reason) = capability::classify(&err).unwrap_or_else(|| panic!("the refusal is not classed: {err}"));
        assert_eq!(class, capability::FailureClass::FailedToLoad, "{err}");
        assert!(reason.contains("huge") && reason.contains("budget"), "the reason names the model and the budget: {reason}");
    }

    /// REGRESSION: activation runs on the device's LANE, never the dispatcher.
    /// While one model's activation grinds (or hangs), models on other devices
    /// must keep dispatching. The old code activated inside the dispatcher's
    /// claim, freezing ALL scheduling for the duration.
    #[test]
    fn slow_activation_only_stalls_its_own_device() {
        let builds = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        let models: Vec<Arc<dyn ResidentModel>> = vec![
            Arc::new(SlowActivate { ms: 600 }),
            Arc::new(Slow { name: "fast".into(), vram: GB, ms: 5, builds: builds.clone() }),
        ];
        let exec = Executor::start(models, budgets, Policy::default());

        let (stx, srx) = channel();
        exec.submit(Job::new("slowboot", "run", Invocation::new()).reply(move |r| { let _ = stx.send(r); }));
        // While slowboot activates on its lane, `fast` must complete quickly.
        let t = Instant::now();
        let ok = exec.run_blocking("fast", "run", Invocation::new(), |_| {});
        let fast_elapsed = t.elapsed();
        assert!(ok.is_ok());
        assert!(fast_elapsed < Duration::from_millis(300),
                "fast model blocked behind another model's activation: {fast_elapsed:?}");
        // and slowboot itself still completes
        assert!(srx.recv_timeout(Duration::from_secs(5)).expect("slowboot reply").is_ok());
    }

    /// A model whose `run` blocks until a shared gate is released - so a job can be
    /// held mid-flight while the test inspects the executor. `entered` flips once the
    /// lane is actually executing the job (so the test can wait for the running
    /// state deterministically, with no sleeps-as-timing).
    struct Gated {
        name: String,
        vram: u64,
        entered: Arc<AtomicU32>,
        release: Arc<AtomicBool>,
    }
    struct GatedInst {
        entered: Arc<AtomicU32>,
        release: Arc<AtomicBool>,
    }
    impl ResidentModel for Gated {
        fn manifest(&self) -> Manifest {
            Manifest::new(&self.name, "gated", vec![ActionSpec::new("run", "run")])
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
            InstanceKey::new(&self.name, "default")
        }
        fn estimate(&self, _k: &InstanceKey) -> MemCost {
            MemCost::new(self.vram, 0)
        }
        fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
            Ok(Box::new(GatedInst { entered: self.entered.clone(), release: self.release.clone() }))
        }
    }
    impl Instance for GatedInst {
        fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
            self.entered.fetch_add(1, Ordering::SeqCst);
            // Block until released - bounded so a bug can never hang the suite.
            let start = Instant::now();
            while !self.release.load(Ordering::SeqCst) {
                if start.elapsed() > Duration::from_secs(5) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            Ok(Outcome::new().blob("out", Blob::new(Media::Bytes, vec![1])))
        }
    }

    /// `Executor::in_flight` reports both a RUNNING job (claimed onto a lane) and a
    /// QUEUED one (still waiting), with stable, monotonic submit-order ids. Two
    /// 20 GB models on a 24 GB card: only one fits, so while `a` runs (gated) `b`
    /// cannot be placed and sits queued - a deterministic queued+running mix.
    #[test]
    fn in_flight_reports_queued_and_running_jobs_with_monotonic_ids() {
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0);
        let entered = Arc::new(AtomicU32::new(0));
        let release = Arc::new(AtomicBool::new(false));
        let models: Vec<Arc<dyn ResidentModel>> = vec![
            Arc::new(Gated { name: "a".into(), vram: 20 * GB, entered: entered.clone(), release: release.clone() }),
            Arc::new(Gated { name: "b".into(), vram: 20 * GB, entered: entered.clone(), release: release.clone() }),
        ];
        let exec = Executor::start(models, budgets, Policy::default());

        let (tx, rx) = channel();
        let (ta, tb) = (tx.clone(), tx.clone());
        exec.submit(Job::new("a", "run", Invocation::new()).reply(move |r| { let _ = ta.send(r); }));
        exec.submit(Job::new("b", "run", Invocation::new()).reply(move |r| { let _ = tb.send(r); }));

        // Wait until `a` is genuinely running on its lane (no timing guesswork).
        let start = Instant::now();
        while entered.load(Ordering::SeqCst) == 0 {
            assert!(start.elapsed() < Duration::from_secs(5), "gated run never started");
            std::thread::sleep(Duration::from_millis(2));
        }

        let jobs = exec.in_flight();
        // Both jobs are in flight: exactly one running, one queued (only one 20 GB
        // model fits the card). Which model the scheduler picked to run is not fixed,
        // so assert the split by phase, not by name.
        let running: Vec<_> = jobs.iter().filter(|j| j.phase == "running").collect();
        let queued: Vec<_> = jobs.iter().filter(|j| j.phase == "queued").collect();
        assert_eq!(running.len(), 1, "exactly one running, jobs={jobs:?}");
        assert_eq!(queued.len(), 1, "exactly one queued, jobs={jobs:?}");
        assert_eq!(running[0].action, "run");
        // Ids are monotonic in SUBMIT order (independent of which was scheduled): `a`
        // submitted first, so its id is the smaller one.
        let a = jobs.iter().find(|j| j.model == "a").expect("a in flight");
        let b = jobs.iter().find(|j| j.model == "b").expect("b in flight");
        assert!(a.id < b.id, "ids must be monotonic in submit order: a={} b={}", a.id, b.id);
        assert!(jobs.iter().all(|j| j.since_ms < 5_000), "since_ms should be a small elapsed, jobs={jobs:?}");

        // Release: both finish and the in-flight list drains.
        release.store(true, Ordering::SeqCst);
        rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        // The list drains once both groups' `Done` land (which the lane sends just
        // after each reply - so poll rather than assume it is already processed).
        let start = Instant::now();
        while !exec.in_flight().is_empty() {
            assert!(start.elapsed() < Duration::from_secs(5), "in-flight never drained: {:?}", exec.in_flight());
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn register_makes_a_model_immediately_listed_and_schedulable() {
        let builds = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0);
        // Starts with nothing registered -- a model discovered later (e.g. a
        // just-completed model-store fetch) is the case this seam exists for.
        let exec = Executor::start(vec![], budgets, Policy::default());
        assert!(exec.manifests().is_empty());

        let model: Arc<dyn ResidentModel> = Arc::new(Slow { name: "late".into(), vram: GB, ms: 5, builds: builds.clone() });
        exec.register(model);

        // The manifest snapshot reflects the registration synchronously --
        // register() returns only after updating it, before the dispatcher
        // even sees the message.
        let names: Vec<String> = exec.manifests().iter().map(|m| m.model.clone()).collect();
        assert_eq!(names, vec!["late".to_string()]);

        // And it is schedulable: a Submit enqueued right after register()
        // returns finds it, because both share one FIFO channel.
        let elapsed = submit_wait(&exec, &["late"]);
        assert!(elapsed < Duration::from_secs(2), "registered model never ran in time: {elapsed:?}");
        assert_eq!(builds.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn register_if_absent_is_atomically_idempotent_under_real_concurrency() {
        // A supplier's own single-flight gate only serializes callers that
        // overlap in time (see crates/cli/src/supply.rs's `ensure`) -- a
        // straggler landing after the gate tears down calls `register`-shaped
        // code completely unguarded. `register_if_absent` must still produce
        // exactly ONE manifest entry even when every caller races it with no
        // gate at all, which is the harder bar `register` alone does not clear
        // (a plain check-then-`register()` from separate calls is a TOCTOU).
        let mut budgets = Budgets::new();
        budgets.set(Device::Cpu, 1 << 30, 0);
        let exec = Executor::start(vec![], budgets, Policy::default());

        let builds = Arc::new(AtomicU32::new(0));
        let handles: Vec<_> = (0..16)
            .map(|_| {
                let exec = exec.clone();
                let builds = builds.clone();
                std::thread::spawn(move || {
                    let model: Arc<dyn ResidentModel> = Arc::new(Slow { name: "racy".into(), vram: 0, ms: 0, builds: builds.clone() });
                    exec.register_if_absent(model)
                })
            })
            .collect();
        let newly_registered = handles.into_iter().map(|h| h.join().unwrap()).filter(|&b| b).count();

        assert_eq!(newly_registered, 1, "exactly one of the 16 racing callers must see itself as the first to register");
        let names: Vec<String> = exec.manifests().iter().map(|m| m.model.clone()).collect();
        assert_eq!(names, vec!["racy".to_string()], "the manifest list must carry exactly one entry, not one per racing caller");
    }

    // ------------------------------------------------------------ multi-device

    /// A fake model spanning BOTH gpu0 and gpu1 at once - the `Executor`-level
    /// twin of `manager.rs`'s `MultiFake`, driven through the FULL dispatcher +
    /// lane machinery instead of `ResidencyManager` directly. Its plain
    /// `ResidentModel::estimate`/`activate` are deliberately unusable (zero
    /// cost, hard error) - exactly `Int8ThinkerResident`'s real shape - so any
    /// test that succeeds here proves the model ran via `claim_multi`, never
    /// `claim`.
    struct MultiFake {
        name: String,
        per_gpu: u64,
        live: Arc<AtomicU32>,
    }
    struct MultiFakeInst {
        live: Arc<AtomicU32>,
    }
    impl Drop for MultiFakeInst {
        fn drop(&mut self) {
            self.live.fetch_sub(1, Ordering::SeqCst);
        }
    }
    impl ResidentModel for MultiFake {
        fn manifest(&self) -> Manifest {
            Manifest::new(&self.name, "fake multi", vec![ActionSpec::new("run", "run")])
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
            InstanceKey::new(&self.name, "default")
        }
        fn estimate(&self, _k: &InstanceKey) -> MemCost {
            MemCost::new(0, 0) // never consulted -- registered ONLY via register_multi
        }
        fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
            Err("MultiFake: single-device activate is not this model's contract".to_string())
        }
    }
    impl MultiDeviceResidentModel for MultiFake {
        fn estimate_multi(&self, _k: &InstanceKey) -> MultiDeviceCost {
            MultiDeviceCost::new(vec![(Device::Gpu(0), self.per_gpu), (Device::Gpu(1), self.per_gpu)], 0)
        }
        fn activate_multi(&self, _k: &InstanceKey, devices: &[Device]) -> Result<Box<dyn Instance>, String> {
            assert_eq!(devices, [Device::Gpu(0), Device::Gpu(1)], "activate_multi must see exactly the devices estimate_multi named");
            self.live.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(MultiFakeInst { live: self.live.clone() }))
        }
    }
    impl Instance for MultiFakeInst {
        fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
            Ok(Outcome::new().blob("out", Blob::new(Media::Bytes, vec![1])))
        }
    }

    /// A server whose every card runs a workload that does not lend it (a fine-tune holding its card for the whole run)
    /// cannot serve: it says so (`Stats::serving_held`), so a router stops sending it requests that would wait, making
    /// no token until the run ends (13-41 queued on each training card, knowledge #611). A workload that lends its
    /// card while it waits does not hold it, and the card serves again once the run ends.
    #[test]
    fn a_card_running_a_workload_that_does_not_lend_it_is_held_from_serving() {
        struct Train(Arc<AtomicBool>);
        struct TrainInst(Arc<AtomicBool>);
        impl ResidentModel for Train {
            fn manifest(&self) -> Manifest {
                Manifest::new("train", "a workload", vec![ActionSpec::new("run", "run")])
            }
            fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
                InstanceKey::new("train", "default")
            }
            fn estimate(&self, _k: &InstanceKey) -> MemCost {
                MemCost::new(4 * GB, 0)
            }
            fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
                Ok(Box::new(TrainInst(self.0.clone())))
            }
            fn transient(&self) -> bool {
                true
            }
        }
        impl Instance for TrainInst {
            fn run(&mut self, _a: &str, inv: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
                let wait = || {
                    while !self.0.load(Ordering::SeqCst) {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                };
                if inv.get_bool("lend").unwrap_or(false) {
                    inv.lease.lent(wait);
                } else {
                    wait();
                }
                Ok(Outcome::new())
            }
        }
        let held = |exec: &Executor, want: bool| {
            let deadline = Instant::now() + Duration::from_secs(10);
            while exec.stats().serving_held != want && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(10));
            }
            exec.stats().serving_held
        };
        let release = Arc::new(AtomicBool::new(false));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0);
        let exec = Executor::start(vec![Arc::new(Train(release.clone()))], budgets, Policy::default());
        assert!(!exec.stats().serving_held, "an idle server serves");
        for (lend, holds) in [(false, true), (true, false)] {
            release.store(false, Ordering::SeqCst);
            let (tx, rx) = channel();
            exec.submit(Job::new("train", "run", Invocation::new().set("lend", serde_json::json!(lend))).reply(move |r| tx.send(r).unwrap()));
            std::thread::sleep(Duration::from_millis(200));
            assert_eq!(held(&exec, holds), holds, "a run that lends its card: {lend}");
            release.store(true, Ordering::SeqCst);
            rx.recv_timeout(Duration::from_secs(10)).expect("answered").unwrap();
            assert!(!held(&exec, false), "the card serves again once the run ends");
        }
        exec.shutdown();
    }

    /// Every served model advertises how many of its sequences the server decodes at once, a multi-device one too:
    /// the 27B, registered multi-device, named no bound, so a router compared its load with the server's nominal sum of
    /// every model (3466) and sent 244 requests to one card (knowledge #610).
    #[test]
    fn a_multi_device_model_advertises_its_decode_slots_too() {
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        let exec = Executor::start(vec![], budgets, Policy::default());
        exec.register_multi(Arc::new(MultiFake { name: "int8thinker".into(), per_gpu: GB, live: Arc::default() }));
        assert_eq!(exec.model_decode_slots("int8thinker"), Some(1), "a model declaring no batch decodes one sequence");
        assert_eq!(exec.slot_group("int8thinker").as_deref(), Some("int8thinker"));
        exec.shutdown();
    }

    /// A model's advertised decode slots are what its scheduler admits now, not its nominal batch: a card short of
    /// memory runs fewer sequences at once ("at most 30-32 run at once" on a 64-wide 27B), and a router that sends it
    /// its nominal batch queues the rest on it.
    #[test]
    fn a_models_decode_slots_are_the_width_its_scheduler_admits_now() {
        use crate::model::JobFeed;
        const BATCH: usize = 64;
        const ADMITTED: usize = 30;
        struct Wide(Arc<AtomicBool>);
        struct WideInst(Arc<AtomicBool>);
        impl ResidentModel for Wide {
            fn manifest(&self) -> Manifest {
                Manifest::new("wide", "a batching model", vec![ActionSpec::new("run", "run")])
            }
            fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
                InstanceKey::new("wide", "default")
            }
            fn estimate(&self, _k: &InstanceKey) -> MemCost {
                MemCost::new(GB, 0)
            }
            fn batch_limit(&self) -> Option<usize> {
                Some(BATCH)
            }
            fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
                Ok(Box::new(WideInst(self.0.clone())))
            }
        }
        impl Instance for WideInst {
            fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
                Ok(Outcome::new())
            }
            fn run_open(&mut self, _a: &str, invs: &[Invocation], _p: &mut dyn FnMut(usize, Progress), feed: &mut dyn JobFeed) -> bool {
                while !self.0.load(Ordering::SeqCst) {
                    feed.publish(vec![(crate::ADMITTED_WIDTH.to_string(), serde_json::json!(ADMITTED))]);
                    std::thread::sleep(Duration::from_millis(10));
                }
                for i in 0..invs.len() {
                    feed.finish(i, Ok(Outcome::new()));
                }
                while !feed.close() {}
                true
            }
        }
        let release = Arc::new(AtomicBool::new(false));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 8 * GB, 0);
        let exec = Executor::start(vec![Arc::new(Wide(release.clone()))], budgets, Policy::default());
        assert_eq!(exec.model_decode_slots("wide"), Some(BATCH), "nothing built: the nominal batch");
        let (tx, rx) = channel();
        exec.submit(Job::new("wide", "run", Invocation::new()).reply(move |r| tx.send(r).unwrap()));
        let deadline = Instant::now() + Duration::from_secs(10);
        while exec.model_decode_slots("wide") != Some(ADMITTED) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(exec.model_decode_slots("wide"), Some(ADMITTED), "the busy instance's scheduler admits {ADMITTED}");
        release.store(true, Ordering::SeqCst);
        rx.recv_timeout(Duration::from_secs(10)).expect("answered").unwrap();
        exec.shutdown();
    }

    #[test]
    fn multi_device_model_runs_through_the_executor_and_occupies_every_device() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        let exec = Executor::start(vec![], budgets, Policy::default());
        exec.register_multi(Arc::new(MultiFake { name: "int8thinker".into(), per_gpu: 15 * GB, live: live.clone() }));

        let r = exec.run_blocking("int8thinker", "run", Invocation::new(), |_| {});
        assert!(r.is_ok(), "{r:?}");
        assert_eq!(live.load(Ordering::SeqCst), 1);

        let report = exec.residency();
        assert_eq!(report.multi_placements.len(), 1);
        assert!(report.placements.is_empty(), "a multi-device instance must not also appear in the single-device placements list");
        let mut devs = report.multi_placements[0].devices.clone();
        devs.sort_by_key(|&(d, _)| match d {
            Device::Gpu(i) => i,
            _ => u32::MAX,
        });
        assert_eq!(devs, vec![(Device::Gpu(0), 15 * GB), (Device::Gpu(1), 15 * GB)]);
        let gpu0 = report.budgets.iter().find(|b| b.device == Device::Gpu(0)).expect("gpu0 budget");
        let gpu1 = report.budgets.iter().find(|b| b.device == Device::Gpu(1)).expect("gpu1 budget");
        assert!(gpu0.used >= 15 * GB, "gpu0.used={}", gpu0.used);
        assert!(gpu1.used >= 15 * GB, "gpu1.used={}", gpu1.used);
    }

    /// A model whose defaulted context was sized to a free card, served after a co-tenant took 8 GB of it: the first
    /// request re-plans it to the card as it is, runs, and the executor's listing advertises the new context.
    #[test]
    fn a_re_planned_model_runs_and_is_listed_with_its_new_context() {
        struct Defaulted(std::sync::atomic::AtomicU64);
        impl ResidentModel for Defaulted {
            fn manifest(&self) -> Manifest {
                Manifest::new("defaulted", "a defaulted plan", vec![ActionSpec::new("run", "run")]).with_max_context_tokens(self.0.load(Ordering::SeqCst))
            }
            fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
                InstanceKey::new("defaulted", "default")
            }
            fn estimate(&self, _k: &InstanceKey) -> MemCost {
                MemCost::new(0, 0)
            }
            fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
                Err("multi-device only".to_string())
            }
            fn replan(&self, _k: &InstanceKey, usable: &[(Device, u64)]) -> Option<String> {
                let room = usable.iter().find(|(d, _)| *d == Device::Gpu(0))?.1;
                let tokens = room.checked_sub(10 * GB)? >> 20;
                (tokens < self.0.load(Ordering::SeqCst)).then(|| format!("--ctx {} -> {tokens}", self.0.swap(tokens, Ordering::SeqCst)))
            }
        }
        impl MultiDeviceResidentModel for Defaulted {
            fn estimate_multi(&self, _k: &InstanceKey) -> MultiDeviceCost {
                MultiDeviceCost::new(vec![(Device::Gpu(0), 10 * GB + (self.0.load(Ordering::SeqCst) << 20))], 0)
            }
            fn activate_multi(&self, _k: &InstanceKey, _devices: &[Device]) -> Result<Box<dyn Instance>, String> {
                Ok(Box::new(MultiFakeInst { live: Arc::new(AtomicU32::new(0)) }))
            }
        }
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0);
        let probe: CapacityProbe = Arc::new(|| vec![(Device::Gpu(0), 16 * GB)]);
        let exec = Executor::start_with_probe(vec![], budgets, Policy::default(), Some(probe));
        exec.register_multi(Arc::new(Defaulted((14 * 1024).into())));
        assert_eq!(exec.manifests()[0].max_context_tokens, Some(14 * 1024), "sized at the scan to the free card");
        // The co-tenant is seen once the dispatcher has measured the card.
        let deadline = Instant::now() + std::time::Duration::from_secs(20);
        while exec.residency().budgets.iter().find(|b| b.device == Device::Gpu(0)).is_none_or(|b| b.total > 16 * GB) {
            assert!(Instant::now() < deadline, "the capacity probe never applied");
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let r = exec.run_blocking("defaulted", "run", Invocation::new(), |_| {});
        assert!(r.is_ok(), "re-planned to the card as it is now, it runs: {r:?}");
        assert_eq!(exec.manifests()[0].max_context_tokens, Some(6 * 1024), "the listing advertises the new context");
    }

    /// A multi-only model (zero-cost `estimate`, hard-erroring `activate`) must
    /// run via `claim_multi` even when a CPU budget is ALSO present - the case
    /// that would silently break if `register_multi` ever also called
    /// `register` (a zero-cost model's PLAIN `estimate` places it on the CPU
    /// lane preferentially, per `place::pick_device`'s zero-cost branch, where
    /// `MultiFake::activate` deliberately errors).
    #[test]
    fn a_multi_only_model_is_never_claimed_on_the_single_device_path() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0).set(Device::Cpu, 128 * GB, 0);
        let exec = Executor::start(vec![], budgets, Policy::default());
        exec.register_multi(Arc::new(MultiFake { name: "int8thinker".into(), per_gpu: GB, live: live.clone() }));
        let r = exec.run_blocking("int8thinker", "run", Invocation::new(), |_| {});
        assert!(r.is_ok(), "must run via claim_multi, not land on the CPU lane's single-device activate: {r:?}");
        assert_eq!(live.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_hot_multi_device_instance_is_reused_not_rebuilt() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        let exec = Executor::start(vec![], budgets, Policy::default());
        exec.register_multi(Arc::new(MultiFake { name: "int8thinker".into(), per_gpu: GB, live: live.clone() }));
        assert!(exec.run_blocking("int8thinker", "run", Invocation::new(), |_| {}).is_ok());
        assert!(exec.run_blocking("int8thinker", "run", Invocation::new(), |_| {}).is_ok());
        assert_eq!(exec.stats().builds, 1, "second run must reuse the hot instance, not rebuild");
        assert_eq!(exec.stats().resident_multi, 1);
        assert_eq!(live.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn an_unknown_model_name_still_replies_no_model_even_with_multi_models_registered() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        let exec = Executor::start(vec![], budgets, Policy::default());
        exec.register_multi(Arc::new(MultiFake { name: "int8thinker".into(), per_gpu: GB, live }));
        assert!(exec.run_blocking("totally-unknown", "run", Invocation::new(), |_| {}).is_err());
    }

    /// A model whose `activate_multi` always fails.
    struct MultiBadActivate;
    impl ResidentModel for MultiBadActivate {
        fn manifest(&self) -> Manifest {
            Manifest::new("badmulti", "always fails multi activate", vec![ActionSpec::new("run", "run")])
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
            InstanceKey::new("badmulti", "default")
        }
        fn estimate(&self, _k: &InstanceKey) -> MemCost {
            MemCost::new(0, 0)
        }
        fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
            Err("not this model's contract".to_string())
        }
    }
    impl MultiDeviceResidentModel for MultiBadActivate {
        fn estimate_multi(&self, _k: &InstanceKey) -> MultiDeviceCost {
            MultiDeviceCost::new(vec![(Device::Gpu(0), GB), (Device::Gpu(1), GB)], 0)
        }
        fn activate_multi(&self, _k: &InstanceKey, _devices: &[Device]) -> Result<Box<dyn Instance>, String> {
            Err("checkpoint not found: /nope-multi.safetensors".to_string())
        }
    }

    /// Mirrors `activation_failure_replies_errors_and_does_not_wedge_the_executor`
    /// for the multi-device path: every queued job gets the error, BOTH
    /// devices' budgets are unwound (not just one - this is what distinguishes
    /// `build_failed_multi` from `build_failed`), and the executor stays alive.
    #[test]
    fn multi_device_activation_failure_replies_errors_and_unwinds_both_budgets() {
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        let exec = Executor::start(vec![], budgets, Policy::default());
        exec.register_multi(Arc::new(MultiBadActivate));

        let (tx, rx) = channel();
        for _ in 0..3 {
            let tx = tx.clone();
            exec.submit(Job::new("badmulti", "run", Invocation::new()).reply(move |r| { let _ = tx.send(r); }));
        }
        for _ in 0..3 {
            let r = rx.recv_timeout(Duration::from_secs(5)).expect("reply must arrive, not hang");
            let e = r.expect_err("activation failure must surface");
            assert!(e.contains("checkpoint not found"), "err: {e}");
        }

        let report = exec.residency();
        assert!(report.multi_placements.is_empty(), "failed multi-device claim must leave nothing resident");
        let gpu0 = report.budgets.iter().find(|b| b.device == Device::Gpu(0)).expect("gpu0 budget");
        let gpu1 = report.budgets.iter().find(|b| b.device == Device::Gpu(1)).expect("gpu1 budget");
        assert_eq!(gpu0.used, 0, "budget must be unwound on EVERY device, not just one");
        assert_eq!(gpu1.used, 0, "budget must be unwound on EVERY device, not just one");

        // the executor is still alive: an ordinary model runs fine afterwards
        exec.register(Arc::new(Slow { name: "good".into(), vram: GB, ms: 5, builds: Arc::new(AtomicU32::new(0)) }));
        assert!(exec.run_blocking("good", "run", Invocation::new(), |_| {}).is_ok());
    }

    /// A multi-device model whose `run` blocks until a shared gate is
    /// released - the multi-device twin of `Gated`/`GatedInst`, so a job can
    /// be held mid-flight while the test inspects `busy`/`in_flight`.
    struct MultiGated {
        name: String,
        per_gpu: u64,
        entered: Arc<AtomicU32>,
        release: Arc<AtomicBool>,
    }
    struct MultiGatedInst {
        entered: Arc<AtomicU32>,
        release: Arc<AtomicBool>,
    }
    impl ResidentModel for MultiGated {
        fn manifest(&self) -> Manifest {
            Manifest::new(&self.name, "gated multi", vec![ActionSpec::new("run", "run")])
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
            InstanceKey::new(&self.name, "default")
        }
        fn estimate(&self, _k: &InstanceKey) -> MemCost {
            MemCost::new(0, 0)
        }
        fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
            Err("MultiGated: single-device activate is not this model's contract".to_string())
        }
    }
    impl MultiDeviceResidentModel for MultiGated {
        fn estimate_multi(&self, _k: &InstanceKey) -> MultiDeviceCost {
            MultiDeviceCost::new(vec![(Device::Gpu(0), self.per_gpu), (Device::Gpu(1), self.per_gpu)], 0)
        }
        fn activate_multi(&self, _k: &InstanceKey, _devices: &[Device]) -> Result<Box<dyn Instance>, String> {
            Ok(Box::new(MultiGatedInst { entered: self.entered.clone(), release: self.release.clone() }))
        }
    }
    impl Instance for MultiGatedInst {
        fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
            self.entered.fetch_add(1, Ordering::SeqCst);
            let start = Instant::now();
            while !self.release.load(Ordering::SeqCst) {
                if start.elapsed() > Duration::from_secs(5) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            Ok(Outcome::new().blob("out", Blob::new(Media::Bytes, vec![1])))
        }
    }

    /// THE busy-tracking test: while a multi-device group genuinely holds
    /// BOTH gpu0 and gpu1, a single-device model that would otherwise fit
    /// trivially (1 GB on a 24 GB card) must not even be CLAIMED, let alone
    /// run - proving `busy` really gained every device the group claimed, not
    /// just its home lane's device.
    ///
    /// Uses a SECOND `Gated` instance (not `Slow`) for the single-device job
    /// so the check is deterministic rather than a timing race: if `busy`
    /// only tracked the home device (the bug this pins), the single-device
    /// job would be claimed onto the OTHER, still-idle card and its own
    /// `entered2` counter would flip within microseconds - polling
    /// `exec.in_flight()` for a `"queued"` snapshot cannot reliably observe
    /// that (a fast wrongly-scheduled job can start AND finish inside one
    /// poll interval, so the racy version of this test silently passed
    /// against the very bug it was written to catch - confirmed once by
    /// deliberately reintroducing that bug and rerunning this exact test).
    /// Blocking `single` on its own gate makes a wrongly-early start
    /// observable no matter how fast the dispatcher reacts.
    #[test]
    fn a_running_multi_device_group_makes_every_device_it_uses_busy() {
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        let entered = Arc::new(AtomicU32::new(0));
        let release = Arc::new(AtomicBool::new(false));
        let entered2 = Arc::new(AtomicU32::new(0));
        let release2 = Arc::new(AtomicBool::new(false));
        let exec = Executor::start(vec![], budgets, Policy::default());
        exec.register_multi(Arc::new(MultiGated { name: "thinker".into(), per_gpu: GB, entered: entered.clone(), release: release.clone() }));
        exec.register(Arc::new(Gated { name: "single".into(), vram: GB, entered: entered2.clone(), release: release2.clone() }));

        let (tx, rx) = channel();
        exec.submit(Job::new("thinker", "run", Invocation::new()).reply(move |r| { let _ = tx.send(r); }));
        let start = Instant::now();
        while entered.load(Ordering::SeqCst) == 0 {
            assert!(start.elapsed() < Duration::from_secs(5), "gated multi-device run never started");
            std::thread::sleep(Duration::from_millis(2));
        }

        let (stx, srx) = channel();
        exec.submit(Job::new("single", "run", Invocation::new()).reply(move |r| { let _ = stx.send(r); }));

        // Deterministic negative check over a generous window (in-process
        // scheduling reacts in microseconds either way, so 300ms is ample
        // margin, not a tight race): `single` must never enter while `thinker`
        // still holds both cards.
        let start = Instant::now();
        while start.elapsed() < Duration::from_millis(300) {
            assert_eq!(entered2.load(Ordering::SeqCst), 0, "single-device job started while both cards are held by the multi-device group");
            std::thread::sleep(Duration::from_millis(5));
        }
        let single_job = exec.in_flight().into_iter().find(|j| j.model == "single").expect("single job still in flight");
        assert_eq!(single_job.phase, "queued");

        release.store(true, Ordering::SeqCst);
        assert!(rx.recv_timeout(Duration::from_secs(5)).unwrap().is_ok());
        release2.store(true, Ordering::SeqCst);
        assert!(srx.recv_timeout(Duration::from_secs(5)).unwrap().is_ok());
    }

    #[test]
    fn evict_multi_frees_every_device_and_refuses_while_pinned() {
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        let entered = Arc::new(AtomicU32::new(0));
        let release = Arc::new(AtomicBool::new(false));
        let exec = Executor::start(vec![], budgets, Policy::default());
        exec.register_multi(Arc::new(MultiGated { name: "thinker".into(), per_gpu: 5 * GB, entered: entered.clone(), release: release.clone() }));

        let (tx, rx) = channel();
        exec.submit(Job::new("thinker", "run", Invocation::new()).reply(move |r| { let _ = tx.send(r); }));
        let start = Instant::now();
        while entered.load(Ordering::SeqCst) == 0 {
            assert!(start.elapsed() < Duration::from_secs(5), "gated run never started");
            std::thread::sleep(Duration::from_millis(2));
        }

        let report = exec.residency();
        let key = report.multi_placements[0].key.clone();
        assert!(!exec.evict_multi(key.clone()), "must refuse to evict a PINNED (actively running) instance");

        release.store(true, Ordering::SeqCst);
        assert!(rx.recv_timeout(Duration::from_secs(5)).unwrap().is_ok());

        // Poll until the group's Done has actually landed (unpinned) before
        // expecting a real eviction to succeed.
        let start = Instant::now();
        loop {
            if exec.evict_multi(key.clone()) {
                break;
            }
            assert!(start.elapsed() < Duration::from_secs(5), "evict_multi never succeeded once unpinned");
            std::thread::sleep(Duration::from_millis(2));
        }
        let report = exec.residency();
        assert!(report.multi_placements.is_empty());
        let gpu0 = report.budgets.iter().find(|b| b.device == Device::Gpu(0)).expect("gpu0 budget");
        assert_eq!(gpu0.used, 0);
    }

    /// [`Executor::evict`]'s single-device analogue of
    /// `evict_multi_frees_every_device_and_refuses_while_pinned` - the
    /// self-improve continuous-training hot-swap primitive (P4/P5): refuses
    /// while a job is actively running (pinned), succeeds and frees the
    /// device once it isn't.
    #[test]
    fn evict_frees_the_device_and_refuses_while_pinned() {
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0);
        let entered = Arc::new(AtomicU32::new(0));
        let release = Arc::new(AtomicBool::new(false));
        let exec = Executor::start(vec![], budgets, Policy::default());
        exec.register(Arc::new(Gated { name: "adapter-model".into(), vram: 5 * GB, entered: entered.clone(), release: release.clone() }));

        let (tx, rx) = channel();
        exec.submit(Job::new("adapter-model", "run", Invocation::new()).reply(move |r| { let _ = tx.send(r); }));
        let start = Instant::now();
        while entered.load(Ordering::SeqCst) == 0 {
            assert!(start.elapsed() < Duration::from_secs(5), "gated run never started");
            std::thread::sleep(Duration::from_millis(2));
        }

        let key = InstanceKey::new("adapter-model", "default");
        assert!(!exec.evict(key.clone()), "must refuse to evict a PINNED (actively running) instance");

        release.store(true, Ordering::SeqCst);
        assert!(rx.recv_timeout(Duration::from_secs(5)).unwrap().is_ok());

        // Poll until the job's Done has actually landed (unpinned) before
        // expecting a real eviction to succeed - same pattern as the
        // multi-device test above.
        let start = Instant::now();
        loop {
            if exec.evict(key.clone()) {
                break;
            }
            assert!(start.elapsed() < Duration::from_secs(5), "evict never succeeded once unpinned");
            std::thread::sleep(Duration::from_millis(2));
        }
        let report = exec.residency();
        let gpu0 = report.budgets.iter().find(|b| b.device == Device::Gpu(0)).expect("gpu0 budget");
        assert_eq!(gpu0.used, 0, "evict must free the device's budget");

        // Evicting an unknown key (never resident) is a clean `false`, not a panic.
        assert!(!exec.evict(InstanceKey::new("never-registered", "default")));
    }

    /// The executor of a card measured `free_gb` GiB free (of 24 GiB, 2 GiB reserved), serving a 22 GiB model
    /// `fills`, once the dispatcher has measured the card.
    fn short_card(free_gb: &Arc<AtomicU32>, policy: Policy) -> Executor {
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 2 * GB);
        let probe_free = free_gb.clone();
        let probe: CapacityProbe = Arc::new(move || vec![(Device::Gpu(0), u64::from(probe_free.load(Ordering::SeqCst)) * GB)]);
        let exec = Executor::start_with_probe(Vec::new(), budgets, policy, Some(probe));
        // A registration is a message: the dispatcher measures the card right after it.
        exec.register(Arc::new(Slow { name: "fills".into(), vram: 22 * GB, ms: 1, builds: Arc::new(AtomicU32::new(0)) }));
        // Submit only once the dispatcher has measured the short card, or the job races the first probe.
        let measured = Instant::now() + Duration::from_secs(10);
        let want = u64::from(free_gb.load(Ordering::SeqCst)) * GB;
        while exec.residency().budgets.iter().find(|b| b.device == Device::Gpu(0)).is_some_and(|b| b.total != want) {
            assert!(Instant::now() < measured, "the capacity probe never ran");
            std::thread::sleep(Duration::from_millis(5));
        }
        exec
    }

    /// A card whose memory is held right now (another process, memory not yet returned) delays a request, it does not
    /// refuse it: the request waits in the queue, the model is listed in `Stats::unservable` with the reason, and once
    /// the memory returns the request is served and the entry clears.
    #[test]
    fn a_request_for_a_model_the_card_is_short_of_waits_and_is_served_when_the_memory_returns() {
        let free_gb = Arc::new(AtomicU32::new(19)); // 3 GB short of the 22 GB the model needs
        let exec = short_card(&free_gb, Policy::default());
        let key = InstanceKey::new("fills", "default");

        let (tx, rx) = channel();
        exec.submit(Job::new("fills", "run", Invocation::new()).reply(move |r| {
            let _ = tx.send(r);
        }));
        let listed = Instant::now() + Duration::from_secs(10);
        while !exec.stats().unservable.contains_key(&key) {
            assert!(Instant::now() < listed, "the model must be listed unservable while the card is short");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(exec.stats().unservable[&key].contains("right now"), "the reason must say the shortage is current: {}", exec.stats().unservable[&key]);
        assert!(rx.recv_timeout(Duration::from_millis(300)).is_err(), "the request waits for the memory, it is not answered");
        assert_eq!(exec.stats().queue_depth, 1, "the request is still queued");

        // The memory is back: the next measurement lets it run and clears the entry.
        free_gb.store(24, Ordering::SeqCst);
        let served = rx.recv_timeout(Duration::from_secs(20)).expect("the request is answered once the memory returns");
        assert!(served.is_ok(), "{served:?}");
        assert!(exec.stats().unservable.is_empty(), "{:?}", exec.stats().unservable);
    }

    /// A request that waited for memory until its queue deadline is refused then, and the refusal says what it waited
    /// for, not only how long.
    #[test]
    fn a_request_still_short_of_memory_at_its_deadline_is_refused_with_the_shortage() {
        let free_gb = Arc::new(AtomicU32::new(19));
        let admission = crate::contract::Contract { queue_deadline: Duration::from_millis(400), ..crate::contract::Contract::default() };
        let exec = short_card(&free_gb, Policy { admission, ..Policy::default() });
        let err = exec.run_blocking("fills", "run", Invocation::new(), |_| {}).expect_err("the card stays short");
        assert!(err.contains("queue deadline"), "it is refused at its deadline: {err}");
        assert!(err.contains("right now"), "the refusal names the shortage it waited for: {err}");
    }

    /// What an observer reads of the server (`Executor::observe`): each card's memory as the manager accounts it,
    /// and each serving instance's life, its build (when, how long) and its eviction (when, after how long resident).
    #[test]
    fn an_observer_reads_each_cards_memory_and_each_instances_build_and_eviction() {
        let builds = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0);
        let models: Vec<Arc<dyn ResidentModel>> = vec![
            Arc::new(Slow { name: "small".into(), vram: 10 * GB, ms: 1, builds: builds.clone() }),
            Arc::new(Slow { name: "large".into(), vram: 20 * GB, ms: 1, builds: builds.clone() }),
        ];
        let exec = Executor::start(models, budgets, Policy::default());
        exec.run_blocking("small", "run", Invocation::new(), |_| {}).expect("served");
        let seen = exec.observe();
        let card = seen.cards.iter().find(|c| c.device == Device::Gpu(0)).expect("the card is listed");
        assert_eq!((card.total_bytes, card.used_bytes, card.free_bytes, card.workload_reservation_bytes, card.serving_held), (24 * GB, 10 * GB, 14 * GB, 0, false));
        let small = seen.lives.iter().find(|l| l.key.model == "small").expect("the built instance is listed");
        assert_eq!((small.state, small.devices.as_slice()), (crate::LifeState::Resident, [Device::Gpu(0)].as_slice()));
        assert!(small.last_build.is_some_and(|b| b.succeeded), "{small:?}");
        assert_eq!(small.last_eviction, None);
        // The large model needs the card: the small one is evicted, and says so.
        exec.run_blocking("large", "run", Invocation::new(), |_| {}).expect("served");
        let seen = exec.observe();
        let small = seen.lives.iter().find(|l| l.key.model == "small").expect("an evicted instance stays listed");
        assert_eq!(small.state, crate::LifeState::Evicted);
        assert!(small.devices.is_empty());
        let evicted = small.last_eviction.expect("its eviction is recorded");
        assert!(evicted.resident_for.is_some() && !evicted.demoted, "{evicted:?}");
        assert!(evicted.at_unix_ms >= small.last_build.unwrap().ended_unix_ms);
        let large = seen.lives.iter().find(|l| l.key.model == "large").unwrap();
        assert_eq!(large.state, crate::LifeState::Resident);
        assert_eq!(seen.cards.iter().find(|c| c.device == Device::Gpu(0)).unwrap().used_bytes, 20 * GB);
        exec.shutdown();
    }

    /// Every answer to a job for a registered model is counted per model: results with their tokens, cancellations,
    /// and errors by failure class.
    #[test]
    fn every_answer_is_counted_per_model_by_kind() {
        struct Answers;
        struct AnswersInst;
        impl ResidentModel for Answers {
            fn manifest(&self) -> Manifest {
                Manifest::new("answers", "answers as asked", vec![ActionSpec::new("run", "run")])
            }
            fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
                InstanceKey::new("answers", "default")
            }
            fn estimate(&self, _k: &InstanceKey) -> MemCost {
                MemCost::new(0, 1 << 20)
            }
            fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
                Ok(Box::new(AnswersInst))
            }
        }
        impl Instance for AnswersInst {
            fn run(&mut self, _a: &str, inv: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
                match inv.get_str("do").as_deref() {
                    Some("fail") => Err(capability::failure::tag(capability::FailureClass::Unavailable, "the card is gone")),
                    Some("break") => Err("something broke".to_string()),
                    _ => {
                        let mut out = Outcome::new();
                        out.outputs = serde_json::json!({"prompt_tokens": 3, "completion_tokens": 5});
                        Ok(out)
                    }
                }
            }
        }
        let mut budgets = Budgets::new();
        budgets.set(Device::Cpu, 8 * GB, 0);
        let exec = Executor::start(vec![Arc::new(Answers)], budgets, Policy::default());
        for what in ["ok", "ok", "fail", "break"] {
            let _ = exec.run_blocking("answers", "run", Invocation::new().set("do", serde_json::json!(what)), |_| {});
        }
        let mut cancelled = Invocation::new();
        cancelled.cancel = capability::CancelToken::armed();
        cancelled.cancel.cancel();
        let _ = exec.run_blocking("answers", "run", cancelled, |_| {});
        let _ = exec.run_blocking("unknown", "run", Invocation::new(), |_| {});
        let served = exec.served();
        assert_eq!(served.len(), 1, "a model that is not registered is not counted: {served:?}");
        let answers = &served["answers"];
        assert_eq!((answers.completed, answers.prompt_tokens, answers.completion_tokens, answers.cancelled), (2, 6, 10, 1));
        assert_eq!(answers.refused, [("internal".to_string(), 1), ("unavailable".to_string(), 1)].into_iter().collect());
        exec.shutdown();
    }

    /// A workload job is listed with its state, how long it waited for its device, and what it reports about itself
    /// through its invocation's report, which the executor arms; it stays listed once it ended.
    #[test]
    fn a_workload_job_is_listed_with_its_wait_its_state_and_its_own_report() {
        struct Trainer(Arc<Mutex<std::sync::mpsc::Receiver<()>>>);
        struct TrainerInst(Arc<Mutex<std::sync::mpsc::Receiver<()>>>);
        impl ResidentModel for Trainer {
            fn manifest(&self) -> Manifest {
                Manifest::new("trainer", "a workload", vec![ActionSpec::new("train", "train")])
            }
            fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
                InstanceKey::new("trainer", "default")
            }
            fn estimate(&self, _k: &InstanceKey) -> MemCost {
                MemCost::new(4 * GB, 0)
            }
            fn transient(&self) -> bool {
                true
            }
            fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
                Ok(Box::new(TrainerInst(self.0.clone())))
            }
        }
        impl Instance for TrainerInst {
            fn run(&mut self, _a: &str, inv: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
                let waited = inv.report.admitted_after().map(|d| d.as_secs_f64());
                inv.report.publish(serde_json::json!({"step": 1, "waited": waited}));
                let _ = self.0.lock().unwrap().recv_timeout(Duration::from_secs(30));
                inv.report.publish(serde_json::json!({"step": 2, "waited": waited}));
                Ok(Outcome::new())
            }
        }
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0);
        let (finish, gate) = channel();
        let exec = Executor::start(vec![Arc::new(Trainer(Arc::new(Mutex::new(gate))))], budgets, Policy::default());
        let (tx, rx) = channel();
        exec.submit(Job::new("trainer", "train", Invocation::new()).reply(move |r| {
            let _ = tx.send(r);
        }));
        let deadline = Instant::now() + Duration::from_secs(10);
        let running = loop {
            let jobs = exec.workloads();
            if let Some(job) = jobs.iter().find(|j| j.report.is_some()) {
                break job.clone();
            }
            assert!(Instant::now() < deadline, "the job never reported: {jobs:?}");
            std::thread::sleep(Duration::from_millis(5));
        };
        assert_eq!((running.model.as_str(), running.action.as_str(), running.state), ("trainer", "train", crate::observe::WorkloadState::Running));
        assert!(running.started_unix_ms.is_some_and(|t| t >= running.submitted_unix_ms) && running.ended_unix_ms.is_none());
        assert!(running.report.as_ref().unwrap()["waited"].is_number(), "the executor told the job how long it waited: {:?}", running.report);
        let seen = exec.observe();
        let card = seen.cards.iter().find(|c| c.device == Device::Gpu(0)).unwrap();
        assert_eq!((card.workload_reservation_bytes, card.serving_held), (4 * GB, true), "the running workload holds its card: {card:?}");
        assert!(seen.lives.iter().all(|l| l.key.model != "trainer"), "a workload's instance is the job's record, not a life");
        finish.send(()).unwrap();
        rx.recv_timeout(Duration::from_secs(10)).expect("answered").expect("completed");
        let ended = exec.workloads();
        assert_eq!(ended.len(), 1);
        assert_eq!(ended[0].state, crate::observe::WorkloadState::Completed);
        assert!(ended[0].ended_unix_ms.is_some() && ended[0].wall >= ended[0].queued_for);
        assert_eq!(ended[0].report.as_ref().unwrap()["step"], 2, "the last report stays readable after the job ended");
        exec.shutdown();
    }
}
