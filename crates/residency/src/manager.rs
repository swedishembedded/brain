// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The [`ResidencyManager`]: given `(model, action, invocation)`, ensure the right
//! model instance is **Hot** on a device - placing it on the emptiest GPU that fits,
//! or evicting least-recently-used instances to make room - then run it. Dropping an
//! evicted [`Instance`] frees its device memory (RAII). This is the "use all the
//! memory automatically" core; the scheduler (next) drives concurrency and batching
//! on top of it.
//!
//! Single-device instances are handled directly (`claim`/`run`/`evict`, tracked
//! in [`crate::lru::Residents`]). A model that spans multiple devices AT ONCE
//! (e.g. an int8 MoE model layer-sharded across two GPUs) registers separately
//! via [`ResidencyManager::register_multi`] and is placed by
//! [`ResidencyManager::claim_multi`] - real, honest per-device accounting via
//! [`crate::multi::MultiDeviceCost`]/[`crate::multi::pick_devices`] against the
//! SAME [`Budgets`] every single-device instance shares (so a multi-device
//! instance's bytes are never invisible to a single-device claim's budget
//! check, and vice versa).
//!
//! **How a multi-device instance is evicted.** Multi-device instances are not
//! tracked in [`crate::lru::Residents`] (whose `Entry` is single-device by
//! construction), so the cost-aware scoring never picks one. They give way
//! in two other ways: a single-device claim that finds no room evicts an
//! idle one (`evict_multi_to_fit`), and a multi-device claim that cannot
//! be satisfied by evicting single-device residents evicts the idle
//! multi-device ones that hold the room, least recently claimed first, and
//! only when that is enough (`plan_multi_eviction`: nothing is destroyed for
//! a claim that still would not fit). A claimed instance (building, or a lane
//! running a job on it) is never taken. `crate::executor` layers the async `Executor`
//! dispatch this module's synchronous `claim_multi` needed on top.
//!
//! **A workload on any N cards.** A model whose [`ResidentModel::cards`] is
//! above one (a data-parallel fine-tune, one rank per card) is placed by
//! [`ResidencyManager::claim_cards`] (the `cards` submodule): the manager picks
//! the cards, unlike `claim_multi`, whose model names its own device set, and
//! the claim is then a multi-device entry like any other.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use capability::{ActionResult, Invocation, Manifest, Progress};

use crate::budget::Budgets;
use crate::lru::{Residents, Slot};
use crate::multi::{pick_devices, MultiDeviceCost, MultiDeviceResidentModel};
use crate::runplan::{Eviction, PlanError, Placement, RunPlan};
use crate::place::{could_ever_fit, fits_when_empty, no_exclude, pick_device, plan_eviction_with, CostAware, EvictionPolicy};
use crate::{Device, InstanceKey, MemCost, ResidentModel, Tier};

mod cards;
mod life;

pub use life::{BuildRecord, EvictionRecord, InstanceLife, LifeState};

/// A hot instance handle; the scheduler runs it outside the manager lock while its slot stays claimed.
pub use crate::model::InstanceHandle;

/// An instance taken out of residency but not dropped: the caller drops it
/// where a slow or wedged teardown (a driver that stopped answering) cannot
/// stall scheduling, then gives its memory back with
/// [`ResidencyManager::release_abandoned`]. Until then the bytes stay
/// charged, so nothing is placed over memory the old instance may still hold.
#[must_use = "an abandoned instance's memory stays charged until release_abandoned"]
pub struct Abandoned {
    pub key: InstanceKey,
    /// What the instance is charged on each device it occupied.
    pub charges: Vec<(Device, u64)>,
    pub instance: InstanceHandle,
}

/// Why a claim could not produce a runnable instance. The executor MUST treat
/// these differently: `NoCapacity` is transient (retry when a lane frees a
/// device); `TooLarge` and `Activate` are permanent for the key - the queued
/// jobs must be failed, or they wait forever and wedge the group.
#[derive(Debug)]
pub enum ClaimError {
    /// No free device can host the instance right now (SOME device's usable
    /// budget could hold it, but not without evicting more than is
    /// currently evictable - try again once something frees).
    NoCapacity(String),
    /// The instance exceeds EVERY device's budget even at the most capacity any
    /// device has ever shown - no eviction, however aggressive, could ever make
    /// room. Checked BEFORE planning any eviction, so a claim that can never
    /// succeed never costs anything else its residency (see
    /// `place::could_ever_fit`).
    TooLarge(String),
    /// A device could hold the instance (its size, or the most it has had), but
    /// the live capacity measurement says it does not fit one now even with
    /// nothing resident: a neighbouring process holds the memory, an earlier
    /// process has not returned it yet, or this process leaked it (a device that
    /// faulted is never destroyed). Evicting cannot help, so the executor keeps
    /// the jobs queued, reports the model unservable with this reason, and
    /// claims again on every round and capacity measurement: the jobs run when
    /// the memory returns, or are refused at their queue deadline naming it.
    Starved(String),
    /// The model/instance itself is unusable (unknown model, activation error).
    Activate(String),
}

impl std::fmt::Display for ClaimError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ClaimError::NoCapacity(e) | ClaimError::TooLarge(e) | ClaimError::Starved(e) | ClaimError::Activate(e) => write!(f, "{e}"),
        }
    }
}

impl From<ClaimError> for String {
    fn from(e: ClaimError) -> String {
        e.to_string()
    }
}

/// What a successful claim yields: an already-hot instance, or a placed,
/// pre-accounted, claimed slot whose **build is deferred to the caller's
/// thread**. Deferring matters: `activate()` can take seconds (weight load,
/// NPU graph compile) or hang outright, and it must never run on the
/// dispatcher thread where it would freeze ALL scheduling. The caller runs
/// [`ResidentModel::activate`] and then reports
/// [`ResidencyManager::adopt`] (success) or
/// [`ResidencyManager::build_failed`] (unwind the accounting).
pub enum Claimed {
    Hot(InstanceHandle),
    Build(Arc<dyn ResidentModel>),
    /// The instance is Warm (a prior eviction called
    /// [`Instance::demote`] instead of dropping it) - the caller must run
    /// [`Instance::promote`] on `device` (deferred to its own thread, same
    /// reason `Build`'s `activate` is: it can be slow) and report
    /// [`ResidencyManager::adopt`]/[`build_failed`](ResidencyManager::build_failed)
    /// exactly as for a fresh build. The existing `Instance` is reused, not
    /// rebuilt from the checkpoint.
    Promote(InstanceHandle),
}

/// [`Claimed`]'s multi-device sibling - carries a [`MultiDeviceResidentModel`]
/// (whose `activate_multi` takes a device SET) instead of a `ResidentModel`,
/// since [`ResidencyManager::claim_multi`] needs a different build contract,
/// not just a different placement.
pub enum ClaimedMulti {
    Hot(InstanceHandle),
    Build(Arc<dyn MultiDeviceResidentModel>),
    /// A [`ResidencyManager::claim_cards`] placement: build with [`ResidentModel::activate_cards`] across the cards
    /// the manager chose.
    Cards(Arc<dyn ResidentModel>),
}

/// One resident instance's placement - the per-model residency the stats
/// subsystem renders (which model is Hot, on which device, at what memory cost).
#[derive(Clone, Debug)]
pub struct InstancePlacement {
    pub key: InstanceKey,
    pub device: Device,
    pub tier: Tier,
    /// Bytes this instance occupies **on its device** (VRAM/RAM/NPU as applicable).
    pub mem: u64,
}

/// One device's live budget (total capacity, reserved headroom, bytes in use) -
/// the accelerator memory picture the stats subsystem renders (nvidia-smi-like).
#[derive(Clone, Copy, Debug)]
pub struct DeviceBudget {
    pub device: Device,
    pub total: u64,
    pub reserved: u64,
    pub used: u64,
}

/// One multi-device resident instance's placement - [`InstancePlacement`]'s
/// sibling for an instance that spans several devices instead of one.
#[derive(Clone, Debug)]
pub struct MultiInstancePlacement {
    pub key: InstanceKey,
    /// `(device, bytes on that device)` - every device this instance
    /// occupies, each with its own real byte count (never summed into one
    /// figure that could be mistaken for a single-device cost).
    pub devices: Vec<(Device, u64)>,
    pub tier: Tier,
}

/// A point-in-time residency + budget snapshot: every placed instance plus every
/// device's budget. Produced by [`ResidencyManager::report`] and surfaced through
/// the [`Executor`](crate::Executor) residency accessor so callers outside the
/// dispatcher thread (stats, D-Bus) can render the live memory/residency tree
/// without reaching into the manager's internals. Deterministically ordered.
#[derive(Clone, Debug, Default)]
pub struct ResidencyReport {
    pub placements: Vec<InstancePlacement>,
    /// Multi-device placements - kept SEPARATE from `placements` rather than
    /// folded in (an `InstancePlacement` has exactly one `device: Device`
    /// field, singular by construction; forcing a multi-device instance into
    /// that shape would mean picking one device to report and hiding the
    /// rest, exactly the kind of lying figure this crate's `multi` module
    /// exists to avoid). A renderer that ignores this field simply doesn't
    /// show multi-device instances, which is honest (empty), not wrong.
    pub multi_placements: Vec<MultiInstancePlacement>,
    pub budgets: Vec<DeviceBudget>,
}

/// A single-device [`MemCost`] naming `need` bytes on exactly `d`'s class
/// (VRAM for a GPU, NPU bytes for an NPU, host RAM for the CPU) and nothing
/// else - what [`plan_eviction_with`] needs to evaluate ONE specific device
/// of a multi-device cost in isolation. Shared by [`ResidencyManager::
/// claim_multi`] (which actually evicts) and [`ResidencyManager::
/// placeable_multi`] (which only checks feasibility) so the two stay in
/// lock-step by construction rather than by two independently-maintained
/// `match`es.
fn synth_cost_for(d: Device, need: u64) -> MemCost {
    match d {
        Device::Gpu(_) => MemCost::new(need, 0),
        Device::Npu(_) => MemCost::new(0, 0).with_npu(need),
        // Freeing host memory for a part a placement already put there is not a choice of where compute runs.
        Device::Cpu => MemCost::host_work(need),
    }
}

/// Total order over devices for deterministic reporting: CPU, then GPUs by index,
/// then NPUs by index (HashMap iteration order is otherwise unstable).
fn device_order(d: Device) -> (u8, u32) {
    match d {
        Device::Cpu => (0, 0),
        Device::Gpu(i) => (1, i),
        Device::Npu(i) => (2, i),
    }
}

/// Owns the resident model instances, their budgets, and the LRU. Not thread-safe by
/// itself - the scheduler owns one behind its worker(s).
pub struct ResidencyManager {
    models: HashMap<String, Arc<dyn ResidentModel>>,
    /// Models placeable across several devices at once - a SEPARATE registry
    /// from `models` (see this file's own module doc): `claim_multi` looks
    /// here, `claim` never does. A model may be registered in both maps
    /// under the same name if it wants to be reachable either way (not
    /// required by anything here).
    multi_models: HashMap<String, Arc<dyn MultiDeviceResidentModel>>,
    /// Single-device models [`Self::retire`] was told to drop: kept resolvable
    /// until [`Self::sweep_retired`] finds no job left that names them, so a
    /// job already queued for a retired model still runs.
    retiring: HashSet<String>,
    budgets: Budgets,
    residents: Residents,
    /// Multi-device residents' bookkeeping - parallel to `residents` but
    /// keyed on the same `InstanceKey` space. A name must not be claimed
    /// both ways at once, and BOTH claim paths enforce it: `claim` refuses a
    /// key resident here, `claim_multi` refuses a key resident in
    /// `residents` (each with a clean `ClaimError::Activate`, never a
    /// dispatcher-killing panic).
    multi_residents: HashMap<InstanceKey, MultiEntry>,
    /// Counts multi-device claims, for [`MultiEntry::last_claimed`].
    multi_claims: u64,
    /// Each built instance's metrics as [`Self::all_metrics`] last read them: what a busy instance reports.
    last_metrics: HashMap<InstanceKey, Vec<(String, serde_json::Value)>>,
    /// Eviction/promotion audit log (most recent last) for reporting/tests.
    /// BOUNDED (a ring of the last [`Self::MAX_EVENTS`]): a long-lived server
    /// churning instances used to grow this Vec forever - an unbounded audit
    /// log with no production reader is a slow leak, not observability.
    pub events: std::collections::VecDeque<String>,
    /// Cumulative counters (never reset) - instance builds and evictions.
    pub builds: u64,
    pub evictions: u64,
    /// Which resident to evict first when a claim needs room. Defaults to
    /// [`CostAware`] (GDSF: `uses * reload_cost / age`) rather than strict LRU
    /// -- swapping a large model back in costs far more than a small one, and
    /// `brain perf residency` measured `CostAware` beating strict LRU on hit
    /// rate under a shifting Zipf load. See `place.rs`'s
    /// module doc for the measurement this generalizes from.
    eviction: Box<dyn EvictionPolicy>,
    /// Models that re-sized their defaulted plan since [`Self::take_replanned`] last asked
    /// ([`ResidentModel::replan`]): their manifests (the context they advertise) have changed.
    replanned: Vec<String>,
    /// Each serving instance's builds and evictions, for an observer ([`Self::lives`]).
    lives: HashMap<InstanceKey, life::Life>,
}

/// One multi-device resident instance's bookkeeping - parallel to
/// [`crate::lru::Entry`], but spanning several devices and (see this file's
/// module doc) deliberately NOT part of the LRU/cost-aware eviction pool.
struct MultiEntry {
    cost: MultiDeviceCost,
    devices: Vec<Device>,
    slot: MultiSlot,
    /// The manager's claim counter at this entry's latest claim: the
    /// least recently claimed idle entry is the first made to give way.
    last_claimed: u64,
}

/// Where a multi-device instance is in its life: [`Slot`] without the warm
/// tier, which no multi-device instance is demoted to.
enum MultiSlot {
    /// Placed, charged on every device and claimed; the claimer builds the instance.
    Building { since: Instant },
    /// Built, a group running on it.
    Running(InstanceHandle),
    /// Built and idle: it may give way to another claim.
    Idle(InstanceHandle),
}

impl MultiSlot {
    fn claimed(&self) -> bool {
        !matches!(self, MultiSlot::Idle(_))
    }

    fn instance(&self) -> Option<&InstanceHandle> {
        match self {
            MultiSlot::Building { .. } => None,
            MultiSlot::Running(h) | MultiSlot::Idle(h) => Some(h),
        }
    }

    fn building_since(&self) -> Option<Instant> {
        match self {
            MultiSlot::Building { since } => Some(*since),
            _ => None,
        }
    }
}

impl ResidencyManager {
    pub fn new(budgets: Budgets) -> ResidencyManager {
        ResidencyManager {
            models: HashMap::new(),
            multi_models: HashMap::new(),
            retiring: HashSet::new(),
            budgets,
            residents: Residents::new(),
            multi_residents: HashMap::new(),
            multi_claims: 0,
            last_metrics: HashMap::new(),
            events: std::collections::VecDeque::new(),
            builds: 0,
            evictions: 0,
            eviction: Box::new(CostAware),
            replanned: Vec::new(),
            lives: HashMap::new(),
        }
    }

    /// The models whose plan was re-sized since the last call ([`ResidentModel::replan`]), so the caller reads their
    /// manifests again; empty almost always.
    pub fn take_replanned(&mut self) -> Vec<String> {
        std::mem::take(&mut self.replanned)
    }

    /// `model`'s manifest as it answers now (single- or multi-device), for a caller refreshing what it lists after
    /// a re-plan.
    pub fn manifest_of(&self, model: &str) -> Option<capability::Manifest> {
        self.models.get(model).map(|m| m.manifest()).or_else(|| self.multi_models.get(model).map(|m| m.manifest()))
    }

    /// A starved or too-large claim's second chance: offer `m` the bytes each device can give this server right now,
    /// less what running workloads reserved there ([`ResidentModel::replan`]). `true` when the model re-sized its defaulted plan, which is logged as a warning
    /// naming every value that changed, and the claim is worth trying once more.
    fn replan_starved(&mut self, model: &str, m: &dyn ResidentModel, key: &InstanceKey) -> bool {
        // A running workload's reservation is never evicted for serving, so a plan may count only on what is left.
        let usable: Vec<(Device, u64)> = self.budgets.devices().filter(|d| *d != Device::Cpu).map(|d| (d, self.budgets.usable_on(d).saturating_sub(self.workload_reservation_on(d)))).collect();
        match m.replan(key, &usable) {
            Some(change) => {
                crate::log::warn(&format!("{key}: its defaulted plan no longer fit the memory this server can use now, so it was re-planned: {change}"));
                self.event(format!("replan {key}: {change}"));
                self.replanned.push(model.to_string());
                true
            }
            None => false,
        }
    }

    /// The audit ring's bound - see `events`.
    const MAX_EVENTS: usize = 256;

    fn event(&mut self, e: String) {
        crate::log::info(&e);
        if self.events.len() >= Self::MAX_EVENTS {
            self.events.pop_front();
        }
        self.events.push_back(e);
    }

    /// Override the eviction policy (builder-style) -- e.g. `Lru` for an A/B
    /// comparison, or a test wanting strict recency semantics.
    pub fn with_eviction_policy(mut self, policy: Box<dyn EvictionPolicy>) -> ResidencyManager {
        self.eviction = policy;
        self
    }

    /// Number of resident (budget-accounted) instances. Counted from the
    /// accounting map, not the built-instance map: a deferred build is already
    /// resident (placed, budgeted, claimed) while its lane is still activating.
    pub fn resident_count(&self) -> usize {
        self.residents.iter().count()
    }

    /// Every currently-built instance's own [`Instance::metrics`], keyed by
    /// `InstanceKey`. Polled by the DISPATCHER thread, so this must NEVER
    /// block: a lane holds an instance's handle for the whole of a group (see
    /// `run_group`), and a blocking `.lock()` froze the dispatcher for the
    /// length of a running job (reproduced by
    /// `in_flight_reports_queued_and_running_jobs_with_monotonic_ids`). An
    /// instance that cannot be locked reports what it said when it last could,
    /// overlaid with what its running group last `published`
    /// ([`crate::JobFeed::publish`]). Skipping it instead hid exactly the
    /// instances that were working: a loaded fleet's `/health` said every slot
    /// was free and named no KV in every sample (knowledge #608).
    pub fn all_metrics(&mut self, published: &HashMap<InstanceKey, Vec<(String, serde_json::Value)>>) -> HashMap<InstanceKey, Vec<(String, serde_json::Value)>> {
        let built = self.built();
        self.last_metrics.retain(|k, _| built.iter().any(|(b, _)| b == k));
        for (k, h) in &built {
            match h.try_lock() {
                Ok(inst) => {
                    self.last_metrics.insert(k.clone(), inst.metrics());
                }
                Err(_) => {
                    if let Some(fresh) = published.get(k) {
                        let last = self.last_metrics.entry(k.clone()).or_default();
                        for (name, value) in fresh {
                            match last.iter_mut().find(|(n, _)| n == name) {
                                Some(slot) => slot.1 = value.clone(),
                                None => last.push((name.clone(), value.clone())),
                            }
                        }
                    }
                }
            }
        }
        self.last_metrics.clone()
    }

    /// Every built instance, single- and multi-device: each slot that holds one.
    fn built(&self) -> Vec<(InstanceKey, InstanceHandle)> {
        let single = self.residents.slots().filter_map(|(k, s)| s.instance().map(|h| (k.clone(), h.clone())));
        let multi = self.multi_residents.iter().filter_map(|(k, e)| e.slot.instance().map(|h| (k.clone(), h.clone())));
        single.chain(multi).collect()
    }

    pub fn register(&mut self, model: Arc<dyn ResidentModel>) {
        let name = model.manifest().model;
        self.retiring.remove(&name);
        self.models.insert(name, model);
    }

    /// Stop resolving `model` for new work once nothing in flight names it:
    /// the dispatcher half of [`Executor::unregister`](crate::Executor::unregister).
    /// The entry stays until [`Self::sweep_retired`] sees no job for it, so a
    /// job queued before the retirement is still served.
    pub fn retire(&mut self, model: &str) {
        if self.models.contains_key(model) || self.multi_models.contains_key(model) {
            self.retiring.insert(model.to_string());
        }
    }

    /// Drop every retired model for which `in_use` says no queued or running
    /// job names it; the dropped [`ResidentModel`] is released here, which is
    /// how a model that holds a lease on shared state gives it back exactly
    /// when its last job is done, and the instance it built under its own name is
    /// evicted with it.
    pub fn sweep_retired(&mut self, in_use: impl Fn(&str) -> bool) {
        let done: Vec<String> = self.retiring.iter().filter(|m| !in_use(m)).cloned().collect();
        for model in done {
            self.retiring.remove(&model);
            self.models.remove(&model);
            self.multi_models.remove(&model);
            // The instance a model built under its own name goes with it; one shared with other ids (a base's, which
            // its adapter views are keyed by) is named for the base, so a view's retirement never reaches it.
            let own: Vec<InstanceKey> = self.residents.iter().filter(|(key, _)| key.model == model).map(|(key, _)| key.clone()).collect();
            for key in own {
                self.evict(&key);
            }
            self.life_forget(&model);
            self.event(format!("retired {model}"));
        }
    }

    /// Let the model `model` name mark `inv` (see [`ResidentModel::stamp`]).
    /// A model that is not registered leaves `inv` alone: the caller's
    /// "no model" reply is the only outcome.
    pub fn stamp(&self, model: &str, inv: &mut Invocation) {
        if let Some(m) = self.models.get(model) {
            m.stamp(inv);
        } else if let Some(m) = self.multi_models.get(model) {
            m.stamp(inv);
        }
    }

    /// Whether the model `model` accepts the job `(action, inv)` ([`ResidentModel::check_job`]); a model
    /// that is not registered accepts it here, and the caller's "no model" reply is the only outcome.
    pub fn check_job(&self, model: &str, action: &str, inv: &Invocation) -> Result<(), String> {
        match self.models.get(model) {
            Some(m) => m.check_job(action, inv),
            None => Ok(()),
        }
    }

    /// Register a model reachable via [`Self::claim_multi`] - a SEPARATE
    /// registry from [`Self::register`] (see this file's own module doc).
    pub fn register_multi(&mut self, model: Arc<dyn MultiDeviceResidentModel>) {
        let name = model.manifest().model;
        self.retiring.remove(&name);
        self.multi_models.insert(name, model);
    }

    pub fn manifests(&self) -> Vec<Manifest> {
        self.models.values().map(|m| m.manifest()).collect()
    }

    /// The instance key for `(model, action, inv)`, or `None` if the model is
    /// unknown under EITHER registry. Falls back to `multi_models` only when
    /// `models` doesn't have it - strictly additive: every model reachable
    /// before this fallback existed resolves exactly as it did (the single-
    /// device registry is always checked first), and this only adds names
    /// that previously produced `None` here (and, downstream, the executor's
    /// `Msg::Submit` handler's `no model 'x'` reply).
    pub fn instance_key_for(&self, model: &str, action: &str, inv: &Invocation) -> Option<InstanceKey> {
        // A retired model stays resolvable for the jobs already queued under
        // it (`claim` finds it) but takes no new one.
        self.models
            .get(model)
            .filter(|_| !self.retiring.contains(model))
            .map(|m| m.instance_key(action, inv))
            .or_else(|| self.multi_models.get(model).filter(|_| !self.retiring.contains(model)).map(|m| m.instance_key(action, inv)))
    }

    /// How many replicas `model` runs at once ([`ResidentModel::replicas`]), under either registry; 1 for an
    /// unknown model.
    pub fn replicas(&self, model: &str) -> usize {
        self.models.get(model).map(|m| m.replicas()).or_else(|| self.multi_models.get(model).map(|m| m.replicas())).unwrap_or(1).max(1)
    }

    /// How `model` wants its jobs spread over its replicas ([`ResidentModel::replica_routing`]), under either registry.
    pub fn replica_routing(&self, model: &str) -> Option<crate::affinity::ReplicaRouting> {
        self.models.get(model).map(|m| m.replica_routing()).or_else(|| self.multi_models.get(model).map(|m| m.replica_routing())).flatten()
    }

    /// `inv`'s prompt as a prefix chain ([`ResidentModel::prefix_chain`]); empty for an unknown model.
    pub fn prefix_chain(&self, model: &str, inv: &Invocation) -> crate::affinity::PrefixChain {
        match self.models.get(model) {
            Some(m) => m.prefix_chain(inv),
            None => self.multi_models.get(model).map(|m| m.prefix_chain(inv)).unwrap_or_default(),
        }
    }

    /// Whether the instance `key` names is built or being built, on any device: its caches exist or are about to.
    pub fn is_resident(&self, key: &InstanceKey) -> bool {
        self.residents.contains(key) || self.multi_residents.contains_key(key)
    }

    /// The device a single-device instance is resident on, if it is.
    pub fn resident_device(&self, key: &InstanceKey) -> Option<Device> {
        self.residents.get(key).map(|e| e.device)
    }

    /// Whether `model`'s instance `key` could run today on a device outside
    /// `exclude`, once that device were empty. False for a model registered
    /// only as multi-device, whose placement this does not answer, and for an
    /// unregistered one.
    pub fn fits_outside(&self, key: &InstanceKey, model: &str, exclude: &HashSet<Device>) -> bool {
        let Some(m) = self.models.get(model) else { return false };
        let cost = self.hot_cost(&**m, key);
        match m.cards(key) {
            1 => crate::place::fits_when_empty_outside(&cost, &self.budgets, exclude),
            // As many cards outside `exclude` as the run spans, each able to hold its share.
            count => {
                let cards = if cost.npu > 0 { self.budgets.npus() } else { self.budgets.gpus() };
                cards.into_iter().filter(|d| !exclude.contains(d) && self.budgets.usable_on(*d) >= cost.resident_on(*d)).count() >= count
            }
        }
    }

    /// The devices a multi-device instance can run on: the ones it occupies
    /// while resident, else the ones its estimate names (it is built across
    /// exactly those). Empty for a model not registered as multi-device.
    pub fn multi_placement(&self, key: &InstanceKey, model: &str) -> Vec<Device> {
        if let Some(e) = self.multi_residents.get(key) {
            return e.devices.clone();
        }
        self.multi_models.get(model).map(|m| self.hot_cost_multi(&**m, key).devices().collect()).unwrap_or_default()
    }

    /// Whether the replica `key` names can run on this machine as its devices are budgeted now: it is hot, or every device it needs has
    /// a budget that holds its share with nothing else resident. A replica whose card another process holds is not one: its jobs would
    /// be refused for the budget, so the executor routes around it until the capacity probe sees the card free again.
    pub fn replica_can_run(&self, key: &InstanceKey, model: &str) -> bool {
        if self.is_resident(key) {
            return true;
        }
        if let Some(m) = self.multi_models.get(model) {
            let cost = self.hot_cost_multi(&**m, key);
            return cost.devices().all(|d| self.budgets.get(d).is_some() && self.budgets.usable_on(d) >= cost.on(d));
        }
        match self.models.get(model) {
            Some(m) => fits_when_empty(&self.hot_cost(&**m, key), &self.budgets),
            None => true,
        }
    }

    /// Whether `model` is registered as a [`MultiDeviceResidentModel`] - the
    /// executor's `assign` uses this to pick between the `claim`/`placeable`
    /// and `claim_multi`/`placeable_multi` branches for a queued group.
    pub fn is_multi(&self, model: &str) -> bool {
        self.multi_models.contains_key(model)
    }

    /// What `key` of `m` costs placed Hot: its estimate with its peak
    /// activation, or the operator's fallback when it declares none
    /// ([`MemCost::placed`]). The one figure every placement, eviction plan,
    /// charge and release of this manager uses, so they cannot disagree.
    fn hot_cost(&self, m: &dyn ResidentModel, key: &InstanceKey) -> MemCost {
        m.estimate(key).placed(self.budgets.activation_fallback())
    }

    /// [`Self::hot_cost`] for a multi-device model.
    fn hot_cost_multi(&self, m: &dyn MultiDeviceResidentModel, key: &InstanceKey) -> MultiDeviceCost {
        m.estimate_multi(key).placed(self.budgets.activation_fallback())
    }

    /// Whether `model` is a workload ([`ResidentModel::transient`]): the
    /// admission contract owes it a guaranteed slot.
    pub fn is_transient(&self, model: &str) -> bool {
        self.models.get(model).is_some_and(|m| m.transient())
    }

    /// The devices outside `exclude` that could hold `key` once they were
    /// empty: the accelerators of the class its cost names, else the host
    /// tier. What a workload waiting for room has its holds taken on
    /// ([`crate::contract::Holds`]); empty when no device ever could.
    pub fn fit_devices(&self, key: &InstanceKey, model: &str, exclude: &HashSet<Device>) -> Vec<Device> {
        let Some(m) = self.models.get(model) else { return Vec::new() };
        let cost = self.hot_cost(&**m, key);
        let mut out: Vec<Device> = Vec::new();
        for (devices, need) in [(self.budgets.npus(), cost.npu), (self.budgets.gpus(), cost.vram)] {
            if need > 0 {
                out.extend(devices.into_iter().filter(|d| !exclude.contains(d) && self.budgets.usable_on(*d) >= need));
            }
        }
        let host = crate::place::host_need(&cost);
        if out.is_empty() && host > 0 && !exclude.contains(&Device::Cpu) && self.budgets.hosts(&cost) && self.budgets.usable_on(Device::Cpu) >= host {
            out.push(Device::Cpu);
        }
        out
    }

    /// The batch size `model` asks for ([`ResidentModel::batch_limit`]), under
    /// either registry; `None` when it declares none or is unknown.
    pub fn batch_limit(&self, model: &str) -> Option<usize> {
        match self.models.get(model) {
            Some(m) => m.batch_limit(),
            None => self.multi_models.get(model).and_then(|m| m.batch_limit()),
        }
    }

    /// Number of resident multi-device instances (parallel to
    /// [`Self::resident_count`], which only counts single-device ones).
    pub fn resident_multi_count(&self) -> usize {
        self.multi_residents.len()
    }

    /// **What would happen if this job started?** - the same computation
    /// [`Self::placeable`] performs, with its reasoning kept instead of
    /// collapsed into a bool.
    ///
    /// Answers required memory, where it already is (if anywhere), which
    /// device it would go to, exactly which residents would be evicted to
    /// make room and what that frees, every device it could run on at all,
    /// and the bytes that would cross into device memory to activate it.
    ///
    /// Mutates nothing and reserves nothing. See [`crate::runplan`]'s own
    /// module doc on why a plan is a prediction rather than a reservation,
    /// and why that distinction is stated rather than hidden.
    ///
    /// # Errors
    ///
    /// [`PlanError`] when no such model is registered, or when the model
    /// cannot derive an instance key for this action and these parameters.
    /// A model that IS registered and CAN derive a key but cannot fit
    /// anywhere is not an error: that is a successful plan whose `refusal`
    /// says so, which is a strictly more useful answer than a failure.
    pub fn plan(&self, model: &str, action: &str, inv: &Invocation) -> Result<RunPlan, PlanError> {
        let key = self
            .instance_key_for(model, action, inv)
            .ok_or_else(|| PlanError::UnknownModel { model: model.to_string() })?;
        let exclude: crate::runplan::Excluded = HashSet::new();

        // A multi-device model is planned through its own cost shape - it
        // names several devices at once, so `pick_device`'s single-device
        // answer would be meaningless for it.
        if let Some(m) = self.multi_models.get(model) {
            let cost = self.hot_cost_multi(&**m, &key);
            let devices: Vec<Device> = cost.devices().collect();
            // `MultiDeviceCost` reports accelerator bytes per device plus
            // one host figure, so the aggregate is the sum of the per-device
            // shares and the single `ram()` - never a per-device ram that
            // does not exist.
            let mut required = MemCost::new(0, cost.ram());
            for device in &devices {
                required.vram += cost.on(*device);
            }
            let resident = self.multi_residents.get(&key).map(|e| Placement {
                // A multi-device instance has no single device; the first
                // in its own declared order is the one a caller means by
                // "where is it", and the rest are reachable from the
                // residency report. Named rather than invented.
                device: e.devices.first().copied().unwrap_or(Device::Cpu),
                tier: Tier::Hot,
            });
            let placeable = resident.is_some()
                || pick_devices(&cost, &self.budgets, &exclude).is_some();
            return Ok(RunPlan {
                model: model.to_string(),
                action: action.to_string(),
                instance_key: key.config.clone(),
            instance_model: key.model.clone(),
                required,
                resident_on: resident.clone(),
                device: devices.first().copied(),
                // Multi-device eviction is per-device inside `claim_multi`
                // and is not projected here rather than being guessed at.
                evict: Vec::new(),
                supported_devices: devices.clone(),
                estimated_transfer: if resident.is_some() { 0 } else { required.vram },
                // A multi-device model has no single budget to be "never fitting" against: `claim_multi` decides per device.
                never_fits: false,
                refusal: if placeable || devices.is_empty() {
                    None
                } else {
                    Some(format!(
                        "'{model}' needs {} devices this host cannot currently supply together",
                        cost.devices().count()
                    ))
                },
            });
        }

        let m = self
            .models
            .get(model)
            .ok_or_else(|| PlanError::UnknownModel { model: model.to_string() })?;
        let cost = self.hot_cost(&**m, &key);
        let supported = crate::runplan::supported_devices(&cost, &self.budgets);
        // Permanent, not a matter of what is resident now: no device (the host tier included) could hold it even empty.
        let never_fits = !could_ever_fit(&cost, &self.budgets);

        if let Some(entry) = self.residents.get(&key) {
            return Ok(RunPlan {
                model: model.to_string(),
                action: action.to_string(),
                instance_key: key.config.clone(),
            instance_model: key.model.clone(),
                required: cost,
                resident_on: Some(Placement { device: entry.device, tier: entry.tier }),
                device: Some(entry.device),
                evict: Vec::new(),
                supported_devices: supported,
                // Already there: nothing crosses a bus to start this job.
                estimated_transfer: 0,
                never_fits,
                refusal: None,
            });
        }

        // The host memory its own process holds must fit beside any device, as `claim` refuses it otherwise.
        if let Err(refused) = self.refuse_host_short(&key, &cost, None, 0) {
            return Ok(RunPlan {
                model: model.to_string(),
                action: action.to_string(),
                instance_key: key.config.clone(),
            instance_model: key.model.clone(),
                required: cost,
                resident_on: None,
                device: None,
                evict: Vec::new(),
                supported_devices: supported,
                estimated_transfer: 0,
                never_fits,
                refusal: Some(refused.to_string()),
            });
        }

        // Fits as things stand: no eviction, no disruption.
        if let Some(device) = pick_device(&cost, &self.budgets, &exclude) {
            return Ok(RunPlan {
                model: model.to_string(),
                action: action.to_string(),
                instance_key: key.config.clone(),
            instance_model: key.model.clone(),
                required: cost,
                resident_on: None,
                device: Some(device),
                evict: Vec::new(),
                supported_devices: supported,
                estimated_transfer: crate::runplan::transfer_for(&cost, Some(device)),
                never_fits,
                refusal: None,
            });
        }

        // Does not fit as things stand. What would it cost to make it fit?
        // The victims come from the SAME policy `claim` would apply, in the
        // same order, so the answer is a prediction of what will actually
        // happen rather than a plausible-looking one.
        if let Some(plan) = plan_eviction_with(
            &*self.eviction,
            &cost,
            &self.budgets,
            &self.residents,
            std::slice::from_ref(&key),
            &exclude,
        ) {
            let evict = plan
                .victims
                .iter()
                .map(|victim| Eviction {
                    model: crate::runplan::model_of(victim),
                    instance_key: victim.config.clone(),
                    device: plan.device,
                    frees: self
                        .residents
                        .get(victim)
                        .map(|e| match plan.device {
                            Device::Cpu => e.cost.ram,
                            Device::Gpu(_) => e.cost.vram,
                            Device::Npu(_) => e.cost.npu,
                        })
                        .unwrap_or(0),
                })
                .collect();
            return Ok(RunPlan {
                model: model.to_string(),
                action: action.to_string(),
                instance_key: key.config.clone(),
            instance_model: key.model.clone(),
                required: cost,
                resident_on: None,
                device: Some(plan.device),
                evict,
                supported_devices: supported,
                estimated_transfer: crate::runplan::transfer_for(&cost, Some(plan.device)),
                never_fits,
                refusal: None,
            });
        }

        // Nowhere to put it, and nothing that could be moved out of the way.
        // The refusal names the reason a caller can act on: too big for any
        // device this host has, versus every device being occupied by
        // something unevictable.
        let refusal = if could_ever_fit(&cost, &self.budgets) {
            format!(
                "'{model}' needs {} device bytes, and every device large enough is fully \
                 occupied by instances that cannot be evicted right now",
                cost.vram.max(cost.ram)
            )
        } else {
            format!(
                "'{model}' needs {} device bytes, more than any device on this host has",
                cost.vram.max(cost.ram)
            )
        };
        Ok(RunPlan {
            model: model.to_string(),
            action: action.to_string(),
            instance_key: key.config.clone(),
            instance_model: key.model.clone(),
            required: cost,
            resident_on: None,
            device: None,
            evict: Vec::new(),
            supported_devices: supported,
            estimated_transfer: 0,
            never_fits,
            refusal: Some(refusal),
        })
    }

    /// The refusal for a cost no device can take with nothing resident, if it is
    /// one: [`ClaimError::TooLarge`] when no device has ever been able to hold it,
    /// [`ClaimError::Starved`] when one could but the live measurement says it
    /// cannot now. `Ok` when an empty device would hold it (eviction may help).
    fn refuse_unfittable(&self, key: &InstanceKey, cost: &MemCost) -> Result<(), ClaimError> {
        let mib = cost.vram.max(cost.ram).max(cost.npu) >> 20;
        if !could_ever_fit(cost, &self.budgets) {
            return Err(ClaimError::TooLarge(format!("{key} ({mib} MiB) exceeds every device's budget even with nothing resident")));
        }
        if !fits_when_empty(cost, &self.budgets) {
            return Err(ClaimError::Starved(format!(
                "{key} ({mib} MiB) does not fit the memory this server can use right now ({}) even with nothing resident, though it has fitted before: another process holds the memory, or this process leaked it after a device fault; its requests wait for it and run when the memory returns",
                self.usable_summary()
            )));
        }
        Ok(())
    }

    /// Each accelerator's current usable bytes against the most it has had, for
    /// messages ("gpu0 90112 MiB of 94208 MiB").
    fn usable_summary(&self) -> String {
        let mut devices: Vec<Device> = self.budgets.gpus();
        devices.extend(self.budgets.npus());
        devices.iter().map(|&d| format!("{d:?} {} MiB of {} MiB", self.budgets.usable_on(d) >> 20, self.budgets.ceiling_on(d) >> 20)).collect::<Vec<_>>().join(", ")
    }

    /// Could `key` run **now** on a device not in `exclude`? A resident instance is
    /// runnable iff its device is free; a cold one iff it can be placed (or evicted
    /// into) on some free device. Used by the parallel scheduler to skip groups whose
    /// only device is busy, without mutating anything.
    pub fn placeable(&self, key: &InstanceKey, model: &str, exclude: &HashSet<Device>) -> bool {
        if let Some(e) = self.residents.get(key) {
            return !exclude.contains(&e.device);
        }
        let m = match self.models.get(model) {
            Some(m) => m,
            None => return false,
        };
        let cost = self.hot_cost(&**m, key);
        if pick_device(&cost, &self.budgets, exclude).is_some()
            || plan_eviction_with(&*self.eviction, &cost, &self.budgets, &self.residents, std::slice::from_ref(key), exclude).is_some()
        {
            return true;
        }
        // Neither fits now nor is evictable into. If it could never fit even on a
        // fully empty device (e.g. `--device npu` excluded the CPU/GPU this model
        // actually needs), returning `false` here would leave it permanently
        // unplaceable: the cost never changes, so every future round would repeat
        // this same "not placeable" verdict and the group would sit in the queue
        // forever with no error and no explanation. Let it through instead so it
        // reaches `claim()`, which turns the same unplaceable cost into a real,
        // per-job `ClaimError::TooLarge` -- a clean failure instead of a silent
        // hang. Mirrors `placeable_multi`'s identical fix (see its own doc).
        // `claim` falls back to idle multi-device residents (invisible to the planner above) when no
        // single-device plan exists; agree with it, or the job waits in the queue and is never claimed.
        self.plan_multi_victims(&cost, exclude).is_some() || !fits_when_empty(&cost, &self.budgets)
    }

    /// [`Self::placeable`]'s multi-device sibling - the executor's scheduling
    /// filter for a [`MultiDeviceResidentModel`] group, mirroring exactly what
    /// [`Self::claim_multi`] can achieve (direct fit OR its own per-device LRU
    /// eviction fallback) WITHOUT mutating anything, the same relationship
    /// `placeable`/`claim` already have.
    ///
    /// Returns `true` - deliberately, though it reads like the wrong answer -
    /// when `estimate_multi` names ZERO devices. An empty cost is that
    /// method's documented "this model is unavailable right now" signal (see
    /// its own doc); filtering the group out HERE would mean it is never
    /// `placeable` on any future round either (the cost won't change), so its
    /// jobs would sit in the queue forever with no error and no explanation.
    /// Returning `true` instead lets the group reach [`Self::claim_multi`],
    /// which turns the same empty cost into a real, per-job
    /// [`ClaimError::Activate`] - a clean failure instead of a silent hang.
    pub fn placeable_multi(&self, key: &InstanceKey, model: &str, exclude: &HashSet<Device>) -> bool {
        if let Some(e) = self.multi_residents.get(key) {
            return e.devices.iter().all(|d| !exclude.contains(d));
        }
        let m = match self.multi_models.get(model) {
            Some(m) => m,
            None => return false,
        };
        let cost = self.hot_cost_multi(&**m, key);
        let wanted: Vec<Device> = cost.devices().collect();
        if wanted.is_empty() {
            return true; // unavailable model -- see doc above
        }
        if pick_devices(&cost, &self.budgets, exclude).is_some() {
            return true;
        }
        // Mirror claim_multi's per-device eviction fallback, read-only: every
        // named device must independently either already fit or be evictable
        // (single-device LRU victims on THAT device alone -- `only_d` excludes
        // every other device so `plan_eviction_with` cannot "succeed" by
        // picking a different card than the one actually needed).
        let every_device: HashSet<Device> = self.budgets.devices().collect();
        // ...or, failing that, idle multi-device residents may give way.
        let single_ok = wanted.iter().all(|&d| {
            if exclude.contains(&d) {
                return false;
            }
            let need = cost.on(d);
            if self.budgets.get(d).is_none() {
                // A device this server does not schedule (`--device`) can never
                // hold the share: permanent, like "too large" below, so the
                // group goes on to `claim_multi` for a real error.
                return true;
            }
            // Pool-clamped (`usable_on`/`fits_on`), never the raw per-device
            // `Budget` - see `multi::pick_devices` for why.
            if self.budgets.usable_on(d) < need {
                // PERMANENTLY too large for this device. Reporting that as
                // "not placeable right now" is what `placeable`'s own escape
                // hatch exists to avoid: the cost never changes, so every
                // future round repeats the verdict and the group sits in the
                // queue forever with no error and no reply. Let it through to
                // `claim_multi`, which turns the same figure into a real
                // per-job `ClaimError` - a clean failure instead of a hang.
                return true;
            }
            if self.budgets.fits_on(d, need) {
                return true;
            }
            let mut only_d = every_device.clone();
            only_d.remove(&d);
            plan_eviction_with(&*self.eviction, &synth_cost_for(d, need), &self.budgets, &self.residents, &[], &only_d).is_some()
        });
        single_ok || (wanted.iter().all(|d| !exclude.contains(d)) && self.plan_multi_eviction(&cost).is_some())
    }

    pub fn models(&self) -> Vec<String> {
        let mut v: Vec<String> = self.models.keys().cloned().collect();
        v.sort();
        v
    }

    /// Current tier of each resident instance (for `Residency` reporting).
    pub fn residency(&self) -> Vec<(InstanceKey, Device, Tier)> {
        self.residents.iter().map(|(k, e)| (k.clone(), e.device, e.tier)).collect()
    }

    /// A full residency + budget snapshot for stats/reporting: every placed
    /// instance (with its device-memory cost) plus every device's budget,
    /// deterministically ordered. This is the data-source the stats subsystem and
    /// the D-Bus `StatsSnapshot`/`StatsStream` surface render from - it is
    /// computed inside the dispatcher thread (which owns the manager) and shipped
    /// out via the [`Executor`](crate::Executor) residency accessor.
    pub fn report(&self) -> ResidencyReport {
        let mut placements: Vec<InstancePlacement> = self
            .residents
            .iter()
            .map(|(k, e)| InstancePlacement { key: k.clone(), device: e.device, tier: e.tier, mem: e.cost.resident_on(e.device) })
            .collect();
        placements.sort_by_key(|a| (a.key.model.clone(), a.key.config.clone(), device_order(a.device)));
        let mut multi_placements: Vec<MultiInstancePlacement> = self
            .multi_residents
            .iter()
            .map(|(k, e)| MultiInstancePlacement {
                key: k.clone(),
                devices: e.devices.iter().map(|&d| (d, e.cost.on(d))).collect(),
                tier: Tier::Hot,
            })
            .collect();
        multi_placements.sort_by_key(|a| (a.key.model.clone(), a.key.config.clone()));
        let mut budgets: Vec<DeviceBudget> = self
            .budgets
            .devices()
            .filter_map(|d| self.budgets.get(d).map(|b| DeviceBudget { device: d, total: b.total, reserved: b.reserved, used: b.used }))
            .collect();
        budgets.sort_by_key(|b| device_order(b.device));
        ResidencyReport { placements, multi_placements, budgets }
    }

    /// Every budgeted device as an observer reads it ([`crate::observe::CardObservation`]), accelerators by index
    /// first; `held` are the devices a running workload holds from serving.
    pub fn cards(&self, held: &HashSet<Device>) -> Vec<crate::observe::CardObservation> {
        let mut devices: Vec<Device> = self.budgets.devices().collect();
        devices.sort_by_key(|&d| device_order(d));
        devices
            .into_iter()
            .filter_map(|d| {
                let b = self.budgets.get(d)?;
                Some(crate::observe::CardObservation {
                    device: d,
                    total_bytes: b.total,
                    reserved_bytes: b.reserved,
                    used_bytes: b.used,
                    free_bytes: self.budgets.free_on(d),
                    ceiling_bytes: self.budgets.ceiling_on(d),
                    workload_reservation_bytes: self.workload_reservation_on(d),
                    serving_held: held.contains(&d),
                })
            })
            .collect()
    }

    pub fn budgets(&self) -> &Budgets {
        &self.budgets
    }

    /// Ensure the instance for `(model, action, inv)` is Hot, then run the action.
    /// Promotes (evicting LRU as needed) automatically. Pins the instance while it
    /// runs so a concurrent request can't evict it mid-job. (Synchronous path -
    /// deferred builds run inline on this thread.)
    pub fn run(&mut self, model: &str, action: &str, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult {
        let (handle, key) = self.claim_built(model, action, inv)?;
        let out = handle.lock().unwrap().run(action, inv, progress);
        self.release(&key);
        out
    }

    /// [`claim`](Self::claim) + build inline when needed - for synchronous callers
    /// that are not a scheduler dispatcher.
    fn claim_built(&mut self, model: &str, action: &str, inv: &Invocation) -> Result<(InstanceHandle, InstanceKey), String> {
        let (claimed, device, key) = self.claim(model, action, inv, 0, &no_exclude()).map_err(String::from)?;
        let handle = match claimed {
            Claimed::Hot(h) => h,
            Claimed::Build(m) => match m.activate(&key, device) {
                Ok(inst) => self.adopt(&key, Arc::new(Mutex::new(inst))),
                Err(e) => {
                    self.build_failed(&key);
                    return Err(e);
                }
            },
            Claimed::Promote(h) => {
                let result = h.lock().unwrap().promote(device);
                match result {
                    Ok(()) => self.adopt(&key, h),
                    Err(e) => {
                        self.build_failed(&key);
                        return Err(e);
                    }
                }
            }
        };
        Ok((handle, key))
    }

    /// Place + **pin** the instance for `(model, action, inv)`, returning either a
    /// hot handle or a deferred build (see [`Claimed`]). The caller runs the handle
    /// (outside the manager lock, so other lanes proceed) and MUST call
    /// [`release`](Self::release) after - or, for a deferred build,
    /// [`adopt`](Self::adopt) / [`build_failed`](Self::build_failed) first.
    /// `replica` selects which of the model's [`ResidentModel::replicas`] this
    /// claim is for (0 for a model with one). `exclude` names devices a concurrent
    /// lane is already using (so this placement avoids them).
    pub fn claim(
        &mut self,
        model: &str,
        action: &str,
        inv: &Invocation,
        replica: usize,
        exclude: &HashSet<Device>,
    ) -> Result<(Claimed, Device, InstanceKey), ClaimError> {
        // A plan that does not fit the memory there is now (taken since, or never there: a generous default on a
        // small card) is the model's to re-size when it chose it itself.
        match self.claim_once(model, action, inv, replica, exclude) {
            Err(refused @ (ClaimError::Starved(_) | ClaimError::TooLarge(_))) => {
                let Some(m) = self.models.get(model).cloned() else { return Err(refused) };
                let key = m.instance_key(action, inv).replica(replica);
                if self.replan_starved(model, &*m, &key) {
                    self.claim_once(model, action, inv, replica, exclude)
                } else {
                    Err(refused)
                }
            }
            other => other,
        }
    }

    /// [`Self::claim`] without the re-plan of a starved model.
    fn claim_once(
        &mut self,
        model: &str,
        action: &str,
        inv: &Invocation,
        replica: usize,
        exclude: &HashSet<Device>,
    ) -> Result<(Claimed, Device, InstanceKey), ClaimError> {
        let m = self
            .models
            .get(model)
            .ok_or_else(|| ClaimError::Activate(format!("no model '{model}'")))?
            .clone();
        let key = m.instance_key(action, inv).replica(replica);
        // Cross-registry guard: a key resident as a MULTI-device instance
        // must never be claimed through the single-device path (a panic here
        // would be on the dispatcher thread, killing scheduling for the whole
        // server).
        if self.multi_residents.contains_key(&key) {
            return Err(ClaimError::Activate(format!("{key}: resident as a multi-device instance - claim it via claim_multi, not claim")));
        }
        let warm = match self.residents.resident(&key) {
            None => None,
            Some((entry, Slot::Idle(handle))) => {
                let handle = handle.clone();
                self.residents.touch(&key);
                self.residents.set_slot(&key, |_| Some(Slot::Running(handle.clone())));
                return Ok((Claimed::Hot(handle), entry.device, key));
            }
            Some((entry, Slot::Warm(handle))) => Some((entry, handle.clone())),
            // One claim at a time: a second one would charge the budget twice
            // (a build in flight) or hand one instance to two groups, the
            // first of whose release would make it evictable under the second.
            Some((_, Slot::Building { .. } | Slot::Promoting { .. } | Slot::Running(_))) => {
                return Err(ClaimError::NoCapacity(format!("{key}: already claimed (a build or a group in flight) - retry when that claim ends")));
            }
        };
        if let Some((entry, handle)) = warm {
            // Warm: place it like a cold build (pick a device, evict if
            // needed - the entry itself is never a candidate victim of its
            // own placement, same as a cold build's `keep`), but hand back
            // `Claimed::Promote` so the caller reuses the existing
            // `Instance` via `promote()` instead of rebuilding it.
            let hot_cost = self.hot_cost(&*m, &key);
            let held = host_part(&self.single_charges(&entry.cost, entry.device));
            self.refuse_host_short(&key, &hot_cost, None, held)?;
            // An instance that kept a device context on its card (a worker's) goes back to that card when it fits
            // there: the worker that holds it promotes in place, where another card needs a new worker built.
            let kept_home = entry.cost.context > 0 && !exclude.contains(&entry.device) && self.budgets.fits_on(entry.device, hot_cost.resident_on(entry.device).saturating_sub(entry.cost.resident_on(entry.device)));
            let device = match kept_home.then_some(entry.device).or_else(|| pick_device(&hot_cost, &self.budgets, exclude)) {
                Some(d) => d,
                None => {
                    self.refuse_unfittable(&key, &hot_cost)?;
                    let plan = plan_eviction_with(&*self.eviction, &hot_cost, &self.budgets, &self.residents, std::slice::from_ref(&key), exclude);
                    match self.accelerator_before_host(plan, &hot_cost, exclude) {
                        Some(d) => d,
                        None => {
                            return Err(ClaimError::NoCapacity(format!(
                                "{key} ({} MiB) has no room right now - nothing currently evictable frees enough",
                                hot_cost.vram.max(hot_cost.ram).max(hot_cost.npu) >> 20
                            )))
                        }
                    }
                }
            };
            self.refuse_host_short(&key, &hot_cost, Some(device), held)?;
            self.refund(&entry.cost, entry.device);
            self.charge(&hot_cost, device);
            let promoting = Slot::Promoting { instance: handle.clone(), since: Instant::now() };
            self.residents.replace(&key, hot_cost, device, |_| Some(promoting));
            self.life_building(&key);
            self.event(format!("promote {key} -> {device:?} (warm->hot)"));
            return Ok((Claimed::Promote(handle), device, key));
        }
        // Cold: place + pre-account + claim NOW (so nothing steals the budget or
        // evicts the slot), but defer the potentially slow/hanging activate() to
        // the caller's thread.
        // A defaulted plan sized when the card was busier grows into the room the card has now, beside everything that
        // stays resident (knowledge #616).
        let room: Vec<(Device, u64)> = self.budgets.gpus().into_iter().chain(self.budgets.npus()).filter(|d| !exclude.contains(d)).map(|d| (d, self.budgets.free_on(d))).collect();
        if let Some(change) = m.fit_to_room(&key, &room) {
            self.event(format!("fit {key} to the room the card has: {change}"));
        }
        let cost = self.hot_cost(&*m, &key);
        self.refuse_host_short(&key, &cost, None, 0)?;
        let device = match pick_device(&cost, &self.budgets, exclude) {
            Some(d) => d,
            None => {
                // Checked BEFORE planning any eviction: a claim that could never
                // fit on any device even fully empty must fail cleanly right now,
                // not after evicting everything else and still not fitting.
                self.refuse_unfittable(&key, &cost)?;
                let plan = plan_eviction_with(&*self.eviction, &cost, &self.budgets, &self.residents, std::slice::from_ref(&key), exclude);
                match self.accelerator_before_host(plan, &cost, exclude) {
                    Some(d) => d,
                    None => {
                        return Err(ClaimError::NoCapacity(format!(
                            "{key} ({} MiB) has no room right now - nothing currently evictable frees enough",
                            cost.vram.max(cost.ram).max(cost.npu) >> 20
                        )))
                    }
                }
            }
        };
        self.refuse_host_short(&key, &cost, Some(device), 0)?;
        self.charge(&cost, device);
        self.residents.insert(key.clone(), cost, device, Slot::Building { since: Instant::now() });
        self.life_building(&key);
        self.event(format!("promote {key} -> {device:?} (building)"));
        Ok((Claimed::Build(m), device, key))
    }

    /// A deferred build succeeded: adopt the instance so later claims find it hot.
    /// Without a build or promotion in flight for `key` there is nothing to adopt
    /// into: that is logged, and the instance is not recorded.
    pub fn adopt(&mut self, key: &InstanceKey, handle: InstanceHandle) -> InstanceHandle {
        let since = self.residents.slot(key).and_then(Slot::building_since);
        if since.is_none() || !self.residents.set_slot(key, |_| Some(Slot::Running(handle.clone()))) {
            self.event(format!("adopt {key}: no build in flight - the instance is not recorded"));
            return handle;
        }
        self.builds += 1;
        self.life_built(key, since, true);
        self.event(format!("built {key}"));
        handle
    }

    /// A claimed group failed: unwind the resident slot, and hand back the
    /// instance (when one was built) as [`Abandoned`] instead of dropping it
    /// here; without one the budget is released at once. The claim is over -
    /// do NOT also call [`release`](Self::release).
    pub fn unwind_failed(&mut self, key: &InstanceKey) -> Option<Abandoned> {
        let Some(instance) = self.residents.slot(key)?.instance().cloned() else {
            self.build_failed(key);
            return None;
        };
        let (entry, slot) = self.residents.remove(key)?;
        self.life_built(key, slot.building_since(), false);
        self.life_evicted(key, false);
        self.event(format!("build-failed {key} (instance abandoned)"));
        Some(Abandoned { key: key.clone(), charges: self.single_charges(&entry.cost, entry.device), instance })
    }

    /// [`Self::unwind_failed`]'s multi-device sibling.
    pub fn unwind_failed_multi(&mut self, key: &InstanceKey) -> Option<Abandoned> {
        let Some(instance) = self.multi_residents.get(key)?.slot.instance().cloned() else {
            self.build_failed_multi(key);
            return None;
        };
        let entry = self.multi_residents.remove(key)?;
        let mut charges: Vec<(Device, u64)> = entry.devices.iter().map(|&d| (d, entry.cost.on(d))).collect();
        if self.charges_multi_host(&entry.cost, &entry.devices) {
            charges.push((Device::Cpu, entry.cost.ram()));
        }
        self.life_built(key, entry.slot.building_since(), false);
        self.life_evicted(key, false);
        self.event(format!("build-failed {key} (multi-device, instance abandoned)"));
        Some(Abandoned { key: key.clone(), charges, instance })
    }

    /// Take an idle resident off its device without dropping it, so a later
    /// claim builds the key afresh elsewhere: for an instance on a device that
    /// stopped working, whose teardown may block in its driver. `None` when
    /// the key is not resident or is claimed.
    pub fn abandon_resident(&mut self, key: &InstanceKey) -> Option<Abandoned> {
        let instance = match self.residents.slot(key)? {
            Slot::Idle(h) | Slot::Warm(h) => h.clone(),
            Slot::Building { .. } | Slot::Promoting { .. } | Slot::Running(_) => return None,
        };
        let (entry, _slot) = self.residents.remove(key)?;
        self.evictions += 1;
        self.life_evicted(key, false);
        self.event(format!("abandon {key} <- {:?}", entry.device));
        Some(Abandoned { key: key.clone(), charges: self.single_charges(&entry.cost, entry.device), instance })
    }

    /// An [`Abandoned`] instance was dropped: give back what it was charged.
    pub fn release_abandoned(&mut self, key: &InstanceKey, charges: &[(Device, u64)]) {
        for &(device, bytes) in charges {
            self.budgets.release(device, bytes);
        }
        self.event(format!("dropped {key}"));
    }

    /// A deferred build failed: unwind the pre-accounted budget + resident slot
    /// (a warm instance whose promotion failed is dropped with it).
    /// The claim is over - do NOT also call [`release`](Self::release).
    pub fn build_failed(&mut self, key: &InstanceKey) {
        let since = match self.residents.remove(key) {
            Some((entry, slot)) => {
                self.refund(&entry.cost, entry.device);
                slot.building_since()
            }
            None => None,
        };
        self.life_built(key, since, false);
        self.event(format!("build-failed {key}"));
    }

    /// End a claim: a running instance becomes idle and most-recently-used. An instance of a
    /// [transient](ResidentModel::transient) model (a workload) is dropped instead, returning its
    /// reservation. A claim that never adopted an instance (released while building or promoting) has
    /// nothing to keep and is unwound as a failed build.
    pub fn release(&mut self, key: &InstanceKey) {
        if self.residents.slot(key).is_some_and(|s| s.building_since().is_some()) {
            self.event(format!("release {key}: its build never adopted - unwound"));
            self.build_failed(key);
            return;
        }
        self.residents.set_slot(key, |s| match s {
            Slot::Running(h) => Some(Slot::Idle(h.clone())),
            _ => None,
        });
        if self.models.get(&key.model).is_some_and(|m| m.transient()) {
            self.evict_entry(key);
            return;
        }
        // Recency only: `claim` already counted this job's use (see
        // `Residents::touch_recency`).
        self.residents.touch_recency(key);
    }

    /// [`Self::claim`]'s multi-device sibling - places (or finds hot) an
    /// instance of a [`MultiDeviceResidentModel`] registered via
    /// [`Self::register_multi`]. See this file's own module doc for what the
    /// eviction fallback here does and does not cover.
    pub fn claim_multi(
        &mut self,
        model: &str,
        action: &str,
        inv: &Invocation,
        replica: usize,
        exclude: &HashSet<Device>,
    ) -> Result<(ClaimedMulti, Vec<Device>, InstanceKey), ClaimError> {
        // A plan that does not fit the memory there is now (taken since, or never there: a generous default on a
        // small card) is the model's to re-size when it chose it itself.
        match self.claim_multi_once(model, action, inv, replica, exclude) {
            Err(refused @ (ClaimError::Starved(_) | ClaimError::TooLarge(_))) => {
                let Some(m) = self.multi_models.get(model).cloned() else { return Err(refused) };
                let key = m.instance_key(action, inv).replica(replica);
                if self.replan_starved(model, &*m, &key) {
                    self.claim_multi_once(model, action, inv, replica, exclude)
                } else {
                    Err(refused)
                }
            }
            other => other,
        }
    }

    /// [`Self::claim_multi`] without the re-plan of a starved model.
    fn claim_multi_once(
        &mut self,
        model: &str,
        action: &str,
        inv: &Invocation,
        replica: usize,
        exclude: &HashSet<Device>,
    ) -> Result<(ClaimedMulti, Vec<Device>, InstanceKey), ClaimError> {
        let m = self
            .multi_models
            .get(model)
            .ok_or_else(|| ClaimError::Activate(format!("no multi-device model '{model}'")))?
            .clone();
        let key = m.instance_key(action, inv).replica(replica);
        // Cross-registry guard, symmetric to `claim`'s: a key resident as a
        // SINGLE-device instance must not be claimed through the multi path
        // (a panic here would be on the dispatcher thread).
        if self.residents.get(&key).is_some() {
            return Err(ClaimError::Activate(format!("{key}: resident as a single-device instance - claim it via claim, not claim_multi")));
        }
        if let Some(entry) = self.multi_residents.get_mut(&key) {
            // One claim at a time, as for `claim`: a build in flight would be
            // charged on every device a second time, a running instance handed
            // to two groups.
            let MultiSlot::Idle(handle) = &entry.slot else {
                return Err(ClaimError::NoCapacity(format!("{key}: already claimed (a build or a group in flight) - retry when that claim ends")));
            };
            let handle = handle.clone();
            entry.slot = MultiSlot::Running(handle.clone());
            self.multi_claims += 1;
            entry.last_claimed = self.multi_claims;
            let devices = entry.devices.clone();
            return Ok((ClaimedMulti::Hot(handle), devices, key));
        }
        let cost = self.hot_cost_multi(&*m, &key);
        let wanted: Vec<Device> = cost.devices().collect();
        if wanted.is_empty() {
            let why = m.unavailable_reason(&key).unwrap_or_else(|| "estimate_multi named zero devices".to_string());
            return Err(ClaimError::Activate(format!("{key}: {why}")));
        }
        let devices = match pick_devices(&cost, &self.budgets, exclude) {
            Some(d) => d,
            None => {
                // Per-device eviction fallback: for EACH device this instance
                // needs, evict single-device LRU victims on THAT device
                // specifically to make room - never touching another
                // multi-device resident (this manager's own module doc names
                // that as the deliberate scope limit). Reuses the existing
                // single-device eviction planner per device by excluding
                // every other device, so it cannot "succeed" by picking a
                // different one than the one actually needed.
                // TWO passes, and the split is the whole point. The first pass
                // only PLANS - it mutates nothing - so a device that turns out
                // to be impossible is discovered before any resident has been
                // destroyed for it. This loop used to evict device by device
                // as it went, which meant a claim wanting `[(gpu0, 15 GiB),
                // (gpu1, 30 GiB)]` on 24 GiB cards destroyed gpu0's 20 GiB
                // resident and only THEN discovered gpu1 could never hold its
                // share - and the executor's retry then did it again to
                // whatever had taken its place. An eviction thrash loop that
                // got worse on every retry, and the exact inverse of the
                // invariant `too_large_for_any_device_fails_cleanly_without_
                // evicting_anything` pins for the single-device path.
                //
                // Planning per device is exact rather than merely
                // conservative: `only_d` restricts each plan to victims on
                // that ONE device, so no two devices' plans can name the same
                // victim and the plans cannot interfere.
                let plan_singles = || -> Result<Vec<InstanceKey>, ClaimError> {
                    let every_device: HashSet<Device> = self.budgets.devices().collect();
                    let mut victims: Vec<InstanceKey> = Vec::new();
                    for &d in &wanted {
                        if exclude.contains(&d) {
                            return Err(ClaimError::NoCapacity(format!("{key}: device {d:?} is excluded")));
                        }
                        let need = cost.on(d);
                        if self.budgets.get(d).is_none() {
                            return Err(ClaimError::TooLarge(format!("{key}: device {d:?} has no budget")));
                        }
                        // Pool-clamped, so a unified-memory box cannot book the
                        // same physical bytes twice (see `multi::pick_devices`).
                        if self.budgets.ceiling_on(d) < need {
                            // PERMANENT: no eviction, however aggressive, can make
                            // this device hold this share. `TooLarge`, not
                            // `NoCapacity` - the executor retries the latter
                            // forever, and `placeable_multi` deliberately lets a
                            // group through to here precisely so it gets a real,
                            // final error instead of sitting in the queue.
                            return Err(ClaimError::TooLarge(format!(
                                "{key} ({} MiB on {d:?}) is too large for that device's budget even with nothing resident",
                                need >> 20
                            )));
                        }
                        if self.budgets.usable_on(d) < need {
                            return Err(ClaimError::Starved(format!(
                                "{key} ({} MiB on {d:?}) does not fit the memory this server can use right now ({}) even with nothing resident, though it has fitted before: another process holds the memory, or this process leaked it after a device fault; its requests wait for it and run when the memory returns",
                                need >> 20,
                                self.usable_summary()
                            )));
                        }
                        if self.budgets.fits_on(d, need) {
                            continue; // already fits on this device, nothing to evict here
                        }
                        let mut only_d = every_device.clone();
                        only_d.remove(&d);
                        let plan = plan_eviction_with(&*self.eviction, &synth_cost_for(d, need), &self.budgets, &self.residents, &[], &only_d)
                            .ok_or_else(|| ClaimError::NoCapacity(format!("{key}: cannot free {} MiB on {d:?}", need >> 20)))?;
                        victims.extend(plan.victims);
                    }
                    Ok(victims)
                };
                let victims = match plan_singles() {
                    Ok(v) => v,
                    // Not enough single-device residents to evict: idle multi-device
                    // ones that hold the room give way, least recently claimed first.
                    Err(ClaimError::NoCapacity(why)) => {
                        let yielding = self.plan_multi_eviction(&cost).ok_or(ClaimError::NoCapacity(why))?;
                        for k in &yielding {
                            self.evict_multi(k);
                        }
                        Vec::new()
                    }
                    Err(e) => return Err(e),
                };
                // Every device is satisfiable; only now destroy anything.
                for victim in &victims {
                    self.evict_entry(victim);
                }
                pick_devices(&cost, &self.budgets, exclude)
                    .ok_or_else(|| ClaimError::NoCapacity(format!("{key}: does not fit even after eviction")))?
            }
        };
        // The host bytes are a real charge and must FIT before anything is
        // reserved - checked here rather than inside `charge_multi_host` so a
        // refusal happens before the per-device budgets are touched.
        if self.charges_multi_host(&cost, &devices) && !self.budgets.fits_on(Device::Cpu, cost.ram()) {
            return Err(ClaimError::NoCapacity(format!("{key}: {} MiB of host RAM does not fit right now", cost.ram() >> 20)));
        }
        for &d in &devices {
            self.budgets.alloc(d, cost.on(d));
        }
        self.charge_multi_host(&cost, &devices);
        self.multi_claims += 1;
        self.multi_residents.insert(key.clone(), MultiEntry { cost, devices: devices.clone(), slot: MultiSlot::Building { since: Instant::now() }, last_claimed: self.multi_claims });
        self.life_building(&key);
        self.event(format!("promote {key} -> {devices:?} (building, multi-device)"));
        Ok((ClaimedMulti::Build(m), devices, key))
    }

    /// The idle multi-device instances to evict so `cost` fits, the least
    /// recently claimed first, or `None` when evicting every idle one would
    /// still not make room (nothing is destroyed on a `None`, and a claimed
    /// instance is never a candidate).
    fn plan_multi_eviction(&self, cost: &MultiDeviceCost) -> Option<Vec<InstanceKey>> {
        let mut idle: Vec<(&InstanceKey, &MultiEntry)> = self.multi_residents.iter().filter(|(_, e)| !e.slot.claimed()).collect();
        idle.sort_by_key(|(_, e)| e.last_claimed);
        let mut chosen: Vec<&MultiEntry> = Vec::new();
        let mut keys = Vec::new();
        let fits = |chosen: &[&MultiEntry]| cost.devices().all(|d| self.budgets.free_on(d) + chosen.iter().map(|e| e.cost.on(d)).sum::<u64>() >= cost.on(d));
        for (key, entry) in idle {
            if fits(&chosen) {
                break;
            }
            chosen.push(entry);
            keys.push(key.clone());
        }
        fits(&chosen).then_some(keys)
    }

    /// [`Self::adopt`]'s multi-device sibling.
    pub fn adopt_multi(&mut self, key: &InstanceKey, handle: InstanceHandle) -> InstanceHandle {
        let Some(entry) = self.multi_residents.get_mut(key).filter(|e| matches!(e.slot, MultiSlot::Building { .. })) else {
            self.event(format!("adopt {key}: no multi-device build in flight - the instance is not recorded"));
            return handle;
        };
        let since = entry.slot.building_since();
        entry.slot = MultiSlot::Running(handle.clone());
        self.builds += 1;
        self.life_built(key, since, true);
        self.event(format!("built {key} (multi-device)"));
        handle
    }

    /// [`Self::build_failed`]'s multi-device sibling: unwinds the
    /// pre-accounted budget on EVERY device this claim reserved.
    pub fn build_failed_multi(&mut self, key: &InstanceKey) {
        let since = match self.multi_residents.remove(key) {
            Some(entry) => {
                self.refund_multi(&entry);
                entry.slot.building_since()
            }
            None => None,
        };
        self.life_built(key, since, false);
        self.event(format!("build-failed {key} (multi-device)"));
    }

    /// [`Self::release`]'s multi-device sibling. An instance of a [transient](ResidentModel::transient) model (a
    /// workload on several cards, [`Self::claim_cards`]) is dropped instead, returning every card's charge.
    pub fn release_multi(&mut self, key: &InstanceKey) {
        let Some(entry) = self.multi_residents.get_mut(key) else { return };
        let handle = match &entry.slot {
            MultiSlot::Building { .. } => {
                self.event(format!("release {key}: its multi-device build never adopted - unwound"));
                self.build_failed_multi(key);
                return;
            }
            MultiSlot::Running(h) | MultiSlot::Idle(h) => h.clone(),
        };
        entry.slot = MultiSlot::Idle(handle);
        if self.models.get(&key.model).is_some_and(|m| m.transient()) {
            self.evict_multi(key);
        }
    }

    /// Demote (drop) a multi-device instance, freeing its memory on EVERY
    /// device it occupied. Public (unlike the single-device [`Self::evict`]):
    /// nothing auto-evicts a multi-device resident (this file's own module
    /// doc explains why), so a caller that genuinely wants one gone -
    /// swapping to a different checkpoint, a shutdown path - calls this
    /// directly.
    ///
    /// Refuses (returns `false`, evicts nothing) while the instance is
    /// CLAIMED - building, or a lane is running a job against it. Evicting
    /// out from under a running job would drop the `Instance` (freeing its GPU
    /// memory) while a lane still holds a strong `Arc` to it and is mid-call -
    /// the budget would say the memory is free while the lane is still using
    /// it, exactly the kind of lying figure this crate's `multi` module exists
    /// to avoid. Returns `true` if an idle entry was found and evicted; a key
    /// that was never resident answers `false` too - check separately if the
    /// caller needs to distinguish "refused" from "nothing to evict".
    pub fn evict_multi(&mut self, key: &InstanceKey) -> bool {
        if self.multi_residents.get(key).is_none_or(|e| e.slot.claimed()) {
            return false;
        }
        let Some(entry) = self.multi_residents.remove(key) else { return false };
        self.refund_multi(&entry);
        self.evictions += 1;
        self.life_evicted(key, false);
        self.event(format!("evict {key} <- {:?} (multi-device)", entry.devices));
        true
    }

    /// Give back everything a multi-device entry is charged, on every device and the host.
    fn refund_multi(&mut self, entry: &MultiEntry) {
        for &d in &entry.devices {
            self.budgets.release(d, entry.cost.on(d));
        }
        self.refund_multi_host(&entry.cost, &entry.devices);
    }

    /// Run several same-key invocations of one action on a single hot instance -
    /// the hot-path-reuse batch. The instance is promoted once and claimed for the
    /// whole group (so it can't be evicted between jobs), then its `run_batch` runs
    /// them (a model with real batch support does one forward; others loop).
    pub fn run_batch(&mut self, model: &str, action: &str, invs: &[Invocation], progress: &mut dyn FnMut(Progress)) -> Result<Vec<ActionResult>, String> {
        let first = invs.first().ok_or("empty batch")?;
        let (handle, key) = self.claim_built(model, action, first)?;
        let out = handle.lock().unwrap().run_batch(action, invs, &mut |_i, p| progress(p));
        self.release(&key);
        Ok(out)
    }

    /// Public single-device sibling of [`Self::evict_multi`] - same
    /// claimed-refusal contract: refuses (returns `false`, evicts nothing)
    /// while `key` is building or a job is running against it, or if it isn't
    /// resident at all. For a caller that genuinely wants a specific
    /// instance gone right now - e.g. swapping in a newly-trained LoRA
    /// adapter (self-improve roadmap P4/P5's continuous-training hot-swap:
    /// bump the served model-card's adapter path, then call this so the
    /// NEXT claim rebuilds against it instead of reusing the stale Hot/Warm
    /// instance) - as opposed to [`Self::evict_entry`] below, the automatic
    /// make-room-for-something-else path, whose callers are offered only
    /// idle candidates (`Residents::lru_on`).
    pub fn evict(&mut self, key: &InstanceKey) -> bool {
        if self.residents.slot(key).is_none_or(Slot::claimed) {
            return false;
        }
        self.evict_entry(key);
        true
    }

    /// Re-size each accelerator's budget from a LIVE measurement of how much
    /// of it is free, so a neighbouring process taking or releasing VRAM
    /// changes what this scheduler believes it may use.
    ///
    /// `free` is `(device, bytes free right now)` as the driver reports it -
    /// which already excludes both this process's own allocations and every
    /// other process's. The budget's `total` is therefore set to
    /// `used + free`: what we hold plus what is genuinely still available. Not
    /// `free` alone, which would double-count our own residents (they are
    /// already charged in `used` AND absent from `free`) and evict them one by
    /// one on every refresh.
    ///
    /// The `reserved` headroom is preserved: it is a policy figure
    /// (`--reserve-gb`), not a measurement.
    ///
    /// A device the probe does not report is left exactly as it is - a probe
    /// that cannot see a card must not silently zero it. Likewise the host
    /// tier, which this never touches: `Device::Cpu`'s budget is host RAM, a
    /// different measurement with a different meaning.
    ///
    /// The budget can legitimately shrink BELOW what is already charged, when
    /// a neighbour takes bytes we were counting on. That is not an error to
    /// hide: `Budget::free` reports 0, nothing new is placed, and the eviction
    /// planner starts reclaiming - which is the correct response to the card
    /// having been taken out from under us.
    pub fn refresh_accelerator_capacity(&mut self, free: &[(Device, u64)]) {
        for &(d, free_now) in free {
            if matches!(d, Device::Cpu) {
                continue;
            }
            let workload = self.workload_reservation_on(d);
            let Some(b) = self.budgets.get_mut(d) else { continue };
            let measured = b.used.saturating_add(free_now);
            // A workload's reservation is in `used` from the moment it is placed, but its run allocates it as it goes,
            // so `free_now` still holds the part not allocated yet: counted twice, serving was given it and its growth
            // ran the run out of memory (knowledge #611). While a workload holds the card, a measurement may shrink it,
            // never grow it.
            b.measure(if workload > 0 { measured.min(b.total) } else { measured });
        }
    }

    /// The bytes charged on `device` to workloads ([`ResidentModel::transient`]) placed there now: reserved for a run
    /// that may not have allocated them yet, so no serving instance may count on them.
    fn workload_reservation_on(&self, device: Device) -> u64 {
        let single: u64 = self.residents.iter().filter(|(k, e)| e.device == device && self.is_transient(&k.model)).map(|(_, e)| e.cost.resident_on(device)).sum();
        let multi: u64 = self.multi_residents.iter().filter(|(k, e)| e.devices.contains(&device) && self.is_transient(&k.model)).map(|(_, e)| e.cost.on(device)).sum();
        single + multi
    }

    /// Execute an eviction plan, but try a CARD before accepting the host
    /// tier.
    ///
    /// `plan_eviction_with` offers the host tier as its last class, which is
    /// what makes "never fail" true. It is still the slowest possible answer,
    /// so before taking it, try the one victim class that planner cannot see:
    /// an idle multi-device resident sitting on a card
    /// ([`Self::evict_multi_to_fit`]). Order of preference, fastest first:
    /// single-device eviction on an accelerator, then multi-device eviction on
    /// an accelerator, then the host tier.
    fn accelerator_before_host(&mut self, plan: Option<crate::place::EvictionPlan>, cost: &MemCost, exclude: &HashSet<Device>) -> Option<Device> {
        if let Some(p) = &plan {
            if p.device != Device::Cpu {
                let victims = p.victims.clone();
                let device = p.device;
                for victim in &victims {
                    self.evict_entry(victim);
                }
                return Some(device);
            }
        }
        if let Some(d) = self.evict_multi_to_fit(cost, exclude) {
            return Some(d);
        }
        let p = plan?;
        for victim in &p.victims {
            self.evict_entry(victim);
        }
        Some(p.device)
    }

    /// Free a CARD for a single-device claim by dropping idle
    /// multi-device residents that occupy it.
    ///
    /// `plan_eviction_with` reads `self.residents` only; `multi_residents` is
    /// a separate map it has never seen. So once a large multi-device model
    /// was resident, every later single-device claim that needed its card got
    /// `NoCapacity` - forever, with no automatic recovery, because the only
    /// thing that could release it was an explicit external
    /// `Executor::evict_multi` call that nothing on the serving path makes.
    ///
    /// Plans before it destroys anything, same discipline as `claim_multi`.
    /// Victims are taken cheapest-first (smallest bytes on that card), which
    /// is the closest thing to a policy available here: `MultiEntry` carries
    /// no recency or use count, so `EvictionPolicy` cannot score it. Taking
    /// the least is at least a bounded, explicable loss. Wiring
    /// multi-residents into `Residents` so the real policy applies to them is
    /// the proper fix and is deliberately not attempted here.
    fn evict_multi_to_fit(&mut self, cost: &MemCost, exclude: &HashSet<Device>) -> Option<Device> {
        let (d, victims) = self.plan_multi_victims(cost, exclude)?;
        for k in victims {
            self.evict_multi(&k);
        }
        self.budgets.fits_on(d, cost.vram).then_some(d)
    }

    /// Read-only half of [`Self::evict_multi_to_fit`]: the card a single-device `cost` could be given by dropping
    /// idle multi-device residents, and which ones, or `None` when no card can be freed enough. Shared with
    /// [`Self::placeable`], which must agree with what `claim` will do: a job `placeable` rejects is never claimed,
    /// so it would wait out its admission deadline although `claim` would have made room.
    fn plan_multi_victims(&self, cost: &MemCost, exclude: &HashSet<Device>) -> Option<(Device, Vec<InstanceKey>)> {
        if cost.vram == 0 {
            return None;
        }
        let mut cards: Vec<Device> = self.budgets.gpus().into_iter().filter(|d| !exclude.contains(d)).collect();
        // Emptiest card first: fewest victims to reach the target.
        cards.sort_by_key(|&d| (std::cmp::Reverse(self.budgets.free_on(d)), format!("{d:?}")));
        for d in cards {
            if self.budgets.usable_on(d) < cost.vram {
                continue; // can never fit here, even emptied
            }
            let mut victims: Vec<(InstanceKey, u64)> = self
                .multi_residents
                .iter()
                .filter(|(_, e)| !e.slot.claimed() && e.devices.contains(&d))
                .map(|(k, e)| (k.clone(), e.cost.on(d)))
                .collect();
            victims.sort_by_key(|(k, bytes)| (*bytes, format!("{k}")));
            // How far down the list do we have to go, and is it enough?
            let mut freed = 0u64;
            let mut take = 0usize;
            let deficit = cost.vram.saturating_sub(self.budgets.free_on(d));
            for (_, bytes) in &victims {
                if freed >= deficit {
                    break;
                }
                freed += bytes;
                take += 1;
            }
            if freed < deficit {
                continue; // this card cannot be freed enough; destroy nothing
            }
            return Some((d, victims.into_iter().take(take).map(|(k, _)| k).collect()));
        }
        None
    }

    /// Host RAM a multi-device instance holds "regardless of accelerator
    /// placement" - `MultiDeviceCost::ram`'s own words. It was declared by
    /// every multi-device model in the repo and charged by nothing: the field
    /// had no `alloc` call site anywhere, so a model staging GiB-scale bytes
    /// on the host was invisible to the host budget and an unbounded number of
    /// them could be admitted.
    ///
    /// Skipped when the cost already names `Device::Cpu` explicitly - that
    /// entry is charged by the per-device loop, and charging both would
    /// double-count one model's own host bytes.
    fn charge_multi_host(&mut self, cost: &crate::multi::MultiDeviceCost, devices: &[Device]) {
        if self.charges_multi_host(cost, devices) {
            self.budgets.alloc(Device::Cpu, cost.ram());
        }
    }

    /// The exact inverse of [`Self::charge_multi_host`] - same condition, so
    /// the two cannot drift and leave the host budget permanently short.
    fn refund_multi_host(&mut self, cost: &crate::multi::MultiDeviceCost, devices: &[Device]) {
        if self.charges_multi_host(cost, devices) {
            self.budgets.release(Device::Cpu, cost.ram());
        }
    }

    /// What a single-device instance of `cost` resident on `device` is charged, device by device: its bytes there
    /// ([`MemCost::resident_on`]) and the host memory a process of its own holds ([`MemCost::process_host`]), which
    /// goes to the host on the same condition as a multi-device model's host bytes
    /// ([`Self::charges_multi_host`]). Every charge and its refund go through this one list, so they cannot drift.
    fn single_charges(&self, cost: &MemCost, device: Device) -> Vec<(Device, u64)> {
        let mut charges = vec![(device, cost.resident_on(device))];
        let process = self.process_host_charge(cost);
        if process > 0 {
            charges.push((Device::Cpu, process));
        }
        charges
    }

    /// The part of [`Self::single_charges`] that is the instance's own process: the same on every device.
    fn process_host_charge(&self, cost: &MemCost) -> u64 {
        if self.budgets.get(Device::Cpu).is_some_and(|b| b.total > 0) {
            cost.process_host
        } else {
            0
        }
    }

    fn charge(&mut self, cost: &MemCost, device: Device) {
        for (d, bytes) in self.single_charges(cost, device) {
            self.budgets.alloc(d, bytes);
        }
    }

    /// The exact inverse of [`Self::charge`].
    fn refund(&mut self, cost: &MemCost, device: Device) {
        for (d, bytes) in self.single_charges(cost, device) {
            self.budgets.release(d, bytes);
        }
    }

    /// Refuse a claim whose host charge does not fit beside it: on `device` once one is chosen, else the part that
    /// any device needs (the instance's own process). `held` is what the key already holds on the host and gives back
    /// by moving. Checked before anything is charged; the first check also runs before any eviction, so a claim the
    /// host cannot take never costs another resident its place. Nothing is evicted for host memory, so a shortage
    /// fails the claim: [`ClaimError::TooLarge`] when the host could never hold it, else [`ClaimError::Starved`], which
    /// leaves the job queued until the host memory frees or its deadline passes.
    fn refuse_host_short(&self, key: &InstanceKey, cost: &MemCost, device: Option<Device>, held: u64) -> Result<(), ClaimError> {
        let need = match device {
            Some(d) => host_part(&self.single_charges(cost, d)),
            None => self.process_host_charge(cost),
        };
        let need = need.saturating_sub(held);
        if need == 0 || self.budgets.fits_on(Device::Cpu, need) {
            return Ok(());
        }
        let (mib, free, ceiling) = (need >> 20, self.budgets.free_on(Device::Cpu) >> 20, self.budgets.ceiling_on(Device::Cpu) >> 20);
        if need > self.budgets.ceiling_on(Device::Cpu) {
            return Err(ClaimError::TooLarge(format!("{key} needs {mib} MiB of host memory beside its device, more than the host budget's {ceiling} MiB")));
        }
        Err(ClaimError::Starved(format!(
            "{key} needs {mib} MiB of host memory beside its device and the host budget has {free} MiB free; nothing is evicted for host memory, so it waits for host memory to free"
        )))
    }

    /// Whether a multi-device model's host bytes are accounted against
    /// `Device::Cpu` at all: only when it declares some and the host has a
    /// budget (`total > 0`) to account them in. A CPU excluded from compute
    /// (`--device gpu0,gpu1`) keeps its budget of host memory
    /// ([`crate::budget::Budgets::exclude_cpu_compute`]), so staging bytes are
    /// checked and charged there like any other host bytes (knowledge #511).
    fn charges_multi_host(&self, cost: &crate::multi::MultiDeviceCost, devices: &[Device]) -> bool {
        cost.ram() > 0 && !devices.contains(&Device::Cpu) && self.budgets.get(Device::Cpu).is_some_and(|b| b.total > 0)
    }

    /// Free `key`'s device slot to make room for something else. Tries a
    /// soft demotion to `Tier::Warm` first (releases the device buffers,
    /// keeps the `Instance` and its host bytes alive, so a later claim for
    /// the same key can [`Instance::promote`] straight back instead of
    /// rebuilding from the checkpoint); a model that hasn't opted in
    /// (`demote` defaults to `Err`) is dropped. A claimed slot is never
    /// taken: the planners only offer idle ones, and one that is claimed
    /// anyway is refused here, where the slot says so.
    fn evict_entry(&mut self, key: &InstanceKey) {
        let (entry, idle) = match self.residents.resident(key) {
            None => return,
            Some((entry, Slot::Idle(handle))) => (entry, Some(handle.clone())),
            Some((entry, Slot::Warm(_))) => (entry, None),
            Some((_, Slot::Building { .. } | Slot::Promoting { .. } | Slot::Running(_))) => {
                self.event(format!("evict {key}: refused, a claim holds it"));
                return;
            }
        };
        if let (Some(handle), Some(model)) = (idle, self.models.get(&key.model).cloned()) {
            let warm_cost = model.estimate_at(key, Tier::Warm);
            // The Warm copy is a real host-RAM charge - it must FIT
            // (pool-aware: on a unified-memory box the HOST_POOL is
            // the same physical bytes the accelerators use). Checked
            // BEFORE `demote()` releases anything: repeated multi-GB
            // demotions that nothing refuses are exactly the swap
            // cliff memauth's doc warns about. When it doesn't fit,
            // fall through to the full drop below - freeing the
            // device slot is the caller's actual requirement; keeping
            // a warm copy is only an optimization. What the Hot
            // entry already holds on the host is freed by the same
            // move, so only the difference has to fit.
            //
            // An instance whose demotion keeps a device context of its own (a worker process's) stays Warm
            // on its card, charged that context there: the context is what is left of it on the card.
            let home = if warm_cost.context > 0 { entry.device } else { Device::Cpu };
            let held = host_part(&self.single_charges(&entry.cost, entry.device));
            let need = host_part(&self.single_charges(&warm_cost, home)).saturating_sub(held);
            if self.budgets.fits_on(Device::Cpu, need) && handle.lock().unwrap().demote(Tier::Warm).is_ok() {
                self.refund(&entry.cost, entry.device);
                self.charge(&warm_cost, home);
                self.residents.replace(key, warm_cost, home, |_| Some(Slot::Warm(handle.clone())));
                self.life_evicted(key, true);
                self.event(format!("demote {key} <- {:?} (warm)", entry.device));
                return;
            }
        }
        // Full drop: the fallback whenever `demote` isn't supported, the
        // instance was already Warm, or its model is gone. Dropping the slot
        // drops the Instance, which frees the device.
        if let Some((entry, _slot)) = self.residents.remove(key) {
            self.refund(&entry.cost, entry.device);
            self.evictions += 1;
            self.life_evicted(key, false);
            self.event(format!("evict {key} <- {:?}", entry.device));
        }
    }
}

/// The bytes of a charge list that land on the host.
fn host_part(charges: &[(Device, u64)]) -> u64 {
    charges.iter().filter(|(d, _)| *d == Device::Cpu).map(|&(_, b)| b).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemCost;
    use capability::{ActionResult, ActionSpec, Blob, Media, Outcome};
    use std::sync::atomic::{AtomicU32, Ordering};

    const GB: u64 = 1 << 30;

    /// A fake model whose instances count live GPU builds (via a shared counter), so
    /// a test can watch automatic swap free memory without a GPU.
    struct Fake {
        name: String,
        vram: u64,
        live: Arc<AtomicU32>,
    }
    struct FakeInst {
        live: Arc<AtomicU32>,
    }
    impl Drop for FakeInst {
        fn drop(&mut self) {
            self.live.fetch_sub(1, Ordering::SeqCst);
        }
    }
    impl ResidentModel for Fake {
        fn manifest(&self) -> Manifest {
            Manifest::new(&self.name, "fake", vec![ActionSpec::new("run", "run")])
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
            InstanceKey::new(&self.name, "default")
        }
        fn estimate(&self, _k: &InstanceKey) -> MemCost {
            MemCost::new(self.vram, 0)
        }
        fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn crate::Instance>, String> {
            self.live.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(FakeInst { live: self.live.clone() }))
        }
    }
    impl crate::Instance for FakeInst {
        fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
            Ok(Outcome::new().blob("out", Blob::new(Media::Bytes, vec![1])))
        }
    }

    /// Knowledge #616: a model whose defaulted pool was sized when the server started on a busier card grows it into
    /// the room the card has when it is built, beside what stays resident there, and evicts nothing for the growth.
    #[test]
    fn a_cold_build_grows_a_defaulted_pool_into_the_room_beside_what_stays_resident() {
        struct Pooled {
            pool: std::sync::Mutex<u64>,
            live: Arc<AtomicU32>,
        }
        impl ResidentModel for Pooled {
            fn manifest(&self) -> Manifest {
                Manifest::new("pooled", "pooled", vec![ActionSpec::new("run", "run")])
            }
            fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
                InstanceKey::new("pooled", "default")
            }
            fn estimate(&self, _k: &InstanceKey) -> MemCost {
                MemCost::new(10 * GB + *self.pool.lock().unwrap(), 0)
            }
            fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn crate::Instance>, String> {
                self.live.fetch_add(1, Ordering::SeqCst);
                Ok(Box::new(FakeInst { live: self.live.clone() }))
            }
            fn fit_to_room(&self, _k: &InstanceKey, room: &[(Device, u64)]) -> Option<String> {
                let room = room.iter().map(|&(_, b)| b).max()?.checked_sub(10 * GB)?;
                let mut pool = self.pool.lock().unwrap();
                (room > *pool).then(|| {
                    *pool = room;
                    format!("pool -> {room}")
                })
            }
        }
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 94 * GB, 2 * GB);
        let mut mgr = ResidencyManager::new(budgets);
        // Sized at startup while something else held most of the card: a 10 GB pool.
        let pooled = Arc::new(Pooled { pool: std::sync::Mutex::new(10 * GB), live: live.clone() });
        mgr.register(pooled.clone());
        mgr.register(Arc::new(Fake { name: "other".into(), vram: 30 * GB, live: live.clone() }));
        mgr.run("other", "run", &Invocation::new(), &mut |_| {}).unwrap();
        mgr.run("pooled", "run", &Invocation::new(), &mut |_| {}).unwrap();
        assert_eq!(*pooled.pool.lock().unwrap(), 52 * GB, "the pool takes the 62 GB the card has beside the other model, less its fixed 10");
        assert_eq!(live.load(Ordering::SeqCst), 2, "the other model stays resident: nothing was evicted for the growth");
        assert_eq!(mgr.budgets.get(Device::Gpu(0)).unwrap().used, 92 * GB);
    }

    /// A workload (a job that holds the device only while it runs, such as a fine-tune) is not a
    /// model that stays resident: once its run is released the instance is dropped and its
    /// reservation returned at once, so the bytes it needed do not stay charged to the card and
    /// push serving residents out.
    #[test]
    fn a_transient_model_gives_its_reservation_back_when_its_run_is_released() {
        struct Workload(Fake);
        impl ResidentModel for Workload {
            fn manifest(&self) -> Manifest {
                self.0.manifest()
            }
            fn instance_key(&self, a: &str, i: &Invocation) -> InstanceKey {
                self.0.instance_key(a, i)
            }
            fn estimate(&self, k: &InstanceKey) -> MemCost {
                self.0.estimate(k)
            }
            fn activate(&self, k: &InstanceKey, d: Device) -> Result<Box<dyn crate::Instance>, String> {
                self.0.activate(k, d)
            }
            fn transient(&self) -> bool {
                true
            }
        }
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 2 * GB);
        let mut mgr = ResidencyManager::new(budgets);
        mgr.register(Arc::new(Workload(Fake { name: "job".into(), vram: 20 * GB, live: live.clone() })));
        mgr.register(Arc::new(Fake { name: "served".into(), vram: 10 * GB, live: live.clone() }));

        mgr.run("job", "run", &Invocation::new(), &mut |_| {}).unwrap();
        assert_eq!(live.load(Ordering::SeqCst), 0, "the finished workload's instance is dropped");
        assert_eq!(mgr.budgets.get(Device::Gpu(0)).unwrap().used, 0, "and its 20 GB are free again");
        assert!(mgr.residency().is_empty());

        // A served model that was resident is evicted FOR the job, and stays out once the job is gone.
        mgr.run("served", "run", &Invocation::new(), &mut |_| {}).unwrap();
        mgr.run("job", "run", &Invocation::new(), &mut |_| {}).unwrap();
        assert_eq!(live.load(Ordering::SeqCst), 0);
        assert_eq!(mgr.budgets.get(Device::Gpu(0)).unwrap().used, 0);
    }

    /// An instance whose own process holds host memory is charged it on the host beside its card, and every way
    /// it leaves the card (evicted for another, evicted outright) gives both charges back.
    #[test]
    fn an_instance_with_a_process_of_its_own_charges_the_host_beside_its_card_until_it_leaves() {
        struct OwnProcess(Fake);
        impl ResidentModel for OwnProcess {
            fn manifest(&self) -> Manifest {
                self.0.manifest()
            }
            fn instance_key(&self, a: &str, i: &Invocation) -> InstanceKey {
                self.0.instance_key(a, i)
            }
            fn estimate(&self, k: &InstanceKey) -> MemCost {
                self.0.estimate(k).with_process_host(GB)
            }
            fn activate(&self, k: &InstanceKey, d: Device) -> Result<Box<dyn crate::Instance>, String> {
                self.0.activate(k, d)
            }
        }
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Cpu, 4 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        for n in ["a", "b"] {
            mgr.register(Arc::new(OwnProcess(Fake { name: n.into(), vram: 20 * GB, live: live.clone() })));
        }
        let used = |mgr: &ResidencyManager, d: Device| mgr.budgets.get(d).unwrap().used;

        mgr.run("a", "run", &Invocation::new(), &mut |_| {}).unwrap();
        assert_eq!((used(&mgr, Device::Gpu(0)), used(&mgr, Device::Cpu)), (20 * GB, GB), "a on the card, its process on the host");
        mgr.run("b", "run", &Invocation::new(), &mut |_| {}).unwrap();
        assert_eq!((used(&mgr, Device::Gpu(0)), used(&mgr, Device::Cpu)), (20 * GB, GB), "a evicted for b gives its host charge back");
        assert!(mgr.evict(&InstanceKey::new("b", "default")));
        assert_eq!((used(&mgr, Device::Gpu(0)), used(&mgr, Device::Cpu)), (0, 0), "nothing stays charged once b is gone");
    }

    /// The whole point of `plan`: the prediction it makes is the decision
    /// `claim` then actually takes, victim for victim. If these two could
    /// disagree, a caller showing "starting this will evict Qwen3 14B"
    /// would be lying, which is worse than saying nothing.
    #[test]
    fn a_plan_predicts_exactly_the_eviction_that_then_happens() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 2 * GB);
        let mut mgr = ResidencyManager::new(budgets);
        for n in ["a", "b", "c"] {
            mgr.register(Arc::new(Fake { name: n.into(), vram: 10 * GB, live: live.clone() }));
        }

        // Nothing loaded: `a` fits outright and disturbs nobody.
        let plan = mgr.plan("a", "run", &Invocation::new()).expect("a is registered");
        assert!(plan.runnable());
        assert!(!plan.never_fits);
        assert!(!plan.disturbs_residents(), "an empty card evicts nothing");
        assert_eq!(plan.device, Some(Device::Gpu(0)));
        assert_eq!(plan.required.vram, 10 * GB);
        assert_eq!(plan.estimated_transfer, 10 * GB, "10 GB has to cross the bus");
        assert_eq!(plan.resident_on, None);

        mgr.run("a", "run", &Invocation::new(), &mut |_| {}).unwrap();
        mgr.run("b", "run", &Invocation::new(), &mut |_| {}).unwrap();

        // Already resident: no load, no transfer, no disruption.
        let plan = mgr.plan("a", "run", &Invocation::new()).unwrap();
        assert_eq!(
            plan.resident_on.as_ref().map(|p| p.device),
            Some(Device::Gpu(0)),
            "a is hot, and the plan says where"
        );
        assert_eq!(plan.estimated_transfer, 0, "nothing crosses a bus for a hot instance");

        // 20 of 22 GB used. `c` needs 10, so something must go -- and the
        // plan names WHICH, before anything happens.
        let plan = mgr.plan("c", "run", &Invocation::new()).unwrap();
        assert!(plan.runnable(), "it can run, at a price");
        assert!(plan.disturbs_residents());
        let predicted: Vec<&str> = plan.evict.iter().map(|e| e.model.as_str()).collect();
        assert_eq!(predicted, vec!["a"], "LRU picks a, and the plan says so");
        assert_eq!(plan.evict[0].frees, 10 * GB);
        assert_eq!(plan.evict[0].device, Device::Gpu(0));

        // Now actually run it, and check the prediction held.
        mgr.run("c", "run", &Invocation::new(), &mut |_| {}).unwrap();
        let hot: Vec<String> = mgr.residency().into_iter().map(|(k, _, _)| k.model).collect();
        assert!(!hot.contains(&"a".to_string()), "the predicted victim is the real one");
        assert!(hot.contains(&"c".to_string()) && hot.contains(&"b".to_string()));
    }

    /// A model too big for any device is a successful plan that says so,
    /// not an error -- "it cannot run here" is exactly the answer a caller
    /// asked for, and a caller that gets an error instead has to guess
    /// whether the model is missing or merely too large.
    #[test]
    fn a_model_that_cannot_fit_anywhere_plans_a_refusal_rather_than_erroring() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 8 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        mgr.register(Arc::new(Fake { name: "huge".into(), vram: 40 * GB, live }));

        let plan = mgr.plan("huge", "run", &Invocation::new()).expect("it IS registered");
        assert!(!plan.runnable());
        assert!(plan.never_fits, "a refusal no eviction or wait can lift is marked as such");
        assert_eq!(plan.instance_model, "huge");
        assert_eq!(plan.device, None);
        assert!(plan.evict.is_empty(), "nothing to evict when nothing would help");
        assert!(
            plan.supported_devices.is_empty(),
            "no device on this host could ever hold it"
        );
        let refusal = plan.refusal.as_deref().expect("just asserted not runnable");
        assert!(
            refusal.contains("more than any device on this host has"),
            "the refusal must distinguish too-big from merely-occupied: {refusal}"
        );
    }

    /// An unregistered model is the one genuine error: there is no estimate
    /// to make, so there is nothing honest to say about it.
    #[test]
    fn planning_an_unregistered_model_is_an_error_not_an_empty_plan() {
        let mgr = ResidencyManager::new(Budgets::new());
        let err = mgr.plan("nope", "run", &Invocation::new()).unwrap_err();
        assert_eq!(err, PlanError::UnknownModel { model: "nope".to_string() });
        assert!(err.to_string().contains("no model 'nope' is registered"));
    }

    /// The JSON a remote caller sees carries the answer, the reasoning and
    /// the device names brain's own `--device` flag accepts -- so a caller
    /// can hand a plan's answer straight back as a request.
    #[test]
    fn the_wire_shape_carries_the_reasoning_and_reusable_device_names() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(1), 24 * GB, 2 * GB);
        let mut mgr = ResidencyManager::new(budgets);
        mgr.register(Arc::new(Fake { name: "m".into(), vram: 10 * GB, live }));

        let v = mgr.plan("m", "run", &Invocation::new()).unwrap().to_json();
        assert_eq!(v["model"], "m");
        assert_eq!(v["device"], "gpu1", "the same spelling --device accepts");
        assert_eq!(v["required"]["vram"], 10 * GB);
        assert_eq!(v["estimated_transfer"], 10 * GB);
        assert_eq!(v["runnable"], true);
        assert_eq!(v["evict"], serde_json::json!([]));
        assert_eq!(v["supported_devices"], serde_json::json!(["gpu1"]));
    }

    #[test]
    fn three_models_on_one_gpu_swap_by_lru() {
        // One 24 GB card, 2 GB reserved → 22 usable. Three 10 GB models: two fit, the
        // third forces the LRU one out.
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 2 * GB);
        let mut mgr = ResidencyManager::new(budgets);
        for n in ["a", "b", "c"] {
            mgr.register(Arc::new(Fake { name: n.into(), vram: 10 * GB, live: live.clone() }));
        }

        // Run a, then b - both fit (20 GB <= 22).
        mgr.run("a", "run", &Invocation::new(), &mut |_| {}).unwrap();
        mgr.run("b", "run", &Invocation::new(), &mut |_| {}).unwrap();
        assert_eq!(live.load(Ordering::SeqCst), 2);
        assert_eq!(mgr.residency().len(), 2);

        // Run c → needs 10, only 2 free → evict LRU (a) → 2 resident, c hot, a gone.
        mgr.run("c", "run", &Invocation::new(), &mut |_| {}).unwrap();
        assert_eq!(live.load(Ordering::SeqCst), 2, "one instance evicted, memory freed");
        let hot: Vec<String> = mgr.residency().into_iter().map(|(k, _, _)| k.model).collect();
        assert!(hot.contains(&"c".to_string()) && hot.contains(&"b".to_string()) && !hot.contains(&"a".to_string()));
        assert!(mgr.events.iter().any(|e| e.contains("evict a")), "events: {:?}", mgr.events);

        // Re-running b (still hot) is a no-op promotion.
        let before = live.load(Ordering::SeqCst);
        mgr.run("b", "run", &Invocation::new(), &mut |_| {}).unwrap();
        assert_eq!(live.load(Ordering::SeqCst), before);
    }

    /// A model whose `Instance` implements `demote`/`promote` for real: `live`
    /// counts the `Instance` object's whole lifetime (activate..Drop); `hot`
    /// counts device residency specifically (activate/promote add, demote
    /// subtracts) - the two diverging is exactly the property a Warm
    /// demotion has that a full evict doesn't.
    struct DemotableFake {
        name: String,
        vram: u64,
        warm_ram: u64,
        /// A device context of the instance's own that its demotion keeps on its card (a worker process's).
        context: u64,
        live: Arc<AtomicU32>,
        hot: Arc<AtomicU32>,
    }
    struct DemotableInst {
        live: Arc<AtomicU32>,
        hot: Arc<AtomicU32>,
    }
    impl Drop for DemotableInst {
        fn drop(&mut self) {
            self.live.fetch_sub(1, Ordering::SeqCst);
        }
    }
    impl ResidentModel for DemotableFake {
        fn manifest(&self) -> Manifest {
            Manifest::new(&self.name, "fake", vec![ActionSpec::new("run", "run")])
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
            InstanceKey::new(&self.name, "default")
        }
        fn estimate(&self, _k: &InstanceKey) -> MemCost {
            MemCost::new(self.vram + self.context, 0).with_kept_context(self.context)
        }
        fn estimate_at(&self, k: &InstanceKey, tier: Tier) -> MemCost {
            match tier {
                Tier::Hot => self.estimate(k),
                Tier::Warm | Tier::Cold if self.context > 0 => MemCost::new(self.context, self.warm_ram).with_kept_context(self.context),
                Tier::Warm | Tier::Cold => MemCost::new(0, self.warm_ram),
            }
        }
        fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn crate::Instance>, String> {
            self.live.fetch_add(1, Ordering::SeqCst);
            self.hot.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(DemotableInst { live: self.live.clone(), hot: self.hot.clone() }))
        }
    }
    impl crate::Instance for DemotableInst {
        fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
            Ok(Outcome::new().blob("out", Blob::new(Media::Bytes, vec![1])))
        }
        fn demote(&mut self, tier: Tier) -> Result<(), String> {
            if tier == Tier::Hot {
                return Err("Hot is not a demotion target".to_string());
            }
            self.hot.fetch_sub(1, Ordering::SeqCst);
            Ok(())
        }
        fn promote(&mut self, _device: Device) -> Result<(), String> {
            self.hot.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    /// The actual "made real" wiring: evicting a model that opts into
    /// `demote` releases its device slot WITHOUT dropping the `Instance`
    /// (`live` unchanged, `hot` drops) - and a later claim for the same key
    /// promotes it straight back (`hot` rises again, `live` STILL
    /// unchanged: no second `activate()`/checkpoint reload ever happened).
    /// A model that hasn't opted in (`Fake`/`FakeInst`) keeps dropping on
    /// eviction exactly as `three_models_on_one_gpu_swap_by_lru` already
    /// proves - this test is the other half.
    #[test]
    fn evict_demotes_to_warm_when_the_model_opts_in_and_a_later_claim_promotes_it_back() {
        let live = Arc::new(AtomicU32::new(0));
        let hot = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 2 * GB); // 22 GB usable
        budgets.set(Device::Cpu, 64 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        mgr.register(Arc::new(DemotableFake { name: "a".into(), vram: 10 * GB, warm_ram: GB, context: 0, live: live.clone(), hot: hot.clone() }));
        mgr.register(Arc::new(Fake { name: "b".into(), vram: 10 * GB, live: live.clone() }));
        mgr.register(Arc::new(Fake { name: "c".into(), vram: 10 * GB, live: live.clone() }));

        mgr.run("a", "run", &Invocation::new(), &mut |_| {}).unwrap();
        mgr.run("b", "run", &Invocation::new(), &mut |_| {}).unwrap();
        assert_eq!(live.load(Ordering::SeqCst), 2);
        assert_eq!(hot.load(Ordering::SeqCst), 1);
        assert_eq!(mgr.budgets.get(Device::Cpu).unwrap().used, 0);

        // c needs 10, only 2 GB free -> evict LRU (a) -> demote to Warm,
        // not a full drop.
        mgr.run("c", "run", &Invocation::new(), &mut |_| {}).unwrap();
        assert_eq!(hot.load(Ordering::SeqCst), 0, "a's device slot must be released");
        // a (demoted, still alive) + b (hot) + c (just activated) = 3.
        assert_eq!(live.load(Ordering::SeqCst), 3, "a's Instance must still be alive -- demoted, not dropped");
        assert_eq!(mgr.budgets.get(Device::Cpu).unwrap().used, GB, "the Warm RAM charge must be tracked");
        assert!(mgr.events.iter().any(|e| e.contains("demote a")), "events: {:?}", mgr.events);
        let tiers: HashMap<String, Tier> = mgr.residency().into_iter().map(|(k, _, t)| (k.model, t)).collect();
        assert_eq!(tiers.get("a"), Some(&Tier::Warm));
        assert_eq!(tiers.get("c"), Some(&Tier::Hot));

        // Claiming "a" again promotes it back -- same Instance (live
        // unchanged: no second activate), device-resident again (hot back
        // to 1). This itself needs room: c (10) + b (10) = 20 <= 22, so a's
        // 10 GB forces one more LRU eviction (b, non-demotable -> full drop).
        mgr.run("a", "run", &Invocation::new(), &mut |_| {}).unwrap();
        assert_eq!(hot.load(Ordering::SeqCst), 1, "a must be device-resident again");
        // b's full drop (3 -> 2) proves the eviction-for-room still happened;
        // a itself contributed no change to `live` (promote, not activate).
        assert_eq!(live.load(Ordering::SeqCst), 2, "promoting a reused the existing Instance, no rebuild");
        assert_eq!(mgr.budgets.get(Device::Cpu).unwrap().used, 0, "the Warm RAM charge must be released on promote");
        assert!(mgr.events.iter().any(|e| e.contains("warm->hot")), "events: {:?}", mgr.events);
        let tiers: HashMap<String, Tier> = mgr.residency().into_iter().map(|(k, _, t)| (k.model, t)).collect();
        assert_eq!(tiers.get("a"), Some(&Tier::Hot));
    }

    /// An instance whose demotion keeps a device context of its own on its card (a worker process hosting it) is
    /// Warm on that card, charged the context there and nothing on the host, so the card is never over-committed by
    /// what the demotion could not free; the eviction planner counts a Hot one's demotion as freeing only the rest,
    /// and evicting the Warm one again drops it and frees the context.
    #[test]
    fn a_demotion_that_keeps_a_device_context_keeps_it_charged_on_its_card() {
        let live = Arc::new(AtomicU32::new(0));
        let hot = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0);
        budgets.set(Device::Cpu, 64 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        mgr.register(Arc::new(DemotableFake { name: "a".into(), vram: 10 * GB, warm_ram: GB, context: GB, live: live.clone(), hot: hot.clone() }));
        mgr.register(Arc::new(Fake { name: "b".into(), vram: 11 * GB, live: live.clone() }));
        mgr.register(Arc::new(Fake { name: "c".into(), vram: 13 * GB, live: live.clone() }));
        mgr.run("a", "run", &Invocation::new(), &mut |_| {}).unwrap();
        mgr.run("c", "run", &Invocation::new(), &mut |_| {}).unwrap();
        assert_eq!(mgr.budgets.get(Device::Gpu(0)).unwrap().used, 24 * GB, "the card is full");

        // b needs 11 GB and none are free. a's demotion frees 10 of its 11: counting all 11 the planner would take
        // a alone and the card would hold 25 GiB, so it takes c as well.
        mgr.run("b", "run", &Invocation::new(), &mut |_| {}).unwrap();
        let used = mgr.budgets.get(Device::Gpu(0)).unwrap().used;
        assert!(used <= 24 * GB, "the card is charged {} GiB of its 24", used >> 30);
        let tiers: HashMap<String, (Device, Tier)> = mgr.residency().into_iter().map(|(k, d, t)| (k.model, (d, t))).collect();
        assert_eq!(tiers.get("a"), Some(&(Device::Gpu(0), Tier::Warm)), "a is Warm on the card its context stays on: {tiers:?}");
        assert_eq!(mgr.budgets.get(Device::Cpu).unwrap().used, 0, "a's worker holds its host bytes; the host is not charged them");
        assert_eq!(used, 11 * GB + GB, "b and a's context");
        assert_eq!(hot.load(Ordering::SeqCst), 0, "a's device buffers were released");

        // A claim that needs the context's room too drops a, which frees it.
        mgr.register(Arc::new(Fake { name: "d".into(), vram: 12 * GB + GB / 2, live: live.clone() }));
        mgr.run("d", "run", &Invocation::new(), &mut |_| {}).unwrap();
        assert!(mgr.residency().iter().all(|(k, _, _)| k.model != "a"), "a was dropped: {:?}", mgr.residency());
        assert!(mgr.budgets.get(Device::Gpu(0)).unwrap().used <= 24 * GB);
    }

    /// A Warm instance that kept a device context on its card is promoted back onto that card when it fits there,
    /// even with an emptier card beside it: its worker promotes in place, where another card needs a new worker.
    #[test]
    fn a_warm_instance_that_kept_a_context_is_promoted_on_its_own_card() {
        let live = Arc::new(AtomicU32::new(0));
        let hot = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0);
        budgets.set(Device::Gpu(1), 24 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        mgr.register(Arc::new(DemotableFake { name: "a".into(), vram: 10 * GB, warm_ram: GB, context: GB, live: live.clone(), hot: hot.clone() }));
        mgr.register(Arc::new(Fake { name: "b".into(), vram: 6 * GB, live: live.clone() }));
        mgr.register(Arc::new(Fake { name: "c".into(), vram: 3 * GB, live: live.clone() }));
        // Placement prefers the card with the most free: c on gpu0, a on gpu1, and once a is Warm b beside it.
        mgr.run("c", "run", &Invocation::new(), &mut |_| {}).unwrap();
        mgr.run("a", "run", &Invocation::new(), &mut |_| {}).unwrap();
        let (home, other) = (Device::Gpu(1), Device::Gpu(0));
        assert!(mgr.evict(&InstanceKey::new("a", "default")));
        assert_eq!(mgr.residency().into_iter().find(|(k, _, _)| k.model == "a").map(|(_, d, t)| (d, t)), Some((home, Tier::Warm)));
        mgr.run("b", "run", &Invocation::new(), &mut |_| {}).unwrap();
        assert!(mgr.budgets.free_on(other) > mgr.budgets.free_on(home), "the other card is the emptier one");
        mgr.run("a", "run", &Invocation::new(), &mut |_| {}).unwrap();
        let tiers: HashMap<String, (Device, Tier)> = mgr.residency().into_iter().map(|(k, d, t)| (k.model, (d, t))).collect();
        assert_eq!(tiers.get("a"), Some(&(home, Tier::Hot)), "a came back to the card its worker holds, not {other:?}: {tiers:?}");
        assert_eq!(hot.load(Ordering::SeqCst), 1);
    }

    /// SPEC (audit F2): a Warm demotion charges host RAM, so it must CHECK the
    /// host budget first. When the warm bytes don't fit, eviction falls through
    /// to a full drop - never an unrefused overcommit (the swap cliff on
    /// unified-memory boxes).
    #[test]
    fn warm_demotion_that_does_not_fit_host_ram_falls_back_to_a_full_drop() {
        let live = Arc::new(AtomicU32::new(0));
        let hot = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 2 * GB); // 22 GB usable
        budgets.set(Device::Cpu, 4 * GB, 0); // too small for an 8 GB warm cache
        let mut mgr = ResidencyManager::new(budgets);
        mgr.register(Arc::new(DemotableFake { name: "a".into(), vram: 20 * GB, warm_ram: 8 * GB, context: 0, live: live.clone(), hot: hot.clone() }));
        mgr.register(Arc::new(Fake { name: "c".into(), vram: 20 * GB, live: live.clone() }));

        mgr.run("a", "run", &Invocation::new(), &mut |_| {}).unwrap();
        // c forces an eviction of a; the 8 GB warm copy exceeds the 4 GB CPU
        // budget, so a must be fully dropped, not demoted.
        mgr.run("c", "run", &Invocation::new(), &mut |_| {}).unwrap();
        assert_eq!(live.load(Ordering::SeqCst), 1, "a must be fully dropped when its warm copy cannot fit host RAM");
        assert_eq!(mgr.budgets.get(Device::Cpu).unwrap().used, 0, "no host charge may be left behind");
        assert!(mgr.events.iter().any(|e| e.contains("evict a")), "events: {:?}", mgr.events);
        assert!(!mgr.events.iter().any(|e| e.contains("demote a")), "events: {:?}", mgr.events);
    }

    /// SPEC (audit F3): one name resident through one registry must be REFUSED
    /// (clean ClaimError) when claimed through the other - both directions.
    /// Before the guard existed, each direction panicked the dispatcher thread
    /// via an expect() on the other registry's bookkeeping.
    #[test]
    fn cross_registry_claims_are_refused_cleanly_not_panics() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        // The same name registered BOTH ways (explicitly permitted).
        mgr.register(Arc::new(Fake { name: "x".into(), vram: GB, live: live.clone() }));
        mgr.register_multi(Arc::new(MultiFake { name: "x".into(), per_gpu: GB, live: live.clone() }));

        // Resident via the multi path -> the single-device claim must refuse.
        let (_handle, key) = claim_multi_built(&mut mgr, "x").unwrap();
        let err = mgr.claim("x", "run", &Invocation::new(), 0, &no_exclude()).err().expect("must be refused");
        assert!(matches!(err, ClaimError::Activate(_)), "expected Activate, got {err:?}");
        assert!(err.to_string().contains("claim_multi"), "{err}");
        mgr.release_multi(&key);
        mgr.evict_multi(&key);

        // Resident via the single path -> the multi claim must refuse.
        mgr.run("x", "run", &Invocation::new(), &mut |_| {}).unwrap();
        let err = mgr.claim_multi("x", "run", &Invocation::new(), 0, &HashSet::new()).err().expect("must be refused");
        assert!(matches!(err, ClaimError::Activate(_)), "expected Activate, got {err:?}");
        assert!(err.to_string().contains("via claim"), "{err}");
    }

    /// A model bigger than every device's usable budget, even fully empty,
    /// must fail cleanly with `ClaimError::TooLarge` and cost NOTHING else
    /// its residency - no eviction plan is even attempted, because none
    /// could ever succeed (the "larger than every tier" scenario).
    #[test]
    fn too_large_for_any_device_fails_cleanly_without_evicting_anything() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 2 * GB); // 22 GB usable, ever.
        let mut mgr = ResidencyManager::new(budgets);
        mgr.register(Arc::new(Fake { name: "small".into(), vram: 10 * GB, live: live.clone() }));
        mgr.register(Arc::new(Fake { name: "huge".into(), vram: 100 * GB, live: live.clone() }));

        // A resident already occupies the card -- if TooLarge were mistakenly
        // planned as an eviction, this would be the (wrong) victim.
        mgr.run("small", "run", &Invocation::new(), &mut |_| {}).unwrap();
        assert_eq!(live.load(Ordering::SeqCst), 1);

        let err = mgr.claim("huge", "run", &Invocation::new(), 0, &no_exclude()).err().expect("must be refused");
        assert!(matches!(err, ClaimError::TooLarge(_)), "expected TooLarge, got {err:?}");

        // Nothing was evicted or touched to serve a claim that could never succeed.
        assert_eq!(mgr.evictions, 0);
        assert_eq!(live.load(Ordering::SeqCst), 1, "the existing resident must be untouched");
        let hot: Vec<String> = mgr.residency().into_iter().map(|(k, _, _)| k.model).collect();
        assert_eq!(hot, vec!["small".to_string()]);
    }

    /// `--device npu` on a model with no NPU path (`MemCost.npu == 0`, e.g. an
    /// LLM): the job can never be placed (no NPU-eligible cost, CPU/GPU excluded
    /// from compute), so it must fail fast with `ClaimError::TooLarge` -- not
    /// hang in the queue forever. Regression for `placeable()` lacking the
    /// `could_ever_fit` escape hatch `placeable_multi()` already had: without
    /// it, `Executor::assign` never calls `claim()` for this group (it never
    /// appears in `placeable`), so no error is ever produced and the caller
    /// just times out with a generic 429 once the HTTP layer's own admission
    /// deadline expires.
    #[test]
    fn placeable_lets_a_permanently_unplaceable_job_through_so_claim_can_fail_it_cleanly() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Npu(0), 8 * GB, 0); // only an NPU is schedulable ...
        let mut mgr = ResidencyManager::new(budgets);
        mgr.register(Arc::new(Fake { name: "llm".into(), vram: 4 * GB, live })); // ... but this model has no NPU path (npu cost == 0)

        let key = InstanceKey::new("llm", "default");
        assert!(
            mgr.placeable(&key, "llm", &no_exclude()),
            "must let the group through to claim() rather than hang it in the queue forever"
        );

        let err = mgr.claim("llm", "run", &Invocation::new(), 0, &no_exclude()).err().expect("must be refused");
        assert!(matches!(err, ClaimError::TooLarge(_)), "expected TooLarge, got {err:?}");
    }

    #[test]
    fn balances_across_two_gpus() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        for n in ["a", "b"] {
            mgr.register(Arc::new(Fake { name: n.into(), vram: 20 * GB, live: live.clone() }));
        }
        mgr.run("a", "run", &Invocation::new(), &mut |_| {}).unwrap();
        mgr.run("b", "run", &Invocation::new(), &mut |_| {}).unwrap();
        // Both resident, one per card (b placed on the emptier GPU 1).
        let devs: Vec<Device> = mgr.residency().into_iter().map(|(_, d, _)| d).collect();
        assert!(devs.contains(&Device::Gpu(0)) && devs.contains(&Device::Gpu(1)));
        assert_eq!(live.load(Ordering::SeqCst), 2);
    }

    /// A fake model that spans BOTH gpu0 and gpu1 at once - occupies real,
    /// distinct bytes on each, the shape `MultiDeviceCost` exists for.
    struct MultiFake {
        name: String,
        per_gpu: u64,
        live: Arc<AtomicU32>,
    }
    impl ResidentModel for MultiFake {
        fn manifest(&self) -> Manifest {
            Manifest::new(&self.name, "fake multi", vec![ActionSpec::new("run", "run")])
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
            InstanceKey::new(&self.name, "default")
        }
        fn estimate(&self, _k: &InstanceKey) -> MemCost {
            MemCost::new(0, 0) // not the path claim_multi uses; never consulted there
        }
        fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn crate::Instance>, String> {
            Err("MultiFake: single-device activate is not this model's contract".to_string())
        }
    }
    impl crate::multi::MultiDeviceResidentModel for MultiFake {
        fn estimate_multi(&self, _k: &InstanceKey) -> crate::multi::MultiDeviceCost {
            crate::multi::MultiDeviceCost::new(vec![(Device::Gpu(0), self.per_gpu), (Device::Gpu(1), self.per_gpu)], 0)
        }
        fn activate_multi(&self, _k: &InstanceKey, devices: &[Device]) -> Result<Box<dyn crate::Instance>, String> {
            assert_eq!(devices, [Device::Gpu(0), Device::Gpu(1)], "activate_multi must see exactly the devices estimate_multi named");
            self.live.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(FakeInst { live: self.live.clone() }))
        }
    }

    fn claim_multi_built(mgr: &mut ResidencyManager, model: &str) -> Result<(InstanceHandle, InstanceKey), String> {
        let (claimed, devices, key) = mgr.claim_multi(model, "run", &Invocation::new(), 0, &HashSet::new()).map_err(String::from)?;
        let handle = match claimed {
            ClaimedMulti::Hot(h) => h,
            ClaimedMulti::Build(m) => match m.activate_multi(&key, &devices) {
                Ok(inst) => mgr.adopt_multi(&key, Arc::new(Mutex::new(inst))),
                Err(e) => {
                    mgr.build_failed_multi(&key);
                    return Err(e);
                }
            },
            ClaimedMulti::Cards(_) => unreachable!("claim_multi builds on the devices the model names, never on chosen cards"),
        };
        Ok((handle, key))
    }

    /// A multi-device model that cannot be placed says WHY in the error every
    /// queued job gets, not only in a server log nobody reads.
    #[test]
    fn an_unavailable_multi_device_model_reports_its_reason_to_the_job() {
        struct Refused;
        impl ResidentModel for Refused {
            fn manifest(&self) -> Manifest {
                Manifest::new("refused", "never fits", vec![ActionSpec::new("run", "run")])
            }
            fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
                InstanceKey::new("refused", "default")
            }
            fn estimate(&self, _k: &InstanceKey) -> MemCost {
                MemCost::new(0, 0)
            }
            fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn crate::Instance>, String> {
                Err("unused".to_string())
            }
        }
        impl crate::multi::MultiDeviceResidentModel for Refused {
            fn estimate_multi(&self, _k: &InstanceKey) -> crate::multi::MultiDeviceCost {
                crate::multi::MultiDeviceCost::default()
            }
            fn unavailable_reason(&self, _k: &InstanceKey) -> Option<String> {
                Some("max_batch 256 needs 120 GiB but 95 GiB is budgeted; lower --max-batch".to_string())
            }
            fn activate_multi(&self, _k: &InstanceKey, _d: &[Device]) -> Result<Box<dyn crate::Instance>, String> {
                Err("unused".to_string())
            }
        }
        let mut mgr = ResidencyManager::new(Budgets::new());
        mgr.register_multi(Arc::new(Refused));
        let err = claim_multi_built(&mut mgr, "refused").err().expect("an unplaceable model must fail its claim");
        assert!(err.contains("lower --max-batch"), "the reason must reach the caller: {err}");
    }

    #[test]
    fn multi_device_claim_reserves_real_bytes_on_every_named_device() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        mgr.register_multi(Arc::new(MultiFake { name: "int8thinker".into(), per_gpu: 15 * GB, live: live.clone() }));

        let (handle, key) = claim_multi_built(&mut mgr, "int8thinker").unwrap();
        assert_eq!(live.load(Ordering::SeqCst), 1);
        assert!(handle.lock().unwrap().run("run", &Invocation::new(), &mut |_| {}).is_ok());

        // Real per-device accounting: 15 GB used on EACH card, not double
        // counted, not folded into one figure.
        assert_eq!(mgr.budgets().get(Device::Gpu(0)).unwrap().used, 15 * GB);
        assert_eq!(mgr.budgets().get(Device::Gpu(1)).unwrap().used, 15 * GB);

        let report = mgr.report();
        assert_eq!(report.multi_placements.len(), 1);
        assert_eq!(report.multi_placements[0].key, key);
        let mut devs = report.multi_placements[0].devices.clone();
        devs.sort_by_key(|&(d, _)| match d {
            Device::Gpu(i) => i,
            _ => u32::MAX,
        });
        assert_eq!(devs, vec![(Device::Gpu(0), 15 * GB), (Device::Gpu(1), 15 * GB)]);
        assert!(report.placements.is_empty(), "a multi-device instance must not also appear in the single-device placements list");

        mgr.release_multi(&key);
        drop(handle); // drop this test's OWN strong ref -- evict_multi's removal of the slot is not the last one otherwise
        mgr.evict_multi(&key);
        assert_eq!(live.load(Ordering::SeqCst), 0, "evict_multi must free every device");
        assert_eq!(mgr.budgets().get(Device::Gpu(0)).unwrap().used, 0);
        assert_eq!(mgr.budgets().get(Device::Gpu(1)).unwrap().used, 0);
    }

    #[test]
    fn multi_device_claim_evicts_single_device_lru_victims_to_make_room() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        // Fill both cards with ordinary single-device residents first.
        for n in ["a", "b"] {
            mgr.register(Arc::new(Fake { name: n.into(), vram: 20 * GB, live: live.clone() }));
        }
        mgr.run("a", "run", &Invocation::new(), &mut |_| {}).unwrap(); // -> gpu0
        mgr.run("b", "run", &Invocation::new(), &mut |_| {}).unwrap(); // -> gpu1
        assert_eq!(live.load(Ordering::SeqCst), 2);

        // A 15 GB-per-card multi-device model needs room neither card has
        // free right now (24 - 20 = 4 GB each) -- must evict on BOTH.
        mgr.register_multi(Arc::new(MultiFake { name: "int8thinker".into(), per_gpu: 15 * GB, live: live.clone() }));
        let (_handle, _key) = claim_multi_built(&mut mgr, "int8thinker").unwrap();
        assert_eq!(live.load(Ordering::SeqCst), 1, "both single-device residents evicted, one multi-device instance now live");
        assert!(mgr.events.iter().any(|e| e.contains("evict a")), "events: {:?}", mgr.events);
        assert!(mgr.events.iter().any(|e| e.contains("evict b")), "events: {:?}", mgr.events);
    }

    #[test]
    fn multi_device_cost_too_large_for_one_device_is_a_clean_error_not_silent_partial_placement() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        // 30 GB on gpu1 alone can never fit a 24 GB card, however much gets evicted.
        mgr.register_multi(Arc::new(MultiFakeUneven { live: live.clone() }));
        let err = match claim_multi_built(&mut mgr, "uneven") {
            Ok(_) => panic!("expected a capacity error"),
            Err(e) => e,
        };
        assert!(err.contains("too large"), "{err}");
        assert_eq!(live.load(Ordering::SeqCst), 0, "a failed claim must not have activated anything");
    }

    /// A device the cost names but the server does not schedule (`--device gpu0`
    /// with a model that wants `gpu1`) can never be reserved. The group must reach
    /// `claim_multi` and get that as a clean error; filtering it out as "not
    /// placeable yet" parks its jobs in the queue forever with no reply.
    #[test]
    fn a_multi_device_cost_naming_an_unscheduled_device_is_refused_not_parked() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        mgr.register_multi(Arc::new(MultiFake { name: "pair".into(), per_gpu: 4 * GB, live: live.clone() }));
        let key = InstanceKey::new("pair", "default");
        assert!(mgr.placeable_multi(&key, "pair", &HashSet::new()), "the group must reach claim_multi so its jobs get an error");
        let err = claim_multi_built(&mut mgr, "pair").err().expect("an unplaceable cost is an error");
        assert!(err.contains("no budget"), "{err}");
        assert_eq!(live.load(Ordering::SeqCst), 0);
    }

    struct MultiFakeUneven {
        live: Arc<AtomicU32>,
    }
    impl ResidentModel for MultiFakeUneven {
        fn manifest(&self) -> Manifest {
            Manifest::new("uneven", "fake", vec![ActionSpec::new("run", "run")])
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
            InstanceKey::new("uneven", "default")
        }
        fn estimate(&self, _k: &InstanceKey) -> MemCost {
            MemCost::new(0, 0)
        }
        fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn crate::Instance>, String> {
            Err("not this model's contract".to_string())
        }
    }
    impl crate::multi::MultiDeviceResidentModel for MultiFakeUneven {
        fn estimate_multi(&self, _k: &InstanceKey) -> crate::multi::MultiDeviceCost {
            crate::multi::MultiDeviceCost::new(vec![(Device::Gpu(0), GB), (Device::Gpu(1), 30 * GB)], 0)
        }
        fn activate_multi(&self, _k: &InstanceKey, _devices: &[Device]) -> Result<Box<dyn crate::Instance>, String> {
            self.live.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(FakeInst { live: self.live.clone() }))
        }
    }

    /// **Rollback.** `claim_multi` used to evict device by device as it went,
    /// so a claim wanting `[(gpu0, 1 GB), (gpu1, 30 GB)]` destroyed gpu0's
    /// resident and only THEN discovered gpu1 could never hold its share. The
    /// executor retries `NoCapacity`, so every retry destroyed more - an
    /// eviction thrash loop that got worse, not better. Nothing may be
    /// evicted for a claim that cannot succeed.
    #[test]
    fn a_multi_device_claim_that_cannot_succeed_evicts_nothing_on_the_way() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        // A single-device resident filling gpu0 - the victim the old code took.
        mgr.register(Arc::new(Fake { name: "victim".into(), vram: 23 * GB, live: live.clone() }));
        mgr.run("victim", "run", &Invocation::new(), &mut |_| {}).expect("victim resident");
        assert_eq!(mgr.resident_count(), 1);

        // ...and a multi model whose gpu0 share NEEDS that resident evicted
        // (10 GB against 1 GB free) while its gpu1 share can never fit a
        // 24 GB card at all. The old loop planned and evicted gpu0 first, then
        // discovered gpu1, and returned with the victim already destroyed.
        mgr.register_multi(Arc::new(MultiFakeRollback { live: live.clone() }));
        let err = match claim_multi_built(&mut mgr, "rollback") {
            Ok(_) => panic!("gpu1's 30 GB share can never fit a 24 GB card"),
            Err(e) => e,
        };
        assert!(err.contains("too large"), "{err}");
        assert_eq!(mgr.resident_count(), 1, "the impossible claim must not have destroyed the resident");
    }

    /// **Multi-device residents are eviction victims too.** `plan_eviction_with`
    /// reads `residents` only; `multi_residents` is a separate map it has never
    /// seen. So once a large multi-device model was resident, every later
    /// single-device claim needing its card got `NoCapacity` forever, with no
    /// automatic recovery - the only thing that could free it was an explicit
    /// external `evict_multi` call the serving path never makes.
    #[test]
    fn a_resident_multi_device_model_can_be_evicted_for_a_single_device_claim() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        mgr.register_multi(Arc::new(MultiFake { name: "spanner".into(), per_gpu: 20 * GB, live: live.clone() }));
        let (_, mkey) = claim_multi_built(&mut mgr, "spanner").expect("multi resident");
        mgr.release_multi(&mkey); // unpinned: a lane finished with it
        assert_eq!(mgr.resident_multi_count(), 1);

        // 16 GB fits neither card while the spanner holds 20 GB of each, and
        // there is no single-device resident anywhere to evict.
        mgr.register(Arc::new(Fake { name: "later".into(), vram: 16 * GB, live: live.clone() }));
        mgr.run("later", "run", &Invocation::new(), &mut |_| {}).expect("the spanner must be evictable");
        assert_eq!(mgr.resident_multi_count(), 0, "the multi-device resident was the only thing in the way");
        let where_ = mgr.residents.get(&InstanceKey::new("later", "default")).map(|e| e.device);
        assert!(matches!(where_, Some(Device::Gpu(_))), "the claim must get a CARD, not the host tier: {where_:?}");
    }

    /// **The dispatcher must see an idle multi-device resident as room for a single-device job.** `assign` asks
    /// `placeable` before it claims, and a job that is not placeable is never claimed, so it waits in the queue
    /// until its admission deadline although `claim` itself would have evicted the idle resident (a served model
    /// that spans cards, a fine-tune that needs one of them). A pinned resident still blocks it.
    #[test]
    fn a_single_device_job_is_placeable_when_an_idle_multi_device_resident_can_give_way() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        mgr.register_multi(Arc::new(MultiFake { name: "spanner".into(), per_gpu: 20 * GB, live: live.clone() }));
        mgr.register(Arc::new(Fake { name: "later".into(), vram: 16 * GB, live: live.clone() }));
        let (_, mkey) = claim_multi_built(&mut mgr, "spanner").expect("multi resident");
        let later = InstanceKey::new("later", "default");
        assert!(!mgr.placeable(&later, "later", &HashSet::new()), "pinned: nothing can give way");
        mgr.release_multi(&mkey);
        assert!(mgr.placeable(&later, "later", &HashSet::new()), "idle: the multi-device resident can give way");
        assert!(!mgr.placeable(&later, "later", &HashSet::from([Device::Gpu(0), Device::Gpu(1)])), "a busy card is not offered");
    }

    /// A multi-device claim that does not fit beside an idle multi-device
    /// resident evicts it (two checkpoints of one model, say, each spanning both
    /// cards): the idle one gives way, the claim builds.
    #[test]
    fn an_idle_multi_device_resident_gives_way_to_another_multi_device_claim() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        for name in ["base", "tuned"] {
            mgr.register_multi(Arc::new(MultiFake { name: name.into(), per_gpu: 20 * GB, live: live.clone() }));
        }
        let (_, first) = claim_multi_built(&mut mgr, "base").expect("the base builds");
        // While a lane still runs on it the base cannot give way.
        assert!(claim_multi_built(&mut mgr, "tuned").is_err(), "a pinned multi-device resident is never taken");
        assert_eq!(mgr.resident_multi_count(), 1);
        mgr.release_multi(&first);
        let (_, second) = claim_multi_built(&mut mgr, "tuned").expect("the idle base gives way");
        assert_eq!(mgr.resident_multi_count(), 1, "one 20 GB model per card pair");
        assert!(mgr.multi_residents.contains_key(&second) && !mgr.multi_residents.contains_key(&first));
    }

    /// The least recently claimed idle multi-device resident goes first, and
    /// only as many as the claim needs.
    #[test]
    fn the_least_recently_claimed_idle_multi_device_resident_gives_way_first() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        for name in ["a", "b", "c"] {
            mgr.register_multi(Arc::new(MultiFake { name: name.into(), per_gpu: 10 * GB, live: live.clone() }));
        }
        let (_, a) = claim_multi_built(&mut mgr, "a").unwrap();
        let (_, b) = claim_multi_built(&mut mgr, "b").unwrap();
        mgr.release_multi(&a);
        mgr.release_multi(&b);
        // `a` is claimed again: `b` is now the least recently claimed.
        let (_, a) = claim_multi_built(&mut mgr, "a").unwrap();
        mgr.release_multi(&a);
        let (_, c) = claim_multi_built(&mut mgr, "c").expect("room is made");
        assert!(mgr.multi_residents.contains_key(&a), "the recently claimed one stays");
        assert!(!mgr.multi_residents.contains_key(&b), "the least recently claimed one gave way");
        assert!(mgr.multi_residents.contains_key(&c));
    }

    /// The dispatcher asks `placeable_multi` before it claims: it agrees that a
    /// claim can be made once the idle multi-device resident can give way, and
    /// that it cannot while that resident is pinned.
    #[test]
    fn a_multi_device_claim_is_placeable_when_an_idle_multi_device_resident_can_give_way() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        for name in ["base", "tuned"] {
            mgr.register_multi(Arc::new(MultiFake { name: name.into(), per_gpu: 20 * GB, live: live.clone() }));
        }
        let (_, first) = claim_multi_built(&mut mgr, "base").unwrap();
        let tuned = InstanceKey::new("tuned", "default");
        assert!(!mgr.placeable_multi(&tuned, "tuned", &HashSet::new()), "pinned: nothing can give way");
        mgr.release_multi(&first);
        assert!(mgr.placeable_multi(&tuned, "tuned", &HashSet::new()), "idle: the base can give way");
    }

    /// ...but a PINNED one is never taken out from under a running lane.
    #[test]
    fn a_pinned_multi_device_resident_is_never_evicted() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        budgets.set(Device::Cpu, 128 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        mgr.register_multi(Arc::new(MultiFake { name: "spanner".into(), per_gpu: 20 * GB, live: live.clone() }));
        claim_multi_built(&mut mgr, "spanner").expect("multi resident"); // still pinned
        mgr.register(Arc::new(Fake { name: "later".into(), vram: 16 * GB, live: live.clone() }));
        mgr.run("later", "run", &Invocation::new(), &mut |_| {}).expect("the host tier absorbs it instead");
        assert_eq!(mgr.resident_multi_count(), 1, "a pinned resident must survive");
        assert_eq!(mgr.residents.get(&InstanceKey::new("later", "default")).map(|e| e.device), Some(Device::Cpu), "slower, but it ran");
    }

    /// **Host RAM declared by a multi-device model is charged.**
    /// `MultiDeviceCost::ram` is documented as bytes held "regardless of
    /// accelerator placement" and had no `alloc` call site anywhere, so an
    /// unbounded number of GiB-scale host stagings could be admitted against a
    /// host budget that never moved.
    #[test]
    fn a_multi_device_models_host_ram_is_charged_and_refunded() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        budgets.set(Device::Cpu, 64 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        mgr.register_multi(Arc::new(MultiFakeHost { live: live.clone() }));
        let (_, key) = claim_multi_built(&mut mgr, "hosty").expect("resident");
        assert_eq!(mgr.budgets.get(Device::Cpu).unwrap().used, 10 * GB, "the declared host bytes must be charged");
        mgr.release_multi(&key);
        assert!(mgr.evict_multi(&key));
        assert_eq!(mgr.budgets.get(Device::Cpu).unwrap().used, 0, "and released again, exactly");
    }

    /// **A CPU excluded from compute does not strand a multi-device model.**
    /// `--device gpu0,gpu1` once gave `Device::Cpu` a zero budget to mean "not a
    /// placement target", and the model's host staging bytes were checked
    /// against it: the claim answered "does not fit right now" for ever. The
    /// host keeps its budget of RAM now ([`Budgets::exclude_cpu_compute`]), so
    /// staging bytes are checked and charged there like any host bytes.
    #[test]
    fn a_multi_device_model_loads_when_the_cpu_is_excluded_from_compute() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        budgets.set(Device::Cpu, 64 * GB, 0).exclude_cpu_compute(true);
        let mut mgr = ResidencyManager::new(budgets);
        mgr.register_multi(Arc::new(MultiFakeHost { live: live.clone() }));
        let (_, key) = claim_multi_built(&mut mgr, "hosty").expect("the GPUs hold it; the host holds its staging");
        assert_eq!(mgr.budgets.get(Device::Cpu).unwrap().used, 10 * GB, "staging is host memory, charged though the CPU computes nothing");
        mgr.release_multi(&key);
        assert!(mgr.evict_multi(&key));
        assert_eq!(mgr.budgets.get(Device::Cpu).unwrap().used, 0);
    }

    /// A resident whose every instance costs `cost`.
    struct CostFake {
        name: &'static str,
        cost: MemCost,
        live: Arc<AtomicU32>,
    }
    impl ResidentModel for CostFake {
        fn manifest(&self) -> Manifest {
            Manifest::new(self.name, "fake", vec![ActionSpec::new("run", "run")])
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
            InstanceKey::new(self.name, "default")
        }
        fn estimate(&self, _k: &InstanceKey) -> MemCost {
            self.cost
        }
        fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn crate::Instance>, String> {
            self.live.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(FakeInst { live: self.live.clone() }))
        }
    }

    /// **Host-side work runs on the host whatever devices the server was given.**
    /// `brain serve --device gpu3` refused `brain/train`'s `check_dataset` ("exceeds
    /// every device's budget") because the CPU excluded from compute was budgeted at
    /// zero bytes. Host work is placed on the host's memory with one GPU, several
    /// GPUs or the CPU alone named; a model computing on the CPU still is not placed
    /// on a CPU excluded from compute, and is refused by name.
    #[test]
    fn host_work_is_placed_on_the_host_whatever_devices_are_named() {
        let cases: [(&str, &[u32], bool); 3] = [("one GPU", &[3], false), ("several GPUs", &[0, 1, 2], false), ("the CPU only", &[], true)];
        for (devices, gpus, cpu_computes) in cases {
            let live = Arc::new(AtomicU32::new(0));
            let mut budgets = Budgets::new();
            for &i in gpus {
                budgets.set(Device::Gpu(i), 96 * GB, 2 * GB);
            }
            budgets.set(Device::Cpu, 64 * GB, 0).exclude_cpu_compute(!cpu_computes);
            let mut mgr = ResidencyManager::new(budgets);
            mgr.register(Arc::new(CostFake { name: "check", cost: MemCost::host_work(256 << 20), live: live.clone() }));
            mgr.register(Arc::new(CostFake { name: "cpu-model", cost: MemCost::new(0, GB), live: live.clone() }));

            let plan = mgr.plan("check", "run", &Invocation::new()).expect("known model");
            assert_eq!((plan.device, plan.refusal.as_deref()), (Some(Device::Cpu), None), "{devices}: the plan places host work on the host");
            assert!(plan.supported_devices.contains(&Device::Cpu), "{devices}: the host is a supported device for host work");
            mgr.run("check", "run", &Invocation::new(), &mut |_| {}).unwrap_or_else(|e| panic!("{devices}: host work refused: {e}"));
            assert_eq!(mgr.residents.get(&InstanceKey::new("check", "default")).map(|e| e.device), Some(Device::Cpu), "{devices}");

            let compute = mgr.run("cpu-model", "run", &Invocation::new(), &mut |_| {});
            match (cpu_computes, compute) {
                (true, Ok(_)) => {}
                (false, Err(e)) => assert!(e.contains("cpu-model"), "{devices}: the refusal names the model: {e}"),
                (_, other) => panic!("{devices}: a model computing on the CPU must run iff the CPU computes, got {other:?}"),
            }
        }
    }

    /// gpu0's share needs an eviction to fit; gpu1's can never fit at all.
    struct MultiFakeRollback {
        live: Arc<AtomicU32>,
    }
    impl ResidentModel for MultiFakeRollback {
        fn manifest(&self) -> Manifest {
            Manifest::new("rollback", "fake", vec![ActionSpec::new("run", "run")])
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
            InstanceKey::new("rollback", "default")
        }
        fn estimate(&self, _k: &InstanceKey) -> MemCost {
            MemCost::new(0, 0)
        }
        fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn crate::Instance>, String> {
            Err("not this model's contract".to_string())
        }
    }
    impl crate::multi::MultiDeviceResidentModel for MultiFakeRollback {
        fn estimate_multi(&self, _k: &InstanceKey) -> crate::multi::MultiDeviceCost {
            crate::multi::MultiDeviceCost::new(vec![(Device::Gpu(0), 10 * GB), (Device::Gpu(1), 30 * GB)], 0)
        }
        fn activate_multi(&self, _k: &InstanceKey, _devices: &[Device]) -> Result<Box<dyn crate::Instance>, String> {
            self.live.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(FakeInst { live: self.live.clone() }))
        }
    }

    struct MultiFakeHost {
        live: Arc<AtomicU32>,
    }
    impl ResidentModel for MultiFakeHost {
        fn manifest(&self) -> Manifest {
            Manifest::new("hosty", "fake", vec![ActionSpec::new("run", "run")])
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
            InstanceKey::new("hosty", "default")
        }
        fn estimate(&self, _k: &InstanceKey) -> MemCost {
            MemCost::new(0, 0)
        }
        fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn crate::Instance>, String> {
            Err("not this model's contract".to_string())
        }
    }
    impl crate::multi::MultiDeviceResidentModel for MultiFakeHost {
        fn estimate_multi(&self, _k: &InstanceKey) -> crate::multi::MultiDeviceCost {
            crate::multi::MultiDeviceCost::new(vec![(Device::Gpu(0), GB), (Device::Gpu(1), GB)], 10 * GB)
        }
        fn activate_multi(&self, _k: &InstanceKey, _devices: &[Device]) -> Result<Box<dyn crate::Instance>, String> {
            self.live.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(FakeInst { live: self.live.clone() }))
        }
    }

    /// A model that runs one replica per card, each charged to its own card.
    struct PerCard {
        replicas: usize,
    }
    impl ResidentModel for PerCard {
        fn manifest(&self) -> Manifest {
            Manifest::new("percard", "fake", vec![ActionSpec::new("run", "run")])
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
            InstanceKey::new("percard", "default")
        }
        fn replicas(&self) -> usize {
            self.replicas
        }
        fn estimate(&self, _k: &InstanceKey) -> MemCost {
            MemCost::new(0, 0)
        }
        fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn crate::Instance>, String> {
            Err("not this model's contract".to_string())
        }
    }
    impl crate::multi::MultiDeviceResidentModel for PerCard {
        fn estimate_multi(&self, k: &InstanceKey) -> crate::multi::MultiDeviceCost {
            crate::multi::MultiDeviceCost::new(vec![(Device::Gpu(k.replica_index() as u32), 14 * GB)], 0)
        }
        fn activate_multi(&self, _k: &InstanceKey, _devices: &[Device]) -> Result<Box<dyn crate::Instance>, String> {
            Err("not built in this test".to_string())
        }
    }

    /// **A replica on a card another process holds is not a replica that can run - until the card is free.** The executor routes a job
    /// to a replica that can run, so a model planned for two cards uses one while the other is held, and both once the capacity probe
    /// sees the second card free again.
    #[test]
    fn a_replica_can_run_only_while_its_card_has_the_budget() {
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        mgr.register_multi(Arc::new(PerCard { replicas: 2 }));
        let key = InstanceKey::new("percard", "default");
        assert!(mgr.replica_can_run(&key.replica(0), "percard") && mgr.replica_can_run(&key.replica(1), "percard"));

        // A neighbour takes all but 6 GB of card 1: the 14 GB replica cannot be built there.
        mgr.refresh_accelerator_capacity(&[(Device::Gpu(1), 6 * GB)]);
        assert!(mgr.replica_can_run(&key.replica(0), "percard"));
        assert!(!mgr.replica_can_run(&key.replica(1), "percard"), "card 1 cannot hold it now");

        // The neighbour exits: the replica comes back without a restart.
        mgr.refresh_accelerator_capacity(&[(Device::Gpu(1), 24 * GB)]);
        assert!(mgr.replica_can_run(&key.replica(1), "percard"));
    }

    /// **A card that shrank under a model is not "too large".** A model sized to
    /// fill the card at startup stops fitting the moment a neighbour (or memory
    /// this process leaked from a faulted device) takes a few GiB. That used to
    /// be reported as the permanent `TooLarge` - and stayed one after the memory
    /// came back, because nothing distinguished it from a model that never fitted.
    /// It is `Starved` instead: refused without evicting anything, and placed
    /// again as soon as the live measurement shows the room.
    #[test]
    fn a_model_that_fitted_before_is_starved_not_too_large_and_recovers() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 2 * GB); // 22 GB usable at start
        let mut mgr = ResidencyManager::new(budgets);
        mgr.register(Arc::new(Fake { name: "fills".into(), vram: 22 * GB, live: live.clone() }));
        mgr.register(Arc::new(Fake { name: "toobig".into(), vram: 23 * GB, live: live.clone() }));
        mgr.run("fills", "run", &Invocation::new(), &mut |_| {}).expect("fits the empty card");
        assert!(mgr.evict(&InstanceKey::new("fills", "default")));

        // 3 GB are gone (a neighbour, or a leaked faulted device): 19 GB usable.
        mgr.refresh_accelerator_capacity(&[(Device::Gpu(0), 21 * GB)]);
        let err = mgr.claim("fills", "run", &Invocation::new(), 0, &no_exclude()).err().expect("no room now");
        assert!(matches!(err, ClaimError::Starved(_)), "expected Starved, got {err:?}");
        assert!(err.to_string().contains("run when the memory returns"), "{err}");
        // A model that never fitted stays a permanent refusal.
        let err = mgr.claim("toobig", "run", &Invocation::new(), 0, &no_exclude()).err().expect("never fits");
        assert!(matches!(err, ClaimError::TooLarge(_)), "expected TooLarge, got {err:?}");

        // The memory returns and the same model is placed again, no restart.
        mgr.refresh_accelerator_capacity(&[(Device::Gpu(0), 24 * GB)]);
        mgr.run("fills", "run", &Invocation::new(), &mut |_| {}).expect("recovered");
    }

    /// A workload's reservation is charged in full when it is placed, but the run allocates it as it goes: a live
    /// measurement then still finds the part it has not allocated free. Counting it twice handed it to serving, whose
    /// growth ran the fine-tune out of memory (`cuMemAlloc`) on its card (knowledge #611). While a workload holds a
    /// card its capacity may fall with a measurement but never rise, and a re-plan is offered the card less the
    /// reservation.
    #[test]
    fn serving_never_grows_into_a_running_workloads_reservation() {
        struct Workload(Fake);
        impl ResidentModel for Workload {
            fn manifest(&self) -> Manifest {
                self.0.manifest()
            }
            fn instance_key(&self, a: &str, i: &Invocation) -> InstanceKey {
                self.0.instance_key(a, i)
            }
            fn estimate(&self, k: &InstanceKey) -> MemCost {
                self.0.estimate(k)
            }
            fn activate(&self, k: &InstanceKey, d: Device) -> Result<Box<dyn crate::Instance>, String> {
                self.0.activate(k, d)
            }
            fn transient(&self) -> bool {
                true
            }
        }
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        mgr.register(Arc::new(Workload(Fake { name: "job".into(), vram: 16 * GB, live: live.clone() })));
        mgr.register(Arc::new(Fake { name: "served".into(), vram: 10 * GB, live: live.clone() }));
        let job = InstanceKey::new("job", "default");
        mgr.claim("job", "run", &Invocation::new(), 0, &no_exclude()).expect("the job is placed");
        // The run has allocated 4 GB of its 16 so far: the card measures 20 GB free.
        mgr.refresh_accelerator_capacity(&[(Device::Gpu(0), 20 * GB)]);
        assert_eq!(mgr.budgets.get(Device::Gpu(0)).unwrap().total, 24 * GB, "the card did not grow");
        assert!(mgr.claim("served", "run", &Invocation::new(), 0, &no_exclude()).is_err(), "8 GB beside the run's reservation do not hold 10");
        // Memory another process takes still shrinks the card.
        mgr.refresh_accelerator_capacity(&[(Device::Gpu(0), 2 * GB)]);
        assert_eq!(mgr.budgets.get(Device::Gpu(0)).unwrap().total, 18 * GB);
        // Once the run ends, the measurement is the card's again.
        mgr.release(&job);
        mgr.refresh_accelerator_capacity(&[(Device::Gpu(0), 24 * GB)]);
        assert_eq!(mgr.budgets.get(Device::Gpu(0)).unwrap().total, 24 * GB);
        mgr.run("served", "run", &Invocation::new(), &mut |_| {}).expect("served once the run is gone");
    }

    /// The multi-device claim path makes the same distinction.
    #[test]
    fn a_multi_device_share_that_fitted_before_is_starved_not_too_large() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0).set(Device::Gpu(1), 24 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        mgr.register_multi(Arc::new(MultiFake { name: "pair".into(), per_gpu: 20 * GB, live }));
        mgr.refresh_accelerator_capacity(&[(Device::Gpu(0), 18 * GB)]);
        let err = mgr.claim_multi("pair", "run", &Invocation::new(), 0, &HashSet::new()).err().expect("gpu0 is short");
        assert!(matches!(err, ClaimError::Starved(_)), "expected Starved, got {err:?}");
        mgr.refresh_accelerator_capacity(&[(Device::Gpu(0), 24 * GB)]);
        claim_multi_built(&mut mgr, "pair").expect("recovered");
    }

    /// A model with a defaulted context: `bytes = fixed + ctx * per_token` on gpu0, re-planned to the longest context
    /// the bytes it is offered hold; with `named` the operator fixed the context and it is never re-planned.
    struct Defaulted {
        ctx: std::sync::atomic::AtomicU64,
        named: bool,
        live: Arc<AtomicU32>,
    }
    const DEFAULTED_FIXED: u64 = 10 * GB;
    const DEFAULTED_PER_TOKEN: u64 = 1 << 20;
    impl ResidentModel for Defaulted {
        fn manifest(&self) -> Manifest {
            Manifest::new("defaulted", "a defaulted plan", vec![ActionSpec::new("run", "run")]).with_max_context_tokens(self.ctx.load(Ordering::SeqCst))
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
            InstanceKey::new("defaulted", "default")
        }
        fn estimate(&self, _k: &InstanceKey) -> MemCost {
            MemCost::new(0, 0)
        }
        fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn crate::Instance>, String> {
            Err("multi-device only".to_string())
        }
        fn replan(&self, _k: &InstanceKey, usable: &[(Device, u64)]) -> Option<String> {
            let room = usable.iter().find(|(d, _)| *d == Device::Gpu(0))?.1;
            let fits = room.checked_sub(DEFAULTED_FIXED)? / DEFAULTED_PER_TOKEN;
            let before = self.ctx.load(Ordering::SeqCst);
            if self.named || fits == 0 || fits >= before {
                return None;
            }
            self.ctx.store(fits, Ordering::SeqCst);
            Some(format!("--ctx {before} -> {fits}"))
        }
    }
    impl crate::multi::MultiDeviceResidentModel for Defaulted {
        fn estimate_multi(&self, _k: &InstanceKey) -> crate::multi::MultiDeviceCost {
            crate::multi::MultiDeviceCost::new(vec![(Device::Gpu(0), DEFAULTED_FIXED + self.ctx.load(Ordering::SeqCst) * DEFAULTED_PER_TOKEN)], 0)
        }
        fn activate_multi(&self, _k: &InstanceKey, _devices: &[Device]) -> Result<Box<dyn crate::Instance>, String> {
            self.live.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(FakeInst { live: self.live.clone() }))
        }
    }

    /// A co-tenant takes memory after the server sized a model's defaulted plan: the claim that would be starved
    /// re-plans the defaulted context to what the card holds now, is placed, and the model's manifest advertises the
    /// new context; a context the operator named is never changed, and stays starved.
    #[test]
    fn a_defaulted_plan_is_resized_to_a_card_a_co_tenant_shrank_and_a_named_one_is_not() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        // Sized at the scan to the free card: 14 GB of context.
        mgr.register_multi(Arc::new(Defaulted { ctx: (14 * 1024).into(), named: false, live: live.clone() }));
        // A co-tenant arrives with 8 GB.
        mgr.refresh_accelerator_capacity(&[(Device::Gpu(0), 16 * GB)]);
        claim_multi_built(&mut mgr, "defaulted").expect("re-planned to what the card holds now");
        assert_eq!(mgr.take_replanned(), vec!["defaulted".to_string()]);
        assert_eq!(mgr.manifest_of("defaulted").and_then(|m| m.max_context_tokens), Some(6 * 1024), "the new context is advertised");
        assert!(mgr.take_replanned().is_empty(), "reported once");

        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        mgr.register_multi(Arc::new(Defaulted { ctx: (14 * 1024).into(), named: true, live }));
        mgr.refresh_accelerator_capacity(&[(Device::Gpu(0), 16 * GB)]);
        let err = mgr.claim_multi("defaulted", "run", &Invocation::new(), 0, &HashSet::new()).err().expect("an operator's context is the operator's");
        assert!(matches!(err, ClaimError::Starved(_)), "{err:?}");
        assert!(mgr.take_replanned().is_empty());
        assert_eq!(mgr.manifest_of("defaulted").and_then(|m| m.max_context_tokens), Some(14 * 1024));
    }

    /// A defaulted plan wider than any card the server has (a model that picks a generous default and narrows it on a
    /// small card) is re-planned the same way instead of being refused as too large; a named one is still refused.
    #[test]
    fn a_defaulted_plan_larger_than_every_card_is_resized_and_a_named_one_is_refused() {
        for named in [false, true] {
            let live = Arc::new(AtomicU32::new(0));
            let mut budgets = Budgets::new();
            budgets.set(Device::Gpu(0), 16 * GB, 0);
            let mut mgr = ResidencyManager::new(budgets);
            mgr.register_multi(Arc::new(Defaulted { ctx: (14 * 1024).into(), named, live }));
            let claimed = mgr.claim_multi("defaulted", "run", &Invocation::new(), 0, &HashSet::new());
            if named {
                assert!(matches!(claimed, Err(ClaimError::TooLarge(_))), "{:?}", claimed.err());
                assert!(mgr.take_replanned().is_empty());
            } else {
                claimed.expect("re-planned to the card");
                assert_eq!(mgr.take_replanned(), vec!["defaulted".to_string()]);
                assert_eq!(mgr.manifest_of("defaulted").and_then(|m| m.max_context_tokens), Some(6 * 1024));
            }
        }
    }

    /// **The daemon adapts to VRAM it does not own.** Budgets used to be frozen
    /// at process start, from the card's TOTAL size, so every byte a
    /// neighbouring process took or released was invisible: the scheduler
    /// placed onto a card somebody else had filled, and never noticed when
    /// they left. `refresh_accelerator_capacity` re-sizes each card from a
    /// live measurement - what we hold plus what is genuinely still free.
    #[test]
    fn a_live_capacity_refresh_tracks_a_neighbouring_process_both_ways() {
        let live = Arc::new(AtomicU32::new(0));
        let mut budgets = Budgets::new();
        budgets.set(Device::Gpu(0), 24 * GB, 2 * GB);
        budgets.set(Device::Cpu, 128 * GB, 0);
        let mut mgr = ResidencyManager::new(budgets);
        mgr.register(Arc::new(Fake { name: "m".into(), vram: 8 * GB, live: live.clone() }));
        mgr.run("m", "run", &Invocation::new(), &mut |_| {}).expect("8 GB fits an empty card");
        assert_eq!(mgr.budgets.free_on(Device::Gpu(0)), 14 * GB);

        // A neighbour takes 12 GB: 4 GB is really free, and we hold 8.
        mgr.refresh_accelerator_capacity(&[(Device::Gpu(0), 4 * GB)]);
        assert_eq!(mgr.budgets.free_on(Device::Gpu(0)), 2 * GB, "12 used by us+them, 2 GB reserve, 4 GB free -> 2 GB placeable");

        // The neighbour exits. Capacity comes BACK without a restart - this is
        // the "always recover again once vram becomes available again" half.
        mgr.refresh_accelerator_capacity(&[(Device::Gpu(0), 16 * GB)]);
        assert_eq!(mgr.budgets.free_on(Device::Gpu(0)), 14 * GB);

        // A device the probe cannot see is left exactly as it was, and the
        // host tier is never touched by an accelerator probe.
        mgr.refresh_accelerator_capacity(&[(Device::Cpu, GB)]);
        assert_eq!(mgr.budgets.get(Device::Cpu).unwrap().total, 128 * GB);
    }
}
