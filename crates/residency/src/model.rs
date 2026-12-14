// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The residency unit: a [`ResidentModel`] the manager can build on a device
//! (promote to Hot), run, and drop (demote), plus the built [`Instance`] that
//! executes actions.
//!
//! A `ResidentModel` is one model *family* (e.g. z-image); a specific build — a
//! size/precision/adapter combination — is identified by an [`InstanceKey`] and,
//! once built, is an `Instance`. The trait stays model-agnostic (it only speaks
//! `capability` types + [`MemCost`]/[`Device`]), so the residency crate never
//! depends on any model crate; the concrete adapters live next to the models.

use capability::{ActionResult, Invocation, Manifest, Progress};

use crate::{AdapterIdentity, Device, InstanceKey, MemCost, Tier, WeightsIdentity};

/// A model family that can be made resident on demand.
pub trait ResidentModel: Send + Sync {
    /// Discovery manifest (same content as `capability::Provider::manifest`).
    fn manifest(&self) -> Manifest;

    /// The config fingerprint that fixes a build for `(action, inv)` — two jobs with
    /// the same key share one hot instance (and may batch). E.g. z-image keys on
    /// `WxH:precision:adapter`; a stateless model keys on a constant.
    fn instance_key(&self, action: &str, inv: &Invocation) -> InstanceKey;

    /// Estimated Hot footprint of the instance named by `key`, *before* building —
    /// what the manager budgets against (reuse `model::plan` where a shape is known).
    fn estimate(&self, key: &InstanceKey) -> MemCost;

    /// How many instances of this model the host can run at once, each on its own devices. The
    /// executor spreads jobs over the replicas (a job goes to the least loaded one); replica `i` is
    /// the build named by `instance_key(..).replica(i)`, and [`Self::estimate`] and
    /// [`Self::activate`] receive that key and place replica `i` where this model decided at
    /// construction. A model that can use spare capacity (a free card) says how many it can hold;
    /// the default is the one instance every model has had. Constant for the life of the model.
    fn replicas(&self) -> usize {
        1
    }

    /// How jobs are spread over the replicas of a model that runs several ([`Self::replicas`]). `None`, the default,
    /// spreads them by load: each job goes to the replica with the fewest. `Some` fills the replicas in turn, builds
    /// the next only when the active ones are full, and sends a request to the replica whose prefix cache holds its
    /// prompt ([`Self::prefix_chain`]); see [`crate::affinity`].
    fn replica_routing(&self) -> Option<crate::affinity::ReplicaRouting> {
        None
    }

    /// The request's prompt as a chain of cumulative digests, for the replica whose prefix cache holds the most of it
    /// to be chosen ([`Self::replica_routing`]). Called once per request on the dispatcher thread, so it hashes the
    /// request text in one pass and never tokenizes or renders. Empty, the default, routes by load alone.
    fn prefix_chain(&self, _inv: &Invocation) -> crate::affinity::PrefixChain {
        crate::affinity::PrefixChain::default()
    }

    /// The most queued jobs one [`Instance::run_batch`] call of this model
    /// should receive, when that differs from the scheduler policy's
    /// `max_batch`. A model that decodes many requests per step (a
    /// continuous-batching LLM with a wide slot pool) declares its slot count
    /// here, so the dispatcher hands it everything queued up to its capacity
    /// rather than the policy's small default. `None` (the default) defers to
    /// the policy.
    fn batch_limit(&self) -> Option<usize> {
        None
    }

    /// Build the instance on `device` (blocking: weight load + upload). The manager
    /// has already reserved room for `estimate(key)` on `device`.
    fn activate(&self, key: &InstanceKey, device: Device) -> Result<Box<dyn Instance>, String>;

    /// How many accelerator cards one instance of `key` runs on at once: a workload that runs as ranks, one per card
    /// (a data-parallel fine-tune). Each card is charged [`Self::estimate`] (one rank's footprint), the cards are any
    /// of the class the estimate names that have room, and [`Self::activate_cards`] builds the instance across them.
    /// This is not the [`crate::MultiDeviceResidentModel`] path, whose device set is the model's own choice: here the
    /// manager chooses which cards. Defaulted to 1, the one card [`Self::activate`] is given.
    fn cards(&self, _key: &InstanceKey) -> usize {
        1
    }

    /// Build the instance of `key` across `devices`: [`Self::cards`] distinct cards, each already charged
    /// [`Self::estimate`]. Called only for a key that runs on more than one card. Defaulted to a refusal: a model that
    /// says it runs on several cards says how it is built on them.
    fn activate_cards(&self, key: &InstanceKey, devices: &[Device]) -> Result<Box<dyn Instance>, String> {
        Err(format!("{key}: this model cannot be built across the cards {devices:?}"))
    }

    /// Estimated footprint at `tier` — what the manager would budget against
    /// *before* calling [`Instance::demote`]/[`promote`](Instance::promote).
    /// Defaulted to [`Self::estimate`] regardless of `tier`: a model that
    /// never overrides `demote` never demotes, so this is never consulted
    /// for anything but `Tier::Hot` unless a model opts into both together.
    fn estimate_at(&self, key: &InstanceKey, _tier: Tier) -> MemCost {
        self.estimate(key)
    }

    /// Mark an invocation the executor accepted for this model, before it is
    /// grouped and run. The one seam through which a model that serves several
    /// selectable ids from one built instance (a base and the adapters riding
    /// on it, each its own model id sharing an [`InstanceKey`]) tells the
    /// instance WHICH id the caller asked for: the instance only ever sees
    /// [`Invocation`]s, never the model string.
    ///
    /// Runs on the dispatcher thread, after the caller's params were
    /// validated and never before: a param written here is the host's word,
    /// not the caller's, so it must not be a name the model's manifest
    /// declares (validation refuses an undeclared param from a caller, which
    /// is what keeps a reserved param unforgeable). A model that serves more
    /// than one id and reads such a param must also override this on its
    /// base id to remove it, or a caller reaching the base through a path
    /// that skips validation could select a sibling.
    ///
    /// Defaulted to a no-op: a model serving one id has nothing to say.
    fn stamp(&self, _inv: &mut Invocation) {}

    /// Refuse a job at the door: called once with each accepted job, before it is queued or any device is
    /// claimed for it, so a request that can never run (a base that is not in the store, settings the
    /// workload cannot honour) fails at once with its reason instead of evicting residents to make room for
    /// it first. Runs on the dispatcher thread: it must be quick and must not touch a device. Defaulted to
    /// accepting every job.
    fn check_job(&self, _action: &str, _inv: &Invocation) -> Result<(), String> {
        Ok(())
    }

    /// Whether this is a **workload** rather than a model: a job that holds its device only while it
    /// runs (a fine-tune), so its instance is dropped, and the bytes [`Self::estimate`] reserved are
    /// returned to the device, the moment the run that claimed it is released. A model keeps its
    /// instance resident for the next request; a workload left resident would stay charged to its
    /// card for memory it no longer holds and push serving residents out for nothing.
    /// Defaulted to `false`.
    fn transient(&self) -> bool {
        false
    }

    /// The fine-tune this model id serves, when it is an adapter view: its
    /// card id and content digest, the facts a model card reports. The
    /// executor records it under the model id when the model is registered,
    /// so a model listing names the adapter without a second call; a later
    /// change of the served release is recorded with
    /// [`Executor::set_served_adapter`](crate::Executor::set_served_adapter).
    ///
    /// Defaulted to `None`: no adapter is known, and none is invented.
    fn adapter_identity(&self) -> Option<AdapterIdentity> {
        None
    }

    /// The base weights this model serves ([`WeightsIdentity`]): read at request time by a model listing, so a digest
    /// that finishes hashing after the server started shows up on the next read. An adapter view reports its base's.
    ///
    /// Defaulted to all-unknown: nothing is invented for a model that does not say.
    fn weights_identity(&self) -> WeightsIdentity {
        WeightsIdentity::default()
    }

    /// Size again, to `usable` (each device this model may use and the bytes this server can use on it right now),
    /// whatever this model chose for itself when it was built because the operator named nothing: its context, its
    /// KV pool, its batch. Called when [`Self::estimate`] (or a multi-device model's `estimate_multi`) does not fit
    /// those bytes even with nothing else resident, before the request is refused as starved or too large: a card
    /// another process took memory on after the server sized its models, or a default wider than any card here. A setting the operator named is never changed.
    /// Returns what changed, which the manager logs and after which it reads the estimate and the manifest again
    /// (a new context is advertised); `None` when nothing was re-chosen (nothing was defaulted, or no smaller plan
    /// fits), and the claim is refused as before.
    ///
    /// Runs on the dispatcher thread, rarely (only when a claim is starved); it may read the checkpoint's
    /// headers but must not touch a device. Defaulted to `None`: a plan fixed at construction.
    fn replan(&self, _key: &InstanceKey, _usable: &[(Device, u64)]) -> Option<String> {
        None
    }

    /// Grow, to `room` (each device this instance may be built on and the bytes free there now beside everything
    /// that stays resident, a running workload's reservation included), what this model sized for itself because the
    /// operator named nothing: a KV pool sized when the server started on a busier card. Called before each cold
    /// build is placed, so a model built on a card with room uses it, and nothing resident is evicted for the growth.
    /// Returns what changed (logged; the estimate is read again after it); `None` when nothing grew. Runs on the
    /// dispatcher thread: it may read the checkpoint's headers but must not touch a device. Defaulted to `None`.
    fn fit_to_room(&self, _key: &InstanceKey, _room: &[(Device, u64)]) -> Option<String> {
        None
    }
}

/// The [`ResidentModel`] methods of a wrapper that restates only its inner
/// model's manifest: each forwards to `self.inner` unchanged, so the wrapper
/// is scheduled, budgeted, built and batched exactly as the model it wraps.
/// One list, so a method the trait gains is forwarded by every such wrapper
/// or by none.
macro_rules! forward_resident_model {
    () => {
        fn instance_key(&self, action: &str, inv: &Invocation) -> InstanceKey {
            self.inner.instance_key(action, inv)
        }
        fn estimate(&self, key: &InstanceKey) -> MemCost {
            self.inner.estimate(key)
        }
        fn estimate_at(&self, key: &InstanceKey, tier: Tier) -> MemCost {
            self.inner.estimate_at(key, tier)
        }
        fn batch_limit(&self) -> Option<usize> {
            self.inner.batch_limit()
        }
        fn replicas(&self) -> usize {
            self.inner.replicas()
        }
        fn replica_routing(&self) -> Option<crate::affinity::ReplicaRouting> {
            self.inner.replica_routing()
        }
        fn prefix_chain(&self, inv: &Invocation) -> crate::affinity::PrefixChain {
            self.inner.prefix_chain(inv)
        }
        fn activate(&self, key: &InstanceKey, device: Device) -> Result<Box<dyn Instance>, String> {
            self.inner.activate(key, device)
        }
        fn cards(&self, key: &InstanceKey) -> usize {
            self.inner.cards(key)
        }
        fn activate_cards(&self, key: &InstanceKey, devices: &[Device]) -> Result<Box<dyn Instance>, String> {
            self.inner.activate_cards(key, devices)
        }
        fn stamp(&self, inv: &mut Invocation) {
            self.inner.stamp(inv)
        }
        fn check_job(&self, action: &str, inv: &Invocation) -> Result<(), String> {
            self.inner.check_job(action, inv)
        }
        fn transient(&self) -> bool {
            self.inner.transient()
        }
        fn adapter_identity(&self) -> Option<AdapterIdentity> {
            self.inner.adapter_identity()
        }
        fn weights_identity(&self) -> WeightsIdentity {
            self.inner.weights_identity()
        }
        fn replan(&self, key: &InstanceKey, usable: &[(Device, u64)]) -> Option<String> {
            self.inner.replan(key, usable)
        }
        fn fit_to_room(&self, key: &InstanceKey, room: &[(Device, u64)]) -> Option<String> {
            self.inner.fit_to_room(key, room)
        }
    };
}

/// A model served under a second id by the SAME resident: every request for
/// `id` runs on the inner model's instance (one set of weights, one batch),
/// exactly as if it had named the inner model. Use it where two ids must mean
/// one engine instead of loading a second copy of the checkpoint.
pub struct Alias<M: ResidentModel + ?Sized> {
    id: String,
    inner: std::sync::Arc<M>,
}

impl<M: ResidentModel + ?Sized> Alias<M> {
    pub fn new(id: impl Into<String>, inner: std::sync::Arc<M>) -> Alias<M> {
        Alias { id: id.into(), inner }
    }
}

impl<M: ResidentModel + ?Sized> ResidentModel for Alias<M> {
    fn manifest(&self) -> Manifest {
        let mut manifest = self.inner.manifest();
        manifest.model = self.id.clone();
        manifest
    }
    forward_resident_model!();
}

/// A model registered with the architecture of the weights it serves declared
/// on its manifest ([`Manifest::architecture`]): what a registrant that knows
/// the architecture (a catalog entry's resolver spec, a model card's family)
/// wraps a resident in, so the resident itself need not say. Everything else
/// is the inner model's, single- and multi-device alike.
pub struct OfArchitecture<M: ResidentModel + ?Sized> {
    architecture: &'static str,
    inner: std::sync::Arc<M>,
}

impl<M: ResidentModel + ?Sized> OfArchitecture<M> {
    pub fn new(architecture: &'static str, inner: std::sync::Arc<M>) -> OfArchitecture<M> {
        OfArchitecture { architecture, inner }
    }
}

impl<M: ResidentModel + ?Sized> ResidentModel for OfArchitecture<M> {
    fn manifest(&self) -> Manifest {
        self.inner.manifest().with_architecture(self.architecture)
    }
    forward_resident_model!();
}

impl<M: crate::multi::MultiDeviceResidentModel + ?Sized> crate::multi::MultiDeviceResidentModel for OfArchitecture<M> {
    fn estimate_multi(&self, key: &InstanceKey) -> crate::multi::MultiDeviceCost {
        self.inner.estimate_multi(key)
    }
    fn unavailable_reason(&self, key: &InstanceKey) -> Option<String> {
        self.inner.unavailable_reason(key)
    }
    fn activate_multi(&self, key: &InstanceKey, devices: &[Device]) -> Result<Box<dyn Instance>, String> {
        self.inner.activate_multi(key, devices)
    }
}

/// The live end of a running job group: how an [`Instance::run_open`] call
/// learns of jobs that arrived AFTER the group started, and hands each job's
/// result back the moment it is done instead of when the whole group is.
///
/// Indices are the order jobs joined the group: the `invs` given to
/// `run_open` are `0..invs.len()`, each job [`take`](Self::take) returns
/// follows, and the `progress`/`finish` calls name a job by that index.
pub trait JobFeed {
    /// Jobs queued for this group since the last call, at most `max`.
    /// Non-blocking; empty when nothing has arrived or `max` is 0.
    fn take(&mut self, max: usize) -> Vec<Invocation>;

    /// Job `index` is finished: deliver its result to its caller now.
    /// Frees the slot it held, so a queued job can take it.
    fn finish(&mut self, index: usize, result: ActionResult);

    /// Turn away jobs that are waiting to join this group but can never run,
    /// without giving them a slot. `check` is asked once about each waiting job
    /// that has not been asked yet and answers with the error to deliver, or
    /// `None` to leave the job waiting. A refused job's caller is answered at
    /// once, however long the running jobs will take: refusing a request is not
    /// work that should wait for a free slot. The default asks about each job
    /// [`Self::unscreened`] hands out and [`refuses`](Self::refuse) the ones
    /// `check` turns away.
    fn screen(&mut self, check: &mut dyn FnMut(&Invocation) -> Option<String>) {
        for (ticket, inv) in self.unscreened() {
            if let Some(why) = check(&inv) {
                self.refuse(ticket, why);
            }
        }
    }

    /// The jobs waiting to join this group that have not been screened yet,
    /// each with the ticket [`Self::refuse`] names it by; from now on they
    /// count as screened. What [`Self::screen`] asks about, and what a feed
    /// whose check runs elsewhere (a worker process) sends there. The default
    /// has none.
    fn unscreened(&mut self) -> Vec<(u64, Invocation)> {
        Vec::new()
    }

    /// Refuse the waiting job `ticket` names (from [`Self::unscreened`]) with
    /// `why`, answering its caller at once; nothing when it has joined the
    /// group or left since. The default refuses nothing.
    fn refuse(&mut self, ticket: u64, why: String) {
        let _ = (ticket, why);
    }

    /// Stop accepting further jobs because the instance has nothing running.
    /// `false` means a job slipped in between the last `take` and now - it is
    /// waiting to be taken and the group must not end yet. After `true`, jobs
    /// for this key wait for the next group.
    fn close(&mut self) -> bool;

    /// The instance's [`Instance::metrics`] as of now, published while the group runs. The instance is locked for
    /// the whole group, so the dispatcher cannot read its metrics then; it reads the last published snapshot instead
    /// (`ResidencyManager::all_metrics`), which is what keeps `/health`'s free slots and free KV true under load
    /// (knowledge #608). A model calls it after a scheduler pass, at most every [`METRICS_PUBLISH_INTERVAL`]. The
    /// default drops it.
    fn publish(&mut self, metrics: Vec<(String, serde_json::Value)>) {
        let _ = metrics;
    }
}

/// How often a running group publishes its metrics ([`JobFeed::publish`]), and how often the dispatcher reads every
/// instance's: fresh enough for a router probing every few seconds, rare enough to cost nothing beside a decode step.
pub const METRICS_PUBLISH_INTERVAL: std::time::Duration = std::time::Duration::from_millis(250);

/// The metric (in [`Instance::metrics`]) naming how many sequences an instance's scheduler admits at once now: its
/// batch, or fewer while its card has shown it holds no more. What a model's card advertises as its `decode_slots`
/// ([`crate::Executor::model_decode_slots`]).
pub const ADMITTED_WIDTH: &str = "admitted_width";

/// A built instance as the manager holds it: shared with the lane that runs it,
/// which runs it outside the manager lock.
pub type InstanceHandle = std::sync::Arc<std::sync::Mutex<Box<dyn Instance>>>;

/// A built, Hot model instance. Dropping it frees the device memory (RAII), so the
/// manager demotes simply by dropping. Actions run on the manager's worker thread,
/// never on an async/bus thread.
pub trait Instance: Send {
    /// Run one action; `progress` streams updates for streaming actions.
    fn run(&mut self, action: &str, inv: &Invocation, progress: &mut dyn FnMut(Progress)) -> ActionResult;

    /// Run a batch of same-key invocations. Default = sequential loop; a model with
    /// real batch support overrides this (P4). Results align with `invs`. `progress`
    /// is called with the batch index so per-sequence token streams stay separate.
    /// A job whose token fired while an earlier one ran is answered "cancelled"
    /// without running.
    fn run_batch(&mut self, action: &str, invs: &[Invocation], progress: &mut dyn FnMut(usize, Progress)) -> Vec<ActionResult> {
        invs.iter().enumerate().map(|(i, inv)| inv.cancel.check().and_then(|()| self.run(action, inv, &mut |p| progress(i, p)))).collect()
    }

    /// Run `invs` as an OPEN group: a model that decodes many requests per step
    /// admits jobs that arrive while the group runs, between its steps, and
    /// finishes each job as soon as it completes - continuous batching across
    /// everything queued for this instance, not only what was queued when the
    /// call started. Returns `true` when it handled the group (every job's
    /// result delivered through `feed`); `false`, having done nothing, when
    /// the model only batches a closed group ([`Self::run_batch`]) - the
    /// default.
    fn run_open(&mut self, _action: &str, _invs: &[Invocation], _progress: &mut dyn FnMut(usize, Progress), _feed: &mut dyn JobFeed) -> bool {
        false
    }

    /// Model-specific observability metrics (e.g. a paged-KV serving engine's
    /// prefix-cache hit rate) — polled by the dispatcher between runs and
    /// exposed via `Executor::stats().metrics`. Default: nothing extra to
    /// report, which is correct for every model that doesn't override it.
    fn metrics(&self) -> Vec<(String, serde_json::Value)> {
        Vec::new()
    }

    /// Move this instance down to `tier` (`Warm`: release device buffers,
    /// keep host/mapped bytes; `Cold`: additionally `madvise(DONTNEED)` the
    /// mapping) — an alternative to the manager dropping and later fully
    /// rebuilding the instance from the checkpoint. Defaulted to
    /// `Err("demote: unsupported")`: **every existing model's behaviour is
    /// unchanged** — the manager's eviction still just drops the instance —
    /// unless a model deliberately opts in by overriding this (and
    /// [`ResidentModel::estimate_at`] with real per-tier numbers).
    /// `tier == Hot` is never a valid `demote` target (that is
    /// [`Self::promote`]'s job); implementations may debug-assert this but
    /// need not check it in release.
    fn demote(&mut self, _tier: Tier) -> Result<(), String> {
        Err("demote: unsupported".to_string())
    }

    /// The inverse of [`Self::demote`]: rebuild whatever `demote` released
    /// on `device`, returning to `Tier::Hot`. Only ever called on an
    /// instance a prior `demote` call returned `Ok(())` for — defaulted to
    /// `Err` for the same reason `demote` is.
    fn promote(&mut self, _device: Device) -> Result<(), String> {
        Err("promote: unsupported".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use capability::{ActionSpec, Blob, Media, Outcome};
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Arc;

    /// A fake resident model: `activate` bumps a shared "live GPU instances" counter,
    /// dropping the instance decrements it — so a test can assert promote/evict frees
    /// device memory without a GPU.
    struct FakeModel {
        vram: u64,
        live: Arc<AtomicU32>,
    }
    struct FakeInstance {
        live: Arc<AtomicU32>,
        runs: u32,
    }
    impl Drop for FakeInstance {
        fn drop(&mut self) {
            self.live.fetch_sub(1, Ordering::SeqCst);
        }
    }
    impl ResidentModel for FakeModel {
        fn manifest(&self) -> Manifest {
            Manifest::new("fake", "fake", vec![ActionSpec::new("run", "run")])
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
            InstanceKey::new("fake", "default")
        }
        fn estimate(&self, _k: &InstanceKey) -> MemCost {
            MemCost::new(self.vram, 0)
        }
        fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
            self.live.fetch_add(1, Ordering::SeqCst);
            Ok(Box::new(FakeInstance { live: self.live.clone(), runs: 0 }))
        }
    }
    impl Instance for FakeInstance {
        fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
            self.runs += 1;
            Ok(Outcome::new().blob("out", Blob::new(Media::Bytes, vec![self.runs as u8])))
        }
    }

    #[test]
    fn activate_run_batch_and_drop_frees() {
        let live = Arc::new(AtomicU32::new(0));
        let m = FakeModel { vram: 1 << 30, live: live.clone() };
        let key = m.instance_key("run", &Invocation::new());
        assert_eq!(m.estimate(&key).vram, 1 << 30);

        let mut inst = m.activate(&key, Device::Gpu(0)).unwrap();
        assert_eq!(live.load(Ordering::SeqCst), 1);
        // single run
        assert!(inst.run("run", &Invocation::new(), &mut |_| {}).is_ok());
        // default batch = sequential loop
        let res = inst.run_batch("run", &[Invocation::new(), Invocation::new()], &mut |_, _| {});
        assert_eq!(res.len(), 2);
        assert!(res.iter().all(|r| r.is_ok()));

        drop(inst); // demote
        assert_eq!(live.load(Ordering::SeqCst), 0, "dropping the instance must free the device");
    }

    /// The default batch runs no job whose token already fired: it is answered
    /// "cancelled" and the instance never sees it.
    #[test]
    fn the_default_batch_skips_a_job_cancelled_before_its_turn() {
        let live = Arc::new(AtomicU32::new(0));
        let m = FakeModel { vram: 1, live };
        let mut inst = m.activate(&m.instance_key("run", &Invocation::new()), Device::Cpu).unwrap();
        let mut cancelled = Invocation::new();
        cancelled.cancel = capability::CancelToken::armed();
        cancelled.cancel.cancel();
        let res = inst.run_batch("run", &[cancelled, Invocation::new()], &mut |_, _| {});
        assert_eq!(res[0].as_ref().unwrap_err(), capability::failure::CANCELLED);
        assert_eq!(res[1].as_ref().unwrap().blobs["out"].bytes, vec![1], "only the live job ran");
    }

    /// The default `demote`/`promote`/`estimate_at` must be a complete no-op
    /// for a model that never overrides them — this is the "every existing
    /// model's behaviour is unchanged" guarantee the whole design depends
    /// on, verified rather than merely claimed.
    #[test]
    fn demote_promote_and_estimate_at_default_to_unsupported_and_hot_only() {
        let live = Arc::new(AtomicU32::new(0));
        let m = FakeModel { vram: 1 << 30, live: live.clone() };
        let key = m.instance_key("run", &Invocation::new());

        assert_eq!(m.estimate_at(&key, Tier::Warm), m.estimate(&key), "default estimate_at ignores tier");
        assert_eq!(m.estimate_at(&key, Tier::Cold), m.estimate(&key));

        let mut inst = m.activate(&key, Device::Gpu(0)).unwrap();
        assert!(inst.demote(Tier::Warm).is_err(), "default demote must refuse, not silently pretend to succeed");
        assert!(inst.promote(Device::Gpu(0)).is_err());
        assert_eq!(live.load(Ordering::SeqCst), 1, "a refused demote must not have freed anything");
    }

    /// A model that DOES opt in: `demote(Warm)` releases the simulated
    /// device resource (the shared counter) while the `Instance` itself
    /// stays alive (unlike a full evict+drop, which the FakeModel/
    /// FakeInstance pair above already covers) — `promote` re-acquires it.
    /// This is the contract [`ResidencyManager`](crate::manager::
    /// ResidencyManager) can build real Warm-tier eviction on, proven here
    /// at the trait level.
    struct DemotableInstance {
        live: Arc<AtomicU32>,
        resident: bool,
    }
    impl Instance for DemotableInstance {
        fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
            Ok(Outcome::new())
        }
        fn demote(&mut self, tier: Tier) -> Result<(), String> {
            if tier == Tier::Hot {
                return Err("demote: Hot is not a demotion target".to_string());
            }
            if self.resident {
                self.live.fetch_sub(1, Ordering::SeqCst);
                self.resident = false;
            }
            Ok(())
        }
        fn promote(&mut self, _device: Device) -> Result<(), String> {
            if !self.resident {
                self.live.fetch_add(1, Ordering::SeqCst);
                self.resident = true;
            }
            Ok(())
        }
    }

    #[test]
    fn a_model_that_opts_in_can_be_demoted_to_warm_then_promoted_back() {
        let live = Arc::new(AtomicU32::new(1)); // starts Hot/resident
        let mut inst: Box<dyn Instance> = Box::new(DemotableInstance { live: live.clone(), resident: true });

        assert!(inst.demote(Tier::Warm).is_ok());
        assert_eq!(live.load(Ordering::SeqCst), 0, "demote(Warm) must release the device resource");

        assert!(inst.promote(Device::Gpu(0)).is_ok());
        assert_eq!(live.load(Ordering::SeqCst), 1, "promote must rebuild what demote released");

        // Idempotent in the direction that matters: demoting an
        // already-Warm instance again does not double-release.
        assert!(inst.demote(Tier::Cold).is_ok());
        assert_eq!(live.load(Ordering::SeqCst), 0);
        assert!(inst.demote(Tier::Cold).is_ok());
        assert_eq!(live.load(Ordering::SeqCst), 0, "demoting an already-non-resident instance must not underflow");
    }
    struct One;
    impl ResidentModel for One {
        fn manifest(&self) -> Manifest {
            Manifest::new("one", "a model", Vec::new())
        }
        fn instance_key(&self, _a: &str, _i: &Invocation) -> InstanceKey {
            InstanceKey::new("one", "default")
        }
        fn estimate(&self, _k: &InstanceKey) -> MemCost {
            MemCost::new(1, 0)
        }
        fn batch_limit(&self) -> Option<usize> {
            Some(8)
        }
        fn activate(&self, _k: &InstanceKey, _d: Device) -> Result<Box<dyn Instance>, String> {
            Err("not built in this test".into())
        }
    }

    /// A second id for the same resident must be listed under its own name yet
    /// run on the inner model's instance, or every id would load its own copy
    /// of the weights and never share a batch.
    #[test]
    fn an_alias_is_listed_under_its_own_id_and_shares_the_inner_instance() {
        let inner = Arc::new(One);
        let alias = Alias::new("other", inner.clone());
        assert_eq!(alias.manifest().model, "other");
        assert_eq!(inner.manifest().model, "one");
        let inv = Invocation::new();
        assert_eq!(alias.instance_key("generate", &inv), inner.instance_key("generate", &inv));
        assert_eq!(alias.batch_limit(), Some(8));
    }
}
