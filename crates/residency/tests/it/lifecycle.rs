// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for keeping many models resident on
// shared accelerators without leaking or double-booking their memory for its
// clients. If your team needs expertise in verified resource lifecycles for
// model serving then you can procure our services by sending an email to
// info@swedishembedded.com.

//! The life of a model instance in the [`ResidencyManager`], driven through its
//! public API: each transition on its own, then seeded random sequences of
//! every operation the executor performs, with the invariants checked after
//! every step.
//!
//! A single-device instance is Absent, Building (claimed cold, no instance
//! yet), Promoting (a warm instance claimed back), Running, Idle or Warm; a
//! multi-device one is Absent, Building, Running or Idle. Invariants:
//!
//! * every device's `used` bytes are exactly what its placements and the
//!   abandoned-but-not-dropped instances are charged: a reservation is released
//!   on success, on a failed build, on a failed run and on eviction;
//! * a claimed instance (building, promoting or running) is never evicted,
//!   demoted or abandoned, and an explicit eviction of one is refused;
//! * a claim hands back the instance built for that key (its adapter), never
//!   another key's;
//! * the instance objects alive are exactly those the states hold plus the
//!   abandoned ones not yet dropped, and none survives the final drain;
//! * the observer's view ([`ResidencyManager::lives`]) agrees with the state.

use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};

use capability::{ActionResult, ActionSpec, Invocation, Manifest, Outcome, Progress};
use residency::budget::Budgets;
use residency::manager::{Abandoned, ClaimError, Claimed, ClaimedMulti, InstanceHandle};
use residency::place::no_exclude;
use residency::{Device, Instance, InstanceKey, LifeState, MemCost, MultiDeviceCost, MultiDeviceResidentModel, ResidencyManager, ResidentModel, Tier};

const GB: u64 = 1 << 30;

/// A built instance: knows the key it was built for and counts itself alive.
struct Inst {
    key: InstanceKey,
    demotable: bool,
    live: Arc<AtomicI64>,
}

impl Drop for Inst {
    fn drop(&mut self) {
        self.live.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Instance for Inst {
    fn run(&mut self, _a: &str, _i: &Invocation, _p: &mut dyn FnMut(Progress)) -> ActionResult {
        Ok(Outcome::new())
    }
    fn metrics(&self) -> Vec<(String, serde_json::Value)> {
        vec![("key".to_string(), serde_json::Value::String(self.key.to_string()))]
    }
    fn demote(&mut self, tier: Tier) -> Result<(), String> {
        match (self.demotable, tier) {
            (true, Tier::Warm) => Ok(()),
            _ => Err("not demotable".to_string()),
        }
    }
    fn promote(&mut self, _device: Device) -> Result<(), String> {
        Ok(())
    }
}

fn built(key: &InstanceKey, demotable: bool, live: &Arc<AtomicI64>) -> Box<dyn Instance> {
    live.fetch_add(1, Ordering::SeqCst);
    Box::new(Inst { key: key.clone(), demotable, live: live.clone() })
}

/// The key a handle's instance was built for.
fn built_for(handle: &InstanceHandle) -> String {
    let metrics = handle.lock().unwrap().metrics();
    metrics.into_iter().find(|(n, _)| n == "key").and_then(|(_, v)| v.as_str().map(str::to_string)).expect("the instance names its key")
}

/// A single-device model; the action names the adapter, so each action is an instance key of its own.
struct Single {
    name: &'static str,
    vram: u64,
    /// Host bytes once demoted; `None` when it cannot be demoted.
    warm: Option<u64>,
    transient: bool,
    live: Arc<AtomicI64>,
}

impl ResidentModel for Single {
    fn manifest(&self) -> Manifest {
        Manifest::new(self.name, "lifecycle", vec![ActionSpec::new("a0", "a0"), ActionSpec::new("a1", "a1")])
    }
    fn instance_key(&self, action: &str, _inv: &Invocation) -> InstanceKey {
        InstanceKey::new(self.name, action)
    }
    fn estimate(&self, _key: &InstanceKey) -> MemCost {
        MemCost::new(self.vram, 0).with_activation(0)
    }
    fn estimate_at(&self, key: &InstanceKey, tier: Tier) -> MemCost {
        match (tier, self.warm) {
            (Tier::Hot, _) | (_, None) => self.estimate(key),
            (_, Some(ram)) => MemCost::new(0, ram).with_activation(0),
        }
    }
    fn activate(&self, key: &InstanceKey, _device: Device) -> Result<Box<dyn Instance>, String> {
        Ok(built(key, self.warm.is_some(), &self.live))
    }
    fn transient(&self) -> bool {
        self.transient
    }
}

/// A model that names its own device set.
struct Multi {
    name: &'static str,
    per: Vec<(Device, u64)>,
    live: Arc<AtomicI64>,
}

impl ResidentModel for Multi {
    fn manifest(&self) -> Manifest {
        Manifest::new(self.name, "lifecycle", vec![ActionSpec::new("a0", "a0")])
    }
    fn instance_key(&self, action: &str, _inv: &Invocation) -> InstanceKey {
        InstanceKey::new(self.name, action)
    }
    fn estimate(&self, _key: &InstanceKey) -> MemCost {
        MemCost::new(0, 0)
    }
    fn activate(&self, _key: &InstanceKey, _device: Device) -> Result<Box<dyn Instance>, String> {
        Err("multi-device only".to_string())
    }
}

impl MultiDeviceResidentModel for Multi {
    fn estimate_multi(&self, _key: &InstanceKey) -> MultiDeviceCost {
        MultiDeviceCost::new(self.per.clone(), 0).with_activation(0)
    }
    fn activate_multi(&self, key: &InstanceKey, _devices: &[Device]) -> Result<Box<dyn Instance>, String> {
        Ok(built(key, false, &self.live))
    }
}

/// Two 10 GiB cards and a small host, so claims contend for cards, demotions for host memory.
fn manager(live: &Arc<AtomicI64>) -> ResidencyManager {
    let mut budgets = Budgets::new();
    budgets.set(Device::Gpu(0), 10 * GB, 0);
    budgets.set(Device::Gpu(1), 10 * GB, 0);
    budgets.set(Device::Cpu, 12 * GB, 0);
    let mut mgr = ResidencyManager::new(budgets);
    let single = |name, vram, warm, transient| Arc::new(Single { name, vram, warm, transient, live: live.clone() });
    mgr.register(single("s0", 4 * GB, Some(GB), false));
    mgr.register(single("s1", 6 * GB, None, false));
    mgr.register(single("s2", 5 * GB, Some(2 * GB), false));
    mgr.register(single("w", 3 * GB, None, true));
    mgr.register_multi(Arc::new(Multi { name: "m0", per: vec![(Device::Gpu(0), 3 * GB), (Device::Gpu(1), 3 * GB)], live: live.clone() }));
    mgr.register_multi(Arc::new(Multi { name: "m1", per: vec![(Device::Gpu(0), 5 * GB), (Device::Gpu(1), 2 * GB)], live: live.clone() }));
    mgr
}

fn used(mgr: &ResidencyManager, d: Device) -> u64 {
    mgr.budgets().get(d).map_or(0, |b| b.used)
}

fn inv() -> Invocation {
    Invocation::new()
}

/// What a test's own run of the lane does with a deferred single-device claim: build or promote, then adopt.
fn adopt(mgr: &mut ResidencyManager, claimed: Claimed, device: Device, key: &InstanceKey) -> InstanceHandle {
    match claimed {
        Claimed::Hot(h) => h,
        Claimed::Build(m) => {
            let inst = m.activate(key, device).expect("activates");
            mgr.adopt(key, Arc::new(Mutex::new(inst)))
        }
        Claimed::Promote(h) => {
            h.lock().unwrap().promote(device).expect("promotes");
            mgr.adopt(key, h)
        }
    }
}

fn adopt_multi(mgr: &mut ResidencyManager, claimed: ClaimedMulti, devices: &[Device], key: &InstanceKey) -> InstanceHandle {
    match claimed {
        ClaimedMulti::Hot(h) => h,
        ClaimedMulti::Build(m) => {
            let inst = m.activate_multi(key, devices).expect("activates");
            mgr.adopt_multi(key, Arc::new(Mutex::new(inst)))
        }
        ClaimedMulti::Cards(m) => {
            let inst = m.activate_cards(key, devices).expect("activates");
            mgr.adopt_multi(key, Arc::new(Mutex::new(inst)))
        }
    }
}

fn tier_of(mgr: &ResidencyManager, key: &InstanceKey) -> Option<Tier> {
    mgr.residency().into_iter().find(|(k, _, _)| k == key).map(|(_, _, t)| t)
}

// ------------------------------------------------------------ transitions

#[test]
fn a_cold_claim_reserves_its_bytes_until_eviction_through_build_run_and_release() {
    let live = Arc::new(AtomicI64::new(0));
    let mut mgr = manager(&live);
    let (claimed, device, key) = mgr.claim("s0", "a0", &inv(), 0, &no_exclude()).expect("claims");
    assert!(matches!(claimed, Claimed::Build(_)), "absent -> building");
    assert_eq!(used(&mgr, device), 4 * GB, "reserved before the build runs");
    assert_eq!(mgr.lives().iter().find(|l| l.key == key).map(|l| l.state), Some(LifeState::Building));
    let handle = adopt(&mut mgr, claimed, device, &key);
    assert_eq!(built_for(&handle), key.to_string());
    drop(handle);
    assert_eq!(mgr.lives().iter().find(|l| l.key == key).map(|l| l.state), Some(LifeState::Resident), "building -> running");
    mgr.release(&key);
    assert_eq!(used(&mgr, device), 4 * GB, "an idle instance stays charged");
    let (claimed, again, _) = mgr.claim("s0", "a0", &inv(), 0, &no_exclude()).expect("claims hot");
    assert!(matches!(claimed, Claimed::Hot(_)) && again == device, "idle -> running on its device");
    drop(claimed);
    mgr.release(&key);
    assert!(mgr.evict(&key), "idle -> evicted (demoted)");
    assert_eq!(tier_of(&mgr, &key), Some(Tier::Warm));
    assert_eq!((used(&mgr, device), used(&mgr, Device::Cpu)), (0, GB), "the warm copy is charged to the host, the card is free");
    assert!(mgr.evict(&key), "warm -> absent");
    assert_eq!((used(&mgr, device), used(&mgr, Device::Cpu)), (0, 0));
    assert_eq!(live.load(Ordering::SeqCst), 0, "the evicted instance was dropped");
}

#[test]
fn a_failed_or_abandoned_claim_gives_its_reservation_back() {
    let live = Arc::new(AtomicI64::new(0));
    let mut mgr = manager(&live);
    // A build that fails (or is cancelled before it adopts) returns its bytes at once.
    let (_, device, key) = mgr.claim("s1", "a0", &inv(), 0, &no_exclude()).expect("claims");
    mgr.build_failed(&key);
    assert_eq!(used(&mgr, device), 0);
    assert!(!mgr.is_resident(&key));
    // A lane reporting a failed group before anything was built: nothing to drop, bytes back now.
    let (_, device, key) = mgr.claim("s1", "a0", &inv(), 0, &no_exclude()).expect("claims");
    assert!(mgr.unwind_failed(&key).is_none());
    assert_eq!(used(&mgr, device), 0);
    // A running instance whose worker failed: it is abandoned, and its bytes stay charged until it is dropped.
    let (claimed, device, key) = mgr.claim("s1", "a0", &inv(), 0, &no_exclude()).expect("claims");
    let _ = adopt(&mut mgr, claimed, device, &key);
    let Abandoned { key: gone, charges, instance } = mgr.unwind_failed(&key).expect("abandoned");
    assert!(!mgr.is_resident(&key));
    assert_eq!(used(&mgr, device), 6 * GB, "charged until the abandoned instance is dropped");
    drop(instance);
    mgr.release_abandoned(&gone, &charges);
    assert_eq!(used(&mgr, device), 0);
    assert_eq!(live.load(Ordering::SeqCst), 0);
}

#[test]
fn a_claimed_instance_is_never_evicted_demoted_or_abandoned() {
    let live = Arc::new(AtomicI64::new(0));
    let mut mgr = manager(&live);
    let exclude_gpu1 = [Device::Gpu(1), Device::Cpu].into_iter().collect();
    let (claimed, device, key) = mgr.claim("s1", "a0", &inv(), 0, &exclude_gpu1).expect("claims");
    assert_eq!(device, Device::Gpu(0));
    // Building: neither an eviction nor a claim that needs its room takes it.
    assert!(!mgr.evict(&key));
    assert!(mgr.abandon_resident(&key).is_none());
    assert!(matches!(mgr.claim("s2", "a0", &inv(), 0, &exclude_gpu1), Err(ClaimError::NoCapacity(_))));
    let _ = adopt(&mut mgr, claimed, device, &key);
    // Running: the same.
    assert!(!mgr.evict(&key));
    assert!(mgr.abandon_resident(&key).is_none());
    assert!(matches!(mgr.claim("s2", "a0", &inv(), 0, &exclude_gpu1), Err(ClaimError::NoCapacity(_))));
    assert_eq!(tier_of(&mgr, &key), Some(Tier::Hot));
    assert_eq!(used(&mgr, Device::Gpu(0)), 6 * GB);
    // Released, it gives way.
    mgr.release(&key);
    let (_, d, _) = mgr.claim("s2", "a0", &inv(), 0, &exclude_gpu1).expect("room once it is idle");
    assert_eq!(d, Device::Gpu(0));
    assert!(!mgr.is_resident(&key), "the idle, undemotable instance was dropped for the room");
}

#[test]
fn each_adapter_gets_back_the_instance_built_for_it() {
    let live = Arc::new(AtomicI64::new(0));
    let mut mgr = manager(&live);
    let mut keys = Vec::new();
    for action in ["a0", "a1"] {
        let (claimed, device, key) = mgr.claim("s0", action, &inv(), 0, &no_exclude()).expect("claims");
        let _ = adopt(&mut mgr, claimed, device, &key);
        mgr.release(&key);
        keys.push(key);
    }
    assert_ne!(keys[0], keys[1], "an adapter is a key of its own");
    for (action, key) in ["a0", "a1"].iter().zip(&keys) {
        let (claimed, _, claimed_key) = mgr.claim("s0", action, &inv(), 0, &no_exclude()).expect("claims hot");
        let Claimed::Hot(h) = claimed else { panic!("hot") };
        assert_eq!((&claimed_key, built_for(&h)), (key, key.to_string()));
        mgr.release(key);
    }
    // Demoted and promoted back, it is still the same adapter's instance.
    assert!(mgr.evict(&keys[1]));
    let (claimed, device, key) = mgr.claim("s0", "a1", &inv(), 0, &no_exclude()).expect("claims warm");
    let Claimed::Promote(h) = claimed else { panic!("promote") };
    assert_eq!(built_for(&h), keys[1].to_string());
    let _ = adopt(&mut mgr, Claimed::Promote(h), device, &key);
    assert_eq!(live.load(Ordering::SeqCst), 2, "promoting reused the instance");
}

#[test]
fn a_multi_device_claim_is_charged_on_every_device_and_released_from_each() {
    let live = Arc::new(AtomicI64::new(0));
    let mut mgr = manager(&live);
    let (claimed, devices, key) = mgr.claim_multi("m1", "a0", &inv(), 0, &no_exclude()).expect("claims");
    assert_eq!((used(&mgr, Device::Gpu(0)), used(&mgr, Device::Gpu(1))), (5 * GB, 2 * GB));
    assert!(!mgr.evict_multi(&key), "a building multi-device instance is pinned");
    let _ = adopt_multi(&mut mgr, claimed, &devices, &key);
    assert!(!mgr.evict_multi(&key), "a running one too");
    mgr.release_multi(&key);
    assert!(mgr.evict_multi(&key));
    assert_eq!((used(&mgr, Device::Gpu(0)), used(&mgr, Device::Gpu(1))), (0, 0));
    assert_eq!(live.load(Ordering::SeqCst), 0);
}

#[test]
fn one_claim_at_a_time_and_a_claim_that_never_adopted_is_unwound_by_its_release() {
    let live = Arc::new(AtomicI64::new(0));
    let mut mgr = manager(&live);
    // Building, promoting or running, a second claim of the same key is refused: it would charge the build twice or
    // hand one instance to two groups.
    let (claimed, device, key) = mgr.claim("s0", "a0", &inv(), 0, &no_exclude()).expect("claims");
    assert!(matches!(mgr.claim("s0", "a0", &inv(), 0, &no_exclude()), Err(ClaimError::NoCapacity(_))), "building");
    let _ = adopt(&mut mgr, claimed, device, &key);
    assert!(matches!(mgr.claim("s0", "a0", &inv(), 0, &no_exclude()), Err(ClaimError::NoCapacity(_))), "running");
    mgr.release(&key);
    assert!(mgr.evict(&key));
    let (claimed, _, _) = mgr.claim("s0", "a0", &inv(), 0, &no_exclude()).expect("claims warm");
    assert!(matches!(claimed, Claimed::Promote(_)));
    assert!(matches!(mgr.claim("s0", "a0", &inv(), 0, &no_exclude()), Err(ClaimError::NoCapacity(_))), "promoting");
    drop(claimed);
    // Released before it adopted, a promotion never happened: unwound, the warm instance dropped with it.
    mgr.release(&key);
    assert!(!mgr.is_resident(&key));
    assert_eq!((used(&mgr, device), used(&mgr, Device::Cpu), live.load(Ordering::SeqCst)), (0, 0, 0));
    // The same for a cold build, single- and multi-device.
    let (_, device, key) = mgr.claim("s1", "a0", &inv(), 0, &no_exclude()).expect("claims");
    mgr.release(&key);
    assert_eq!((mgr.is_resident(&key), used(&mgr, device)), (false, 0));
    let (_, _, key) = mgr.claim_multi("m0", "a0", &inv(), 0, &no_exclude()).expect("claims");
    assert!(matches!(mgr.claim_multi("m0", "a0", &inv(), 0, &no_exclude()), Err(ClaimError::NoCapacity(_))));
    mgr.release_multi(&key);
    assert_eq!((mgr.is_resident(&key), used(&mgr, Device::Gpu(0)), used(&mgr, Device::Gpu(1))), (false, 0, 0));
    // An instance adopted with no build in flight is not recorded: nothing is charged for it, nothing claims it.
    let stray = InstanceKey::new("s2", "a0");
    let _ = mgr.adopt(&stray, Arc::new(Mutex::new(built(&stray, true, &live))));
    assert!(!mgr.is_resident(&stray));
    assert_eq!(live.load(Ordering::SeqCst), 0, "the caller's handle was the last one");
}

// ------------------------------------------------------------ random sequences

/// Where the test believes a key is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum S {
    Absent,
    Building,
    Promoting,
    Running,
    Idle,
    Warm,
}

impl S {
    fn claimed(self) -> bool {
        matches!(self, S::Building | S::Promoting | S::Running)
    }
    fn has_instance(self) -> bool {
        matches!(self, S::Promoting | S::Running | S::Idle | S::Warm)
    }
}

/// xorshift64*: a seeded sequence, the same on every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }
}

struct Harness {
    mgr: ResidencyManager,
    live: Arc<AtomicI64>,
    /// `(model, action)` -> state, single- and multi-device keys alike.
    state: HashMap<InstanceKey, S>,
    multi: HashMap<InstanceKey, bool>,
    /// Devices a deferred claim was placed on (the lane builds there).
    placed: HashMap<InstanceKey, Vec<Device>>,
    pending: HashMap<InstanceKey, PendingBuild>,
    abandoned: Vec<Abandoned>,
    trace: Vec<String>,
}

enum PendingBuild {
    Single(Claimed),
    Multi(ClaimedMulti),
}

const SINGLES: [(&str, &str); 8] = [("s0", "a0"), ("s0", "a1"), ("s1", "a0"), ("s1", "a1"), ("s2", "a0"), ("s2", "a1"), ("w", "a0"), ("w", "a1")];
const MULTIS: [(&str, &str); 2] = [("m0", "a0"), ("m1", "a0")];

impl Harness {
    fn new() -> Harness {
        let live = Arc::new(AtomicI64::new(0));
        let mgr = manager(&live);
        let mut state = HashMap::new();
        let mut multi = HashMap::new();
        for (m, a) in SINGLES {
            state.insert(InstanceKey::new(m, a), S::Absent);
            multi.insert(InstanceKey::new(m, a), false);
        }
        for (m, a) in MULTIS {
            state.insert(InstanceKey::new(m, a), S::Absent);
            multi.insert(InstanceKey::new(m, a), true);
        }
        Harness { mgr, live, state, multi, placed: HashMap::new(), pending: HashMap::new(), abandoned: Vec::new(), trace: Vec::new() }
    }

    fn fail(&self, why: String) -> ! {
        panic!("{why}\ntrace (last 40):\n  {}", self.trace.iter().rev().take(40).rev().cloned().collect::<Vec<_>>().join("\n  "))
    }

    fn keys_in(&self, pick: impl Fn(S, bool) -> bool) -> Vec<InstanceKey> {
        let mut keys: Vec<InstanceKey> = self.state.iter().filter(|(k, s)| pick(**s, self.multi[*k])).map(|(k, _)| k.clone()).collect();
        keys.sort_by_key(|k| k.to_string());
        keys
    }

    fn set(&mut self, key: &InstanceKey, s: S) {
        self.state.insert(key.clone(), s);
    }

    fn check_identity(&self, handle: &InstanceHandle, key: &InstanceKey) {
        let got = built_for(handle);
        if got != key.to_string() {
            self.fail(format!("a claim of {key} handed back the instance of {got}"));
        }
    }

    fn step(&mut self, rng: &mut Rng) {
        match rng.below(10) {
            0 | 1 => self.claim_single(rng),
            2 => self.claim_multi(rng),
            3 | 4 => self.finish_build(rng),
            5 | 6 => self.end_run(rng),
            7 => self.evict(rng),
            8 => self.abandon(rng),
            _ => self.drop_abandoned(rng),
        }
    }

    fn claim_single(&mut self, rng: &mut Rng) {
        let keys = self.keys_in(|s, multi| !multi && !s.claimed());
        let Some(key) = keys.get(rng.below(keys.len().max(1))).cloned() else { return };
        let before = self.state[&key];
        let result = self.mgr.claim(&key.model, &key.config, &inv(), 0, &no_exclude());
        self.trace.push(format!("claim {key} ({before:?}) -> {}", result.as_ref().map_or_else(|e| format!("Err({e})"), |_| "Ok".to_string())));
        let Ok((claimed, device, got)) = result else { return };
        if got != key {
            self.fail(format!("claim of {key} placed {got}"));
        }
        let next = match (&claimed, before) {
            (Claimed::Hot(h), S::Idle) => {
                self.check_identity(h, &key);
                S::Running
            }
            (Claimed::Promote(h), S::Warm) => {
                self.check_identity(h, &key);
                S::Promoting
            }
            (Claimed::Build(_), S::Absent) => S::Building,
            (_, before) => self.fail(format!("claim of {key} from {before:?} answered the wrong kind of claim")),
        };
        self.set(&key, next);
        match claimed {
            Claimed::Hot(_) => {}
            deferred => {
                self.placed.insert(key.clone(), vec![device]);
                self.pending.insert(key, PendingBuild::Single(deferred));
            }
        }
    }

    fn claim_multi(&mut self, rng: &mut Rng) {
        let keys = self.keys_in(|s, multi| multi && !s.claimed());
        let Some(key) = keys.get(rng.below(keys.len().max(1))).cloned() else { return };
        let before = self.state[&key];
        let result = self.mgr.claim_multi(&key.model, &key.config, &inv(), 0, &no_exclude());
        self.trace.push(format!("claim_multi {key} ({before:?}) -> {}", result.as_ref().map_or_else(|e| format!("Err({e})"), |_| "Ok".to_string())));
        let Ok((claimed, devices, _)) = result else { return };
        let next = match (&claimed, before) {
            (ClaimedMulti::Hot(h), S::Idle) => {
                self.check_identity(h, &key);
                S::Running
            }
            (ClaimedMulti::Build(_), S::Absent) => S::Building,
            (_, before) => self.fail(format!("claim_multi of {key} from {before:?} answered the wrong kind of claim")),
        };
        self.set(&key, next);
        if let ClaimedMulti::Build(_) = claimed {
            self.placed.insert(key.clone(), devices);
            self.pending.insert(key, PendingBuild::Multi(claimed));
        }
    }

    /// The lane ends a deferred build: adopted, failed, or the group failed.
    fn finish_build(&mut self, rng: &mut Rng) {
        let keys = self.keys_in(|s, _| matches!(s, S::Building | S::Promoting));
        let Some(key) = keys.get(rng.below(keys.len().max(1))).cloned() else { return };
        let pending = self.pending.remove(&key).expect("a deferred claim is pending");
        let devices = self.placed.remove(&key).expect("placed");
        let roll = rng.below(100);
        let before = self.state[&key];
        self.trace.push(format!("finish_build {key} ({before:?}) roll {roll}"));
        match pending {
            PendingBuild::Single(claimed) if roll < 70 => {
                let h = adopt(&mut self.mgr, claimed, devices[0], &key);
                self.check_identity(&h, &key);
                self.set(&key, S::Running);
            }
            PendingBuild::Multi(claimed) if roll < 70 => {
                let h = adopt_multi(&mut self.mgr, claimed, &devices, &key);
                self.check_identity(&h, &key);
                self.set(&key, S::Running);
            }
            PendingBuild::Single(claimed) if roll < 85 => {
                // The build or promotion failed on the lane: the instance (a warm one) is dropped with the slot.
                drop(claimed);
                self.mgr.build_failed(&key);
                self.set(&key, S::Absent);
            }
            PendingBuild::Multi(claimed) if roll < 85 => {
                drop(claimed);
                self.mgr.build_failed_multi(&key);
                self.set(&key, S::Absent);
            }
            claimed => {
                // The group failed (its build errored and the lane reported `Done { failed }`).
                drop(claimed);
                let abandoned = if self.multi[&key] { self.mgr.unwind_failed_multi(&key) } else { self.mgr.unwind_failed(&key) };
                match (before, abandoned) {
                    (S::Building, None) => {}
                    (S::Promoting, Some(a)) => self.abandoned.push(a),
                    (before, a) => self.fail(format!("unwinding {key} from {before:?} abandoned {}", a.is_some())),
                }
                self.set(&key, S::Absent);
            }
        }
    }

    /// The lane ends a group on a built instance: released, or failed.
    fn end_run(&mut self, rng: &mut Rng) {
        let keys = self.keys_in(|s, _| s == S::Running);
        let Some(key) = keys.get(rng.below(keys.len().max(1))).cloned() else { return };
        let multi = self.multi[&key];
        if rng.chance(80) {
            self.trace.push(format!("release {key}"));
            if multi {
                self.mgr.release_multi(&key);
            } else {
                self.mgr.release(&key);
            }
            let transient = key.model == "w";
            self.set(&key, if transient { S::Absent } else { S::Idle });
        } else {
            self.trace.push(format!("unwind_failed {key} (Running)"));
            let abandoned = if multi { self.mgr.unwind_failed_multi(&key) } else { self.mgr.unwind_failed(&key) };
            match abandoned {
                Some(a) => self.abandoned.push(a),
                None => self.fail(format!("a failed run of {key} abandoned nothing")),
            }
            self.set(&key, S::Absent);
        }
    }

    fn evict(&mut self, rng: &mut Rng) {
        let keys = self.keys_in(|_, _| true);
        let key = keys[rng.below(keys.len())].clone();
        let before = self.state[&key];
        let evicted = if self.multi[&key] { self.mgr.evict_multi(&key) } else { self.mgr.evict(&key) };
        self.trace.push(format!("evict {key} ({before:?}) -> {evicted}"));
        let expected = matches!(before, S::Idle | S::Warm);
        if evicted != expected {
            self.fail(format!("evicting {key} in {before:?} answered {evicted}"));
        }
        // Where it went (demoted or dropped) is read back by `observe`.
    }

    fn abandon(&mut self, rng: &mut Rng) {
        let keys = self.keys_in(|_, multi| !multi);
        let key = keys[rng.below(keys.len())].clone();
        let before = self.state[&key];
        let abandoned = self.mgr.abandon_resident(&key);
        self.trace.push(format!("abandon {key} ({before:?}) -> {}", abandoned.is_some()));
        match (before, abandoned) {
            (S::Idle | S::Warm, Some(a)) => {
                self.abandoned.push(a);
                self.set(&key, S::Absent);
            }
            (S::Absent | S::Building | S::Promoting | S::Running, None) => {}
            (before, a) => self.fail(format!("abandoning {key} in {before:?} answered {}", a.is_some())),
        }
    }

    fn drop_abandoned(&mut self, rng: &mut Rng) {
        if self.abandoned.is_empty() {
            return;
        }
        let Abandoned { key, charges, instance } = self.abandoned.swap_remove(rng.below(self.abandoned.len()));
        self.trace.push(format!("dropped {key}"));
        drop(instance);
        self.mgr.release_abandoned(&key, &charges);
    }

    /// Read back where every key is, allowing an idle or warm key to have been demoted or dropped by another key's
    /// claim, and check every invariant.
    fn observe(&mut self) {
        let report = self.mgr.report();
        let lives: HashMap<InstanceKey, LifeState> = self.mgr.lives().into_iter().map(|l| (l.key, l.state)).collect();
        let mut keys: Vec<InstanceKey> = self.state.keys().cloned().collect();
        keys.sort_by_key(|k| k.to_string());
        for key in keys {
            let s = self.state[&key];
            let single = report.placements.iter().find(|p| p.key == key).map(|p| p.tier);
            let multi = report.multi_placements.iter().any(|p| p.key == key);
            let seen = match (self.multi[&key], single, multi) {
                (false, None, false) | (true, None, false) => S::Absent,
                (false, Some(Tier::Hot), false) => S::Idle,
                (false, Some(Tier::Warm), false) => S::Warm,
                (true, None, true) => S::Idle,
                other => self.fail(format!("{key} is placed as {other:?}")),
            };
            let now = match (s, seen) {
                (claimed, S::Idle) if claimed.claimed() => claimed,
                (claimed, seen) if claimed.claimed() => self.fail(format!("claimed {key} ({claimed:?}) was taken off its device: now {seen:?}")),
                (S::Idle, S::Idle | S::Warm | S::Absent) | (S::Warm, S::Warm | S::Absent) | (S::Absent, S::Absent) => seen,
                (s, seen) => self.fail(format!("{key} went from {s:?} to {seen:?}")),
            };
            if now == S::Warm && key.model == "s1" {
                self.fail(format!("{key} cannot be demoted but is warm"));
            }
            self.set(&key, now);
            if key.model != "w" {
                let expected = match now {
                    S::Building | S::Promoting => Some(LifeState::Building),
                    S::Running | S::Idle => Some(LifeState::Resident),
                    S::Warm => Some(LifeState::Warm),
                    S::Absent => None,
                };
                let got = lives.get(&key).copied();
                let agrees = match (expected, got) {
                    (Some(e), Some(g)) => e == g,
                    (None, None | Some(LifeState::Evicted | LifeState::NotLoaded)) => true,
                    _ => false,
                };
                if !agrees {
                    self.fail(format!("{key} is {now:?} but its life says {got:?}"));
                }
            }
        }
        // Every device's charge is exactly its placements plus what abandoned instances still hold.
        let mut expected: HashMap<Device, u64> = HashMap::new();
        for p in &report.placements {
            *expected.entry(p.device).or_default() += p.mem;
        }
        for p in &report.multi_placements {
            for &(d, b) in &p.devices {
                *expected.entry(d).or_default() += b;
            }
        }
        for a in &self.abandoned {
            for &(d, b) in &a.charges {
                *expected.entry(d).or_default() += b;
            }
        }
        for b in &report.budgets {
            let want = expected.get(&b.device).copied().unwrap_or(0);
            if b.used != want {
                self.fail(format!("{:?} is charged {} MiB but holds {} MiB", b.device, b.used >> 20, want >> 20));
            }
            if b.used > b.total {
                self.fail(format!("{:?} is over-committed: {} of {} MiB", b.device, b.used >> 20, b.total >> 20));
            }
        }
        let held = self.state.values().filter(|s| s.has_instance()).count() as i64 + self.abandoned.len() as i64;
        let live = self.live.load(Ordering::SeqCst);
        if live != held {
            self.fail(format!("{live} instances alive, but the states and abandoned list hold {held}"));
        }
        let resident = self.state.iter().filter(|(k, s)| !self.multi[*k] && **s != S::Absent).count();
        if self.mgr.resident_count() != resident {
            self.fail(format!("resident_count {} but {resident} single-device keys are placed", self.mgr.resident_count()));
        }
    }

    /// End every claim, drop what was abandoned and evict everything: nothing may stay charged or alive.
    fn drain(&mut self) {
        for key in self.keys_in(|s, _| matches!(s, S::Building | S::Promoting)) {
            self.pending.remove(&key);
            if self.multi[&key] {
                self.mgr.build_failed_multi(&key);
            } else {
                self.mgr.build_failed(&key);
            }
            self.set(&key, S::Absent);
        }
        for key in self.keys_in(|s, _| s == S::Running) {
            if self.multi[&key] {
                self.mgr.release_multi(&key);
            } else {
                self.mgr.release(&key);
            }
            self.set(&key, if key.model == "w" { S::Absent } else { S::Idle });
        }
        for a in std::mem::take(&mut self.abandoned) {
            let Abandoned { key, charges, instance } = a;
            drop(instance);
            self.mgr.release_abandoned(&key, &charges);
        }
        // Twice: an idle instance is demoted first, then the warm copy dropped.
        for _ in 0..2 {
            for key in self.keys_in(|s, _| s != S::Absent) {
                if self.multi[&key] {
                    self.mgr.evict_multi(&key);
                } else {
                    self.mgr.evict(&key);
                }
            }
        }
        let report = self.mgr.report();
        if !report.placements.is_empty() || !report.multi_placements.is_empty() {
            self.fail(format!("still placed after the drain: {:?} {:?}", report.placements, report.multi_placements));
        }
        for b in &report.budgets {
            if b.used != 0 {
                self.fail(format!("{:?} still charged {} MiB after the drain", b.device, b.used >> 20));
            }
        }
        if self.live.load(Ordering::SeqCst) != 0 {
            self.fail(format!("{} instances still alive after the drain", self.live.load(Ordering::SeqCst)));
        }
    }
}

#[test]
fn random_operation_sequences_keep_every_residency_invariant() {
    for seed in 1..=300u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let mut h = Harness::new();
        h.trace.push(format!("seed {seed}"));
        for _ in 0..400 {
            h.step(&mut rng);
            h.observe();
        }
        h.drain();
    }
}
