// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The resident-instance table: which model instances hold a place on a device,
//! where each is in its life ([`Slot`]), at what cost, and when each was last
//! used: the state the manager evicts against (least-recently-used first).

use std::collections::HashMap;
use std::time::Instant;

use crate::model::InstanceHandle;
use crate::{Device, InstanceKey, MemCost, Tier};

/// What an eviction policy scores of one resident instance, and what a report
/// reads of it: a copy of its record at the moment it is read.
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    pub cost: MemCost,
    pub device: Device,
    /// Monotonic last-use stamp (larger = more recent).
    pub last_use: u64,
    /// How many times this instance has been used — the popularity signal a
    /// cost-aware eviction policy scores against.
    pub uses: u64,
    /// `Hot` (on `device`, ready to run, or being built or promoted there) or
    /// `Warm` (demoted: the `Instance` itself is still alive, `device` is where
    /// its warm footprint `cost` is charged: the host, or its card when it
    /// keeps a device context there).
    pub tier: Tier,
}

/// Where a resident single-device instance is in its life. The instance lives
/// in the variant that has one, so a slot cannot claim to be built without it,
/// and the three claimed variants are the only ones the eviction planner never
/// sees.
///
/// ```text
///  (absent) --claim--> Building --adopt--> Running --release--> Idle --claim--> Running
///                         |                   |                  |
///                    build_failed        unwind_failed         evict: demote --> Warm --claim--> Promoting --adopt--> Running
///                         v                   v                  v                  |                |
///                     (absent)       (absent, Abandoned)     (absent)            evict          build_failed / unwind_failed
/// ```
pub enum Slot {
    /// Placed, charged and claimed; the claimer builds the instance on its own thread.
    Building { since: Instant },
    /// A warm instance claimed back: charged hot on its device, promoted on the claimer's thread.
    Promoting { instance: InstanceHandle, since: Instant },
    /// Built and hot, a group running on it.
    Running(InstanceHandle),
    /// Built and hot, idle: the eviction planner may take it.
    Idle(InstanceHandle),
    /// Demoted off its card; promoted back on its next claim.
    Warm(InstanceHandle),
}

impl Slot {
    /// A claim holds it: it must not be evicted, demoted or abandoned.
    pub fn claimed(&self) -> bool {
        matches!(self, Slot::Building { .. } | Slot::Promoting { .. } | Slot::Running(_))
    }

    pub fn tier(&self) -> Tier {
        match self {
            Slot::Warm(_) => Tier::Warm,
            _ => Tier::Hot,
        }
    }

    /// The built instance, unless the build has not produced one yet.
    pub fn instance(&self) -> Option<&InstanceHandle> {
        match self {
            Slot::Building { .. } => None,
            Slot::Promoting { instance, .. } | Slot::Running(instance) | Slot::Idle(instance) | Slot::Warm(instance) => Some(instance),
        }
    }

    /// When the build or promotion in progress started.
    pub fn building_since(&self) -> Option<Instant> {
        match self {
            Slot::Building { since } | Slot::Promoting { since, .. } => Some(*since),
            _ => None,
        }
    }
}

/// One resident's record: its scoring fields and its slot.
struct Resident {
    cost: MemCost,
    device: Device,
    last_use: u64,
    uses: u64,
    slot: Slot,
}

impl Resident {
    fn entry(&self) -> Entry {
        Entry { cost: self.cost, device: self.device, last_use: self.last_use, uses: self.uses, tier: self.slot.tier() }
    }
}

/// Access-ordered table of resident instances. Recency is tracked with a monotonic
/// counter (no linked list); eviction sorts the candidates by `last_use`.
#[derive(Default)]
pub struct Residents {
    map: HashMap<InstanceKey, Resident>,
    tick: u64,
}

impl Residents {
    pub fn new() -> Residents {
        Residents::default()
    }

    /// The current logical time (the last tick issued) — what eviction policies
    /// measure age against.
    pub fn now(&self) -> u64 {
        self.tick
    }

    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    /// Record a newly-resident instance (or overwrite an existing one) as most-recent.
    pub fn insert(&mut self, key: InstanceKey, cost: MemCost, device: Device, slot: Slot) {
        let last_use = self.next_tick();
        self.map.insert(key, Resident { cost, device, last_use, uses: 1, slot });
    }

    /// Move a resident to a new device and cost in place, with the slot `to` makes of its current one: what a
    /// demotion or a promotion does, which changes where and how much an instance costs without it leaving
    /// residency. `to` answers `None` to refuse, and the resident is left as it was. Not a touch: a placement
    /// change, not a use.
    pub fn replace(&mut self, key: &InstanceKey, cost: MemCost, device: Device, to: impl FnOnce(&Slot) -> Option<Slot>) -> bool {
        let Some(r) = self.map.get_mut(key) else { return false };
        let Some(slot) = to(&r.slot) else { return false };
        r.cost = cost;
        r.device = device;
        r.slot = slot;
        true
    }

    /// Change a resident's slot in place (`to` answers `None` to refuse). Not a touch.
    pub fn set_slot(&mut self, key: &InstanceKey, to: impl FnOnce(&Slot) -> Option<Slot>) -> bool {
        let Some(r) = self.map.get_mut(key) else { return false };
        match to(&r.slot) {
            Some(slot) => {
                r.slot = slot;
                true
            }
            None => false,
        }
    }

    /// Mark `key` as just-used (most-recent). No-op if absent.
    pub fn touch(&mut self, key: &InstanceKey) {
        let t = self.next_tick();
        if let Some(r) = self.map.get_mut(key) {
            r.last_use = t;
            r.uses += 1;
        }
    }

    /// Mark an instance most-recently-used WITHOUT counting another use.
    ///
    /// One job touches its instance twice - once when `claim` takes it, once
    /// when `release` gives it back - so `uses` counted every job twice.
    /// perf-number: counting arithmetic of the scoring function, not a timing
    /// `CostAware::score` is `uses * bytes / age`, and while a uniform 2x
    /// cancels out of the ordering, `uses` is also read as a popularity figure
    /// in its own right, and "how many jobs has this served" should mean what
    /// it says. The recency half of `release` is the part that matters (a job
    /// that ran for ten minutes was in use for those ten minutes), so keep it
    /// and drop the double count.
    pub fn touch_recency(&mut self, key: &InstanceKey) {
        let t = self.next_tick();
        if let Some(r) = self.map.get_mut(key) {
            r.last_use = t;
        }
    }

    pub fn remove(&mut self, key: &InstanceKey) -> Option<(Entry, Slot)> {
        self.map.remove(key).map(|r| (r.entry(), r.slot))
    }

    pub fn get(&self, key: &InstanceKey) -> Option<Entry> {
        self.map.get(key).map(Resident::entry)
    }

    /// A resident's record and its slot, read together.
    pub fn resident(&self, key: &InstanceKey) -> Option<(Entry, &Slot)> {
        self.map.get(key).map(|r| (r.entry(), &r.slot))
    }

    pub fn slot(&self, key: &InstanceKey) -> Option<&Slot> {
        self.map.get(key).map(|r| &r.slot)
    }

    pub fn contains(&self, key: &InstanceKey) -> bool {
        self.map.contains_key(key)
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Evictable instances on `device` (not claimed), least-recently-used **first**.
    pub fn lru_on(&self, device: Device) -> Vec<(InstanceKey, Entry)> {
        let mut v: Vec<(InstanceKey, Entry)> = self.map.iter().filter(|(_, r)| r.device == device && !r.slot.claimed()).map(|(k, r)| (k.clone(), r.entry())).collect();
        v.sort_by_key(|(_, e)| e.last_use);
        v
    }

    /// All resident instances (for reporting).
    pub fn iter(&self) -> impl Iterator<Item = (&InstanceKey, Entry)> {
        self.map.iter().map(|(k, r)| (k, r.entry()))
    }

    /// Every resident's slot.
    pub fn slots(&self) -> impl Iterator<Item = (&InstanceKey, &Slot)> {
        self.map.iter().map(|(k, r)| (k, &r.slot))
    }
}

/// An idle slot over an instance that does nothing, for tables built in tests.
#[cfg(test)]
pub(crate) fn idle() -> Slot {
    struct Nothing;
    impl crate::Instance for Nothing {
        fn run(&mut self, _a: &str, _i: &capability::Invocation, _p: &mut dyn FnMut(capability::Progress)) -> capability::ActionResult {
            Ok(capability::Outcome::new())
        }
    }
    Slot::Idle(std::sync::Arc::new(std::sync::Mutex::new(Box::new(Nothing))))
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;
    fn k(m: &str) -> InstanceKey {
        InstanceKey::new(m, "default")
    }

    #[test]
    fn lru_order_reflects_touches_and_skips_claimed() {
        let mut r = Residents::new();
        r.insert(k("a"), MemCost::new(GB, 0), Device::Gpu(0), idle());
        r.insert(k("b"), MemCost::new(2 * GB, 0), Device::Gpu(0), idle());
        r.insert(k("c"), MemCost::new(3 * GB, 0), Device::Gpu(0), idle());
        // a is oldest so far; touch it so b becomes the LRU.
        r.touch(&k("a"));
        let order: Vec<String> = r.lru_on(Device::Gpu(0)).into_iter().map(|(k, _)| k.model).collect();
        assert_eq!(order, vec!["b", "c", "a"]);
        // claim b → it drops out of the eviction candidates.
        assert!(r.set_slot(&k("b"), |s| s.instance().map(|h| Slot::Running(h.clone()))));
        let order: Vec<String> = r.lru_on(Device::Gpu(0)).into_iter().map(|(k, _)| k.model).collect();
        assert_eq!(order, vec!["c", "a"]);
    }

    #[test]
    fn a_demotion_moves_tier_device_and_cost_in_place() {
        let mut r = Residents::new();
        r.insert(k("a"), MemCost::new(GB, 0), Device::Gpu(0), idle());
        assert_eq!(r.get(&k("a")).unwrap().tier, Tier::Hot);

        let warm_cost = MemCost::new(0, GB / 2);
        assert!(r.replace(&k("a"), warm_cost, Device::Cpu, |s| s.instance().map(|h| Slot::Warm(h.clone()))));
        let e = r.get(&k("a")).unwrap();
        assert_eq!(e.tier, Tier::Warm);
        assert_eq!(e.device, Device::Cpu);
        assert_eq!(e.cost, warm_cost);

        // On an absent key, or one the transition refuses, nothing changes.
        assert!(!r.replace(&k("nope"), warm_cost, Device::Cpu, |s| s.instance().map(|h| Slot::Warm(h.clone()))));
        assert!(!r.replace(&k("a"), MemCost::new(GB, 0), Device::Gpu(0), |_| None));
        assert_eq!(r.get(&k("a")).unwrap().device, Device::Cpu);
    }

    #[test]
    fn per_device_isolation() {
        let mut r = Residents::new();
        r.insert(k("x"), MemCost::new(GB, 0), Device::Gpu(0), idle());
        r.insert(k("y"), MemCost::new(GB, 0), Device::Gpu(1), idle());
        assert_eq!(r.lru_on(Device::Gpu(0)).len(), 1);
        assert_eq!(r.lru_on(Device::Gpu(1)).len(), 1);
        assert_eq!(r.lru_on(Device::Cpu).len(), 0);
    }
}
