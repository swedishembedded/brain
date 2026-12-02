// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Where the routed experts a call selects come from: the device cache of experts as stored (keyed by layer and expert),
//! a host-memory tier of their stored bytes behind it, and storage behind both.
//!
//! Eviction: without a plan, by [`ExpertEviction`]. With one ([`ExpertPlan`], `Model::plan_experts`: the order in which
//! the coming calls select experts, as a training step knows it: its forward's layers, then its recompute's in reverse,
//! each the same selection), the device cache evicts the entry whose next planned use is furthest, an entry no planned
//! call wants first (Belady's rule over the plan; ties by [`ExpertEviction`]). A step whose selected experts outnumber
//! the cache then reads each one at most twice (once in its forward, once more in its recompute only if the cache could
//! not keep it), and keeps across steps the experts the next forward is planned to want.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use checkpoint::pio::RangeBytes;

use super::DevPacked;
use crate::weights::{Bytes, Packed};

/// Which cached expert the device cache evicts to make room, without a plan (and among equally far planned uses).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertEviction {
    /// The least recently used.
    Lru,
    /// The least often used (ties: the least recently used).
    Lfu,
}

/// What the routed-expert caches have done since they were last reset (`Model::expert_cache_stats`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertCacheStats {
    /// Selected experts (per layer and call) found on the device.
    pub hits: u64,
    /// Selected experts not on the device: copied from the host tier ([`ExpertCacheStats::host_hits`]) or read from
    /// storage (the rest).
    pub misses: u64,
    /// Of the misses, those copied from the host tier (`Model::set_expert_host_cache`).
    pub host_hits: u64,
    /// Experts dropped from the device to make room.
    pub evictions: u64,
    /// Experts and bytes on the device now.
    pub entries: usize,
    pub bytes: u64,
    /// Experts and bytes in the host tier now.
    pub host_entries: usize,
    pub host_bytes: u64,
}

impl ExpertCacheStats {
    /// Selected experts read from storage.
    pub fn storage_reads(&self) -> u64 {
        self.misses - self.host_hits
    }
}

/// The order in which the coming calls select routed experts: one slot per call, `(layer, experts)`, the experts `None`
/// where they are not known yet (then every kept expert of that layer counts as wanted by it). A call of a layer takes
/// the next slot of that layer; the experts it selects become that slot's and every later unknown slot's of the same
/// layer (a layer recomputed from the same input selects the same experts).
pub struct ExpertPlan {
    slots: Vec<(usize, Option<HashSet<usize>>)>,
    by_layer: HashMap<usize, Vec<usize>>,
    /// The slot of the running call (the last one a call took); the slots before it are past.
    at: Option<usize>,
}

impl ExpertPlan {
    pub fn new(slots: Vec<(usize, Option<Vec<usize>>)>) -> ExpertPlan {
        let mut by_layer: HashMap<usize, Vec<usize>> = HashMap::new();
        for (i, (l, _)) in slots.iter().enumerate() {
            by_layer.entry(*l).or_default().push(i);
        }
        let slots = slots.into_iter().map(|(l, e)| (l, e.map(|v| v.into_iter().collect()))).collect();
        ExpertPlan { slots, by_layer, at: None }
    }

    /// The slot at which `key` is next wanted after the running call's, `u64::MAX` where no planned call wants it.
    fn next_use(&self, key: (usize, usize)) -> u64 {
        let from = self.at.map_or(0, |a| a + 1);
        let wants = |i: usize| self.slots[i].1.as_ref().is_none_or(|s| s.contains(&key.1));
        self.by_layer.get(&key.0).and_then(|v| v.iter().copied().find(|&i| i >= from && wants(i))).map_or(u64::MAX, |i| i as u64)
    }

    /// A call of layer `l` selecting `chosen` takes the next slot of `l` (none left: the plan does not cover it).
    fn take(&mut self, l: usize, chosen: &[usize]) {
        let from = self.at.map_or(0, |a| a + 1);
        let Some(slots) = self.by_layer.get(&l) else { return };
        let Some(i) = slots.iter().copied().find(|&i| i >= from) else { return };
        self.at = Some(i);
        let set: HashSet<usize> = chosen.iter().copied().collect();
        for &j in slots.iter().filter(|&&j| j > i) {
            if self.slots[j].1.is_none() {
                self.slots[j].1 = Some(set.clone());
            }
        }
        self.slots[i].1 = Some(set);
    }
}

/// Routed experts kept on the device as stored, keyed by `(layer, expert)`.
pub(super) struct ExpertCache {
    pub(super) budget: u64,
    pub(super) eviction: ExpertEviction,
    pub(super) map: HashMap<(usize, usize), CachedExpert>,
    pub(super) used: u64,
    /// Advanced once per MoE call; an entry used in the current call is never evicted.
    pub(super) clock: u64,
    pub(super) stats: ExpertCacheStats,
    pub(super) plan: Option<ExpertPlan>,
    /// The eviction order of the current call (last evicted first), built at its first eviction: within a call the
    /// plan's position and every unprotected entry's recency stay as they are.
    order: (u64, Vec<(usize, usize)>),
}

pub(super) struct CachedExpert {
    pub(super) w: Rc<[DevPacked; 3]>,
    last: u64,
    uses: u64,
}

fn entry_bytes(w: &[DevPacked; 3]) -> u64 {
    w.iter().map(|p| p.bytes).sum()
}

impl ExpertCache {
    pub(super) fn new() -> ExpertCache {
        ExpertCache { budget: 0, eviction: ExpertEviction::Lru, map: HashMap::new(), used: 0, clock: 0, stats: ExpertCacheStats::default(), plan: None, order: (u64::MAX, Vec::new()) }
    }

    /// The start of a call of layer `l` selecting `chosen`: entries used from now on are protected, and the plan (if
    /// any) moves to the call's slot.
    pub(super) fn begin_call(&mut self, l: usize, chosen: &[usize]) {
        self.clock += 1;
        if let Some(p) = self.plan.as_mut() {
            p.take(l, chosen);
        }
    }

    pub(super) fn get(&mut self, key: (usize, usize)) -> Option<Rc<[DevPacked; 3]>> {
        let clock = self.clock;
        let e = self.map.get_mut(&key)?;
        e.last = clock;
        e.uses += 1;
        Some(e.w.clone())
    }

    /// The next entry to evict, protecting the current call's entries when `protect`.
    fn victim(&mut self, protect: bool) -> Option<(usize, usize)> {
        if self.order.0 != self.clock {
            let mut keys: Vec<((usize, usize), u64, u64, u64)> = self.map.iter().map(|(k, e)| (*k, self.plan.as_ref().map_or(0, |p| p.next_use(*k)), e.uses, e.last)).collect();
            // ascending in how soon an entry is wanted: the furthest (or never) planned use last, then the eviction rule's
            // victim last
            match self.eviction {
                ExpertEviction::Lru => keys.sort_by_key(|&(_, next, _, last)| (Reverse(next), last)),
                ExpertEviction::Lfu => keys.sort_by_key(|&(_, next, uses, last)| (Reverse(next), uses, last)),
            }
            keys.reverse();
            self.order = (self.clock, keys.into_iter().map(|k| k.0).collect());
        }
        while let Some(k) = self.order.1.pop() {
            if self.map.get(&k).is_some_and(|e| !(protect && e.last == self.clock)) {
                return Some(k);
            }
        }
        None
    }

    fn evict(&mut self, k: (usize, usize)) {
        let e = self.map.remove(&k).expect("victim present");
        self.used -= entry_bytes(&e.w);
        self.stats.evictions += 1;
    }

    /// Keep `w` if it fits the budget once unprotected entries are evicted.
    pub(super) fn insert(&mut self, key: (usize, usize), w: Rc<[DevPacked; 3]>) {
        let bytes = entry_bytes(&w);
        if bytes > self.budget {
            return;
        }
        while self.used + bytes > self.budget {
            let Some(k) = self.victim(true) else { return };
            self.evict(k);
        }
        self.used += bytes;
        self.map.insert(key, CachedExpert { w, last: self.clock, uses: 1 });
    }

    /// Evict down to the budget (after it shrank).
    pub(super) fn shrink(&mut self) {
        self.clock += 1;
        while self.used > self.budget {
            let Some(k) = self.victim(false) else { break };
            self.evict(k);
        }
    }
}

/// Stored bytes kept in host memory: the buffer a read filled (kept as it is, no copy), or a copy of mapped bytes.
pub(super) enum HostBytes {
    Read(RangeBytes),
    Owned(Vec<u8>),
}

impl std::ops::Deref for HostBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            HostBytes::Read(b) => b,
            HostBytes::Owned(b) => b,
        }
    }
}

impl From<Bytes<'_>> for HostBytes {
    fn from(b: Bytes<'_>) -> HostBytes {
        match b {
            Bytes::Read(b) => HostBytes::Read(b),
            Bytes::Mapped(b) => HostBytes::Owned(b.to_vec()),
        }
    }
}

/// One stored MXFP4 weight in host memory: `[n, k]`, its codes and its E8M0 scales as the checkpoint stores them.
pub(super) struct HostPacked {
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) payload: HostBytes,
    pub(super) scales: HostBytes,
}

impl HostPacked {
    /// An expert's three weights as read (`None` unless every one is MXFP4).
    pub(super) fn expert(parts: Vec<Packed<'_>>) -> Option<[HostPacked; 3]> {
        let v: Vec<HostPacked> = parts
            .into_iter()
            .map(|p| match p {
                Packed::Mxfp4 { n, k, payload, scales } => Some(HostPacked { n, k, payload: payload.into(), scales: scales.into() }),
                Packed::Fp8Tiles { .. } => None,
            })
            .collect::<Option<_>>()?;
        v.try_into().ok()
    }
}

type HostEntry = (Rc<[HostPacked; 3]>, u64);

/// The host-memory tier: routed experts' stored bytes kept in host memory once read from storage, within a byte budget
/// (`Model::set_expert_host_cache`), least recently used evicted. A device miss it holds is a host-to-device copy
/// instead of a storage read.
pub(super) struct HostExperts {
    pub(super) budget: u64,
    /// Each expert's weights and the clock of its last use.
    map: HashMap<(usize, usize), HostEntry>,
    pub(super) used: u64,
    clock: u64,
}

impl HostExperts {
    pub(super) fn new() -> HostExperts {
        HostExperts { budget: 0, map: HashMap::new(), used: 0, clock: 0 }
    }

    pub(super) fn len(&self) -> usize {
        self.map.len()
    }

    pub(super) fn get(&mut self, key: (usize, usize)) -> Option<Rc<[HostPacked; 3]>> {
        self.clock += 1;
        let e = self.map.get_mut(&key)?;
        e.1 = self.clock;
        Some(e.0.clone())
    }

    /// Whether an expert of `bytes` would be kept: the budget holds it.
    pub(super) fn takes(&self, bytes: u64) -> bool {
        bytes <= self.budget
    }

    pub(super) fn insert(&mut self, key: (usize, usize), w: Rc<[HostPacked; 3]>) {
        let bytes: u64 = w.iter().map(|p| (p.payload.len() + p.scales.len()) as u64).sum();
        if !self.takes(bytes) || self.map.contains_key(&key) {
            return;
        }
        while self.used + bytes > self.budget {
            let Some((&k, _)) = self.map.iter().min_by_key(|(_, e)| e.1) else { return };
            self.remove(k);
        }
        self.clock += 1;
        self.used += bytes;
        self.map.insert(key, (w, self.clock));
    }

    fn remove(&mut self, k: (usize, usize)) {
        if let Some((w, _)) = self.map.remove(&k) {
            self.used -= w.iter().map(|p| (p.payload.len() + p.scales.len()) as u64).sum::<u64>();
        }
    }

    /// Evict down to the budget (after it shrank).
    pub(super) fn shrink(&mut self) {
        while self.used > self.budget {
            let Some((&k, _)) = self.map.iter().min_by_key(|(_, e)| e.1) else { break };
            self.remove(k);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plan_wants_each_expert_at_its_next_slot() {
        // a forward over layers 0, 1 then its recompute 1, 0; layer 1's forward experts not known yet
        let mut p = ExpertPlan::new(vec![(0, Some(vec![3, 5])), (1, None), (1, None), (0, None)]);
        assert_eq!(p.next_use((0, 3)), 0);
        assert_eq!(p.next_use((1, 7)), 1, "an unknown slot wants every expert of its layer");
        assert_eq!(p.next_use((2, 0)), u64::MAX);
        p.take(0, &[3, 4]);
        assert_eq!(p.next_use((0, 3)), 3, "the recompute selects what the forward did");
        assert_eq!(p.next_use((0, 5)), u64::MAX, "planned but not selected: wanted by no later call");
        p.take(1, &[7]);
        assert_eq!(p.next_use((1, 7)), 2);
        assert_eq!(p.next_use((1, 8)), u64::MAX);
        p.take(1, &[7]);
        p.take(0, &[3, 4]);
        assert_eq!(p.next_use((0, 3)), u64::MAX);
        p.take(0, &[3]);
        assert_eq!(p.at, Some(3), "a call past the plan takes no slot");
    }
}
