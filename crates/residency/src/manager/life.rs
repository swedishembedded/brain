// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for seeing which models a server
// holds, builds and evicts while it serves, for its clients. If your team
// needs expertise in observable multi-model serving then you can procure our
// services by sending an email to info@swedishembedded.com.

//! Each instance's life as an observer reads it ([`ResidencyManager::lives`]): whether it is resident, being built,
//! demoted or evicted, and when its last build and eviction happened and how long they took.
//!
//! Recorded at the manager's own transitions (claim of a cold or warm instance, adoption, a failed build, every way an
//! instance leaves its device), and its state read from the instance's slot, so it cannot disagree with the residency
//! it describes. A workload's instances
//! ([`ResidentModel::transient`](crate::ResidentModel::transient)) are not recorded: each run builds its own and
//! drops it, and the job's own record says what it did.

use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use super::{MultiSlot, ResidencyManager};
use crate::lru::Slot;
use crate::{Device, InstanceKey};

/// Milliseconds since the Unix epoch now.
fn unix_ms_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

/// An instance's last build: when it ended, how long it took, and whether it succeeded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuildRecord {
    pub ended_unix_ms: u64,
    pub duration: Duration,
    pub succeeded: bool,
}

/// An instance's last eviction: when, how long it had been resident, and whether it was dropped or demoted to the
/// warm tier (kept off its card, rebuilt from host memory).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvictionRecord {
    pub at_unix_ms: u64,
    /// Since it was last built; `None` when it was never seen built (adopted before the manager recorded).
    pub resident_for: Option<Duration>,
    pub demoted: bool,
}

/// What the manager records of one instance between its transitions; when a build in progress started is its slot's.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Life {
    resident_since: Option<Instant>,
    last_build: Option<BuildRecord>,
    last_eviction: Option<EvictionRecord>,
}

/// Where an instance is now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LifeState {
    /// Built and hot on its device(s).
    Resident,
    /// Claimed and being built (or promoted from the warm tier).
    Building,
    /// Demoted to the warm tier: off its card, promoted back on its next claim.
    Warm,
    /// Built once and evicted since.
    Evicted,
    /// Claimed and never built (its builds failed).
    NotLoaded,
}

impl LifeState {
    /// The state's stable name in a metrics document.
    pub fn slug(self) -> &'static str {
        match self {
            LifeState::Resident => "resident",
            LifeState::Building => "building",
            LifeState::Warm => "warm",
            LifeState::Evicted => "evicted",
            LifeState::NotLoaded => "not_loaded",
        }
    }
}

/// One instance's life as [`ResidencyManager::lives`] reports it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstanceLife {
    pub key: InstanceKey,
    pub state: LifeState,
    /// The devices it occupies (resident, building or warm); empty when evicted.
    pub devices: Vec<Device>,
    /// How long the build in progress has run.
    pub building_for: Option<Duration>,
    pub last_build: Option<BuildRecord>,
    pub last_eviction: Option<EvictionRecord>,
}

impl ResidencyManager {
    /// Whether `key` is a workload's instance, which is not recorded (see the module doc).
    fn transient_key(&self, key: &InstanceKey) -> bool {
        self.models.get(&key.model).is_some_and(|m| m.transient())
    }

    /// `key` was claimed cold or warm: its build starts now.
    pub(super) fn life_building(&mut self, key: &InstanceKey) {
        if !self.transient_key(key) {
            self.lives.entry(key.clone()).or_default();
        }
    }

    /// `key`'s build that started at `since` ended, built or not; nothing to record without a build in progress.
    pub(super) fn life_built(&mut self, key: &InstanceKey, since: Option<Instant>, succeeded: bool) {
        let (Some(life), Some(since)) = (self.lives.get_mut(key), since) else { return };
        life.last_build = Some(BuildRecord { ended_unix_ms: unix_ms_now(), duration: since.elapsed(), succeeded });
        if succeeded {
            life.resident_since = Some(Instant::now());
        }
    }

    /// `key` left its device: dropped, abandoned, or `demoted` to the warm tier.
    pub(super) fn life_evicted(&mut self, key: &InstanceKey, demoted: bool) {
        let Some(life) = self.lives.get_mut(key) else { return };
        let resident_for = life.resident_since.take().map(|t| t.elapsed());
        life.last_eviction = Some(EvictionRecord { at_unix_ms: unix_ms_now(), resident_for, demoted });
    }

    /// Forget the lives of `model`'s instances (it was retired).
    pub(super) fn life_forget(&mut self, model: &str) {
        self.lives.retain(|k, _| k.model != model);
    }

    /// Every recorded instance's life now, ordered by key.
    pub fn lives(&self) -> Vec<InstanceLife> {
        let mut lives: Vec<InstanceLife> = self
            .lives
            .iter()
            .map(|(key, life)| {
                let (state, devices, since) = match (self.residents.slot(key), self.multi_residents.get(key)) {
                    (Some(slot), _) => {
                        let state = match slot {
                            Slot::Building { .. } | Slot::Promoting { .. } => LifeState::Building,
                            Slot::Running(_) | Slot::Idle(_) => LifeState::Resident,
                            Slot::Warm(_) => LifeState::Warm,
                        };
                        (state, self.residents.get(key).map(|e| e.device).into_iter().collect(), slot.building_since())
                    }
                    (None, Some(e)) => {
                        let state = match e.slot {
                            MultiSlot::Building { .. } => LifeState::Building,
                            MultiSlot::Running(_) | MultiSlot::Idle(_) => LifeState::Resident,
                        };
                        (state, e.devices.clone(), e.slot.building_since())
                    }
                    (None, None) if life.last_eviction.is_some() => (LifeState::Evicted, Vec::new(), None),
                    (None, None) => (LifeState::NotLoaded, Vec::new(), None),
                };
                InstanceLife { key: key.clone(), state, devices, building_for: since.map(|t| t.elapsed()), last_build: life.last_build, last_eviction: life.last_eviction }
            })
            .collect();
        lives.sort_by(|a, b| (&a.key.model, &a.key.config).cmp(&(&b.key.model, &b.key.config)));
        lives
    }
}
