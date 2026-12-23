// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for reproducible training data orders - epochs, domain mixtures and
// rank partitions that resume exactly - for its clients. If your team needs expertise in data loading for
// large-scale training then you can procure our services by sending an email to info@swedishembedded.com.

//! The order a run draws its training records in: [`RecordSource`] and its rank partition [`RankPartitioned`].
//!
//! A record is an index into a dataset's examples (a fine-tune's example, a pretraining document window). Every
//! order is a pure function of the run's seed, the records and its saved [`SourceState`], so a run resumed from its
//! state draws exactly what the uninterrupted run would have, and every rank of a data-parallel run walks the same
//! global stream:
//!
//! - **sequential**: records `0, 1, 2, ...`, again from 0 after the last;
//! - **uniform**: each draw an independent uniform pick (with replacement), a function of the seed and the draw's
//!   index;
//! - **shuffled epoch**: every record once per epoch, in a fresh permutation per epoch ([`epoch_order`]);
//! - **weighted domain**: records grouped by domain, each domain walked in its own shuffled epochs, the domains
//!   interleaved by smooth weighted round robin so the records delivered from each domain stay within one record
//!   of the requested share at every prefix of the stream ([`Mixture`]). A domain that has delivered every record
//!   once is exhausted, and what happens next is the mixture's [`Exhaustion`] policy, never a silent substitution.
//!
//! [`RankPartitioned`] gives rank `r` of `world` the records at global positions `n` with `n % world == r`: over one
//! epoch of a shuffled-epoch source every record is trained by exactly one rank, and all ranks' records together are
//! the whole stream.

use serde::{Deserialize, Serialize};

use crate::rng::Rng;

/// The order `records` are trained in during `epoch`: a fresh shuffle per epoch (Fisher-Yates, unbiased), seeded by
/// the run's seed and the epoch number, so a resumed run continues the order a straight run would have followed.
pub fn epoch_order(seed: u64, records: usize, epoch: u64) -> Vec<usize> {
    let mut rng = Rng::new(seed ^ epoch.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut order: Vec<usize> = (0..records).collect();
    for i in (1..records).rev() {
        order.swap(i, rng.gen_range_inclusive(0, i as i64) as usize);
    }
    order
}

/// A domain's records walked in shuffled epochs: draw `drawn` is record `epoch_order(seed, n, drawn / n)[drawn % n]`.
#[derive(Clone, Debug)]
struct Epochs {
    seed: u64,
    records: usize,
    drawn: u64,
    /// The epoch `permutation` is the order of.
    epoch: u64,
    permutation: Vec<usize>,
}

impl Epochs {
    fn at(seed: u64, records: usize, drawn: u64) -> Epochs {
        assert!(records > 0, "an order over no records");
        let epoch = drawn / records as u64;
        Epochs { seed, records, drawn, epoch, permutation: epoch_order(seed, records, epoch) }
    }

    fn next(&mut self) -> usize {
        let epoch = self.drawn / self.records as u64;
        if epoch != self.epoch {
            self.epoch = epoch;
            self.permutation = epoch_order(self.seed, self.records, epoch);
        }
        let pick = self.permutation[(self.drawn % self.records as u64) as usize];
        self.drawn += 1;
        pick
    }
}

/// What a weighted-domain source does when a domain has delivered every one of its records once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Exhaustion {
    /// Refuse the draw that would repeat a record: the run stops with [`SourceError::Exhausted`] naming the domain.
    Error,
    /// Walk the domain again in a fresh shuffled epoch: its records repeat, counted in its epochs.
    Repeat,
    /// Drop the domain and share its weight among the others in proportion to theirs; the run stops when every
    /// domain is dropped. The delivered proportions then depart from the requested ones, as the state reports.
    Renormalize,
}

/// A weighted-domain order: one entry per domain, its records (dataset indices) and its requested weight.
#[derive(Clone, Debug, PartialEq)]
pub struct Mixture {
    pub domains: Vec<MixtureDomain>,
    pub exhaustion: Exhaustion,
}

/// One domain of a [`Mixture`].
#[derive(Clone, Debug, PartialEq)]
pub struct MixtureDomain {
    pub name: String,
    pub records: Vec<usize>,
    /// The requested share, relative to the other domains' (finite, at least 0, not all 0).
    pub weight: f64,
}

/// Why a source cannot give the next record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SourceError {
    /// A domain delivered every record and the mixture's policy is [`Exhaustion::Error`], or every domain is
    /// exhausted under [`Exhaustion::Renormalize`].
    Exhausted { domain: String, delivered: u64 },
}

impl std::fmt::Display for SourceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SourceError::Exhausted { domain, delivered } => {
                write!(f, "domain {domain:?} is exhausted after delivering {delivered} records and the mixture's exhaustion policy does not repeat it")
            }
        }
    }
}

impl std::error::Error for SourceError {}

/// The saved position of a [`RecordSource`]: everything its next draw depends on beyond the seed and the records.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceState {
    /// `sequential`, `uniform`, `shuffled_epoch` or `weighted_domain`; a state of another kind is refused.
    pub kind: String,
    /// Records drawn so far.
    pub drawn: u64,
    /// Per domain, for a weighted-domain source: records delivered, and the round robin's credit (`f64` bits, so the
    /// round trip is exact). Empty otherwise.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub domains: Vec<DomainState>,
}

/// One domain's part of a [`SourceState`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DomainState {
    pub name: String,
    pub delivered: u64,
    pub credit_bits: u64,
    pub dropped: bool,
    /// The domain's weight in force (`f64` bits) when a run changed it ([`RecordSource::reweight`]); absent while it is
    /// the mixture's own, as in a state written before weights could change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_bits: Option<u64>,
}

/// How many of each domain's records a weighted-domain source has delivered, against what its weights requested.
#[derive(Clone, Debug, PartialEq)]
pub struct DomainDelivery {
    pub name: String,
    /// The requested share of all draws (the weights normalized).
    pub requested: f64,
    pub delivered: u64,
    /// Passes over the domain's records: delivered over records.
    pub epochs: f64,
    /// Dropped under [`Exhaustion::Renormalize`].
    pub dropped: bool,
}

#[derive(Clone, Debug)]
enum Kind {
    Sequential { records: usize },
    Uniform { seed: u64, records: usize },
    ShuffledEpoch(Epochs),
    Weighted(Weighted),
}

#[derive(Clone, Debug)]
struct Weighted {
    mixture: Mixture,
    /// The weights the mixture was declared with, beside the ones in force ([`RecordSource::reweight`]).
    declared: Vec<f64>,
    walks: Vec<Epochs>,
    credit: Vec<f64>,
    dropped: Vec<bool>,
}

/// A deterministic order over a dataset's records. See the module doc.
#[derive(Clone, Debug)]
pub struct RecordSource {
    kind: Kind,
    drawn: u64,
}

/// SplitMix64 of `x`: a well-mixed 64-bit value per input, for the uniform order's counter-based draws.
fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

impl RecordSource {
    /// Records `0..records` in order, cycling.
    pub fn sequential(records: usize) -> RecordSource {
        assert!(records > 0, "an order over no records");
        RecordSource { kind: Kind::Sequential { records }, drawn: 0 }
    }

    /// Independent uniform picks among `records`, draw `n` a function of `seed` and `n` alone.
    pub fn uniform(seed: u64, records: usize) -> RecordSource {
        assert!(records > 0, "an order over no records");
        RecordSource { kind: Kind::Uniform { seed, records }, drawn: 0 }
    }

    /// Every record once per epoch, each epoch its own permutation ([`epoch_order`]).
    pub fn shuffled_epoch(seed: u64, records: usize) -> RecordSource {
        RecordSource { kind: Kind::ShuffledEpoch(Epochs::at(seed, records, 0)), drawn: 0 }
    }

    /// The domains of `mixture` interleaved by their weights, each walked in its own shuffled epochs. Refused: no
    /// domain, a domain without records, a weight that is not finite or below 0, all weights 0, two domains of one
    /// name.
    pub fn weighted(seed: u64, mixture: Mixture) -> Result<RecordSource, String> {
        if mixture.domains.is_empty() {
            return Err("a mixture names at least one domain".to_string());
        }
        for (i, d) in mixture.domains.iter().enumerate() {
            if d.records.is_empty() {
                return Err(format!("mixture domain {:?} has no records", d.name));
            }
            if !d.weight.is_finite() || d.weight < 0.0 {
                return Err(format!("mixture domain {:?} has weight {}; a weight is a finite number of at least 0", d.name, d.weight));
            }
            if mixture.domains[..i].iter().any(|o| o.name == d.name) {
                return Err(format!("mixture domain {:?} is named twice", d.name));
            }
        }
        if mixture.domains.iter().all(|d| d.weight == 0.0) {
            return Err("every mixture weight is 0".to_string());
        }
        // Each domain's walk has a seed of its own, so two domains of equal size are not shuffled alike.
        let walks = mixture.domains.iter().enumerate().map(|(i, d)| Epochs::at(mix(seed ^ mix(i as u64 + 1)), d.records.len(), 0)).collect();
        let n = mixture.domains.len();
        // A weight-0 domain is never chosen: it starts dropped.
        let dropped = mixture.domains.iter().map(|d| d.weight == 0.0).collect();
        let declared = mixture.domains.iter().map(|d| d.weight).collect();
        Ok(RecordSource { kind: Kind::Weighted(Weighted { mixture, declared, walks, credit: vec![0.0; n], dropped }), drawn: 0 })
    }

    /// The source after `drawn` draws, for an order whose position is its draw count alone (sequential, uniform,
    /// shuffled epoch). A weighted-domain order's position is its [`SourceState`]: refused.
    pub fn positioned(mut self, drawn: u64) -> Result<RecordSource, String> {
        match &mut self.kind {
            Kind::Sequential { .. } | Kind::Uniform { .. } => {}
            Kind::ShuffledEpoch(walk) => *walk = Epochs::at(walk.seed, walk.records, drawn),
            Kind::Weighted(_) => return Err("a weighted-domain order is positioned by its saved state, not a draw count".to_string()),
        }
        self.drawn = drawn;
        Ok(self)
    }

    /// Records drawn so far.
    pub fn drawn(&self) -> u64 {
        self.drawn
    }

    /// The next record.
    pub fn next_record(&mut self) -> Result<usize, SourceError> {
        let pick = match &mut self.kind {
            Kind::Sequential { records } => (self.drawn % *records as u64) as usize,
            Kind::Uniform { seed, records } => ((u128::from(mix(*seed ^ mix(self.drawn))) * *records as u128) >> 64) as usize,
            Kind::ShuffledEpoch(walk) => walk.next(),
            Kind::Weighted(w) => w.next()?,
        };
        self.drawn += 1;
        Ok(pick)
    }

    /// The source's position, for [`Self::restore`].
    pub fn state(&self) -> SourceState {
        let (kind, domains) = match &self.kind {
            Kind::Sequential { .. } => ("sequential", Vec::new()),
            Kind::Uniform { .. } => ("uniform", Vec::new()),
            Kind::ShuffledEpoch(_) => ("shuffled_epoch", Vec::new()),
            Kind::Weighted(w) => (
                "weighted_domain",
                w.mixture.domains.iter().enumerate().map(|(i, d)| DomainState { name: d.name.clone(), delivered: w.walks[i].drawn, credit_bits: w.credit[i].to_bits(), dropped: w.dropped[i], weight_bits: (d.weight.to_bits() != w.declared[i].to_bits()).then_some(d.weight.to_bits()) }).collect(),
            ),
        };
        SourceState { kind: kind.to_string(), drawn: self.drawn, domains }
    }

    /// Put the source at `state`, which [`Self::state`] of a source over the same records and seed returned. A state of
    /// another kind, or of other domains, is refused.
    pub fn restore(&mut self, state: &SourceState) -> Result<(), String> {
        let own = self.state();
        if state.kind != own.kind {
            return Err(format!("a {} position cannot resume a {} order", state.kind, own.kind));
        }
        match &mut self.kind {
            Kind::Sequential { .. } | Kind::Uniform { .. } => {}
            Kind::ShuffledEpoch(walk) => *walk = Epochs::at(walk.seed, walk.records, state.drawn),
            Kind::Weighted(w) => {
                let names: Vec<&str> = w.mixture.domains.iter().map(|d| d.name.as_str()).collect();
                let saved: Vec<&str> = state.domains.iter().map(|d| d.name.as_str()).collect();
                if names != saved {
                    return Err(format!("the saved position is of domains {saved:?}, not this mixture's {names:?}"));
                }
                if state.domains.iter().map(|d| d.delivered).sum::<u64>() != state.drawn {
                    return Err(format!("the saved position drew {} records and its domains delivered {}", state.drawn, state.domains.iter().map(|d| d.delivered).sum::<u64>()));
                }
                for (i, d) in state.domains.iter().enumerate() {
                    let credit = f64::from_bits(d.credit_bits);
                    if !credit.is_finite() {
                        return Err(format!("domain {:?}'s saved credit is not finite", d.name));
                    }
                    if let Some(bits) = d.weight_bits {
                        let weight = f64::from_bits(bits);
                        if !(weight.is_finite() && weight >= 0.0) {
                            return Err(format!("domain {:?}'s saved weight is not a finite number of at least 0", d.name));
                        }
                        w.mixture.domains[i].weight = weight;
                    }
                    w.walks[i] = Epochs::at(w.walks[i].seed, w.walks[i].records, d.delivered);
                    w.credit[i] = credit;
                    w.dropped[i] = d.dropped;
                }
            }
        }
        self.drawn = state.drawn;
        Ok(())
    }

    /// Draw a weighted-domain order's domains by `weights` (one per domain, in the mixture's order) from the next draw
    /// on: the round robin starts afresh (every credit zero), so the new shares hold from here within one record over
    /// every prefix; a weight-0 domain is no longer drawn, and a domain exhausted under [`Exhaustion::Renormalize`]
    /// stays dropped. Each domain's walk keeps its place. The weights in force are part of [`Self::state`].
    ///
    /// # Errors
    /// Not a weighted-domain order, a count other than the domains', a weight that is not finite or below 0, all 0.
    pub fn reweight(&mut self, weights: &[f64]) -> Result<(), String> {
        let Kind::Weighted(w) = &mut self.kind else { return Err("only a weighted-domain order takes domain weights".to_string()) };
        if weights.len() != w.mixture.domains.len() {
            return Err(format!("{} domain weights for a mixture of {} domains", weights.len(), w.mixture.domains.len()));
        }
        if weights.iter().any(|v| !(v.is_finite() && *v >= 0.0)) || weights.iter().all(|v| *v == 0.0) {
            return Err("domain weights are finite, at least 0, and not all 0".to_string());
        }
        for (i, &weight) in weights.iter().enumerate() {
            let exhausted = w.mixture.exhaustion == Exhaustion::Renormalize && w.walks[i].drawn >= w.walks[i].records as u64;
            w.mixture.domains[i].weight = weight;
            w.dropped[i] = weight == 0.0 || exhausted;
            w.credit[i] = 0.0;
        }
        Ok(())
    }

    /// Per domain, what a weighted-domain source has delivered against its request; `None` for another order.
    pub fn delivery(&self) -> Option<Vec<DomainDelivery>> {
        let Kind::Weighted(w) = &self.kind else { return None };
        let total: f64 = w.mixture.domains.iter().map(|d| d.weight).sum();
        Some(
            w.mixture
                .domains
                .iter()
                .enumerate()
                .map(|(i, d)| DomainDelivery { name: d.name.clone(), requested: d.weight / total, delivered: w.walks[i].drawn, epochs: w.walks[i].drawn as f64 / d.records.len() as f64, dropped: w.dropped[i] })
                .collect(),
        )
    }
}

impl Weighted {
    /// Smooth weighted round robin over the domains not dropped: each gains its weight in credit, the richest is
    /// chosen and pays the round's total. Over any prefix of `n` draws a domain's delivered count stays within one
    /// record of its share of `n` (while the set of domains is unchanged).
    fn next(&mut self) -> Result<usize, SourceError> {
        loop {
            let live: Vec<usize> = (0..self.walks.len()).filter(|&i| !self.dropped[i]).collect();
            let Some(&last) = live.last() else {
                let (i, d) = self.mixture.domains.iter().enumerate().max_by_key(|(i, _)| self.walks[*i].drawn).expect("a mixture has a domain");
                return Err(SourceError::Exhausted { domain: d.name.clone(), delivered: self.walks[i].drawn });
            };
            let total: f64 = live.iter().map(|&i| self.mixture.domains[i].weight).sum();
            let mut best = last;
            for &i in &live {
                self.credit[i] += self.mixture.domains[i].weight;
            }
            for &i in &live {
                // Ties go to the earlier domain, so the order is a function of the declaration alone.
                if self.credit[i] > self.credit[best] || (self.credit[i] == self.credit[best] && i < best) {
                    best = i;
                }
            }
            let walk = &mut self.walks[best];
            let fresh = walk.drawn < walk.records as u64;
            if !fresh && self.mixture.exhaustion != Exhaustion::Repeat {
                // Undo the round: the exhausted domain is not drawn from.
                for &i in &live {
                    self.credit[i] -= self.mixture.domains[i].weight;
                }
                match self.mixture.exhaustion {
                    Exhaustion::Error => return Err(SourceError::Exhausted { domain: self.mixture.domains[best].name.clone(), delivered: walk.drawn }),
                    Exhaustion::Renormalize => {
                        self.dropped[best] = true;
                        self.credit[best] = 0.0;
                        continue;
                    }
                    Exhaustion::Repeat => unreachable!("repeat draws again"),
                }
            }
            self.credit[best] -= total;
            return Ok(self.mixture.domains[best].records[walk.next()]);
        }
    }
}

/// Rank `rank` of `world`'s part of a source: the records at global positions `n` with `n % world == rank`. Every
/// rank consumes the whole global stream (keeping only its own), so all ranks stand at one global position between
/// draws. See the module doc for the exposure guarantee.
#[derive(Clone, Debug)]
pub struct RankPartitioned {
    source: RecordSource,
    rank: usize,
    world: usize,
}

impl RankPartitioned {
    /// Refused unless `rank < world`.
    pub fn new(source: RecordSource, rank: usize, world: usize) -> Result<RankPartitioned, String> {
        if world == 0 || rank >= world {
            return Err(format!("rank {rank} is not one of a world of {world}"));
        }
        Ok(RankPartitioned { source, rank, world })
    }

    /// This rank's next `count` records. The draw consumes the global stream until it holds them and the global
    /// position is a whole number of rounds of `world`, so every rank ends a draw of the same `count` at the same
    /// position (the position a resumed run starts from).
    pub fn take(&mut self, count: usize) -> Result<Vec<usize>, SourceError> {
        let mut mine = Vec::with_capacity(count);
        while mine.len() < count || !self.source.drawn().is_multiple_of(self.world as u64) {
            let position = self.source.drawn();
            let record = self.source.next_record()?;
            if position % self.world as u64 == self.rank as u64 && mine.len() < count {
                mine.push(record);
            }
        }
        Ok(mine)
    }

    /// The global source.
    pub fn source(&self) -> &RecordSource {
        &self.source
    }

    pub fn source_mut(&mut self) -> &mut RecordSource {
        &mut self.source
    }
}
