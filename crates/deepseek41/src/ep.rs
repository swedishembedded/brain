// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Expert parallelism for the whole forward: the routed experts of every layer split over the ranks of one job, each
//! rank keeping its share on its device as stored, the token rows that select an expert sent to the rank that holds it
//! and its weighted output sent back ([`crate::forward::Model::set_expert_parallel`]).
//!
//! What this module decides, and from what:
//!
//! - [`arrangement`]: the parallel arrangement, priced by the shared planner (`model::plan::plan_moe`) on a cluster
//!   the caller measured (each rank's free device memory, its roofline, the link its collectives cross). The forward
//!   executes data parallelism over sequences and expert parallelism over every rank (`tp = pp = cp = 1`,
//!   `ep = world`), so the planner's arrangements are filtered to that set; the one returned says whether the model
//!   fits it and what a rank then holds.
//! - [`ExpertPlacement`]: which rank holds each (layer, expert). Every layer is split alike into contiguous ranges, each
//!   rank's share proportional to the device bytes it has for experts (its measured free memory, less the dense
//!   weights and the working set where it runs sequences). A rank keeps as many of its experts on the device as its
//!   expert cache's budget holds; the rest stream through the cache when selected.
//!
//! Per MoE layer and call ([`crate::forward`]), every rank of the group takes part, whether it brings token rows or
//! only serves experts: the per-pair counts are summed across the group (one small all-reduce, read on the host), then
//! the selected (row, expert) pairs travel with `all_to_all_v` on the device (the token rows, and each pair's expert and
//! routing weight), the receiving rank runs its experts over the rows it received (grouped by expert, the routing
//! weight applied before `w2` as on one device), and the outputs return the same way. The sender adds each row's
//! outputs in ascending expert order, which is the order the one-device forward sums them in, so a rank's MoE output
//! equals one device's wherever the experts' products do.

use std::time::Duration;

use model::collective::Collective;
use model::plan::{plan_moe, Arrangement, Cluster, MoeShape, Workload};

use crate::config::Deepseek41Config;

/// Which rank holds each routed expert of each layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertPlacement {
    ranks: usize,
    layers: usize,
    experts: usize,
    /// `owner[layer * experts + expert]`.
    owner: Vec<u32>,
}

impl ExpertPlacement {
    /// Every layer's `experts` split into contiguous ranges in rank order, rank `r`'s share proportional to
    /// `weights[r]` (largest remainder; a rank of weight 0 holds none). `Err` when no rank has a weight.
    pub fn proportional(layers: usize, experts: usize, weights: &[u64]) -> Result<ExpertPlacement, String> {
        let total: u128 = weights.iter().map(|&w| u128::from(w)).sum();
        if weights.is_empty() || total == 0 {
            return Err(format!("expert placement: {} ranks with no room for experts", weights.len()));
        }
        if weights.len() > u32::MAX as usize {
            return Err("expert placement: too many ranks".into());
        }
        let exact: Vec<u128> = weights.iter().map(|&w| u128::from(w) * experts as u128).collect();
        let mut counts: Vec<usize> = exact.iter().map(|&x| (x / total) as usize).collect();
        let mut rest: Vec<usize> = (0..weights.len()).collect();
        // the largest remainders first, ties to the lower rank
        rest.sort_by(|&a, &b| (exact[b] % total).cmp(&(exact[a] % total)).then(a.cmp(&b)));
        let short = experts - counts.iter().sum::<usize>();
        for &r in rest.iter().take(short) {
            counts[r] += 1;
        }
        let row: Vec<u32> = counts.iter().enumerate().flat_map(|(r, &n)| std::iter::repeat_n(r as u32, n)).collect();
        Ok(ExpertPlacement { ranks: weights.len(), layers, experts, owner: row.iter().copied().cycle().take(layers * experts).collect() })
    }

    pub fn ranks(&self) -> usize {
        self.ranks
    }

    pub fn layers(&self) -> usize {
        self.layers
    }

    pub fn experts(&self) -> usize {
        self.experts
    }

    /// The rank holding `expert` of `layer`.
    pub fn owner(&self, layer: usize, expert: usize) -> usize {
        self.owner[layer * self.experts + expert] as usize
    }

    /// How many experts (over every layer) `rank` holds.
    pub fn held_by(&self, rank: usize) -> usize {
        self.owner.iter().filter(|&&o| o as usize == rank).count()
    }
}

/// One rank's part in an expert-parallel group: the group's collective (rank `rank` of it), and where the experts are.
#[derive(Clone)]
pub struct ExpertParallel<'c> {
    pub collective: &'c dyn Collective,
    pub rank: usize,
    pub placement: ExpertPlacement,
}

/// What the expert exchanges of a model have done since [`crate::forward::Model::reset_ep_stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EpStats {
    /// Forward calls this rank took part in (bringing rows or only serving experts).
    pub calls: u64,
    /// (row, expert) pairs this rank sent, and received to compute.
    pub sent_pairs: u64,
    pub received_pairs: u64,
    /// Host time inside the group's operations: the call header and the per-layer count reductions, the device
    /// exchanges' enqueueing and the waits for them to land. It includes waiting for the slowest rank to reach the
    /// exchange (its own router, its experts), so it bounds the exchange's cost from above.
    pub exchange: Duration,
}

/// The arrangement the forward executes, priced by `model::plan::plan_moe` on `cluster` (module documentation): the
/// best one with `tp = pp = cp = 1` and every rank in one expert group. `Err` when the planner offers none (a world the
/// model's experts do not split over).
pub fn arrangement(cluster: &Cluster, shape: &MoeShape, workload: &Workload) -> Result<Arrangement, String> {
    let world = cluster.gpus();
    plan_moe(cluster, shape, workload)
        .into_iter()
        .find(|a| a.grid.tp == 1 && a.grid.pp == 1 && a.grid.cp == 1 && a.grid.ep == world)
        .ok_or_else(|| format!("expert parallelism: the planner has no arrangement with every one of {world} ranks in one expert group ({} experts per layer)", shape.experts))
}

/// The model's placement figures for the planner, in bytes (`weight_bytes` 1: every weight is counted at its stored
/// size, which varies by tensor): `dense` the bytes one replica keeps on its device (layer weights and head),
/// `expert` one routed expert as stored. Engram tables stay in host memory, so they are not placed.
pub fn moe_shape(cfg: &Deepseek41Config, layers: usize, dense: u64, expert: u64) -> MoeShape {
    let (experts, top_k) = (cfg.experts as usize, cfg.top_k as usize);
    let routed = expert * (layers * experts) as u64;
    MoeShape {
        layers,
        d_model: cfg.dim as usize,
        dense_params: dense,
        expert_params: routed,
        experts,
        active_experts: top_k,
        active_params: dense + expert * (layers * top_k) as u64,
        table_params: 0,
        table_bytes: 0.0,
        weight_bytes: 1.0,
        // token rows travel as f32
        act_elem_bytes: 4.0,
    }
}

/// Device bytes a sequence's cache grows by per position, over `layers`: each compressed layer that owns its KV adds
/// one latent (and, owning index keys, one key) every `ratio` positions; the window rings are fixed.
pub fn kv_bytes_per_token(cfg: &Deepseek41Config, layers: usize) -> f64 {
    let (hd, ihd) = (f64::from(cfg.head_dim), f64::from(cfg.index_head_dim));
    cfg.compress_ratios[..layers].iter().filter(|&&r| r > 0).map(|&r| (hd + ihd) * 4.0 / f64::from(r)).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_layer_splits_in_proportion_to_the_room_in_contiguous_rank_ranges() {
        let p = ExpertPlacement::proportional(2, 10, &[1, 1, 2, 0]).unwrap();
        let row: Vec<usize> = (0..10).map(|e| p.owner(1, e)).collect();
        // 2.5, 2.5, 5, 0: the tie on the remainder goes to the lower rank
        assert_eq!(row, [0, 0, 0, 1, 1, 2, 2, 2, 2, 2]);
        assert_eq!((0..4).map(|r| p.held_by(r)).collect::<Vec<_>>(), [6, 4, 10, 0]);
        let even = ExpertPlacement::proportional(1, 384, &[7, 7, 7, 7]).unwrap();
        assert_eq!((0..4).map(|r| even.held_by(r)).collect::<Vec<_>>(), [96; 4]);
        assert!(ExpertPlacement::proportional(1, 8, &[0, 0]).is_err());
    }
}
