// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The process grid: the rank <-> (tensor, context, pipeline, data) coordinate
//! mapping that composes the parallelism dimensions, and the expert-parallel
//! partition laid over it.
//!
//! A world of `tp·cp·pp·dp` ranks is laid out so **tensor-parallel peers are
//! adjacent** (ranks `0..tp` are one TP group), then context, then pipeline,
//! then data:
//!
//! ```text
//! rank = ((dp_rank · pp + pp_rank) · cp + cp_rank) · tp + tp_rank
//! ```
//!
//! This is the Megatron PTD-P placement with context parallelism next to
//! tensor parallelism: TP needs the tightest coupling (an all-reduce *per
//! layer*) so its peers should share a node / NVLink and get the lowest
//! global-rank stride; CP exchanges attention state per layer and comes next;
//! pipeline crosses nodes (a residual per stage boundary); data-parallel is
//! outermost (one grad all-reduce per step). With `cp = 1` the mapping is the
//! three-dimensional one exactly. The same mapping works whether ranks are
//! threads on one box or processes across a cluster - each dimension's peer
//! set becomes a [`crate::Collective`] group, so the transport is orthogonal to
//! the layout.
//!
//! **Expert parallelism** does not add ranks: the `dp·cp` ranks that hold the
//! same (tp, pp) slice of the dense model also share its expert layers, and
//! `ep` of them at a time split the experts between them. With the replica
//! index `e = dp_rank·cp + cp_rank`, rank `e` is in expert group `e / ep` at
//! position `e % ep` (it holds expert shard `e % ep`). The ranks that hold the
//! same expert shard in different expert groups form its **expert
//! data-parallel** group (`dp·cp / ep` of them): expert gradients reduce
//! there, while dense gradients reduce over the full data-parallel group.
//! Tokens move between the members of an expert group (the all-to-all), so
//! consecutive replicas - adjacent in rank order after tp and cp - form it.

/// A rank's coordinate in the grid.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Coord {
    pub tp: usize,
    pub cp: usize,
    pub pp: usize,
    pub dp: usize,
}

/// A `tp × cp × pp × dp` process grid with an expert-parallel size `ep` that
/// divides `dp·cp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub tp: usize,
    pub cp: usize,
    pub pp: usize,
    pub dp: usize,
    pub ep: usize,
}

impl Grid {
    /// A `tp × pp × dp` grid with no context or expert parallelism.
    pub fn new(tp: usize, pp: usize, dp: usize) -> Grid {
        assert!(tp >= 1 && pp >= 1 && dp >= 1, "grid dims must be >= 1");
        Grid { tp, cp: 1, pp, dp, ep: 1 }
    }

    /// The same grid with `cp` context-parallel ranks per (tp, pp, dp) slot;
    /// the world grows by that factor. Any expert size is kept and must still
    /// divide `dp·cp` ([`Self::check`]).
    pub fn with_cp(self, cp: usize) -> Grid {
        assert!(cp >= 1, "grid dims must be >= 1");
        Grid { cp, ..self }
    }

    /// The same grid with the `dp·cp` replicas of every slot split into expert
    /// groups of `ep`; the world is unchanged.
    pub fn with_ep(self, ep: usize) -> Grid {
        assert!(ep >= 1, "grid dims must be >= 1");
        Grid { ep, ..self }
    }

    /// Whether the grid is well formed: every dimension at least one and the
    /// expert size a divisor of the replicas it partitions.
    pub fn check(&self) -> Result<(), String> {
        if self.tp == 0 || self.cp == 0 || self.pp == 0 || self.dp == 0 || self.ep == 0 {
            return Err(format!("{self:?} has a zero-sized parallelism dimension"));
        }
        let replicas = self.dp * self.cp;
        if !replicas.is_multiple_of(self.ep) {
            return Err(format!("expert parallelism ep={} does not divide the dp·cp = {replicas} replicas of each tensor/pipeline slot", self.ep));
        }
        Ok(())
    }

    pub fn world_size(&self) -> usize {
        self.tp * self.cp * self.pp * self.dp
    }

    /// Coordinate of a global rank (TP fastest, then CP, then PP, then DP).
    pub fn coord(&self, rank: usize) -> Coord {
        debug_assert!(rank < self.world_size(), "rank out of range");
        Coord { tp: rank % self.tp, cp: (rank / self.tp) % self.cp, pp: (rank / (self.tp * self.cp)) % self.pp, dp: rank / (self.tp * self.cp * self.pp) }
    }

    /// Global rank of a coordinate (inverse of [`Self::coord`]).
    pub fn rank(&self, c: Coord) -> usize {
        debug_assert!(c.tp < self.tp && c.cp < self.cp && c.pp < self.pp && c.dp < self.dp, "coord out of range");
        ((c.dp * self.pp + c.pp) * self.cp + c.cp) * self.tp + c.tp
    }

    /// The ranks in this rank's **tensor-parallel** group (same cp+pp+dp, all
    /// tp), in ascending tp order. Length `tp`; `rank` sits at index `coord(rank).tp`.
    pub fn tp_group(&self, rank: usize) -> Vec<usize> {
        let c = self.coord(rank);
        (0..self.tp).map(|tp| self.rank(Coord { tp, ..c })).collect()
    }

    /// The ranks in this rank's **context-parallel** group (same tp+pp+dp, all
    /// cp), in sequence-shard order. Length `cp`.
    pub fn cp_group(&self, rank: usize) -> Vec<usize> {
        let c = self.coord(rank);
        (0..self.cp).map(|cp| self.rank(Coord { cp, ..c })).collect()
    }

    /// The ranks in this rank's **pipeline** group (same tp+cp+dp, all pp), in stage
    /// order. Length `pp`.
    pub fn pp_group(&self, rank: usize) -> Vec<usize> {
        let c = self.coord(rank);
        (0..self.pp).map(|pp| self.rank(Coord { pp, ..c })).collect()
    }

    /// The ranks in this rank's **data-parallel** group (same tp+cp+pp, all dp), in
    /// replica order. Length `dp`.
    pub fn dp_group(&self, rank: usize) -> Vec<usize> {
        let c = self.coord(rank);
        (0..self.dp).map(|dp| self.rank(Coord { dp, ..c })).collect()
    }

    /// `rank`'s replica index among the `dp·cp` ranks holding its (tp, pp)
    /// slice: `dp_rank·cp + cp_rank`.
    fn replica(&self, rank: usize) -> usize {
        let c = self.coord(rank);
        c.dp * self.cp + c.cp
    }

    /// The rank holding (tp, pp) slice of `rank` at replica index `e`.
    fn at_replica(&self, rank: usize, e: usize) -> usize {
        let c = self.coord(rank);
        self.rank(Coord { dp: e / self.cp, cp: e % self.cp, ..c })
    }

    /// Which expert shard `rank` holds: its position in its expert group, in `0..ep`.
    pub fn expert_shard(&self, rank: usize) -> usize {
        self.replica(rank) % self.ep
    }

    /// The ranks in this rank's **expert-parallel** group: `ep` consecutive
    /// replicas of the same (tp, pp) slice, each holding a different expert
    /// shard, in shard order. Tokens are exchanged among them.
    pub fn ep_group(&self, rank: usize) -> Vec<usize> {
        let first = self.replica(rank) / self.ep * self.ep;
        (first..first + self.ep).map(|e| self.at_replica(rank, e)).collect()
    }

    /// The ranks in this rank's **expert data-parallel** group: those holding
    /// the same expert shard of the same (tp, pp) slice in every expert group,
    /// in group order. Length `dp·cp / ep`; expert gradients reduce over it.
    pub fn edp_group(&self, rank: usize) -> Vec<usize> {
        let shard = self.expert_shard(rank);
        (0..self.dp * self.cp / self.ep).map(|g| self.at_replica(rank, g * self.ep + shard)).collect()
    }

    /// How a communicator over the whole world splits into `rank`'s group
    /// along `axis`: `(color, key)`, where the ranks that share a color are
    /// exactly that group (the one the axis's `*_group` method names) and the
    /// key is `rank`'s position in it.
    pub fn split_key(&self, rank: usize, axis: Axis) -> (u32, u32) {
        let c = self.coord(rank);
        let slot = c.pp * self.tp + c.tp; // the (tp, pp) slice
        let slots = self.tp * self.pp;
        let e = self.replica(rank);
        let (color, key) = match axis {
            Axis::Tp => (((c.dp * self.pp + c.pp) * self.cp + c.cp), c.tp),
            Axis::Cp => ((c.dp * self.pp + c.pp) * self.tp + c.tp, c.cp),
            Axis::Pp => ((c.dp * self.cp + c.cp) * self.tp + c.tp, c.pp),
            Axis::Dp => ((c.pp * self.cp + c.cp) * self.tp + c.tp, c.dp),
            Axis::Ep => ((e / self.ep) * slots + slot, e % self.ep),
            Axis::Edp => ((e % self.ep) * slots + slot, e / self.ep),
        };
        (color as u32, key as u32)
    }
}

/// One parallelism dimension of a [`Grid`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    Tp,
    /// Context (sequence) parallelism.
    Cp,
    Pp,
    Dp,
    /// Expert parallelism: the ranks that split one layer's experts.
    Ep,
    /// Expert data parallelism: the replicas of one expert shard.
    Edp,
}

// ---- in-process realisation: one collective per group in each dimension --------

use crate::collective::HostCollective;
use std::sync::Arc;

/// In-process realisation of a [`Grid`]: one [`HostCollective`] per group in each
/// dimension, so rank `r` can reach its tensor / pipeline / data peers. A future
/// networked realisation builds the same per-group communicators over sockets —
/// callers use the returned [`Collective`](crate::Collective) the same way.
pub struct LocalGroups {
    grid: Grid,
    tp: Vec<(Arc<HostCollective>, usize)>, // per rank: (its TP collective, local index in group)
    cp: Vec<(Arc<HostCollective>, usize)>,
    pp: Vec<(Arc<HostCollective>, usize)>,
    dp: Vec<(Arc<HostCollective>, usize)>,
    ep: Vec<(Arc<HostCollective>, usize)>,
    edp: Vec<(Arc<HostCollective>, usize)>,
}

impl LocalGroups {
    pub fn new(grid: Grid) -> LocalGroups {
        let world = grid.world_size();
        let build = |group_of: &dyn Fn(usize) -> Vec<usize>, size: usize| {
            let mut out: Vec<Option<(Arc<HostCollective>, usize)>> = vec![None; world];
            for r in 0..world {
                if out[r].is_some() {
                    continue;
                }
                let members = group_of(r);
                let coll = HostCollective::new(size);
                for (i, &m) in members.iter().enumerate() {
                    out[m] = Some((coll.clone(), i));
                }
            }
            out.into_iter().map(Option::unwrap).collect::<Vec<_>>()
        };
        let tp = build(&|r| grid.tp_group(r), grid.tp);
        let cp = build(&|r| grid.cp_group(r), grid.cp);
        let pp = build(&|r| grid.pp_group(r), grid.pp);
        let dp = build(&|r| grid.dp_group(r), grid.dp);
        let ep = build(&|r| grid.ep_group(r), grid.ep);
        let edp = build(&|r| grid.edp_group(r), grid.dp * grid.cp / grid.ep);
        LocalGroups { grid, tp, cp, pp, dp, ep, edp }
    }

    pub fn grid(&self) -> Grid {
        self.grid
    }
    /// Rank `r`'s tensor-parallel collective + its local index within the group.
    pub fn tp(&self, r: usize) -> (Arc<HostCollective>, usize) {
        self.tp[r].clone()
    }
    /// Rank `r`'s context-parallel collective + its sequence-shard index.
    pub fn cp(&self, r: usize) -> (Arc<HostCollective>, usize) {
        self.cp[r].clone()
    }
    /// Rank `r`'s expert-parallel collective + the expert shard it holds.
    pub fn ep(&self, r: usize) -> (Arc<HostCollective>, usize) {
        self.ep[r].clone()
    }
    /// Rank `r`'s expert data-parallel collective + its expert group's index.
    pub fn edp(&self, r: usize) -> (Arc<HostCollective>, usize) {
        self.edp[r].clone()
    }
    /// Rank `r`'s pipeline collective + its local (stage) index.
    pub fn pp(&self, r: usize) -> (Arc<HostCollective>, usize) {
        self.pp[r].clone()
    }
    /// Rank `r`'s data-parallel collective + its local (replica) index.
    pub fn dp(&self, r: usize) -> (Arc<HostCollective>, usize) {
        self.dp[r].clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Collective;

    #[test]
    fn coord_rank_roundtrip_over_whole_world() {
        for &(tp, pp, dp) in &[(1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), (2, 2, 2), (4, 3, 2), (2, 1, 3)] {
            let g = Grid::new(tp, pp, dp);
            let mut seen = vec![false; g.world_size()];
            for (r, slot) in seen.iter_mut().enumerate() {
                let c = g.coord(r);
                assert_eq!(g.rank(c), r, "roundtrip {r} in {g:?}");
                assert!(c.tp < tp && c.pp < pp && c.dp < dp);
                assert!(!*slot, "coord not unique");
                *slot = true;
            }
            assert!(seen.into_iter().all(|x| x), "grid covers every rank exactly once");
        }
    }

    #[test]
    fn tp_peers_are_adjacent() {
        // TP fastest => ranks 0..tp are one TP group (tightest coupling).
        let g = Grid::new(4, 2, 2); // world 16
        assert_eq!(g.tp_group(0), vec![0, 1, 2, 3]);
        assert_eq!(g.tp_group(5), vec![4, 5, 6, 7]);
        // this rank's index within its TP group equals its tp coord
        for r in 0..g.world_size() {
            assert_eq!(g.tp_group(r)[g.coord(r).tp], r);
        }
    }

    #[test]
    fn pipeline_group_strides_by_tp() {
        let g = Grid::new(4, 2, 2);
        // pp peers of rank 1 (tp=1,pp=0,dp=0): pp=0 -> rank 1, pp=1 -> rank 1+4=5
        assert_eq!(g.pp_group(1), vec![1, 5]);
    }

    #[test]
    fn data_group_strides_by_tp_times_pp() {
        let g = Grid::new(4, 2, 2);
        // dp peers of rank 1: stride tp*pp = 8 -> ranks 1 and 9
        assert_eq!(g.dp_group(1), vec![1, 9]);
    }

    #[test]
    fn groups_have_the_right_sizes_and_shared_coords() {
        let g = Grid::new(2, 3, 2); // world 12
        for r in 0..g.world_size() {
            let c = g.coord(r);
            let tpg = g.tp_group(r);
            let ppg = g.pp_group(r);
            let dpg = g.dp_group(r);
            assert_eq!(tpg.len(), 2);
            assert_eq!(ppg.len(), 3);
            assert_eq!(dpg.len(), 2);
            // every TP peer shares this rank's (pp,dp); etc.
            for &p in &tpg {
                assert_eq!((g.coord(p).pp, g.coord(p).dp), (c.pp, c.dp));
            }
            for &p in &ppg {
                assert_eq!((g.coord(p).tp, g.coord(p).dp), (c.tp, c.dp));
            }
            for &p in &dpg {
                assert_eq!((g.coord(p).tp, g.coord(p).pp), (c.tp, c.pp));
            }
        }
    }

    #[test]
    fn degenerate_1d_grids() {
        let g = Grid::new(1, 1, 1);
        assert_eq!(g.world_size(), 1);
        assert_eq!(g.tp_group(0), vec![0]);
        assert_eq!(g.pp_group(0), vec![0]);
        assert_eq!(g.dp_group(0), vec![0]);
    }

    // ---- LocalGroups: grid -> per-group collectives ----

    #[test]
    fn peers_share_a_collective_non_peers_do_not() {
        let lg = LocalGroups::new(Grid::new(2, 2, 2)); // world 8
        // TP peers 0 and 1 share their TP collective (local idx 0,1); rank 2 is a
        // different TP group.
        let (c0, i0) = lg.tp(0);
        let (c1, i1) = lg.tp(1);
        let (c2, _) = lg.tp(2);
        assert!(Arc::ptr_eq(&c0, &c1), "TP peers share the collective");
        assert!(!Arc::ptr_eq(&c0, &c2), "different TP group => different collective");
        assert_eq!((i0, i1), (0, 1), "local ranks within the TP group");
        // DP peers of rank 0 are 0 and 4 (stride tp*pp=4); they share the DP collective.
        let (d0, _) = lg.dp(0);
        let (d4, l4) = lg.dp(4);
        assert!(Arc::ptr_eq(&d0, &d4));
        assert_eq!(l4, 1);
    }

    /// Expert gradients reduce over the expert replicas, dense ones over the
    /// data replicas: with dp 4 and ep 2, a value summed over `edp` counts two
    /// ranks and over `dp` four.
    #[test]
    fn expert_replicas_reduce_among_themselves_only() {
        let lg = LocalGroups::new(Grid::new(1, 1, 4).with_ep(2));
        let out: Vec<std::sync::Mutex<(Vec<f32>, Vec<f32>)>> = (0..4).map(|_| std::sync::Mutex::new(Default::default())).collect();
        std::thread::scope(|s| {
            for r in 0..4usize {
                let (lg, out) = (&lg, &out);
                s.spawn(move || {
                    let (edp, i) = lg.edp(r);
                    let e = pollster::block_on(edp.all_reduce(i, vec![(r + 1) as f32].into())).unwrap().data;
                    let (dp, j) = lg.dp(r);
                    let d = pollster::block_on(dp.all_reduce(j, vec![(r + 1) as f32].into())).unwrap().data;
                    *out[r].lock().unwrap() = (e, d);
                });
            }
        });
        let r: Vec<(Vec<f32>, Vec<f32>)> = out.into_iter().map(|m| m.into_inner().unwrap()).collect();
        // Expert groups {0,1} and {2,3}: shard 0 is held by ranks 0 and 2, shard 1 by 1 and 3.
        assert_eq!((r[0].0.clone(), r[2].0.clone()), (vec![4.0], vec![4.0])); // 1 + 3
        assert_eq!((r[1].0.clone(), r[3].0.clone()), (vec![6.0], vec![6.0])); // 2 + 4
        assert!(r.iter().all(|(_, d)| d == &vec![10.0]));
    }

    #[test]
    fn tp_collective_all_reduces_within_the_group() {
        // (2,1,1): one TP group of 2. Drive an all-reduce through the grid-derived
        // collective from two threads.
        let lg = LocalGroups::new(Grid::new(2, 1, 1));
        let out: Vec<std::sync::Mutex<Vec<f32>>> = (0..2).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        std::thread::scope(|s| {
            for r in 0..2usize {
                let (lg, out) = (&lg, &out);
                s.spawn(move || {
                    let (coll, local) = lg.tp(r);
                    let z = pollster::block_on(coll.all_reduce(local, vec![(r + 1) as f32, 10.0].into())).unwrap();
                    *out[r].lock().unwrap() = z.data;
                });
            }
        });
        // ranks contribute [1,10] and [2,10] => sum [3,20] on both.
        for m in out {
            assert_eq!(m.into_inner().unwrap(), vec![3.0, 20.0]);
        }
    }

    #[test]
    fn independent_tp_groups_reduce_independently() {
        // (2,2,1): two TP groups {0,1} and {2,3}. Each reduces only within itself.
        let lg = LocalGroups::new(Grid::new(2, 2, 1));
        let out: Vec<std::sync::Mutex<Vec<f32>>> = (0..4).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        std::thread::scope(|s| {
            for r in 0..4usize {
                let (lg, out) = (&lg, &out);
                s.spawn(move || {
                    let (coll, local) = lg.tp(r);
                    *out[r].lock().unwrap() = pollster::block_on(coll.all_reduce(local, vec![r as f32].into())).unwrap().data;
                });
            }
        });
        let r: Vec<Vec<f32>> = out.into_iter().map(|m| m.into_inner().unwrap()).collect();
        assert_eq!(r[0], vec![1.0]); // 0+1
        assert_eq!(r[1], vec![1.0]);
        assert_eq!(r[2], vec![5.0]); // 2+3
        assert_eq!(r[3], vec![5.0]);
    }

    /// The shapes the four-dimensional tests run over: (tp, cp, pp, dp, ep).
    const SHAPES: [(usize, usize, usize, usize, usize); 9] =
        [(1, 1, 1, 4, 1), (2, 1, 1, 2, 2), (2, 2, 2, 2, 4), (4, 1, 1, 1, 1), (1, 1, 3, 2, 2), (2, 2, 1, 3, 3), (1, 2, 2, 2, 2), (4, 1, 2, 4, 4), (2, 3, 1, 2, 6)];

    fn grid4(s: (usize, usize, usize, usize, usize)) -> Grid {
        let g = Grid::new(s.0, s.2, s.3).with_cp(s.1).with_ep(s.4);
        g.check().unwrap();
        g
    }

    #[test]
    fn with_cp_one_the_mapping_is_the_three_dimensional_one() {
        let g = Grid::new(4, 3, 2);
        for r in 0..g.world_size() {
            let c = g.coord(r);
            assert_eq!(c.cp, 0);
            assert_eq!(r, (c.dp * 3 + c.pp) * 4 + c.tp, "rank {r}: the pre-cp formula");
        }
    }

    #[test]
    fn every_rank_has_one_coordinate_in_four_dimensions() {
        for s in SHAPES {
            let g = grid4(s);
            let mut seen = vec![false; g.world_size()];
            for (r, slot) in seen.iter_mut().enumerate() {
                assert_eq!(g.rank(g.coord(r)), r);
                assert!(!*slot);
                *slot = true;
            }
            assert!(seen.into_iter().all(|x| x));
        }
    }

    #[test]
    fn context_peers_sit_right_after_tensor_peers() {
        let g = Grid::new(2, 1, 2).with_cp(2); // world 8
        assert_eq!(g.tp_group(0), vec![0, 1]);
        assert_eq!(g.cp_group(0), vec![0, 2]);
        assert_eq!(g.dp_group(0), vec![0, 4]);
    }

    #[test]
    fn expert_groups_partition_the_replicas_and_expert_replicas_cross_them() {
        for s in SHAPES {
            let g = grid4(s);
            for r in 0..g.world_size() {
                let c = g.coord(r);
                let epg = g.ep_group(r);
                let edp = g.edp_group(r);
                assert_eq!(epg.len(), g.ep);
                assert_eq!(edp.len(), g.dp * g.cp / g.ep);
                assert_eq!(epg[g.expert_shard(r)], r, "a rank sits at its shard's position");
                assert!(edp.contains(&r));
                // Every expert-group member is a replica of the same (tp, pp) slice and holds another shard.
                let shards: Vec<usize> = epg.iter().map(|&m| g.expert_shard(m)).collect();
                assert_eq!(shards, (0..g.ep).collect::<Vec<_>>());
                for &m in epg.iter().chain(&edp) {
                    assert_eq!((g.coord(m).tp, g.coord(m).pp), (c.tp, c.pp));
                }
                // Expert replicas hold the same shard; one per expert group.
                assert!(edp.iter().all(|&m| g.expert_shard(m) == g.expert_shard(r)));
                let mut groups: Vec<Vec<usize>> = edp.iter().map(|&m| g.ep_group(m)).collect();
                groups.dedup();
                assert_eq!(groups.len(), edp.len(), "each expert replica is in a different expert group");
                // An expert group times its replicas is exactly the data-and-context replicas of the slice.
                let mut all: Vec<usize> = epg.iter().flat_map(|&m| g.edp_group(m)).collect();
                all.sort();
                let mut replicas: Vec<usize> = g.dp_group(r).iter().flat_map(|&d| g.cp_group(d)).collect();
                replicas.sort();
                assert_eq!(all, replicas);
            }
        }
    }

    #[test]
    fn an_expert_size_that_does_not_divide_the_replicas_is_refused() {
        assert!(Grid::new(1, 1, 3).with_ep(2).check().is_err());
        assert!(Grid::new(1, 1, 3).with_cp(2).with_ep(2).check().is_ok());
    }

    /// Splitting the world by `split_key` yields exactly the groups the grid
    /// names, each ordered as the grid orders it, for every axis and shape.
    #[test]
    fn a_split_by_key_forms_the_grid_groups() {
        for s in SHAPES {
            let grid = grid4(s);
            for (axis, group) in [
                (Axis::Tp, Grid::tp_group as fn(&Grid, usize) -> Vec<usize>),
                (Axis::Cp, Grid::cp_group),
                (Axis::Pp, Grid::pp_group),
                (Axis::Dp, Grid::dp_group),
                (Axis::Ep, Grid::ep_group),
                (Axis::Edp, Grid::edp_group),
            ] {
                for rank in 0..grid.world_size() {
                    let (color, _) = grid.split_key(rank, axis);
                    let mut members: Vec<usize> = (0..grid.world_size()).filter(|&r| grid.split_key(r, axis).0 == color).collect();
                    members.sort_by_key(|&r| grid.split_key(r, axis).1);
                    assert_eq!(members, group(&grid, rank), "{axis:?} group of rank {rank} in {grid:?}");
                }
            }
        }
    }
}
