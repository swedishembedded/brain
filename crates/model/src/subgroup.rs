// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for splitting large training jobs
// into expert, data and model groups over one set of connections for its
// clients. If your team needs expertise in distributed training communication
// then you can procure our services by sending an email to
// info@swedishembedded.com.

//! A group of some of a larger group's ranks, carried over the larger group's own all-to-all.
//!
//! An expert group smaller than the data-parallel group ([`crate::Grid::ep_group`]) exchanges token rows among its
//! own ranks only, while the dense gradients still reduce over every rank. [`SubGroup`] forms such a group without a
//! second connection: its all-to-all is the parent's, with an empty part for every rank outside the group, so the
//! ranks of every sub-group of one partition make each exchange as one call of the parent. That needs the sub-groups
//! of the partition to make the same sequence of exchanges, which holds for the ranks of one data-parallel run
//! (every rank runs the same model step by step); a sub-group whose peers send it rows from outside the group is
//! refused, naming the rank, instead of taking them. The same holds for a parent of threads in one process and for a
//! launched job's network group, and the parent's device path (zero-length splits for the other ranks) carries it
//! on the cards.
//!
//! Only the all-to-all is offered: an expert group exchanges nothing else, and a reduction over part of the parent
//! cannot be expressed as one call of every rank of the parent without moving the other groups' data.

use std::sync::Arc;

use crate::collective::{Collective, CollectiveError, CollectiveFuture, Payload, TransportReport};

/// The ranks `members` of `parent` as a group of their own: sub-rank `i` is parent rank `members[i]`.
pub struct SubGroup {
    parent: Arc<dyn Collective>,
    members: Vec<usize>,
}

impl SubGroup {
    /// The group of `parent`'s ranks `members`, in that order. Refused for an empty list, a rank outside the parent
    /// and a rank named twice.
    pub fn new(parent: Arc<dyn Collective>, members: Vec<usize>) -> Result<SubGroup, String> {
        let world = parent.world_size();
        if members.is_empty() {
            return Err("a sub-group holds at least one rank".to_string());
        }
        if let Some(&outside) = members.iter().find(|&&m| m >= world) {
            return Err(format!("a sub-group names rank {outside} of a group of {world}"));
        }
        let mut sorted = members.clone();
        sorted.sort_unstable();
        if sorted.windows(2).any(|w| w[0] == w[1]) {
            return Err(format!("a sub-group names a rank twice: {members:?}"));
        }
        Ok(SubGroup { parent, members })
    }

    /// The parent's ranks this group holds, in sub-rank order.
    pub fn members(&self) -> &[usize] {
        &self.members
    }

    fn parent_rank(&self, rank: usize) -> Result<usize, CollectiveError> {
        self.members.get(rank).copied().ok_or(CollectiveError::RankOutOfRange { rank, world_size: self.members.len() })
    }

    fn not_offered<'a, T: Send + 'a>(&self, op: &str) -> CollectiveFuture<'a, T> {
        let why = format!("a sub-group of ranks {:?} exchanges rows all-to-all only; {op} runs over the whole group", self.members);
        Box::pin(async move { Err(CollectiveError::Transport(why)) })
    }
}

impl std::fmt::Debug for SubGroup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SubGroup").field("members", &self.members).field("parent_world", &self.parent.world_size()).finish()
    }
}

impl Collective for SubGroup {
    fn world_size(&self) -> usize {
        self.members.len()
    }

    fn transport(&self) -> TransportReport {
        self.parent.transport()
    }

    fn all_reduce<'a>(&'a self, _rank: usize, _local: Payload) -> CollectiveFuture<'a, Payload> {
        self.not_offered("an all-reduce")
    }

    fn all_gather<'a>(&'a self, _rank: usize, _local: Payload) -> CollectiveFuture<'a, Payload> {
        self.not_offered("an all-gather")
    }

    fn reduce_scatter<'a>(&'a self, _rank: usize, _local: Payload) -> CollectiveFuture<'a, Payload> {
        self.not_offered("a reduce-scatter")
    }

    fn broadcast<'a>(&'a self, _rank: usize, _local: Payload, _root: usize) -> CollectiveFuture<'a, Payload> {
        self.not_offered("a broadcast")
    }

    /// The parent's all-to-all with this group's parts at its members and an empty part for every other rank; what
    /// comes back from the members, in sub-rank order. A non-empty part from a rank outside the group is refused.
    fn all_to_all_v<'a>(&'a self, rank: usize, parts: Vec<Payload>) -> CollectiveFuture<'a, Vec<Payload>> {
        Box::pin(async move {
            let me = self.parent_rank(rank)?;
            if parts.len() != self.members.len() {
                return Err(CollectiveError::WorldSizeMismatch { world_size: self.members.len(), len: parts.len() });
            }
            let dtype = parts.first().map(|p| p.dtype).unwrap_or(gpu_core::select::Dtype::F32);
            let mut wide: Vec<Payload> = (0..self.parent.world_size()).map(|_| Payload::new(dtype, Vec::new())).collect();
            for (part, &member) in parts.into_iter().zip(&self.members) {
                wide[member] = part;
            }
            let mut got = self.parent.all_to_all_v(me, wide).await?;
            if let Some((stray, _)) = got.iter().enumerate().find(|(r, p)| !self.members.contains(r) && !p.data.is_empty()) {
                return Err(CollectiveError::Transport(format!("rank {stray} outside the sub-group {:?} sent rank {me} rows: the sub-groups of the group are out of step", self.members)));
            }
            Ok(self.members.iter().map(|&m| std::mem::replace(&mut got[m], Payload::new(dtype, Vec::new()))).collect())
        })
    }

    /// The parent's device all-to-all with zero-length splits for every rank outside the group.
    fn all_to_all_v_device<'a>(
        &'a self,
        rank: usize,
        gpu: &'a gpu_core::Gpu,
        send: &'a gpu_core::DeviceBuffer,
        send_splits: &'a [(u64, u64)],
        recv: &'a gpu_core::DeviceBuffer,
        recv_splits: &'a [(u64, u64)],
        dtype: gpu_core::CollectiveDtype,
    ) -> CollectiveFuture<'a, bool> {
        Box::pin(async move {
            let me = self.parent_rank(rank)?;
            let n = self.members.len();
            if send_splits.len() != n || recv_splits.len() != n {
                return Err(CollectiveError::WorldSizeMismatch { world_size: n, len: send_splits.len().max(recv_splits.len()) });
            }
            let widen = |splits: &[(u64, u64)]| {
                let mut wide = vec![(0u64, 0u64); self.parent.world_size()];
                for (&split, &member) in splits.iter().zip(&self.members) {
                    wide[member] = split;
                }
                wide
            };
            let (send_wide, recv_wide) = (widen(send_splits), widen(recv_splits));
            self.parent.all_to_all_v_device(me, gpu, send, &send_wide, recv, &recv_wide, dtype).await
        })
    }

    fn settle_device<'a>(&'a self, rank: usize, gpu: &'a gpu_core::Gpu) -> CollectiveFuture<'a, ()> {
        Box::pin(async move {
            let me = self.parent_rank(rank)?;
            self.parent.settle_device(me, gpu).await
        })
    }

    /// A failed member breaks the whole parent: the other sub-groups' ranks wait in the same exchanges.
    fn abort(&self, why: &str) {
        self.parent.abort(why);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HostCollective;

    /// Every rank of a 4-rank group runs `body(rank)` on its own thread; the results in rank order.
    fn on_ranks<T: Send>(body: impl Fn(usize) -> T + Sync) -> Vec<T> {
        std::thread::scope(|s| {
            let body = &body;
            let handles: Vec<_> = (0..4).map(|r| s.spawn(move || body(r))).collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }

    #[test]
    fn two_sub_groups_exchange_among_their_own_ranks_in_one_call_of_the_parent() {
        let parent: Arc<dyn Collective> = HostCollective::new(4);
        let groups = [vec![0, 1], vec![2, 3]];
        let got = on_ranks(|r| {
            let group = SubGroup::new(Arc::clone(&parent), groups[r / 2].clone()).unwrap();
            assert_eq!(group.world_size(), 2);
            let me = r % 2;
            // Sub-rank `me` sends `[r, j]` to sub-rank `j`, with rank 3 sending nothing to its peer.
            let parts = (0..2).map(|j| Payload::f32(if r == 3 && j == 0 { Vec::new() } else { vec![r as f32, j as f32] })).collect();
            pollster::block_on(group.all_to_all_v(me, parts)).unwrap()
        });
        let data = |r: usize| got[r].iter().map(|p| p.data.clone()).collect::<Vec<_>>();
        assert_eq!(data(0), vec![vec![0.0, 0.0], vec![1.0, 0.0]]);
        assert_eq!(data(1), vec![vec![0.0, 1.0], vec![1.0, 1.0]]);
        assert_eq!(data(2), vec![vec![2.0, 0.0], vec![]]);
        assert_eq!(data(3), vec![vec![2.0, 1.0], vec![3.0, 1.0]]);
    }

    #[test]
    fn rows_from_outside_the_sub_group_and_other_ops_are_refused_by_name() {
        let parent: Arc<dyn Collective> = HostCollective::new(4);
        // Ranks 0 and 1 form a group; ranks 2 and 3 address the whole parent and send rank 0 a row.
        let got = on_ranks(|r| match r {
            0 | 1 => {
                let group = SubGroup::new(Arc::clone(&parent), vec![0, 1]).unwrap();
                pollster::block_on(group.all_to_all_v(r, vec![Payload::f32(vec![1.0]), Payload::f32(vec![2.0])])).err().map(|e| e.to_string())
            }
            _ => {
                let parts = (0..4).map(|j| Payload::f32(if j == 0 { vec![9.0] } else { Vec::new() })).collect();
                pollster::block_on(parent.all_to_all_v(r, parts)).err().map(|e| e.to_string())
            }
        });
        let refused = got[0].as_deref().expect("rank 0 took rows from outside its group");
        assert!(refused.contains("rank 2 outside the sub-group [0, 1]"), "{refused}");
        assert_eq!(got[1], None, "rank 1 received only its group's rows");

        let group = SubGroup::new(Arc::clone(&parent), vec![2, 3]).unwrap();
        let e = pollster::block_on(group.all_reduce(0, Payload::f32(vec![1.0]))).unwrap_err().to_string();
        assert!(e.contains("all-to-all only") && e.contains("an all-reduce"), "{e}");
        assert!(SubGroup::new(Arc::clone(&parent), vec![]).is_err());
        assert!(SubGroup::new(Arc::clone(&parent), vec![1, 4]).unwrap_err().contains("rank 4"));
        assert!(SubGroup::new(parent, vec![1, 1]).unwrap_err().contains("twice"));
    }
}
