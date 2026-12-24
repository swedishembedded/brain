// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Expert parallelism: one MoE layer whose routed experts are split over the ranks of an expert group.
//!
//! Rank `i` of a group of `P` ranks holds experts `[i * E / P, (i + 1) * E / P)` (its expert shard,
//! [`crate::Grid::expert_shard`]) and its own tokens, routed on that rank exactly as on one device (a dense
//! `[rows, n_experts]` gate). [`moe_ep_fwd`] then
//!
//! 1. routes on the device with the grouped forward's own steps ([`super::expert_fwd_grouped`]): per-expert row
//!    counts, the row permutation and the token rows gathered in expert order, then token order. Experts are
//!    numbered by shard, so that order is also destination-rank order: the rows for rank `j` are one contiguous
//!    block;
//! 2. exchanges the per-expert counts, a fixed-size all-to-all of `E / P` counts per pair of ranks;
//! 3. reads the counts on the host - this rank's `E` and the `E` it receives - the ONE host read of the layer, which
//!    the variable-size exchange needs for its splits (a later step can size the exchange on the device instead);
//! 4. exchanges the token rows with [`all_to_all_v_buffers`]: received sender by sender, each sender's rows by local
//!    expert, then by the sender's token order;
//! 5. regroups the received rows by local expert on the device (`moe_ep_offsets`, `moe_ep_regroup`) and runs the
//!    local experts with the grouped GEMMs of the one-device path, unweighted;
//! 6. puts the outputs back in received order and returns them with the inverse exchange, so every row lands at the
//!    position the one-device grouped forward would have computed it at;
//! 7. combines each token's `top_k` outputs weighted by its gate with the one-device combine kernel, in the same
//!    top-k order.
//!
//! Nothing is dropped (no capacity factor: every routed row is sent, however unbalanced), and the order is fixed
//! (by sender, then expert, then token), so the result does not depend on timing. Because every expert output row is
//! the same GEMM over the same row and the combine is the same kernel over the same values in the same order, the
//! fp32 payload reproduces [`super::expert_fwd_grouped_glu`] on one device bit for bit, as long as the grouped GEMM's
//! value for a row does not depend on where in its expert block the row sits (it does not: the K-reduction of a row is
//! the same loop wherever the tile starts). A bf16 payload rounds each token row once on the way out and each expert
//! output once on the way back; nothing else changes.
//!
//! bf16 rows travel as whole 16-byte groups: a row of `d_model` bf16 values is `2 * d_model` bytes, so every slice of
//! the exchange starts on a 16-byte boundary exactly when `d_model` is a multiple of 8 (NCCL moves a bf16 chunk that
//! is not whole 16-byte groups at half speed). [`moe_ep_fwd`] refuses a bf16 payload for any other width rather than
//! pad.
//!
//! # Backward
//!
//! [`moe_ep_bwd`] is the same exchange in reverse around the grouped backward ([`super::expert_bwd_grouped_glu`]):
//! the token rank computes the routing weights' gradient and each routed row's output gradient (`gate * d_out`) from
//! its own saved expert outputs, the output gradient rows go to the expert ranks the way the tokens went, the local
//! experts run their backward over the rows and activations [`moe_ep_fwd_train`] kept ([`EpSaved`]), and the input
//! gradient rows come back the way the outputs came back, where each token sums its `top_k` rows in top-k order. The
//! counts are the forward's, so the backward has no count exchange and no host read.
//!
//! With an fp32 payload the input and routing gradients are bit for bit the one-device grouped backward's: every
//! compacted row's arithmetic is the same and the sums run in the same order. So are the experts' weight gradients,
//! against one device holding the group's tokens in rank order: an expert's rows arrive sender by sender, each sender's
//! in token order, which is that device's order. A bf16 payload rounds each output-gradient row on the way out and each
//! input-gradient row on the way back.

use std::time::{Duration, Instant};

use gpu_core::{CollectiveDtype, DeviceBuffer, Gpu, Step};

use super::{
    grouped_combine, grouped_dexp, grouped_dx_sum, grouped_experts, grouped_experts_bwd, grouped_route, GroupBwdWork, GroupLayout, GroupWork, GroupedAct, GroupedBank, GroupedBankGrads,
    GroupedExpertBwdIds, GroupedExpertBwdScratch, GroupedExpertFwdIds, GroupedExpertScratch, MoeShape, GROUP_GEMM_BM,
};
use crate::collective::{all_to_all_v_buffers, Collective};
use crate::glu::{GluIds, GluSpec};

/// The kernels expert parallelism adds to the grouped forward's ([`GroupedExpertFwdIds`]): register these beside
/// them.
pub const EP_KERNELS: &[(&str, &str)] = &[
    ("moe_ep_offsets", kernels::MOE_EP_OFFSETS),
    ("moe_ep_regroup", kernels::MOE_EP_REGROUP),
    ("pack_bf16", kernels::PACK_BF16),
    ("unpack_bf16", kernels::UNPACK_BF16),
];

/// Kernel indices [`moe_ep_fwd`] dispatches beside the grouped forward's.
#[derive(Clone, Copy, Debug)]
pub struct EpIds {
    /// `moe_ep_offsets.wgsl`: each local expert's row count, row offset and tile offset from the received counts.
    pub offsets: usize,
    /// `moe_ep_regroup.wgsl`: received order to expert order and back.
    pub regroup: usize,
    /// `pack_bf16.wgsl`, for a bf16 payload.
    pub pack_bf16: usize,
    /// `unpack_bf16.wgsl`, for a bf16 payload.
    pub unpack_bf16: usize,
}

impl EpIds {
    /// The indices of [`EP_KERNELS`] in `g`'s registered pipelines; `Err` names the first one missing.
    pub fn resolve(g: &Gpu) -> Result<EpIds, String> {
        let k = |name: &str| g.kernel_index(name).ok_or_else(|| format!("expert parallelism needs the kernel '{name}' registered (model::moe::ep::EP_KERNELS)"));
        Ok(EpIds { offsets: k("moe_ep_offsets")?, regroup: k("moe_ep_regroup")?, pack_bf16: k("pack_bf16")?, unpack_bf16: k("unpack_bf16")? })
    }
}

/// The element type token rows and expert outputs travel in between the ranks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpPayload {
    /// fp32: the exchange changes no value.
    F32,
    /// bf16: half the bytes; each token row and each expert output is rounded once (to nearest even).
    Bf16,
}

/// A rank's expert group: the collective over the group's ranks (rank `i` of it holds expert shard `i`) and this
/// rank's position in it.
#[derive(Clone, Copy)]
pub struct ExpertGroup<'a> {
    pub collective: &'a dyn Collective,
    pub rank: usize,
}

impl ExpertGroup<'_> {
    /// How many ranks split the experts.
    pub fn ranks(&self) -> usize {
        self.collective.world_size()
    }
}

/// The expert group a model trains its routed experts over ([`crate::Model::set_expert_parallel`]): shared, because
/// the model holds it for its whole life (every training forward and backward exchanges rows over it), and this
/// rank's position in it. Rank `i` of the group computes expert shard `i` ([`local_experts`]) for every rank's tokens.
#[derive(Clone)]
pub struct ExpertParallel {
    pub collective: std::sync::Arc<dyn Collective>,
    pub rank: usize,
}

impl ExpertParallel {
    /// The group as one layer's call borrows it.
    pub fn group(&self) -> ExpertGroup<'_> {
        ExpertGroup { collective: &*self.collective, rank: self.rank }
    }

    /// How many ranks split the experts.
    pub fn ranks(&self) -> usize {
        self.collective.world_size()
    }

    /// `Err` naming what does not fit when `n_experts` routed experts cannot be split over this group: a rank outside
    /// it, or a count the ranks do not divide.
    pub fn check(&self, n_experts: u32) -> Result<(), String> {
        let ranks = self.ranks();
        if self.rank >= ranks {
            return Err(format!("expert parallelism: rank {} of an expert group of {ranks}", self.rank));
        }
        if ranks == 0 || !(n_experts as usize).is_multiple_of(ranks) {
            return Err(format!("expert parallelism: {n_experts} experts do not split evenly over {ranks} ranks"));
        }
        Ok(())
    }
}

impl std::fmt::Debug for ExpertParallel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExpertParallel").field("rank", &self.rank).field("ranks", &self.ranks()).finish()
    }
}

/// The experts shard `shard` of `ranks` holds, of `n_experts`: a contiguous range, `n_experts / ranks` long.
pub fn local_experts(n_experts: u32, ranks: usize, shard: usize) -> std::ops::Range<u32> {
    let per = n_experts / ranks as u32;
    shard as u32 * per..(shard as u32 + 1) * per
}

/// What one [`moe_ep_fwd`] moved and, when asked, how long each phase took.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EpStats {
    /// Rows this rank sent to each rank of the group (itself included), in rank order.
    pub sent_rows: Vec<u64>,
    /// Rows this rank received from each rank, in rank order: the rows its experts computed.
    pub received_rows: Vec<u64>,
    /// Per-phase wall time, when [`EpOptions::timed`]: route (to the count exchange), counts (exchange and host read),
    /// dispatch (the token exchange), experts (regroup, grouped GEMMs, back to received order), combine (the return
    /// exchange and the weighted combine). For [`moe_ep_bwd`]: route is the combine's backward on the token rank, counts
    /// is zero (the forward's counts are reused), dispatch the output-gradient exchange, experts the local experts'
    /// backward, combine the input-gradient exchange and each token's sum.
    pub phases: Option<EpPhases>,
}

/// [`EpStats::phases`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EpPhases {
    pub route: Duration,
    pub counts: Duration,
    pub dispatch: Duration,
    pub experts: Duration,
    pub combine: Duration,
}

/// How [`moe_ep_fwd`] runs.
#[derive(Clone, Copy, Debug)]
pub struct EpOptions {
    pub payload: EpPayload,
    /// Wait for the device after every phase and record its time ([`EpStats::phases`]); costs the overlap between
    /// phases, so only for a measurement.
    pub timed: bool,
}

/// One rank's local expert weights: the gate (or fused gate/up) bank, the up bank for a separate layout, and the down
/// bank, each holding the shard's `n_experts / ranks` experts back to back in expert order, the layout
/// [`super::expert_fwd_grouped_glu`] reads for all of them; f32, or held as stored ([`super::GroupedBank::Stored`], frozen).
#[derive(Clone, Copy)]
pub struct LocalBanks<'a> {
    pub gate_up: GroupedBank<'a>,
    pub up: Option<GroupedBank<'a>>,
    pub down: GroupedBank<'a>,
}

impl<'a> LocalBanks<'a> {
    /// f32 banks.
    pub fn f32(gate_up: &'a DeviceBuffer, up: Option<&'a DeviceBuffer>, down: &'a DeviceBuffer) -> LocalBanks<'a> {
        LocalBanks { gate_up: GroupedBank::F32(gate_up), up: up.map(GroupedBank::F32), down: GroupedBank::F32(down) }
    }
}

/// One MoE layer's routed experts over `group` (module documentation): `out[rows, d_model]` becomes what
/// [`super::expert_fwd_grouped_glu`] would compute on one device holding all `shape.n_experts` experts, for this
/// rank's `x[rows, d_model]` and dense `gate[rows, n_experts]`. Every rank of the group calls it, each with its own
/// tokens (`shape.rows` may differ per rank, zero included) and its own shard of the experts (`banks`).
///
/// `scratch` is [`GroupedExpertScratch::new_for`] `shape` and the same `glu` spec, over ALL `n_experts` (it holds this
/// rank's routing). Blocks until the layer is done on this rank: the count read in the middle is a host
/// synchronisation, and the end settles the group's device operations so a lost peer is an error here.
#[allow(clippy::too_many_arguments)]
pub fn moe_ep_fwd(
    g: &Gpu,
    ids: &GroupedExpertFwdIds,
    ep: &EpIds,
    glu: (&GluSpec, &GluIds),
    group: ExpertGroup,
    shape: &MoeShape,
    x: &DeviceBuffer,
    gate: &DeviceBuffer,
    banks: LocalBanks,
    scratch: &GroupedExpertScratch,
    options: EpOptions,
    out: &DeviceBuffer,
) -> Result<EpStats, String> {
    ep_fwd(g, ids, ep, glu, group, shape, x, gate, banks, scratch, options, out, false).map(|(stats, _)| stats)
}

/// What [`moe_ep_fwd_train`] keeps of a layer's forward for [`moe_ep_bwd`]: how many rows went to and came from each
/// rank, and on an expert rank that received rows, the local experts' layout, the permutation between received and
/// expert order, and the activations of the received rows (their inputs, projections and hidden values). The token
/// side's state (routing, compacted expert outputs) stays in the layer's [`GroupedExpertScratch`], which must not be
/// reused before the backward either.
pub struct EpSaved {
    sent_rows: Vec<u64>,
    received_rows: Vec<u64>,
    local: Option<EpLocal>,
}

/// The expert side of [`EpSaved`], over the `rows` received rows of `experts` local experts.
struct EpLocal {
    experts: u32,
    rows: u32,
    row_count: DeviceBuffer,
    row_start: DeviceBuffer,
    tile_start: DeviceBuffer,
    /// Expert order to received order (`fwd[i]` is the received row at expert-ordered row `i`), and back.
    fwd: DeviceBuffer,
    inv: DeviceBuffer,
    x_e: DeviceBuffer,
    gate_pre: DeviceBuffer,
    up: DeviceBuffer,
    h: DeviceBuffer,
}

/// [`moe_ep_fwd`] for training: the same forward (the same output, bit for bit), keeping what [`moe_ep_bwd`] reads.
#[allow(clippy::too_many_arguments)]
pub fn moe_ep_fwd_train(
    g: &Gpu,
    ids: &GroupedExpertFwdIds,
    ep: &EpIds,
    glu: (&GluSpec, &GluIds),
    group: ExpertGroup,
    shape: &MoeShape,
    x: &DeviceBuffer,
    gate: &DeviceBuffer,
    banks: LocalBanks,
    scratch: &GroupedExpertScratch,
    options: EpOptions,
    out: &DeviceBuffer,
) -> Result<(EpStats, EpSaved), String> {
    ep_fwd(g, ids, ep, glu, group, shape, x, gate, banks, scratch, options, out, true).map(|(stats, saved)| (stats, saved.expect("kept")))
}

/// The checks every expert-parallel call makes before it moves anything: `Err` names what does not fit.
fn check_layer(what: &str, group: &ExpertGroup, shape: &MoeShape, spec: &GluSpec, payload: EpPayload, scratch: &GroupedExpertScratch, up: bool) -> Result<(), String> {
    let (d, e, rows, top_k) = (shape.d_model, shape.n_experts, shape.rows, shape.top_k);
    let (ranks, me) = (group.ranks(), group.rank);
    if me >= ranks {
        return Err(format!("{what}: rank {me} of an expert group of {ranks}"));
    }
    if !(e as usize).is_multiple_of(ranks) {
        return Err(format!("{what}: {e} experts do not split evenly over {ranks} ranks"));
    }
    if payload == EpPayload::Bf16 && !d.is_multiple_of(8) {
        return Err(format!("{what}: a bf16 payload needs d_model to be a multiple of 8 so every slice is whole 16-byte groups; d_model is {d}"));
    }
    if scratch.n_experts != e || scratch.cap < rows * top_k || scratch.fused != spec.is_fused() {
        return Err(format!(
            "{what}: the scratch was built for {} experts, {} routed rows and a {} layout; the layer has {e} experts, {} routed rows and a {} layout",
            scratch.n_experts,
            scratch.cap,
            if scratch.fused { "fused" } else { "separate" },
            rows * top_k,
            if spec.is_fused() { "fused" } else { "separate" }
        ));
    }
    if up == spec.is_fused() {
        return Err(format!("{what}: the up bank must be present exactly for the separate gate/up layout"));
    }
    Ok(())
}

/// The exchange splits (element offset and count per rank) of rows `d` values wide, `rows[j]` of them for rank `j`.
fn row_splits(rows: &[u64], d: u32) -> Vec<(u64, u64)> {
    let mut at = 0;
    rows.iter()
        .map(|&n| {
            let s = (at * d as u64, n * d as u64);
            at += n;
            s
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn ep_fwd(
    g: &Gpu,
    ids: &GroupedExpertFwdIds,
    ep: &EpIds,
    glu: (&GluSpec, &GluIds),
    group: ExpertGroup,
    shape: &MoeShape,
    x: &DeviceBuffer,
    gate: &DeviceBuffer,
    banks: LocalBanks,
    scratch: &GroupedExpertScratch,
    options: EpOptions,
    out: &DeviceBuffer,
    keep: bool,
) -> Result<(EpStats, Option<EpSaved>), String> {
    let (d, ff, e, rows, top_k) = (shape.d_model, shape.moe_ff, shape.n_experts, shape.rows, shape.top_k);
    let (spec, glu_ids) = glu;
    let ranks = group.ranks();
    let me = group.rank;
    let coll = group.collective;
    check_layer("moe_ep_fwd", &group, shape, spec, options.payload, scratch, banks.up.is_some())?;
    let el = e / ranks as u32;
    let (dtype, row_words) = match options.payload {
        EpPayload::F32 => (CollectiveDtype::F32, d),
        EpPayload::Bf16 => (CollectiveDtype::Bf16, d / 2),
    };
    let fail = |what: &str, err: crate::collective::CollectiveError| format!("moe_ep_fwd: {what}: {err}");
    let mut clock = Phases::new(options.timed);

    // 1. Route: counts, permutation and the token rows in expert (= destination) order.
    let compacted = rows * top_k;
    let mut steps = Vec::new();
    if rows > 0 {
        grouped_route(g, ids, shape, x, gate, scratch, &mut steps);
    }
    let packed_x = (options.payload == EpPayload::Bf16).then(|| {
        let buf = g.storage((compacted as u64 * row_words as u64).max(1));
        steps.push(pack_bf16(g, ep, &scratch.x_compact, &buf, compacted * d));
        buf
    });
    // A rank without tokens routes nothing: it sends zero counts and still serves its experts.
    let clears: Vec<&DeviceBuffer> = if rows > 0 { Vec::new() } else { vec![&scratch.row_count] };
    g.submit(&clears, &steps);
    let send_x = packed_x.as_ref().unwrap_or(&scratch.x_compact);
    clock.mark(g, coll, me, send_x, |p, t| p.route = t)?;

    // 2.-3. The per-expert counts: E / P to each rank, read on the host (the layer's one host read).
    let recv_counts = g.storage(e as u64);
    let count_splits: Vec<(u64, u64)> = (0..ranks as u64).map(|j| (j * el as u64, el as u64)).collect();
    all_to_all_v_buffers(coll, me, g, &scratch.row_count, &count_splits, &recv_counts, &count_splits, CollectiveDtype::F32).map_err(|e| fail("count exchange", e))?;
    pollster::block_on(coll.settle_device(me, g)).map_err(|e| fail("count exchange", e))?;
    let words = |buf: &DeviceBuffer| -> Vec<u64> { g.read(buf, e as usize).into_iter().map(|v| v.to_bits() as u64).collect() };
    let per_rank = |counts: Vec<u64>| -> Vec<u64> { counts.chunks(el as usize).map(|c| c.iter().sum()).collect() };
    let sent_rows = per_rank(words(&scratch.row_count));
    let received_rows = per_rank(words(&recv_counts));
    let (send_splits, recv_splits) = (row_splits(&sent_rows, d), row_splits(&received_rows, d));
    let sent: u64 = sent_rows.iter().sum();
    let r: u64 = received_rows.iter().sum();
    if sent > compacted as u64 {
        return Err(format!("moe_ep_fwd: the routing selected {sent} rows, more than rows * top_k = {compacted}"));
    }
    clock.mark(g, coll, me, &recv_counts, |p, t| p.counts = t)?;

    // 4. The token rows to the ranks holding their experts.
    let recv_x = g.storage((r * row_words as u64).max(1));
    all_to_all_v_buffers(coll, me, g, send_x, &send_splits, &recv_x, &recv_splits, dtype).map_err(|e| fail("token exchange", e))?;
    clock.mark(g, coll, me, &recv_x, |p, t| p.dispatch = t)?;

    // 5.-6. The local experts over the received rows, regrouped by expert and back.
    let y_recv = g.storage((r * row_words as u64).max(1));
    let mut local = None;
    if r > 0 {
        let r = r as u32;
        let mut steps = Vec::new();
        let x_r = match options.payload {
            EpPayload::F32 => None,
            EpPayload::Bf16 => {
                let buf = g.storage(r as u64 * d as u64);
                steps.push(unpack_bf16(g, ep, &recv_x, &buf, r * d));
                Some(buf)
            }
        };
        let x_r = x_r.as_ref().unwrap_or(&recv_x);
        let (row_count, row_start, tile_start) = (g.storage(el as u64), g.storage(el as u64), g.storage(el as u64));
        let (fwd, inv) = (g.storage(r as u64), g.storage(r as u64));
        steps.push(g.step(ep.offsets, &[&recv_counts, &row_count, &row_start, &tile_start], &[ranks as u32, el, GROUP_GEMM_BM], el));
        steps.push(g.step(ep.regroup, &[&recv_counts, &row_start, &row_count, &fwd, &inv], &[ranks as u32, el, r], r));
        let x_e = g.storage(r as u64 * d as u64);
        steps.push(g.step(ids.gather, &[&fwd, x_r, &x_e], &[d, r], r * d));
        let gate_rows = if spec.is_fused() { 2 * ff } else { ff };
        let work_up = g.storage(if spec.is_fused() { 1 } else { r as u64 * ff as u64 });
        let (gate_pre, h) = (g.storage(r as u64 * gate_rows as u64), g.storage(r as u64 * ff as u64));
        let work = GroupWork { gate_pre: &gate_pre, up: &work_up, h: &h, fused: spec.is_fused() };
        let layout = GroupLayout { row_start: &row_start, row_count: &row_count, tile_start: &tile_start, experts: el, rows: r };
        let y_e = g.storage(r as u64 * d as u64);
        grouped_experts(g, ids, GroupedAct::Glu(spec, glu_ids), (d, ff), &layout, &x_e, &work, (banks.gate_up, banks.up, banks.down), None, &y_e, &mut steps);
        match options.payload {
            EpPayload::F32 => steps.push(g.step(ids.gather, &[&inv, &y_e, &y_recv], &[d, r], r * d)),
            EpPayload::Bf16 => {
                // The unpacked rows are no longer read: they hold the outputs in received order before they are packed.
                steps.push(g.step(ids.gather, &[&inv, &y_e, x_r], &[d, r], r * d));
                steps.push(pack_bf16(g, ep, x_r, &y_recv, r * d));
            }
        }
        g.submit(&[], &steps);
        if keep {
            local = Some(EpLocal { experts: el, rows: r, row_count, row_start, tile_start, fwd, inv, x_e, gate_pre, up: work_up, h });
        }
    }
    clock.mark(g, coll, me, &y_recv, |p, t| p.experts = t)?;

    // 6.-7. The outputs back to their tokens' ranks, at the positions the routing gave them, and the weighted combine.
    let packed_back = (options.payload == EpPayload::Bf16).then(|| g.storage((compacted as u64 * row_words as u64).max(1)));
    all_to_all_v_buffers(coll, me, g, &y_recv, &recv_splits, packed_back.as_ref().unwrap_or(&scratch.expert_out), &send_splits, dtype).map_err(|e| fail("output exchange", e))?;
    let mut steps = Vec::new();
    if let Some(back) = &packed_back {
        steps.push(unpack_bf16(g, ep, back, &scratch.expert_out, sent as u32 * d));
    }
    if rows > 0 {
        steps.push(grouped_combine(g, ids, shape, gate, scratch, &scratch.expert_out, out));
    }
    g.submit(&[], &steps);
    pollster::block_on(coll.settle_device(me, g)).map_err(|e| fail("output exchange", e))?;
    clock.mark(g, coll, me, out, |p, t| p.combine = t)?;
    let saved = keep.then(|| EpSaved { sent_rows: sent_rows.clone(), received_rows: received_rows.clone(), local });
    Ok((EpStats { sent_rows, received_rows, phases: clock.done() }, saved))
}

/// The backward of one expert-parallel MoE layer (module documentation): every rank of the group calls it after
/// [`moe_ep_fwd_train`], with that forward's `shape`, `gate`, `banks`, `scratch` and `saved` (the scratch untouched
/// since), and `d_out`, the gradient of its `out`. Then, as [`super::expert_bwd_grouped_glu`] does on one device,
///
/// - `d_x` (`[rows, d_model]`) receives this rank's tokens' input gradient through the experts, written or added
///   (`accumulate`);
/// - `d_gate`, when given, is written whole with the routing weights' gradient (`[rows, n_experts]`);
/// - each bank of `grads` given (this rank's shard of it, the layout of `banks`) has the local experts' weight
///   gradients, over every rank's rows routed to them, added into it.
///
/// `ids` supplies the gather (`embed`) the regroup uses; `sb` is [`GroupedExpertBwdScratch::new_for`] the layer's
/// shape and spec. Blocks until the layer's backward is done on this rank.
#[allow(clippy::too_many_arguments)]
pub fn moe_ep_bwd(
    g: &Gpu,
    ids: &GroupedExpertFwdIds,
    bwd: &GroupedExpertBwdIds,
    ep: &EpIds,
    glu: (&GluSpec, &GluIds),
    group: ExpertGroup,
    shape: &MoeShape,
    gate: &DeviceBuffer,
    d_out: &DeviceBuffer,
    banks: LocalBanks,
    grads: &GroupedBankGrads,
    scratch: &GroupedExpertScratch,
    saved: &EpSaved,
    sb: &GroupedExpertBwdScratch,
    options: EpOptions,
    d_gate: Option<&DeviceBuffer>,
    d_x: &DeviceBuffer,
    accumulate: bool,
) -> Result<EpStats, String> {
    let (d, ff, e, rows, top_k) = (shape.d_model, shape.moe_ff, shape.n_experts, shape.rows, shape.top_k);
    let (spec, glu_ids) = glu;
    let (ranks, me, coll) = (group.ranks(), group.rank, group.collective);
    check_layer("moe_ep_bwd", &group, shape, spec, options.payload, scratch, banks.up.is_some())?;
    if sb.fused != spec.is_fused() || sb.cap < rows * top_k {
        return Err(format!("moe_ep_bwd: the backward scratch holds {} routed rows of a {} layout; the layer has {} routed rows", sb.cap, if sb.fused { "fused" } else { "separate" }, rows * top_k));
    }
    if saved.sent_rows.len() != ranks || saved.received_rows.len() != ranks {
        return Err(format!("moe_ep_bwd: the saved forward ran over {} ranks, the group has {ranks}", saved.sent_rows.len()));
    }
    if grads.up.is_some() && spec.is_fused() {
        return Err("moe_ep_bwd: a fused layout has no separate up bank to take a gradient".to_string());
    }
    let el = e / ranks as u32;
    let (dtype, row_words) = match options.payload {
        EpPayload::F32 => (CollectiveDtype::F32, d),
        EpPayload::Bf16 => (CollectiveDtype::Bf16, d / 2),
    };
    let fail = |what: &str, err: crate::collective::CollectiveError| format!("moe_ep_bwd: {what}: {err}");
    let mut clock = Phases::new(options.timed);
    let (send_splits, recv_splits) = (row_splits(&saved.sent_rows, d), row_splits(&saved.received_rows, d));
    let sent: u64 = saved.sent_rows.iter().sum();
    let r: u64 = saved.received_rows.iter().sum();
    let compacted = rows * top_k;

    // 1. The combine's backward on the token rank: the routing weights' gradient and each routed row's output
    // gradient, at its compacted position (destination-rank order).
    let mut steps = Vec::new();
    if rows > 0 {
        if let Some(d_gate) = d_gate {
            steps.push(g.step(bwd.dgate, &[&scratch.top_ids, &scratch.pos_for_slot, &scratch.expert_out, d_out, d_gate], &[rows, d, e, top_k], rows * e));
        }
        steps.push(grouped_dexp(g, bwd, shape, gate, &scratch.top_ids, &scratch.pos_for_slot, d_out, &sb.d_expert_out));
    }
    let packed_dy = (options.payload == EpPayload::Bf16).then(|| {
        let buf = g.storage((compacted as u64 * row_words as u64).max(1));
        steps.push(pack_bf16(g, ep, &sb.d_expert_out, &buf, compacted * d));
        buf
    });
    g.submit(&[], &steps);
    let send_dy = packed_dy.as_ref().unwrap_or(&sb.d_expert_out);
    clock.mark(g, coll, me, send_dy, |p, t| p.route = t)?;

    // 2. The output gradient rows to the ranks holding their experts, the way the tokens went.
    let recv_dy = g.storage((r * row_words as u64).max(1));
    all_to_all_v_buffers(coll, me, g, send_dy, &send_splits, &recv_dy, &recv_splits, dtype).map_err(|e| fail("output-gradient exchange", e))?;
    clock.mark(g, coll, me, &recv_dy, |p, t| p.dispatch = t)?;

    // 3. The local experts' backward over the received rows, in expert order and back.
    let dx_recv = g.storage((r * row_words as u64).max(1));
    if r > 0 {
        let local = saved.local.as_ref().ok_or("moe_ep_bwd: the forward was not run with moe_ep_fwd_train, or received other rows")?;
        if local.rows as u64 != r || local.experts != el {
            return Err(format!("moe_ep_bwd: the saved forward received {} rows for {} experts; the exchange delivers {r} for {el}", local.rows, local.experts));
        }
        let r = r as u32;
        let mut steps = Vec::new();
        let dy_r = match options.payload {
            EpPayload::F32 => None,
            EpPayload::Bf16 => {
                let buf = g.storage(r as u64 * d as u64);
                steps.push(unpack_bf16(g, ep, &recv_dy, &buf, r * d));
                Some(buf)
            }
        };
        let dy_r = dy_r.as_ref().unwrap_or(&recv_dy);
        let dy_e = g.storage(r as u64 * d as u64);
        steps.push(g.step(ids.gather, &[&local.fwd, dy_r, &dy_e], &[d, r], r * d));
        let gate_rows = if spec.is_fused() { 2 * ff } else { ff };
        let (d_h, d_gate_up) = (g.storage(r as u64 * ff as u64), g.storage(r as u64 * gate_rows as u64));
        let d_up = g.storage(if spec.is_fused() { 1 } else { r as u64 * ff as u64 });
        let dx_e = g.storage(r as u64 * d as u64);
        let layout = GroupLayout { row_start: &local.row_start, row_count: &local.row_count, tile_start: &local.tile_start, experts: el, rows: r };
        let work = GroupWork { gate_pre: &local.gate_pre, up: &local.up, h: &local.h, fused: spec.is_fused() };
        let work_bwd = GroupBwdWork { d_h: &d_h, d_gate_up: &d_gate_up, d_up: &d_up };
        grouped_experts_bwd(g, bwd, (spec, glu_ids), (d, ff), &layout, &local.x_e, &work, (banks.gate_up, banks.up, banks.down), grads, &dy_e, &work_bwd, &dx_e, &mut steps);
        match options.payload {
            EpPayload::F32 => steps.push(g.step(ids.gather, &[&local.inv, &dx_e, &dx_recv], &[d, r], r * d)),
            EpPayload::Bf16 => {
                // dy_e is no longer read: it holds the input gradients in received order before they are packed.
                steps.push(g.step(ids.gather, &[&local.inv, &dx_e, &dy_e], &[d, r], r * d));
                steps.push(pack_bf16(g, ep, &dy_e, &dx_recv, r * d));
            }
        }
        g.submit(&[], &steps);
    }
    clock.mark(g, coll, me, &dx_recv, |p, t| p.experts = t)?;

    // 4. The input gradient rows back to their tokens' ranks, at the positions the routing gave them, and each token's
    // sum over its top-k rows.
    let packed_back = (options.payload == EpPayload::Bf16).then(|| g.storage((compacted as u64 * row_words as u64).max(1)));
    all_to_all_v_buffers(coll, me, g, &dx_recv, &recv_splits, packed_back.as_ref().unwrap_or(&sb.d_x_compact), &send_splits, dtype).map_err(|e| fail("input-gradient exchange", e))?;
    let mut steps = Vec::new();
    if let Some(back) = &packed_back {
        steps.push(unpack_bf16(g, ep, back, &sb.d_x_compact, sent as u32 * d));
    }
    if rows > 0 {
        steps.push(grouped_dx_sum(g, bwd, shape, &scratch.top_ids, &scratch.pos_for_slot, &sb.d_x_compact, d_x, accumulate));
    }
    g.submit(&[], &steps);
    pollster::block_on(coll.settle_device(me, g)).map_err(|e| fail("input-gradient exchange", e))?;
    clock.mark(g, coll, me, d_x, |p, t| p.combine = t)?;
    Ok(EpStats { sent_rows: saved.sent_rows.clone(), received_rows: saved.received_rows.clone(), phases: clock.done() })
}

fn pack_bf16(g: &Gpu, ep: &EpIds, x: &DeviceBuffer, out: &DeviceBuffer, total: u32) -> Step {
    g.step(ep.pack_bf16, &[x, out], &[total], total.div_ceil(2).max(1))
}

fn unpack_bf16(g: &Gpu, ep: &EpIds, packed: &DeviceBuffer, out: &DeviceBuffer, total: u32) -> Step {
    g.step(ep.unpack_bf16, &[packed, out], &[total], total.max(1))
}

/// [`EpOptions::timed`]'s clock: at each mark, waits for the card and the group, then records the time since the last.
struct Phases {
    phases: Option<EpPhases>,
    last: Instant,
}

impl Phases {
    fn new(timed: bool) -> Phases {
        Phases { phases: timed.then(EpPhases::default), last: Instant::now() }
    }

    fn mark(&mut self, g: &Gpu, coll: &dyn Collective, rank: usize, written: &DeviceBuffer, set: impl FnOnce(&mut EpPhases, Duration)) -> Result<(), String> {
        let Some(phases) = &mut self.phases else { return Ok(()) };
        pollster::block_on(coll.settle_device(rank, g)).map_err(|e| format!("moe_ep_fwd: {e}"))?;
        // A one-word read waits for every submitted dispatch that wrote the buffer.
        let _ = g.read(written, 1);
        let now = Instant::now();
        set(phases, now - self.last);
        self.last = now;
        Ok(())
    }

    fn done(self) -> Option<EpPhases> {
        self.phases
    }
}
