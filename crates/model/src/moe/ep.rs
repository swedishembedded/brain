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
//! the exchange starts on a 16-byte boundary exactly when `d_model` is a multiple of 8 (NCCL moves a bf16 chunk at
//! half speed otherwise, `.agents/knowledge/625-...`). [`moe_ep_fwd`] refuses a bf16 payload for any other width
//! rather than pad.
//!
//! Forward only. The backward is the same exchange in reverse (the output gradient rows go out the way the outputs
//! came back, the input gradient rows return the way the tokens went) around the grouped backward, which does not
//! exist on one device yet either.

use std::time::{Duration, Instant};

use gpu_core::{CollectiveDtype, DeviceBuffer, Gpu, Step};

use super::{grouped_combine, grouped_experts, grouped_route, GroupLayout, GroupWork, GroupedAct, GroupedExpertFwdIds, GroupedExpertScratch, MoeShape, GROUP_GEMM_BM};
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
    /// exchange and the weighted combine).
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
/// [`super::expert_fwd_grouped_glu`] reads for all of them.
#[derive(Clone, Copy)]
pub struct LocalBanks<'a> {
    pub gate_up: &'a DeviceBuffer,
    pub up: Option<&'a DeviceBuffer>,
    pub down: &'a DeviceBuffer,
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
    let (d, ff, e, rows, top_k) = (shape.d_model, shape.moe_ff, shape.n_experts, shape.rows, shape.top_k);
    let (spec, glu_ids) = glu;
    let ranks = group.ranks();
    let me = group.rank;
    let coll = group.collective;
    if me >= ranks {
        return Err(format!("moe_ep_fwd: rank {me} of an expert group of {ranks}"));
    }
    if !(e as usize).is_multiple_of(ranks) {
        return Err(format!("moe_ep_fwd: {e} experts do not split evenly over {ranks} ranks"));
    }
    if options.payload == EpPayload::Bf16 && !d.is_multiple_of(8) {
        return Err(format!("moe_ep_fwd: a bf16 payload needs d_model to be a multiple of 8 so every slice is whole 16-byte groups; d_model is {d}"));
    }
    if scratch.n_experts != e || scratch.cap < rows * top_k || scratch.fused != spec.is_fused() {
        return Err(format!(
            "moe_ep_fwd: the scratch was built for {} experts, {} routed rows and a {} layout; the layer has {e} experts, {} routed rows and a {} layout",
            scratch.n_experts,
            scratch.cap,
            if scratch.fused { "fused" } else { "separate" },
            rows * top_k,
            if spec.is_fused() { "fused" } else { "separate" }
        ));
    }
    if banks.up.is_some() == spec.is_fused() {
        return Err("moe_ep_fwd: the up bank must be present exactly for the separate gate/up layout".to_string());
    }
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
    let splits = |rows: &[u64]| -> Vec<(u64, u64)> {
        let mut at = 0;
        rows.iter()
            .map(|&n| {
                let s = (at * d as u64, n * d as u64);
                at += n;
                s
            })
            .collect()
    };
    let (send_splits, recv_splits) = (splits(&sent_rows), splits(&received_rows));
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
        grouped_experts(g, ids, GroupedAct::Glu(spec, glu_ids), (d, ff), &layout, &x_e, &work, (banks.gate_up, banks.up, banks.down), &y_e, &mut steps);
        match options.payload {
            EpPayload::F32 => steps.push(g.step(ids.gather, &[&inv, &y_e, &y_recv], &[d, r], r * d)),
            EpPayload::Bf16 => {
                // x_e is no longer read: it holds the outputs in received order before they are packed.
                steps.push(g.step(ids.gather, &[&inv, &y_e, &x_e], &[d, r], r * d));
                steps.push(pack_bf16(g, ep, &x_e, &y_recv, r * d));
            }
        }
        g.submit(&[], &steps);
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
    Ok(EpStats { sent_rows, received_rows, phases: clock.done() })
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
