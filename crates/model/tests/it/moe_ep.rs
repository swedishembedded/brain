// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Expert parallelism (`model::moe::ep::moe_ep_fwd`) against the one-device grouped MoE forward
//! (`model::moe::expert_fwd_grouped_glu` holding every expert).
//!
//! The ranks here are threads of this process over in-process collectives (`LocalGroups`, host all-to-all), all on
//! the test device; `nccl_job.rs` runs the same cases as separate processes on separate cards over NCCL with the
//! fixtures below. Every rank has its own ragged number of tokens (one rank none at all), its own random routing, and
//! two experts no token selects, so a rank whose whole shard idles is exercised too.
//!
//! What is exact and why: with an fp32 payload every expert output row is the same grouped GEMM over the same input
//! row and the same weights as on one device, and the combine is the same kernel over the same values in the same
//! order, so the EP output equals the one-device output bit for bit. A bf16 payload rounds each token row and each
//! expert output once; its exact reference is the same operation over a one-rank group (the same two roundings, no
//! distribution), and against the fp32 one-device output it is held to a tolerance derived from those roundings.

use std::sync::Arc;

use data::rng::Lcg;
use gpu_core::{DeviceBuffer, Gpu};
use model::collective::{Collective, HostCollective};
use model::glu::{GatedAct, GluIds, GluLayout, GluSpec};
use model::moe::ep::{local_experts, moe_ep_fwd, EpIds, EpOptions, EpPayload, EpStats, ExpertGroup, LocalBanks};
use model::moe::{expert_fwd_grouped_glu, router_fwd, GroupedExpertFwdIds, GroupedExpertScratch, MoeIds, MoeShape};
use model::{Grid, LocalGroups};

/// Every kernel the one-device and the expert-parallel forward dispatch.
pub(crate) const PIPES: &[(&str, &str)] = &[
    ("matmul_reg3_grouped", kernels::MATMUL_REG3_GROUPED),
    ("silu_mul", kernels::SILU_MUL),
    ("router_gate", kernels::ROUTER_GATE),
    ("router_topk_compact", kernels::ROUTER_TOPK_COMPACT),
    ("moe_group_counts", kernels::MOE_GROUP_COUNTS),
    ("moe_group_perm_emit", kernels::MOE_GROUP_PERM_EMIT),
    ("moe_group_combine", kernels::MOE_GROUP_COMBINE),
    ("scan_block", kernels::SCAN_BLOCK),
    ("scan_add", kernels::SCAN_ADD),
    ("embed", kernels::EMBED),
    ("glu_act", kernels::GLU_ACT),
    ("moe_ep_offsets", kernels::MOE_EP_OFFSETS),
    ("moe_ep_regroup", kernels::MOE_EP_REGROUP),
    ("pack_bf16", kernels::PACK_BF16),
    ("unpack_bf16", kernels::UNPACK_BF16),
];

/// One expert-parallel test case: the layer's shape and every rank's token count.
#[derive(Clone, Debug)]
pub(crate) struct Case {
    pub seed: u64,
    pub d: u32,
    pub ff: u32,
    pub experts: u32,
    pub top_k: u32,
    /// Tokens on each rank of the expert group; its length is the group size.
    pub rows: Vec<u32>,
    /// Experts no token selects (their router logit is far below every other).
    pub idle: Vec<u32>,
}

impl Case {
    /// The cases both suites run: `ranks` ranks, ragged token counts with one rank empty, `d_model` a multiple of 8
    /// (bf16 rows are whole 16-byte groups) but of no GEMM tile, and experts 2 and 3 idle (with 2 ranks, half of rank
    /// 0's shard; with 4, rank 1's whole shard).
    pub fn ragged(ranks: usize, seed: u64) -> Case {
        let rows = if ranks == 2 { vec![37, 130] } else { [37, 0, 130, 5][..ranks].to_vec() };
        Case { seed, d: 136, ff: 72, experts: 8, top_k: 2, rows, idle: vec![2, 3] }
    }

    pub fn ranks(&self) -> usize {
        self.rows.len()
    }

    pub fn shape(&self, rank: usize) -> MoeShape {
        MoeShape { rows: self.rows[rank], d_model: self.d, moe_ff: self.ff, n_experts: self.experts, top_k: self.top_k }
    }

    pub fn spec() -> GluSpec {
        GluSpec { act: GatedAct::Clamped { limit: 7.0 }, layout: GluLayout::Separate }
    }

    /// Rank `rank`'s tokens and router logits.
    pub fn tokens(&self, rank: usize) -> (Vec<f32>, Vec<f32>) {
        let (m, d, e) = (self.rows[rank] as usize, self.d as usize, self.experts as usize);
        let mut rng = Lcg::new(self.seed ^ (0x9e37_79b9 * (rank as u64 + 1)));
        let x = rng.vec_scaled(m * d, 1.0);
        let mut logits = rng.vec_scaled(m * e, 2.0);
        for row in logits.chunks_mut(e) {
            for &i in &self.idle {
                row[i as usize] = -30.0;
            }
        }
        (x, logits)
    }

    /// The gate, up and down banks of every expert, back to back (`[experts, ff, d]`, `[experts, ff, d]`,
    /// `[experts, d, ff]`).
    pub fn banks(&self) -> [Vec<f32>; 3] {
        let mut rng = Lcg::new(self.seed ^ 0xba4c);
        let n = (self.experts * self.ff * self.d) as usize;
        [rng.vec_scaled(n, 0.3), rng.vec_scaled(n, 0.3), rng.vec_scaled(n, 0.3)]
    }
}

pub(crate) struct Ids {
    pub moe: MoeIds,
    pub grouped: GroupedExpertFwdIds,
    pub glu: GluIds,
    pub ep: EpIds,
}

pub(crate) fn ids(g: &Gpu) -> Ids {
    let k = |name: &str| g.kernel_index(name).unwrap_or_else(|| panic!("kernel '{name}' not registered"));
    let router = k("router_gate");
    Ids {
        moe: MoeIds { router_gate: router, linear_gated: router, silu_mul: k("silu_mul"), scale_add: router },
        grouped: GroupedExpertFwdIds {
            router_topk_compact: k("router_topk_compact"),
            group_counts: k("moe_group_counts"),
            scan_block: k("scan_block"),
            scan_add: k("scan_add"),
            perm_emit: k("moe_group_perm_emit"),
            gather: k("embed"),
            gemm_grouped: k("matmul_reg3_grouped"),
            silu_mul: k("silu_mul"),
            combine: k("moe_group_combine"),
        },
        glu: GluIds { act: k("glu_act"), act_bwd: k("glu_act") },
        ep: EpIds::resolve(g).unwrap(),
    }
}

/// Rank `rank`'s tokens and routing on `g`: `(x, gate)`.
fn routed(g: &Gpu, ids: &Ids, case: &Case, rank: usize) -> (DeviceBuffer, DeviceBuffer) {
    let shape = case.shape(rank);
    let (x, logits) = case.tokens(rank);
    let (xb, lb) = (g.storage(x.len().max(1) as u64), g.storage(logits.len().max(1) as u64));
    if !x.is_empty() {
        g.write_f32(&xb, &x);
        g.write_f32(&lb, &logits);
    }
    let gate = g.storage(logits.len().max(1) as u64);
    if shape.rows > 0 {
        g.submit(&[], &[router_fwd(g, &ids.moe, &shape, &lb, &gate, true, 1.0)]);
    }
    (xb, gate)
}

/// The one-device forward over every expert for rank `rank`'s tokens.
pub(crate) fn one_device(g: &Gpu, ids: &Ids, case: &Case, rank: usize) -> Vec<f32> {
    let shape = case.shape(rank);
    if shape.rows == 0 {
        return Vec::new();
    }
    let (x, gate) = routed(g, ids, case, rank);
    let [gw, uw, dw] = case.banks().map(|b| g.storage_init("bank", &b));
    let spec = Case::spec();
    let scratch = GroupedExpertScratch::new_for(g, &shape, &spec);
    let out = g.storage((shape.rows * shape.d_model) as u64);
    let steps = expert_fwd_grouped_glu(g, &ids.grouped, (&spec, &ids.glu), &shape, &x, &gate, &gw, Some(&uw), &dw, &scratch, &out);
    g.submit(&[], &steps);
    g.read(&out, (shape.rows * shape.d_model) as usize)
}

/// Rank `rank`'s side of the expert-parallel forward over `group` (rank `rank` of it holds shard `rank`) for the tokens
/// and routing of the case's rank `tokens`: its output and what it moved. A one-rank `group` holds every expert.
pub(crate) fn expert_parallel(g: &Gpu, ids: &Ids, case: &Case, group: &dyn Collective, rank: usize, tokens: usize, payload: EpPayload) -> (Vec<f32>, EpStats) {
    let shape = case.shape(tokens);
    let (x, gate) = routed(g, ids, case, tokens);
    let ranks = group.world_size();
    let mine = local_experts(case.experts, ranks, rank);
    let per = (case.ff * case.d) as usize;
    let span = mine.start as usize * per..mine.end as usize * per;
    let [gw, uw, dw] = case.banks().map(|b| g.storage_init("shard", &b[span.clone()]));
    let spec = Case::spec();
    let scratch = GroupedExpertScratch::new_for(g, &shape, &spec);
    let out = g.storage((shape.rows * shape.d_model).max(1) as u64);
    let stats = moe_ep_fwd(
        g,
        &ids.grouped,
        &ids.ep,
        (&spec, &ids.glu),
        ExpertGroup { collective: group, rank },
        &shape,
        &x,
        &gate,
        LocalBanks { gate_up: &gw, up: Some(&uw), down: &dw },
        &scratch,
        EpOptions { payload, timed: false },
        &out,
    )
    .unwrap_or_else(|e| panic!("rank {rank}: {e}"));
    (g.read(&out, (shape.rows * shape.d_model) as usize), stats)
}

/// The bound on |bf16 EP - fp32 one device| for one output value: the token row's rounding (relative 2^-9 per input,
/// carried through two projections and a Lipschitz-1-ish activation) and the expert outputs' rounding (relative 2^-9 of
/// each weighted term) stay well inside 2^-6 of the largest value of the output, the scale every term is bounded by.
pub(crate) fn bf16_tolerance(reference: &[f32]) -> f32 {
    reference.iter().fold(0f32, |m, v| m.max(v.abs())) * (1.0 / 64.0)
}

pub(crate) fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

pub(crate) fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()))
}

/// Every rank's sent counts are its peers' received counts, and every routed row went somewhere.
pub(crate) fn check_conservation(case: &Case, stats: &[EpStats]) {
    for (j, s) in stats.iter().enumerate() {
        for (i, t) in stats.iter().enumerate() {
            assert_eq!(t.sent_rows[j], s.received_rows[i], "rank {i} sent {} rows to rank {j}, which received {}", t.sent_rows[j], s.received_rows[i]);
        }
    }
    for (rank, s) in stats.iter().enumerate() {
        assert_eq!(s.sent_rows.iter().sum::<u64>(), (case.rows[rank] * case.top_k) as u64, "rank {rank}: every routed row is sent (lossless)");
    }
    // A rank whose whole shard is idle receives nothing (the ragged case over 4 ranks: rank 1).
    for (rank, s) in stats.iter().enumerate() {
        if local_experts(case.experts, case.ranks(), rank).all(|e| case.idle.contains(&e)) {
            assert_eq!(s.received_rows.iter().sum::<u64>(), 0, "rank {rank}'s experts are idle");
        }
    }
}

fn check_in_process(ranks: usize) {
    let g = gpu_core::testgpu::dev(PIPES);
    let ids = ids(&g);
    let case = Case::ragged(ranks, 0x05ee_d0e9 + ranks as u64);
    let groups = LocalGroups::new(Grid::new(1, 1, ranks).with_ep(ranks));
    for payload in [EpPayload::F32, EpPayload::Bf16] {
        let runs: Vec<(Vec<f32>, EpStats)> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..ranks)
                .map(|r| {
                    let (g, ids, case, groups) = (&g, &ids, &case, &groups);
                    s.spawn(move || {
                        let (group, at): (Arc<HostCollective>, usize) = groups.ep(r);
                        assert_eq!(at, r, "the expert group's rank is the expert shard");
                        expert_parallel(g, ids, case, &group, at, at, payload)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let stats: Vec<EpStats> = runs.iter().map(|(_, s)| s.clone()).collect();
        check_conservation(&case, &stats);
        for (rank, (got, _)) in runs.iter().enumerate() {
            let reference = one_device(&g, &ids, &case, rank);
            match payload {
                EpPayload::F32 => assert!(same_bits(got, &reference), "rank {rank}: fp32 EP differs from one device by up to {}", max_diff(got, &reference)),
                EpPayload::Bf16 => {
                    let one_rank = HostCollective::new(1);
                    let (exact, _) = expert_parallel(&g, &ids, &case, &one_rank, 0, rank, EpPayload::Bf16);
                    assert!(same_bits(got, &exact), "rank {rank}: bf16 EP over {ranks} ranks differs from one rank by up to {}", max_diff(got, &exact));
                    let tol = bf16_tolerance(&reference);
                    assert!(max_diff(got, &reference) <= tol, "rank {rank}: bf16 EP is {} from fp32, over {tol}", max_diff(got, &reference));
                }
            }
            assert!(case.rows[rank] == 0 || got.iter().any(|v| *v != 0.0), "rank {rank}: an all-zero output routes nothing");
        }
    }
}

#[test]
fn two_ranks_in_process_equal_one_device() {
    check_in_process(2);
}

#[test]
fn four_ranks_in_process_equal_one_device() {
    check_in_process(4);
}

/// The operation refuses what it cannot run rather than computing something else.
#[test]
fn a_bf16_payload_of_a_width_not_whole_16_byte_groups_is_refused() {
    let g = gpu_core::testgpu::dev(PIPES);
    let ids = ids(&g);
    let case = Case { d: 132, ..Case::ragged(2, 1) };
    let one = HostCollective::new(1);
    let shape = case.shape(0);
    let (x, gate) = routed(&g, &ids, &case, 0);
    let [gw, uw, dw] = case.banks().map(|b| g.storage_init("bank", &b));
    let spec = Case::spec();
    let scratch = GroupedExpertScratch::new_for(&g, &shape, &spec);
    let out = g.storage((shape.rows * shape.d_model) as u64);
    let run = |payload| {
        moe_ep_fwd(&g, &ids.grouped, &ids.ep, (&spec, &ids.glu), ExpertGroup { collective: &one, rank: 0 }, &shape, &x, &gate, LocalBanks { gate_up: &gw, up: Some(&uw), down: &dw }, &scratch, EpOptions { payload, timed: false }, &out)
    };
    let err = run(EpPayload::Bf16).unwrap_err();
    assert!(err.contains("multiple of 8"), "{err}");
    run(EpPayload::F32).unwrap();
}
