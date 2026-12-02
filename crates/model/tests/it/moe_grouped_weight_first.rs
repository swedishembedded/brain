// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: the grouped expert forward with the routing weight before the down projection
//! (`model::moe::expert_fwd_grouped_weighted`, `RouteWeight::BeforeDown`) computes what the per-expert weight-first path
//! (`model::glu::expert_fwd_glu_weight_first`, experts summed in ascending order) computes, with and without the
//! activation fake-quant before the down projection, under DeepSeek V4's clamped SwiGLU over separate gate and up
//! projections. The two run the same products in another summation order: without the fake-quant they agree to f32
//! rounding (`1e-5` of the output's scale); with it a quantiser input that lands on a rounding boundary may take the
//! other code, which moves an output by at most a few quantisation steps of one term (`1e-2` of the scale), and the
//! outputs still agree to cosine `1 - 1e-5`. `RouteWeight::AfterDown` is the plain grouped forward, bit for bit.

use data::rng::Lcg;
use gpu_core::Gpu;
use model::act_quant::FakeQuant;
use model::glu::{expert_fwd_glu_weight_first, GatedAct, GluIds, GluLayout, GluScratch, GluSpec, GluWeights};
use model::moe::{expert_fwd_grouped_banks, expert_fwd_grouped_weighted, GroupedBank, GroupedExpertFwdIds, GroupedExpertScratch, MoeIds, MoeShape, RouteWeight};

fn pipes() -> &'static [(&'static str, &'static str)] {
    static LIST: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        let mut v = vec![
            ("matmul_reg3_grouped", kernels::MATMUL_REG3_GROUPED),
            ("silu_mul", kernels::SILU_MUL),
            ("router_topk_compact", kernels::ROUTER_TOPK_COMPACT),
            ("moe_group_counts", kernels::MOE_GROUP_COUNTS),
            ("moe_group_perm_emit", kernels::MOE_GROUP_PERM_EMIT),
            ("moe_group_combine", kernels::MOE_GROUP_COMBINE),
            ("scan_block", kernels::SCAN_BLOCK),
            ("scan_add", kernels::SCAN_ADD),
            ("embed", kernels::EMBED),
            ("glu_act", kernels::GLU_ACT),
            ("glu_act_bwd", kernels::GLU_ACT_BWD),
            ("moe_linear_gated", kernels::MOE_LINEAR_GATED),
            ("scale_add", kernels::SCALE_ADD),
            ("add_inplace", kernels::ADD_INPLACE),
            ("router_gate_sigmoid", kernels::ROUTER_GATE_SIGMOID),
            model::act_quant::KERNELS[0],
        ];
        v.extend_from_slice(model::moe::ROUTE_WEIGHT_KERNELS);
        v
    })
}

fn k(g: &Gpu, name: &str) -> usize {
    g.kernel_index(name).unwrap_or_else(|| panic!("kernel '{name}' not registered"))
}

const SPEC: GluSpec = GluSpec { act: GatedAct::Clamped { limit: 10.0 }, layout: GluLayout::Separate };

#[brain_testutil::test]
fn the_grouped_forward_weighting_before_the_down_projection_is_the_per_expert_weight_first_path() {
    let g = gpu_core::testgpu::dev(pipes());
    let shape = MoeShape { rows: 70, d_model: 128, moe_ff: 96, n_experts: 6, top_k: 3 };
    let MoeShape { rows, d_model: d, moe_ff: ff, n_experts: e, top_k } = shape;
    let (r, du, fu, eu) = (rows as usize, d as usize, ff as usize, e as usize);
    let mut rng = Lcg::random();
    let x = rng.vec_scaled(r * du, 1.0);
    let mut gate = vec![0f32; r * eu];
    for row in 0..r {
        let mut picked = Vec::new();
        while picked.len() < top_k as usize {
            let c = (rng.next_u32() as usize) % eu;
            if !picked.contains(&c) {
                picked.push(c);
            }
        }
        for c in picked {
            gate[row * eu + c] = 0.2 + 0.8 * rng.unit();
        }
    }
    let (w1, w3, w2) = (rng.vec_scaled(eu * fu * du, 0.2), rng.vec_scaled(eu * fu * du, 0.2), rng.vec_scaled(eu * du * fu, 0.2));
    let (xb, gb) = (g.storage_init("x", &x), g.storage_init("gate", &gate));
    let (w1b, w3b, w2b) = (g.storage_init("w1", &w1), g.storage_init("w3", &w3), g.storage_init("w2", &w2));
    let ids = GroupedExpertFwdIds {
        router_topk_compact: k(&g, "router_topk_compact"),
        group_counts: k(&g, "moe_group_counts"),
        scan_block: k(&g, "scan_block"),
        scan_add: k(&g, "scan_add"),
        perm_emit: k(&g, "moe_group_perm_emit"),
        gather: k(&g, "embed"),
        gemm_grouped: k(&g, "matmul_reg3_grouped"),
        silu_mul: k(&g, "silu_mul"),
        combine: k(&g, "moe_group_combine"),
    };
    let glu = GluIds { act: k(&g, "glu_act"), act_bwd: k(&g, "glu_act_bwd") };
    let moe = MoeIds { router_gate: k(&g, "router_gate_sigmoid"), linear_gated: k(&g, "moe_linear_gated"), silu_mul: k(&g, "silu_mul"), scale_add: k(&g, "scale_add") };
    let add = k(&g, "add_inplace");
    let scratch = GroupedExpertScratch::new_for(&g, &shape, &SPEC);
    for quant in [None, Some(FakeQuant::DEEPSEEK_E4M3)] {
        // the per-expert path, experts in ascending order
        let want_b = g.storage((r * du) as u64);
        let (gu, up, h, hw, eo) = (g.storage((r * fu) as u64), g.storage((r * fu) as u64), g.storage((r * fu) as u64), g.storage((r * fu) as u64), g.storage((r * du) as u64));
        let sc = GluScratch { gate_up: &gu, up: Some(&up), h: &h, expert_out: &eo };
        for ex in 0..e {
            let gw = GluWeights { gate_w: &w1b, up_w: Some(&w3b), down_w: &w2b, gate_off: ex * ff * d, down_off: ex * d * ff };
            g.submit(&[], &expert_fwd_glu_weight_first(&g, &moe, add, &glu, &SPEC, &shape, &xb, &gb, &gw, &sc, &hw, &want_b, ex, ex > 0, quant));
        }
        let want = g.read(&want_b, r * du);
        let got_b = g.storage((r * du) as u64);
        let steps = expert_fwd_grouped_weighted(&g, &ids, (&SPEC, &glu), &shape, &xb, &gb, (GroupedBank::F32(&w1b), Some(GroupedBank::F32(&w3b)), GroupedBank::F32(&w2b)), &scratch, RouteWeight::BeforeDown { quant }, &got_b).unwrap();
        g.submit(&[], &steps);
        let got = g.read(&got_b, r * du);
        let scale = want.iter().fold(1f32, |m, v| m.max(v.abs()));
        let worst = got.iter().zip(&want).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale;
        let dot: f64 = got.iter().zip(&want).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
        let norm = |v: &[f32]| v.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (norm(&got) * norm(&want));
        println!("weight first, quant {quant:?}: worst {worst:.3e} of the scale, cosine {cos:.9}");
        let bound = if quant.is_some() { 1e-2 } else { 1e-5 };
        assert!(worst <= bound && cos >= 1.0 - 1e-5, "quant {quant:?}: grouped weight-first differs from the per-expert path by {worst:.3e} (cosine {cos})");
    }
    // AfterDown is the plain grouped forward
    let (a, b) = (g.storage((r * du) as u64), g.storage((r * du) as u64));
    g.submit(&[], &expert_fwd_grouped_banks(&g, &ids, (&SPEC, &glu), &shape, &xb, &gb, (GroupedBank::F32(&w1b), Some(GroupedBank::F32(&w3b)), GroupedBank::F32(&w2b)), &scratch, &a));
    g.submit(&[], &expert_fwd_grouped_weighted(&g, &ids, (&SPEC, &glu), &shape, &xb, &gb, (GroupedBank::F32(&w1b), Some(GroupedBank::F32(&w3b)), GroupedBank::F32(&w2b)), &scratch, RouteWeight::AfterDown, &b).unwrap());
    let (a, b) = (g.read(&a, r * du), g.read(&b, r * du));
    assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "RouteWeight::AfterDown is the plain grouped forward");
}
