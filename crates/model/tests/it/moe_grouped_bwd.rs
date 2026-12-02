// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The grouped MoE backward (`model::moe::expert_bwd_grouped_glu`) against central finite differences of the grouped
//! forward (`expert_fwd_grouped_glu`), and against the per-expert compacted backward (`moe_layer_bwd_set`) where both
//! apply.
//!
//! The gradcheck differentiates the layer `loss = sum(out * w)` with respect to its token rows `x`, its routing weights
//! (the selected entries of the dense gate; an unselected entry is not a weight of the layer, and moving it off zero
//! would change the selection) and the three expert banks, entry by entry (`gradcheck::elementwise_check`: a bank is
//! shared by every row routed to an expert, so a directional check could pass a partial sum, knowledge #187). Every
//! case has `top_k < n_experts` and an expert no row selects; the clamped SwiGLU cases are drawn so pre-activations sit
//! on both sides of the limit, none within a finite-difference step of it.

use data::rng::Lcg;
use gpu_core::{DeviceBuffer, Gpu};
use gradcheck::{elementwise_check, elementwise_check_at, CheckModel, Report};
use model::glu::{GatedAct, GluBwdScratch, GluGrads, GluIds, GluLayout, GluSpec, GluWeights};
use model::moe::{
    expert_bwd_grouped_glu, expert_fwd_grouped_glu, experts_fwd_train_set, moe_layer_bwd_set, ExpertBank, ExpertSet, GroupedBankGrads, GroupedExpertBwdIds, GroupedExpertBwdScratch,
    GroupedExpertFwdIds, GroupedExpertScratch, GroupedGemm, MoeActs, MoeIds, MoeIdsBwd, MoeShape, RouterGrad,
};

/// The grouped forward and backward, and the per-expert compacted path they are compared with.
const PIPES: &[(&str, &str)] = &[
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
    ("moe_group_dgate", kernels::MOE_GROUP_DGATE),
    ("moe_group_dexp", kernels::MOE_GROUP_DEXP),
    ("moe_group_dx_sum", kernels::MOE_GROUP_DX_SUM),
    ("matmul_grouped_nn", kernels::MATMUL_GROUPED_NN),
    ("matmul_grouped_dw", kernels::MATMUL_GROUPED_DW),
    ("moe_linear_gated", kernels::MOE_LINEAR_GATED),
    ("moe_linear_gated_dx", kernels::MOE_LINEAR_GATED_DX),
    ("moe_linear_gated_dw", kernels::MOE_LINEAR_GATED_DW),
    ("scale_add", kernels::SCALE_ADD),
    ("scale_add_dexp", kernels::SCALE_ADD_DEXP),
    ("scale_add_dgate", kernels::SCALE_ADD_DGATE),
    ("moe_scatter_scaled_add", kernels::MOE_SCATTER_SCALED_ADD),
    ("rows_scatter_add", kernels::ROWS_SCATTER_ADD),
    ("matmul_reg3_grouped#tc", kernels::MATMUL_REG3_GROUPED),
    ("matmul_grouped_nn#tc", kernels::MATMUL_GROUPED_NN),
    ("matmul_grouped_dw#tc", kernels::MATMUL_GROUPED_DW),
];

fn k(g: &Gpu, name: &str) -> usize {
    g.kernel_index(name).unwrap_or_else(|| panic!("kernel '{name}' not registered"))
}

fn fwd_ids_for(g: &Gpu, arithmetic: GroupedGemm) -> GroupedExpertFwdIds {
    GroupedExpertFwdIds {
        router_topk_compact: k(g, "router_topk_compact"),
        group_counts: k(g, "moe_group_counts"),
        scan_block: k(g, "scan_block"),
        scan_add: k(g, "scan_add"),
        perm_emit: k(g, "moe_group_perm_emit"),
        gather: k(g, "embed"),
        gemm_grouped: k(g, arithmetic.forward_slot()),
        silu_mul: k(g, "silu_mul"),
        combine: k(g, "moe_group_combine"),
    }
}

fn glu_ids(g: &Gpu) -> GluIds {
    GluIds { act: k(g, "glu_act"), act_bwd: k(g, "glu_act_bwd") }
}

/// One layer: its shape, declared activation, idle experts and seed.
#[derive(Clone, Copy, Debug)]
struct Layer {
    shape: MoeShape,
    spec: GluSpec,
    /// The expert no row selects.
    idle: u32,
    seed: u64,
}

/// Host data of a [`Layer`]: token rows, a dense gate with exactly `top_k` positive weights per row (never `idle`), the
/// three banks (`[E, gate_rows, d]`, `[E, ff, d]` when separate, `[E, d, ff]`) and the loss weights.
struct Data {
    x: Vec<f32>,
    gate: Vec<f32>,
    gate_up: Vec<f32>,
    up: Option<Vec<f32>>,
    down: Vec<f32>,
    wloss: Vec<f32>,
}

impl Layer {
    fn gate_rows(&self) -> u32 {
        if self.spec.is_fused() {
            2 * self.shape.moe_ff
        } else {
            self.shape.moe_ff
        }
    }

    fn data(&self) -> Data {
        let MoeShape { rows, d_model: d, moe_ff: ff, n_experts: e, top_k } = self.shape;
        let (rows, d, ff, e) = (rows as usize, d as usize, ff as usize, e as usize);
        let mut rng = Lcg::new(self.seed);
        let x = rng.vec_scaled(rows * d, 1.0);
        let mut gate = vec![0f32; rows * e];
        let live: Vec<usize> = (0..e).filter(|&i| i != self.idle as usize).collect();
        for r in 0..rows {
            let mut picked = Vec::new();
            while picked.len() < top_k as usize {
                let c = live[(rng.next_u32() as usize) % live.len()];
                if !picked.contains(&c) {
                    picked.push(c);
                }
            }
            for c in picked {
                gate[r * e + c] = 0.2 + 0.8 * rng.unit();
            }
        }
        let gate_up = rng.vec_scaled(e * self.gate_rows() as usize * d, 0.3);
        let up = (!self.spec.is_fused()).then(|| rng.vec_scaled(e * ff * d, 0.3));
        let down = rng.vec_scaled(e * d * ff, 0.3);
        let wloss = rng.vec_scaled(rows * d, 1.0);
        Data { x, gate, gate_up, up, down, wloss }
    }

    /// Every routed (row, expert)'s gate and up pre-activations, from the host data.
    fn pre_activations(&self, data: &Data) -> Vec<(f32, f32)> {
        let MoeShape { rows, d_model: d, moe_ff: ff, n_experts: e, .. } = self.shape;
        let (rows, d, ff, e) = (rows as usize, d as usize, ff as usize, e as usize);
        let gr = self.gate_rows() as usize;
        let dot = |w: &[f32], row: usize, x: &[f32]| -> f32 { (0..d).map(|i| w[row * d + i] * x[i]).sum() };
        let mut out = Vec::new();
        for r in 0..rows {
            let x = &data.x[r * d..(r + 1) * d];
            for ex in (0..e).filter(|&ex| data.gate[r * e + ex] > 0.0) {
                let gu = &data.gate_up[ex * gr * d..(ex + 1) * gr * d];
                for j in 0..ff {
                    let (gv, uv) = match self.spec.layout {
                        GluLayout::Separate => (dot(gu, j, x), dot(&data.up.as_ref().unwrap()[ex * ff * d..(ex + 1) * ff * d], j, x)),
                        GluLayout::Concat => (dot(gu, j, x), dot(gu, ff + j, x)),
                        GluLayout::Interleaved => (dot(gu, 2 * j, x), dot(gu, 2 * j + 1, x)),
                    };
                    out.push((gv, uv));
                }
            }
        }
        out
    }
}

/// The grouped layer on the device, wired for `gradcheck::CheckModel`.
struct Grouped {
    g: Gpu,
    layer: Layer,
    fwd: GroupedExpertFwdIds,
    bwd: GroupedExpertBwdIds,
    glu: GluIds,
    x: DeviceBuffer,
    gate: DeviceBuffer,
    banks: [DeviceBuffer; 3],
    grads: [DeviceBuffer; 3],
    wloss: DeviceBuffer,
    out: DeviceBuffer,
    scratch: GroupedExpertScratch,
    sb: GroupedExpertBwdScratch,
    d_x: DeviceBuffer,
    d_gate: DeviceBuffer,
    wloss_host: Vec<f32>,
}

impl Grouped {
    fn new(g: &Gpu, layer: Layer) -> Grouped {
        Self::new_for(g, layer, GroupedGemm::Reference)
    }

    fn new_for(g: &Gpu, layer: Layer, arithmetic: GroupedGemm) -> Grouped {
        let data = layer.data();
        let MoeShape { rows, d_model: d, .. } = layer.shape;
        let up = data.up.clone().unwrap_or_else(|| vec![0.0]);
        let banks = [g.storage_init("gate_up", &data.gate_up), g.storage_init("up", &up), g.storage_init("down", &data.down)];
        let grads = [data.gate_up.len(), up.len(), data.down.len()].map(|n| g.storage(n as u64));
        Grouped {
            g: g.share(),
            layer,
            fwd: fwd_ids_for(g, arithmetic),
            bwd: GroupedExpertBwdIds::resolve_for(g, arithmetic).unwrap(),
            glu: glu_ids(g),
            x: g.storage_init("x", &data.x),
            gate: g.storage_init("gate", &data.gate),
            banks,
            grads,
            wloss: g.storage_init("wloss", &data.wloss),
            out: g.storage((rows * d) as u64),
            scratch: GroupedExpertScratch::new_for(g, &layer.shape, &layer.spec),
            sb: GroupedExpertBwdScratch::new_for(g, &layer.shape, &layer.spec),
            d_x: g.storage((rows * d) as u64),
            d_gate: g.storage((rows * layer.shape.n_experts) as u64),
            wloss_host: data.wloss,
        }
    }

    fn fused(&self) -> bool {
        self.layer.spec.is_fused()
    }

    fn up(&self) -> Option<&DeviceBuffer> {
        (!self.fused()).then_some(&self.banks[1])
    }

    fn forward(&self) -> Vec<f32> {
        let steps = expert_fwd_grouped_glu(&self.g, &self.fwd, (&self.layer.spec, &self.glu), &self.layer.shape, &self.x, &self.gate, &self.banks[0], self.up(), &self.banks[2], &self.scratch, &self.out);
        self.g.submit(&[], &steps);
        self.g.read(&self.out, self.wloss_host.len())
    }

    /// The backward from the forward just run, with the loss weights as `d_out`; `weights` false leaves the banks
    /// frozen.
    fn backward_with(&self, weights: bool) {
        let fused = self.fused();
        let grads = if weights { GroupedBankGrads { gate_up: Some(&self.grads[0]), up: (!fused).then_some(&self.grads[1]), down: Some(&self.grads[2]) } } else { GroupedBankGrads::default() };
        let steps = expert_bwd_grouped_glu(
            &self.g,
            &self.bwd,
            (&self.layer.spec, &self.glu),
            &self.layer.shape,
            &self.gate,
            &self.wloss,
            (&self.banks[0], self.up(), &self.banks[2]),
            &grads,
            &self.scratch,
            &self.sb,
            Some(&self.d_gate),
            &self.d_x,
            false,
        );
        self.g.submit(&[], &steps);
    }

    fn buffer(&self, name: &str) -> (&DeviceBuffer, &DeviceBuffer) {
        match name {
            "x" => (&self.x, &self.d_x),
            "gate" => (&self.gate, &self.d_gate),
            "gate_up" => (&self.banks[0], &self.grads[0]),
            "up" => (&self.banks[1], &self.grads[1]),
            "down" => (&self.banks[2], &self.grads[2]),
            other => panic!("no parameter {other}"),
        }
    }

    fn len(&self, name: &str) -> usize {
        let MoeShape { rows, d_model: d, moe_ff: ff, n_experts: e, .. } = self.layer.shape;
        (match name {
            "x" => rows * d,
            "gate" => rows * e,
            "gate_up" => e * self.layer.gate_rows() * d,
            "up" | "down" => e * ff * d,
            other => panic!("no parameter {other}"),
        }) as usize
    }
}

impl CheckModel for Grouped {
    fn param_names(&self) -> Vec<String> {
        let mut names = vec!["x", "gate", "gate_up", "down"];
        if !self.fused() {
            names.push("up");
        }
        names.into_iter().map(String::from).collect()
    }
    fn read_weight(&self, name: &str) -> Vec<f32> {
        self.g.read(self.buffer(name).0, self.len(name))
    }
    fn write_weight(&self, name: &str, data: &[f32]) {
        self.g.write_f32(self.buffer(name).0, data);
    }
    fn read_grad(&self, name: &str) -> Vec<f32> {
        self.g.read(self.buffer(name).1, self.len(name))
    }
    fn loss(&self) -> f32 {
        self.forward().iter().zip(&self.wloss_host).map(|(&o, &w)| o as f64 * w as f64).sum::<f64>() as f32
    }
    fn zero_grads(&self) {
        self.g.submit(&[&self.grads[0], &self.grads[1], &self.grads[2], &self.d_x, &self.d_gate], &[]);
    }
    fn backward(&self) {
        self.backward_with(true);
    }
}

/// Every parameter entry by central differences; the gate only at its selected entries.
fn gradcheck(layer: Layer) {
    let g = gpu_core::testgpu::dev(PIPES);
    let m = Grouped::new(&g, layer);
    let mut checked = 0;
    let mut worst = 0f32;
    for name in m.param_names() {
        let report: Report = if name == "gate" {
            let selected: Vec<usize> = m.read_weight("gate").iter().enumerate().filter(|(_, v)| **v > 0.0).map(|(i, _)| i).collect();
            elementwise_check_at(&m, &name, 5e-3, &selected)
        } else {
            elementwise_check(&m, &name, 5e-3)
        };
        for c in &report.checks {
            worst = worst.max(c.rel_err);
            assert!(c.rel_err < 5e-2 || c.abs_err < 1e-3, "{layer:?}: {}: analytic {} vs numeric {} (rel {:.4}, abs {:.5})", c.param, c.analytic, c.numeric, c.rel_err, c.abs_err);
        }
        checked += report.checks.len();
    }
    // The idle expert's slices of the banks get nothing; everything else gets a gradient.
    let dead = gradcheck::zero_grad_params(&m, |_| true);
    assert!(dead.is_empty(), "{layer:?}: parameters with an all-zero gradient: {dead:?}");
    let MoeShape { d_model: d, moe_ff: ff, .. } = layer.shape;
    let idle = layer.idle as usize;
    let per = (layer.gate_rows() * d) as usize;
    assert!(m.read_grad("gate_up")[idle * per..(idle + 1) * per].iter().all(|v| *v == 0.0), "the idle expert's gate/up gradient stays zero");
    assert!(m.read_grad("down")[idle * (d * ff) as usize..(idle + 1) * (d * ff) as usize].iter().all(|v| *v == 0.0), "the idle expert's down gradient stays zero");
    eprintln!("{:?}/{:?}: {checked} gradients checked, worst rel_err {worst:.5}", layer.spec.act, layer.spec.layout);
}

fn small(spec: GluSpec, seed: u64) -> Layer {
    Layer { shape: MoeShape { rows: 6, d_model: 8, moe_ff: 6, n_experts: 5, top_k: 2 }, spec, idle: 2, seed }
}

/// A clamped-SwiGLU layer whose pre-activations cross the limit on every side, none within a step of it.
fn clamped(layout: GluLayout, limit: f32, seed: u64) -> Layer {
    let spec = GluSpec { act: GatedAct::Clamped { limit }, layout };
    for s in seed..seed + 256 {
        let layer = small(spec, s);
        let pre = layer.pre_activations(&layer.data());
        let g_over = pre.iter().any(|&(gv, _)| gv > limit);
        let u_over = pre.iter().any(|&(_, uv)| uv > limit);
        let u_under = pre.iter().any(|&(_, uv)| uv < -limit);
        // a step of the check (5e-3) moves a pre-activation by at most 5e-3 * max(|x|, |w|) <= 5e-3
        let near = pre.iter().any(|&(gv, uv)| (gv - limit).abs() < 1e-2 || (uv - limit).abs() < 1e-2 || (uv + limit).abs() < 1e-2);
        if g_over && u_over && u_under && !near {
            return layer;
        }
    }
    panic!("no seed in {seed}..+256 puts the pre-activations on both sides of the limit {limit} away from it");
}

#[brain_testutil::test]
fn grouped_backward_of_swiglu_over_separate_projections_passes_the_gradcheck() {
    gradcheck(small(GluSpec::default(), 0x6b01));
}

#[brain_testutil::test]
fn grouped_backward_of_swiglu_over_an_interleaved_fused_bank_passes_the_gradcheck() {
    gradcheck(small(GluSpec { act: GatedAct::SwiGlu, layout: GluLayout::Interleaved }, 0x6b02));
}

#[brain_testutil::test]
fn grouped_backward_of_clamped_swiglu_over_separate_projections_passes_the_gradcheck() {
    gradcheck(clamped(GluLayout::Separate, 0.2, 0x6b10));
}

#[brain_testutil::test]
fn grouped_backward_of_clamped_swiglu_over_a_concat_fused_bank_passes_the_gradcheck() {
    gradcheck(clamped(GluLayout::Concat, 0.2, 0x6b20));
}

/// The per-expert compacted backward (`moe_layer_bwd_set` over `experts_fwd_train_set`) of the same layer: the input
/// gradient and the three banks' gradients.
fn per_expert(g: &Gpu, layer: &Layer, data: &Data) -> (Vec<f32>, [Vec<f32>; 3]) {
    let shape = layer.shape;
    let MoeShape { rows, d_model: d, moe_ff: ff, n_experts: e, .. } = shape;
    let fused = layer.spec.is_fused();
    let gr = layer.gate_rows();
    let up = data.up.clone().unwrap_or_else(|| vec![0.0]);
    let banks = [g.storage_init("gate_up", &data.gate_up), g.storage_init("up", &up), g.storage_init("down", &data.down)];
    let grads = [data.gate_up.len(), up.len(), data.down.len()].map(|n| g.storage(n as u64));
    let weights: Vec<GluWeights> = (0..e).map(|i| GluWeights { gate_w: &banks[0], up_w: (!fused).then_some(&banks[1]), down_w: &banks[2], gate_off: i * gr * d, down_off: i * d * ff }).collect();
    let set = ExpertSet { glu: layer.spec, bank: ExpertBank::Dense(&weights) };
    let ids = MoeIds { router_gate: k(g, "moe_linear_gated"), linear_gated: k(g, "moe_linear_gated"), silu_mul: k(g, "silu_mul"), scale_add: k(g, "scale_add") };
    let bwd = MoeIdsBwd {
        scale_add_dexp: k(g, "scale_add_dexp"),
        scale_add_dgate: k(g, "scale_add_dgate"),
        silu_da: k(g, "glu_act_bwd"),
        silu_db: k(g, "glu_act_bwd"),
        linear_dx: k(g, "moe_linear_gated_dx"),
        linear_dw: k(g, "moe_linear_gated_dw"),
        linear_gated: true,
    };
    let (x, gate) = (g.storage_init("x", &data.x), g.storage_init("gate", &data.gate));
    let acts = MoeActs::compact_for(g, &shape, &data.gate, &layer.spec);
    let acc = g.storage((rows * d) as u64);
    let steps = experts_fwd_train_set(g, &ids, &set, &shape, &x, &gate, &acts, &acc).unwrap();
    g.submit(&[&acc], &steps);
    let grads_e: Vec<GluGrads> = (0..e).map(|_| GluGrads { gate_w: Some(&grads[0]), up_w: (!fused).then_some(&grads[1]), down_w: Some(&grads[2]) }).collect();
    let (d_expert_out, d_h, d_gate_up, d_up) = (g.storage((rows * d) as u64), g.storage((rows * ff) as u64), g.storage((rows * gr) as u64), g.storage((rows * ff) as u64));
    let sb = GluBwdScratch { d_expert_out: &d_expert_out, d_h: &d_h, d_gate_up: &d_gate_up, d_up: &d_up };
    let (d_out, d_x) = (g.storage_init("d_out", &data.wloss), g.storage((rows * d) as u64));
    let steps = moe_layer_bwd_set(g, RouterGrad::Detached, &bwd, &set, &grads_e, &shape, &x, &gate, &acts, &sb, &d_out, &d_x).unwrap();
    g.submit(&[&d_x], &steps);
    let read = |b: &DeviceBuffer, n: usize| g.read(b, n);
    (read(&d_x, (rows * d) as usize), [read(&grads[0], data.gate_up.len()), read(&grads[1], up.len()), read(&grads[2], data.down.len())])
}

fn max_rel(a: &[f32], b: &[f32]) -> f32 {
    let scale = a.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

/// Over several 128-row tiles and 64-column tiles per expert, the grouped backward computes what the per-expert
/// compacted backward does: the input gradient and every bank's gradient. The two forwards are different kernels
/// (`matmul_reg3_grouped` against `moe_linear_gated`) whose folds a compiler may contract differently, so the saved
/// activations can differ in the last place; the gradients are compared to 1e-5 of their scale, and the run reports
/// whether they agree bit for bit.
#[brain_testutil::test]
fn grouped_backward_equals_the_per_expert_backward() {
    let g = gpu_core::testgpu::dev(PIPES);
    for (spec, seed) in [(GluSpec { act: GatedAct::Clamped { limit: 7.0 }, layout: GluLayout::Separate }, 0x6b30u64), (GluSpec { act: GatedAct::SwiGlu, layout: GluLayout::Concat }, 0x6b31)] {
        let layer = Layer { shape: MoeShape { rows: 300, d_model: 136, moe_ff: 72, n_experts: 6, top_k: 3 }, spec, idle: 4, seed };
        let data = layer.data();
        let m = Grouped::new(&g, layer);
        m.zero_grads();
        m.forward();
        m.backward();
        let (want_dx, want_w) = per_expert(&g, &layer, &data);
        let got_dx = m.read_grad("x");
        let mut exact = got_dx.iter().zip(&want_dx).all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(max_rel(&want_dx, &got_dx) <= 1e-5, "{spec:?}: d_x differs by {} of its scale", max_rel(&want_dx, &got_dx));
        for (i, name) in ["gate_up", "up", "down"].into_iter().enumerate() {
            if name == "up" && spec.is_fused() {
                continue;
            }
            let got = m.read_grad(name);
            exact &= got.iter().zip(&want_w[i]).all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(max_rel(&want_w[i], &got) <= 1e-5, "{spec:?}: d_{name} differs by {} of its scale", max_rel(&want_w[i], &got));
        }
        eprintln!("{spec:?}: grouped backward equals the per-expert backward {}", if exact { "bit for bit" } else { "within 1e-5" });
    }
}

/// Frozen banks: the input and routing gradients are the same with and without the weight gradients, and nothing is
/// written to a gradient bank.
#[brain_testutil::test]
fn a_frozen_expert_set_gets_the_same_input_gradient_and_no_weight_gradient() {
    let g = gpu_core::testgpu::dev(PIPES);
    let m = Grouped::new(&g, small(GluSpec { act: GatedAct::Clamped { limit: 7.0 }, layout: GluLayout::Separate }, 0x6b40));
    m.zero_grads();
    m.forward();
    m.backward_with(true);
    let (dx, dgate) = (m.read_grad("x"), m.read_grad("gate"));
    m.zero_grads();
    m.backward_with(false);
    assert_eq!(m.read_grad("x"), dx);
    assert_eq!(m.read_grad("gate"), dgate);
    for name in ["gate_up", "up", "down"] {
        assert!(m.read_grad(name).iter().all(|v| *v == 0.0), "{name} is frozen");
    }
}

/// The tensor-core arithmetic ([`GroupedGemm::TensorCore`]): on a device whose tuned table chose a native candidate its
/// GEMMs multiply bf16 operands, elsewhere they are the references. Either way the layer's output, input and routing
/// gradients and every bank's gradient are within the bf16 resolution of the reference arithmetic: both operands of
/// each product rounded to 8 significant bits (a relative 2^-9 each), compounded through the up and down projections
/// and the activation's backward, a few parts in a thousand of each quantity's scale, held here to 2e-2.
#[brain_testutil::test]
fn the_tensor_core_arithmetic_is_within_the_bf16_resolution_of_the_reference() {
    let g = gpu_core::testgpu::dev(PIPES);
    let shapes = [MoeShape { rows: 300, d_model: 136, moe_ff: 72, n_experts: 6, top_k: 3 }, MoeShape { rows: 700, d_model: 512, moe_ff: 264, n_experts: 8, top_k: 2 }];
    for (shape, (spec, seed)) in shapes.into_iter().zip([(GluSpec { act: GatedAct::Clamped { limit: 7.0 }, layout: GluLayout::Separate }, 0x6b50u64), (GluSpec { act: GatedAct::SwiGlu, layout: GluLayout::Interleaved }, 0x6b51)]) {
        let layer = Layer { shape, spec, idle: 4, seed };
        let run = |arithmetic: GroupedGemm| {
            let m = Grouped::new_for(&g, layer, arithmetic);
            m.zero_grads();
            let out = m.forward();
            m.backward();
            let grads: Vec<(String, Vec<f32>)> = m.param_names().into_iter().map(|n| (n.clone(), m.read_grad(&n))).collect();
            (out, grads)
        };
        let (want_out, want) = run(GroupedGemm::Reference);
        let (got_out, got) = run(GroupedGemm::TensorCore);
        let forward = |slot: &str| {
            let kind = k(&g, slot);
            g.native_kernel_for(kind, &[shape.d_model, layer.gate_rows(), shape.n_experts, shape.rows * shape.top_k]).unwrap_or("the WGSL reference")
        };
        let ran = forward("matmul_reg3_grouped#tc");
        let rel = max_rel(&want_out, &got_out);
        eprintln!("{shape:?} {spec:?}: forward ({ran}) within {rel:.2e} of its scale");
        assert!(rel <= 2e-2, "{spec:?}: the output differs by {rel} of its scale");
        for ((name, w), (_, gv)) in want.iter().zip(&got) {
            let rel = max_rel(w, gv);
            eprintln!("  d_{name} within {rel:.2e} of its scale");
            assert!(rel <= 2e-2, "{spec:?}: d_{name} differs by {rel} of its scale");
        }
    }
}
