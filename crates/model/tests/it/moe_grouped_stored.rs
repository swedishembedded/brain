// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The grouped expert passes over banks held as stored (`model::moe::stored`: MXFP4 and FP8-tile experts) against the same
//! passes over the banks decoded to f32 on the host (exact) with the reference arithmetic: the forward, and the frozen
//! backward's input and routing gradients, on the device's native candidates and on the portable path (the bank decoded to
//! f32 on the device, then the grouped slot), both forced.
//!
//! The rows are exact in bf16 and every stored weight decodes exactly, so the first products agree to the fp32 sum; the
//! activation between the projections and the output gradient are rounded to bf16 once on the native path, which bounds
//! the difference to a few bf16 steps of the output's scale. A wrong code, scale, expert or row moves an output by its own
//! size.

use data::rng::Lcg;
use gpu_core::{DeviceBuffer, Gpu, GROUPED_DQ_SLOTS};
use model::glu::{GatedAct, GluIds, GluLayout, GluSpec};
use model::moe::{
    expert_bwd_grouped_banks, expert_bwd_grouped_glu, expert_fwd_grouped_banks, expert_fwd_grouped_glu, GroupedBank, GroupedBankGrads, GroupedExpertBwdIds, GroupedExpertBwdScratch,
    GroupedExpertFwdIds, GroupedExpertScratch, GroupedGemm, MoeShape, StoredBank, StoredBankCtx, StoredExpertBank,
};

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
            ("moe_group_dgate", kernels::MOE_GROUP_DGATE),
            ("moe_group_dexp", kernels::MOE_GROUP_DEXP),
            ("moe_group_dx_sum", kernels::MOE_GROUP_DX_SUM),
            ("matmul_grouped_nn", kernels::MATMUL_GROUPED_NN),
            ("matmul_grouped_dw", kernels::MATMUL_GROUPED_DW),
        ];
        v.extend_from_slice(model::moe::GROUPED_TC_KERNELS);
        v.extend(model::moe::stored::kernels());
        v
    })
}

fn k(g: &Gpu, name: &str) -> usize {
    g.kernel_index(name).unwrap_or_else(|| panic!("kernel '{name}' not registered"))
}

fn fwd_ids(g: &Gpu, arithmetic: GroupedGemm) -> GroupedExpertFwdIds {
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

/// The E2M1 values (bit 3 the sign).
const E2M1: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// The value of an E4M3 byte.
fn e4m3(b: u8) -> f32 {
    let (e, m) = (i32::from((b >> 3) & 0xF), f32::from(b & 7));
    let v = if e == 0 { m / 8.0 * 2f32.powi(-6) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
    if b & 0x80 != 0 { -v } else { v }
}

/// A bank of `e` weights of `n x k` in `format`, random, as stored (codes and scale words) and decoded (f32, exact).
struct HostBank {
    w: Vec<u32>,
    s: Vec<u32>,
    decoded: Vec<f32>,
}

fn host_bank(rng: &mut Lcg, format: StoredBank, e: usize, n: usize, k: usize) -> HostBank {
    let mut decoded = vec![0f32; e * n * k];
    match format {
        StoredBank::Mxfp4 => {
            let codes: Vec<u32> = (0..e * n * k).map(|_| rng.next_u32() & 0xF).collect();
            // Scales 2^-8 .. 2^-4: a block of weights up to 6 / 16.
            let scales: Vec<u32> = (0..e * n * k / 32).map(|_| 119 + rng.next_u32() % 5).collect();
            for (i, c) in codes.iter().enumerate() {
                decoded[i] = E2M1[*c as usize] * 2f32.powi(scales[i / 32] as i32 - 127);
            }
            let w = codes.chunks(8).map(|c| c.iter().enumerate().fold(0u32, |a, (j, v)| a | v << (4 * j))).collect();
            let s = scales.chunks(4).map(|c| c.iter().enumerate().fold(0u32, |a, (j, v)| a | v << (8 * j))).collect();
            HostBank { w, s, decoded }
        }
        StoredBank::Fp8Tile32 => {
            let bytes: Vec<u8> = (0..e * n * k).map(|_| (rng.next_u32() & 0xFF) as u8).map(|b| if b & 0x7F == 0x7F { b ^ 1 } else { b }).collect();
            let scales: Vec<f32> = (0..e * n / 32 * (k / 32)).map(|_| 2f32.powi(-((rng.next_u32() % 6) as i32) - 6)).collect();
            for (i, b) in bytes.iter().enumerate() {
                let (row, col) = (i / k, i % k);
                decoded[i] = e4m3(*b) * scales[(row / 32) * (k / 32) + col / 32];
            }
            let w = bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            HostBank { w, s: scales.iter().map(|v| v.to_bits()).collect(), decoded }
        }
    }
}

/// One layer's host data: bf16-exact rows, a gate with `top_k` picks a row (never the idle expert), the three banks.
struct Layer {
    shape: MoeShape,
    spec: GluSpec,
    x: Vec<f32>,
    gate: Vec<f32>,
    d_out: Vec<f32>,
    banks: [HostBank; 3],
}

fn layer(format: StoredBank, spec: GluSpec, seed: u64) -> Layer {
    let shape = MoeShape { rows: 150, d_model: 384, moe_ff: 256, n_experts: 6, top_k: 3 };
    let MoeShape { rows, d_model: d, moe_ff: ff, n_experts: e, top_k } = shape;
    let (rows, d, ff, e) = (rows as usize, d as usize, ff as usize, e as usize);
    let mut rng = Lcg::new(seed);
    let bf16 = |v: f32| f32::from_bits(v.to_bits() & 0xFFFF_0000);
    let x: Vec<f32> = rng.vec_scaled(rows * d, 1.0).into_iter().map(bf16).collect();
    let mut gate = vec![0f32; rows * e];
    for r in 0..rows {
        let mut picked = Vec::new();
        while picked.len() < top_k as usize {
            let c = (rng.next_u32() as usize) % (e - 1);
            if !picked.contains(&c) {
                picked.push(c);
            }
        }
        for c in picked {
            gate[r * e + c] = 0.2 + 0.8 * rng.unit();
        }
    }
    let gate_rows = if spec.is_fused() { 2 * ff } else { ff };
    let banks = [host_bank(&mut rng, format, e, gate_rows, d), host_bank(&mut rng, format, e, ff, d), host_bank(&mut rng, format, e, d, ff)];
    let d_out = rng.vec_scaled(rows * d, 1.0);
    Layer { shape, spec, x, gate, d_out, banks }
}

/// `(out, d_x, d_gate)` of the forward and the frozen backward: over the stored banks with the tensor-core slots (`stored`),
/// else over the decoded banks with the reference arithmetic.
fn run(g: &Gpu, l: &Layer, format: StoredBank, stored: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let MoeShape { rows, d_model: d, n_experts: e, .. } = l.shape;
    let arithmetic = if stored { GroupedGemm::TensorCore } else { GroupedGemm::Reference };
    let fwd = fwd_ids(g, arithmetic);
    let bwd = GroupedExpertBwdIds::resolve_for(g, arithmetic).unwrap();
    let glu = GluIds { act: k(g, "glu_act"), act_bwd: k(g, "glu_act_bwd") };
    let (x, gate, d_out) = (g.storage_init("x", &l.x), g.storage_init("gate", &l.gate), g.storage_init("d_out", &l.d_out));
    let up = (!l.spec.is_fused()).then_some(());
    let words = |v: &[u32]| {
        let buf = g.storage(v.len() as u64);
        g.write(&buf, v);
        buf
    };
    let dev: Vec<(DeviceBuffer, DeviceBuffer, DeviceBuffer)> = l.banks.iter().map(|b| (words(&b.w), words(&b.s), g.storage_init("decoded", &b.decoded))).collect();
    let ctx = StoredBankCtx::new(g);
    let bank = |i: usize| -> GroupedBank {
        if stored {
            GroupedBank::Stored(StoredExpertBank { w: &dev[i].0, s: &dev[i].1, format, ctx: &ctx })
        } else {
            GroupedBank::F32(&dev[i].2)
        }
    };
    let banks = (bank(0), up.map(|_| bank(1)), bank(2));
    let scratch = GroupedExpertScratch::new_for(g, &l.shape, &l.spec);
    let sb = GroupedExpertBwdScratch::new_for(g, &l.shape, &l.spec);
    let out = g.storage((rows * d) as u64);
    let (d_x, d_gate) = (g.storage((rows * d) as u64), g.storage((rows * e) as u64));
    let mut steps = if stored {
        expert_fwd_grouped_banks(g, &fwd, (&l.spec, &glu), &l.shape, &x, &gate, banks, &scratch, &out)
    } else {
        expert_fwd_grouped_glu(g, &fwd, (&l.spec, &glu), &l.shape, &x, &gate, &dev[0].2, up.map(|_| &dev[1].2), &dev[2].2, &scratch, &out)
    };
    steps.extend(if stored {
        expert_bwd_grouped_banks(g, &bwd, (&l.spec, &glu), &l.shape, &gate, &d_out, banks, &GroupedBankGrads::default(), &scratch, &sb, Some(&d_gate), &d_x, false)
    } else {
        expert_bwd_grouped_glu(g, &bwd, (&l.spec, &glu), &l.shape, &gate, &d_out, (&dev[0].2, up.map(|_| &dev[1].2), &dev[2].2), &GroupedBankGrads::default(), &scratch, &sb, Some(&d_gate), &d_x, false)
    });
    g.submit(&[], &steps);
    (g.read(&out, (rows * d) as usize), g.read(&d_x, (rows * d) as usize), g.read(&d_gate, (rows * e) as usize))
}

/// The largest difference relative to the reference's largest value.
fn max_rel(want: &[f32], got: &[f32]) -> f32 {
    let scale = want.iter().fold(1e-6f32, |m, v| m.max(v.abs()));
    want.iter().zip(got).fold(0f32, |m, (a, b)| if b.is_nan() { f32::INFINITY } else { m.max((a - b).abs()) }) / scale
}

/// The forward and the frozen backward over stored banks, on the native candidates (where the device has them) and on the
/// portable path, agree with the decoded banks' reference arithmetic to a few bf16 steps of the outputs' scale.
#[brain_testutil::test]
fn the_stored_bank_passes_match_the_decoded_banks() {
    let g = gpu_core::testgpu::dev(pipes());
    let specs = [(GluSpec::default(), 0x5701u64), (GluSpec { act: GatedAct::Clamped { limit: 7.0 }, layout: GluLayout::Concat }, 0x5702)];
    for format in [StoredBank::Mxfp4, StoredBank::Fp8Tile32] {
        for (spec, seed) in specs {
            let l = layer(format, spec, seed);
            let want = run(&g, &l, format, false);
            for path in ["native", "portable"] {
                let _pins = (path == "portable").then(|| [gpu_core::pin_candidate(GROUPED_DQ_SLOTS[0], gpu_core::NATIVE_PORTABLE), gpu_core::pin_candidate(GROUPED_DQ_SLOTS[1], gpu_core::NATIVE_PORTABLE)]);
                let timing = g.set_kernel_timing(true);
                g.reset_kernel_times();
                let got = run(&g, &l, format, true);
                // Which kernels ran: the native candidates on a device that has them, never on the forced portable path.
                let ran: Vec<String> = g.kernel_times().unwrap_or_default().into_iter().map(|(name, ..)| name).collect();
                g.set_kernel_timing(false);
                let native = ran.iter().any(|n| n.starts_with("native:matmul_grouped_dq_"));
                if path == "portable" {
                    assert!(!native, "{format:?} {spec:?}: a native candidate ran on the forced portable path: {ran:?}");
                } else if timing && g.has_grouped_dq(0, format) {
                    assert!(native, "{format:?} {spec:?}: no native candidate ran on a device that has them: {ran:?}");
                }
                let (o, dx, dg) = (max_rel(&want.0, &got.0), max_rel(&want.1, &got.1), max_rel(&want.2, &got.2));
                eprintln!("{format:?} {:?}/{:?} {path}: out {o:.2e}, d_x {dx:.2e}, d_gate {dg:.2e} of their scale", spec.act, spec.layout);
                assert!(o < 2e-2 && dx < 2e-2 && dg < 2e-2, "{format:?} {spec:?} {path}: out {o:.3e}, d_x {dx:.3e}, d_gate {dg:.3e}");
            }
        }
    }
}

/// A bank scaled per 128 x 128 block (a block-quantised FP8 release's grid) expanded to the 32 x 32 tiles of
/// `Fp8Tile32` decodes to the same values bit for bit; a grid finer than 32 has no tile form and is refused.
#[brain_testutil::test]
fn a_block_scale_grid_expands_to_tiles_losslessly() {
    let mut rng = Lcg::new(0x5ca1e);
    // Two experts' worth of rows; k past a whole block so the column grid has a partial edge.
    let (n, k, block) = (256usize, 320usize, 128usize);
    let grid = (n.div_ceil(block), k.div_ceil(block));
    let codes: Vec<u8> = (0..n * k).map(|_| (rng.next_u32() & 0xFF) as u8).map(|b| if b & 0x7F == 0x7F { b ^ 1 } else { b }).collect();
    let blocks: Vec<f32> = (0..grid.0 * grid.1).map(|_| (rng.unit() + 0.25) * 2f32.powi(-((rng.next_u32() % 9) as i32))).collect();
    let tiles = model::moe::stored::fp8_tile32_scales(&blocks, (n, k), (block, block)).unwrap();
    assert_eq!(tiles.len(), n / 32 * (k / 32));
    for (i, &c) in codes.iter().enumerate() {
        let (r, col) = (i / k, i % k);
        let want = e4m3(c) * blocks[(r / block) * grid.1 + col / block];
        let got = e4m3(c) * tiles[(r / 32) * (k / 32) + col / 32];
        assert_eq!(want.to_bits(), got.to_bits(), "element ({r}, {col})");
    }
    let e = model::moe::stored::fp8_tile32_scales(&[1.0; 16 * 20], (n, k), (16, 16)).unwrap_err();
    assert!(e.contains("16 x 16"), "{e}");
    let e = model::moe::stored::fp8_tile32_scales(&blocks, (n, k + 16), (block, block)).unwrap_err();
    assert!(e.contains("not whole"), "{e}");
}
