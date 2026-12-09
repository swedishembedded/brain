// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements mixture-of-experts kernels that agree on every backend for its clients. If your team
// needs expertise in MoE inference kernels then you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: `moe_linear_gated` and the combine `scale_add` read row `r`'s gate at `gate[r * n_experts + e_idx]` wherever
//! that lands in the bound buffer, as their WGSL does. A one-expert product over a group of rows whose routing weights
//! start at `off` of a longer weight list (`n_experts = 1`, `e_idx = off`: DeepSeek V4.1's weight-first expert path)
//! reads past the first `m` entries; every backend answers it (the CPU backend's fast paths once read only
//! `m * n_experts` of them).

use data::rng::Lcg;

#[brain_testutil::test]
fn a_one_expert_gate_read_at_an_offset_gates_and_weighs_each_row() {
    let g = gpu_core::testgpu::dev(&[("moe_linear_gated", kernels::MOE_LINEAR_GATED), ("scale_add", kernels::SCALE_ADD)]);
    let id = g.kernel_index("moe_linear_gated").expect("registered");
    let (m, k, n, off) = (3usize, 16usize, 8usize, 5usize);
    let mut rng = Lcg::new(7);
    let x = rng.vec_scaled(m * k, 1.0);
    let w = rng.vec_scaled(n * k, 0.5);
    // Rows 0 and 2 of the group are routed (weight > 0), row 1 is not; the entries before `off` belong to other groups.
    let mut gate = vec![-1.0f32; off + m];
    gate[off] = 0.7;
    gate[off + 2] = 0.3;
    let (xb, wb, gb, ob) = (g.storage_init("x", &x), g.storage_init("w", &w), g.storage_init("gate", &gate), g.storage((m * n) as u64));
    let acc = g.storage((m * n) as u64);
    let product = g.step(id, &[&xb, &wb, &gb, &ob], &[m as u32, k as u32, n as u32, 1, off as u32, 0], (m * n) as u32);
    // The combine weighs each row's product by the same gate entry: acc = gate * out.
    let combine = g.step(g.kernel_index("scale_add").expect("registered"), &[&gb, &ob, &acc], &[m as u32, n as u32, 1, off as u32, 0], (m * n) as u32);
    g.submit(&[], &[product, combine]);
    let (got, combined) = (g.read(&ob, m * n), g.read(&acc, m * n));
    for r in 0..m {
        for c in 0..n {
            let want = if gate[off + r] > 0.0 { (0..k).map(|i| x[r * k + i] * w[c * k + i]).sum::<f32>() } else { 0.0 };
            let at = got[r * n + c];
            assert!((at - want).abs() <= 1e-4 * want.abs().max(1.0), "row {r} col {c}: {at} against {want}");
            assert_eq!(combined[r * n + c], gate[off + r] * at, "row {r} col {c}: the combine weighs by the row's gate");
        }
    }
}
