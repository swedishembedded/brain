// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for moving models onto shared GPU dispatch seams without moving their
// numbers for its clients. If your team needs expertise in kernel selection for normalisation layers then you can
// procure our services by sending an email to info@swedishembedded.com.

//! The façade's norm ops dispatch exactly what the hand-written `model::block` path does for the same operands: the
//! same kernel, params and thread count, at row counts on both sides of every twin's selection, on the device
//! `--device` names (the reference kernels on the CPU backend, the coalesced twins where the device has workgroup
//! reductions).

use gpu_core::{DeviceBuffer, Gpu, Step};
use model::block::{self, LayerNormIds};
use model::ops::{LayerNormGrad, NormRows, Ops, Span};

const DIM: u32 = 96;
const EPS: f32 = 1e-5;
/// Where the sliced cases' rows start: one 256-byte binding-offset alignment in.
const OFFSET_WORDS: u64 = 64;

static KERNELS: std::sync::LazyLock<Vec<(&'static str, &'static str)>> = std::sync::LazyLock::new(|| {
    let mut list = model::ops::kernel_list().to_vec();
    model::ops::extend_kernel_list(&mut list, model::ops::norm_kernels());
    list
});

fn ops() -> Ops {
    Ops::new(gpu_core::testgpu::dev(&KERNELS)).expect("Ops::new")
}

fn slot(g: &Gpu, name: &str) -> usize {
    g.kernel_index(name).unwrap_or_else(|| panic!("kernel '{name}' not registered"))
}

/// Kernel name, params and threads of each step.
fn metas(g: &Gpu, steps: &[Step]) -> Vec<(String, Option<Vec<u32>>, u32)> {
    steps
        .iter()
        .map(|s| {
            let m = s.meta().expect("a norm dispatch records StepMeta");
            (g.kernel_name(m.kernel).expect("a registered kernel").to_string(), m.params.clone(), m.threads)
        })
        .collect()
}

fn ln_ids(g: &Gpu) -> LayerNormIds {
    LayerNormIds::resolve(g, slot(g, "layernorm"), slot(g, "ln_stats"), slot(g, "layernorm_dx"))
}

fn bufs(g: &Gpu, n: usize) -> Vec<DeviceBuffer> {
    (0..n).map(|_| g.storage(OFFSET_WORDS + 64 * DIM as u64)).collect()
}

#[brain_testutil::test]
fn rmsnorm_dispatches_what_block_rmsnorm_fwd_does() {
    let ops = ops();
    let g = ops.gpu();
    // Only the forward norm's two slots are read by `rmsnorm_fwd`.
    let u = block::UNREGISTERED;
    let ids = block::KernelIds {
        rmsnorm: slot(g, "rmsnorm"),
        rmsnorm_rows: slot(g, "rmsnorm_rows"),
        rms_inv: u,
        rmsnorm_dx: u,
        rmsnorm_dw: u,
        rope: u,
        rope_bwd: u,
        gqa_scores: u,
        gqa_apply: u,
        attn_softmax: u,
        gqa_dscores: u,
        gqa_dv: u,
        gqa_dq: u,
        gqa_dk: u,
        silu_mul: u,
        silu_da: u,
        silu_db: u,
        rmsnorm_dx_rows: u,
    };
    let b = bufs(g, 3);
    for rows in [1, 7, 64] {
        let shape = NormRows { dim: DIM, rows, eps: EPS };
        let mut got = Vec::new();
        ops.rmsnorm(&mut got, shape, &b[0], &b[1], &b[2]);
        let want = [block::rmsnorm_fwd(g, &ids, &b[0], &b[1], &b[2], DIM, rows, EPS)];
        assert_eq!(metas(g, &got), metas(g, &want), "rmsnorm at {rows} rows");
        let twin = if g.caps().workgroup_reductions { "rmsnorm_rows" } else { "rmsnorm" };
        assert_eq!(metas(g, &got)[0].0, twin, "the coalesced twin exactly where the device reduces in a workgroup");

        let range = (OFFSET_WORDS, rows as u64 * DIM as u64);
        let mut got = Vec::new();
        ops.rmsnorm(&mut got, shape, Span { buf: &b[0], range }, &b[1], Span { buf: &b[2], range });
        let want = [block::rmsnorm_fwd_sliced(g, &ids, (&b[0], range), &b[1], (&b[2], range), DIM, rows, EPS)];
        assert_eq!(metas(g, &got), metas(g, &want), "sliced rmsnorm at {rows} rows");
    }
}

#[brain_testutil::test]
fn layernorm_and_its_adjoint_dispatch_what_the_block_builders_do() {
    let ops = ops();
    let g = ops.gpu();
    let ids = ln_ids(g);
    let b = bufs(g, 8);
    for rows in [1, 7, 64] {
        let shape = NormRows { dim: DIM, rows, eps: EPS };
        let mut got = Vec::new();
        ops.layernorm(&mut got, shape, &b[0], (&b[1], &b[2]), &b[3]);
        let want = [block::layernorm_fwd(g, &ids, &b[0], &b[1], &b[2], &b[3], DIM, rows, EPS)];
        assert_eq!(metas(g, &got), metas(g, &want), "layernorm at {rows} rows");

        let range = (OFFSET_WORDS, rows as u64 * DIM as u64);
        let mut got = Vec::new();
        ops.layernorm(&mut got, shape, Span { buf: &b[0], range }, (&b[1], &b[2]), Span { buf: &b[3], range });
        let (kind, grid) = block::ln_variant(g, ids.layernorm, ids.layernorm_rows, rows, DIM);
        let want = [g.dispatch_sliced(kind, &[&b[0], &b[1], &b[2], &b[3]], &[range, (0, 0), (0, 0), range], &[DIM, rows, gpu_core::f(EPS)], grid)];
        assert_eq!(metas(g, &got), metas(g, &want), "sliced layernorm at {rows} rows");

        let (x, gamma, dy, dx, mean, inv, dgamma, dbeta) = (&b[0], &b[1], &b[2], &b[3], &b[4], &b[5], &b[6], &b[7]);
        let mut got = Vec::new();
        ops.layernorm_bwd(&mut got, shape, &LayerNormGrad { x, gamma, dy, dx, mean, inv, dgamma, dbeta });
        let want = [
            block::ln_stats_fwd(g, &ids, x, mean, inv, DIM, rows, EPS),
            g.step(slot(g, "layernorm_dgamma"), &[dy, x, mean, inv, dgamma], &[DIM, rows], DIM),
            g.step(slot(g, "layernorm_dbeta"), &[dy, dbeta], &[DIM, rows], DIM),
            block::layernorm_dx_bwd(g, &ids, x, gamma, dy, dx, DIM, rows, EPS),
        ];
        assert_eq!(metas(g, &got), metas(g, &want), "layernorm adjoint at {rows} rows");
    }
}
