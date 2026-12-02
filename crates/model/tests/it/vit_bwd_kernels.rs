// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Kernel-level gradcheck for the new ViT-trunk backward kernels
//! (rope2d sign=-1, ln_head_dx/dgb, scale_chan_dg): analytic grads vs central
//! finite differences of the forward kernels - all smooth ops, so finite
//! differences are exact here. CPU backend (no GPU needed).

use data::rng::{random_seed, Lcg};
use gpu_core::{f, DeviceBuffer, Gpu};

const PIPES: &[(&str, &str)] = &[
    ("rope2d", kernels::ROPE2D),
    ("ln_head", kernels::LN_HEAD),
    ("ln_head_dx", kernels::LN_HEAD_DX),
    ("ln_head_dgb", kernels::LN_HEAD_DGB),
    ("scale_chan", kernels::SCALE_CHAN),
    ("scale_chan_dg", kernels::SCALE_CHAN_DG),
];
const ROPE2D: usize = 0;
const LN_HEAD: usize = 1;
const LN_HEAD_DX: usize = 2;
const LN_HEAD_DGB: usize = 3;
const SCALE_CHAN: usize = 4;
const SCALE_CHAN_DG: usize = 5;
fn buf(g: &Gpu, d: &[f32]) -> DeviceBuffer {
    g.storage_init("t", d)
}

/// dL/dx by the five-point central difference of a scalar loss L = <fwd(x), w>.
///
/// The forward runs in f32, so a difference carries the forward's rounding divided by the step as well as its
/// truncation error. The five-point stencil's truncation shrinks with the step to the fourth power, so a step of 1e-2
/// keeps both small. A two-point difference cannot: even at its best step (about 5e-3) it misses a layer-norm gradient of
/// a head with small variance by more than the 2 % bound in about one seed in a thousand.
fn numeric_grad(fwd: &dyn Fn(&[f32]) -> Vec<f32>, x: &[f32], w: &[f32], i: usize) -> f32 {
    let h = 1e-2f32;
    let loss = |d: f32| -> f64 {
        let mut xs = x.to_vec();
        xs[i] += d;
        fwd(&xs).iter().zip(w).map(|(a, b)| (a * b) as f64).sum()
    };
    ((-loss(2.0 * h) + 8.0 * loss(h) - 8.0 * loss(-h) + loss(-2.0 * h)) / (12.0 * h as f64)) as f32
}

fn assert_close(name: &str, a: f32, n: f32) {
    let denom = a.abs().max(n.abs()).max(1e-3);
    assert!((a - n).abs() / denom < 2e-2, "{name}: analytic {a} vs numeric {n}");
}

#[brain_testutil::test]
fn rope2d_bwd_is_exact_inverse_transpose() {
    // rope2d is orthogonal per pair; its VJP is the sign=-1 rotation applied
    // to the upstream grad. Check dL/dx numerically.
    let g = Gpu::new_cpu(PIPES);
    let (rows, heads, half, stride, off, tmod) = (6u32, 2u32, 4u32, 24u32, 8u32, 3u32);
    let n = (rows * stride) as usize;
    let mut r = Lcg::new(random_seed());
    let x = r.vec(n);
    let cos = r.vec((tmod * half) as usize).iter().map(|v| v.cos()).collect::<Vec<_>>();
    let sin: Vec<f32> = cos.iter().map(|c| (1.0 - c * c).max(0.0).sqrt()).collect();
    let w = r.vec(n);

    let run = |input: &[f32], sign: f32| -> Vec<f32> {
        let b = buf(&g, input);
        let cb = buf(&g, &cos);
        let sb = buf(&g, &sin);
        let s = g.step(ROPE2D, &[&b, &cb, &sb], &[rows, heads, half, stride, off, tmod, f(sign)], rows * heads * half);
        g.submit(&[], &[s]);
        g.read(&b, n)
    };
    // analytic: dx = rope2d(sign=-1)(dL/dy) on the rotated region
    let analytic = run(&w, -1.0);
    let fwd = |input: &[f32]| run(input, 1.0);
    for i in [8usize, 9, 12, 15, 33, 56, 100] {
        assert_close(&format!("rope2d dx[{i}]"), analytic[i], numeric_grad(&fwd, &x, &w, i));
    }
}

#[brain_testutil::test]
fn ln_head_dx_dgb() {
    let g = Gpu::new_cpu(PIPES);
    let (rows, heads, hd, stride, off) = (5u32, 2u32, 8u32, 24u32, 4u32);
    let eps = 1e-5f32;
    let n = (rows * stride) as usize;
    let mut r = Lcg::new(random_seed());
    let x = r.vec(n);
    let gamma = r.vec(hd as usize);
    let beta = r.vec(hd as usize);
    let w = r.vec(n);

    let fwd_full = |xi: &[f32], ga: &[f32], be: &[f32]| -> Vec<f32> {
        let b = buf(&g, xi);
        let gb = buf(&g, ga);
        let bb = buf(&g, be);
        let s = g.step(LN_HEAD, &[&b, &gb, &bb], &[rows, heads, hd, stride, off, f(eps)], rows * heads);
        g.submit(&[], &[s]);
        g.read(&b, n)
    };

    // analytic dx
    let (xb, gb, wb) = (buf(&g, &x), buf(&g, &gamma), buf(&g, &w));
    let dx = g.storage_init("dx", &vec![0.0; n]);
    let s = g.step(LN_HEAD_DX, &[&xb, &gb, &wb, &dx], &[rows, heads, hd, stride, off, f(eps)], rows * heads);
    g.submit(&[], &[s]);
    let dx_a = g.read(&dx, n);
    // analytic dgamma/dbeta
    let dgm = g.storage_init("dg", &vec![0.0; hd as usize]);
    let dbt = g.storage_init("db", &vec![0.0; hd as usize]);
    let wb2 = buf(&g, &w);
    let s = g.step(LN_HEAD_DGB, &[&xb, &wb2, &dgm, &dbt], &[rows, heads, hd, stride, off, f(eps)], hd);
    g.submit(&[], &[s]);
    let dg_a = g.read(&dgm, hd as usize);
    let db_a = g.read(&dbt, hd as usize);

    let fwd_x = |xi: &[f32]| fwd_full(xi, &gamma, &beta);
    // grads only exist inside normalized regions; off=4, stride=24, heads*hd=16
    for i in [4usize, 7, 12, 19, 28, 43, 100] {
        let region = i % 24;
        if !(4..20).contains(&region) {
            continue;
        }
        assert_close(&format!("ln_head dx[{i}]"), dx_a[i], numeric_grad(&fwd_x, &x, &w, i));
    }
    for c in 0..hd as usize {
        let fwd_g = |ga: &[f32]| fwd_full(&x, ga, &beta);
        assert_close(&format!("ln_head dgamma[{c}]"), dg_a[c], numeric_grad(&fwd_g, &gamma, &w, c));
        let fwd_b = |be: &[f32]| fwd_full(&x, &gamma, be);
        assert_close(&format!("ln_head dbeta[{c}]"), db_a[c], numeric_grad(&fwd_b, &beta, &w, c));
    }
}

#[brain_testutil::test]
fn scale_chan_dg_matches() {
    let g = Gpu::new_cpu(PIPES);
    let (rows, c, inner) = (7usize, 5usize, 3usize);
    let total = rows * c * inner;
    let mut r = Lcg::new(random_seed());
    let x = r.vec(total);
    let scale = r.vec(c);
    let w = r.vec(total);

    let fwd_s = |sc: &[f32]| -> Vec<f32> {
        let xb = buf(&g, &x);
        let sb = buf(&g, sc);
        let ob = g.storage(total as u64);
        let s = g.step(SCALE_CHAN, &[&xb, &sb, &ob], &[total as u32, c as u32, inner as u32], total as u32);
        g.submit(&[], &[s]);
        g.read(&ob, total)
    };
    let (xb, wb) = (buf(&g, &x), buf(&g, &w));
    let dg = g.storage_init("dg", &vec![0.0; c]);
    let s = g.step(SCALE_CHAN_DG, &[&xb, &wb, &dg], &[total as u32, c as u32, inner as u32], c as u32);
    g.submit(&[], &[s]);
    let dg_a = g.read(&dg, c);
    for (ci, &got) in dg_a.iter().enumerate() {
        assert_close(&format!("scale_chan dg[{ci}]"), got, numeric_grad(&fwd_s, &scale, &w, ci));
    }
}
