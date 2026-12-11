// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: under `Ops::set_batch_invariant` a dense product computes each activation row as it computes that row alone,
//! at every row count a serving scheduler issues (decode batches, speculative verify rows, prefill chunks). For the
//! f32, bf16 and int8 (Q8_0) tiers, `Ops::matmul` over `m` stacked rows equals, bit for bit, `m` one-row products of the
//! same rows, for `m` across the decode GEMVs' row range, just past it, and past the decode regime. A row whose result
//! depended on its co-batch would make a served sequence's greedy tokens depend on how many other sequences shared its
//! step: by default (the many-row kernels) the bf16 rows move from 9 rows and every tier's from 33 on a P40.
//!
//! Swedish Embedded AB implements batch-invariant inference engines for its clients. If your team needs expertise in
//! deterministic GPU linear algebra for serving, you can procure our services by sending an email to
//! info@swedishembedded.com.

use data::rng::Lcg;
use gpu_core::select::Dtype;
use model::ops::{training_kernel_list, Ops, Weight};

/// Row counts: one, a pair, the decode GEMV's cap, one past it, a verify step of four sequences with three proposals
/// each, and past the decode regime.
const ROWS: [u32; 6] = [1, 2, 8, 9, 16, 33];

/// `[n, k]` weights: a projection wide enough for the tiled GEMMs, and a narrow one (a gate projection of a few heads).
const SHAPES: [(usize, usize); 2] = [(1536, 1024), (40, 1024)];

fn product(ops: &Ops, w: &Weight, x: &[f32], m: u32) -> Vec<f32> {
    let g = ops.gpu();
    let k = w.k();
    let xb = g.storage_init("x", x);
    let y = g.storage(u64::from(m) * u64::from(w.n()));
    let mut s = Vec::new();
    let act = ops.act_for(&mut s, &[w], &xb, 0, m, k);
    ops.matmul(&mut s, w, &act, &y, 0);
    g.submit(&[], &s);
    g.poll_wait();
    g.read(&y, (m * w.n()) as usize)
}

#[brain_testutil::test]
fn every_row_of_a_dense_product_is_that_rows_product_alone_at_every_row_count() {
    let mut ops = Ops::new(gpu_core::testgpu::dev(training_kernel_list()).share()).expect("Ops::new");
    ops.set_batch_invariant(true);
    let mut failures = Vec::new();
    for (n, k) in SHAPES {
        let mut rng = Lcg::new(data::rng::random_seed());
        let raw = rng.vec_scaled(n * k, 0.5);
        let x = rng.vec_scaled(*ROWS.iter().max().unwrap() as usize * k, 1.0);
        for tier in [Dtype::F32, Dtype::BF16, Dtype::I8] {
            let w = Weight::upload(&ops, &raw, n, k, tier);
            let alone: Vec<Vec<f32>> = (0..*ROWS.iter().max().unwrap() as usize).map(|r| product(&ops, &w, &x[r * k..(r + 1) * k], 1)).collect();
            for m in ROWS {
                let got = product(&ops, &w, &x[..m as usize * k], m);
                let moved = got.chunks_exact(n).zip(&alone).filter(|(row, want)| row != &want.as_slice()).count();
                if moved > 0 {
                    failures.push(format!("{:?} [{n}, {k}] m={m}: {moved} rows differ from their one-row product", w.dtype()));
                }
            }
        }
    }
    assert!(failures.is_empty(), "rows depend on their co-batch:\n{}", failures.join("\n"));
}
