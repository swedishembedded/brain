// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: the WGSL kernels of the sparse-attention family are their host references, on random inputs at the real
//! DeepSeek V4 shapes (head_dim 512, rope tail 64, several 64-index blocks):
//! - `rope_pairs_at` is `PairWindow::apply_host`, forward and inverse, and inverse undoes forward;
//! - `sparse_attn_sink` is `sparse_attn_sink_host` in both numerics, with masked (-1) indices, a row with none, and
//!   an index list longer than one online-softmax block;
//! - `gated_pool` is `gated_pool_host`;
//! - the grouped output projection's device steps are `grouped_oproj_host`, with and without the fake-quant;
//! - the fake-quant schemes 1 (floored), 2 and 3 of `act_qdq_nvfp4_mxfp8` are their host references value for value.
//!
//! Tolerances: the device may contract `a*b - c*d` into an fma and evaluates `exp` to a few ulp, so rotations and
//! pools hold to 1e-6 of the operand scale, attention to 1e-5, and the projection (a different k-reduction order on
//! the host) to 1e-5; the quantizers are discrete and must agree exactly.

use data::rng::{random_seed, Lcg};
use model::act_quant::{fake_quant_step, FakeQuant};
use model::grouped_oproj::{grouped_oproj_host, grouped_oproj_steps, OprojScratch, OprojShape};
use model::kv_compress::{gated_pool_host, gated_pool_step};
use model::rope_table::{inv_freq_table, rope_pairs_at_step, DeviceRope, PairWindow};
use model::sparse_attn_sink::{sparse_attn_sink_host, sparse_attn_sink_step, Numerics, SparseShape};

const KS: [(&str, &str); 7] = [
    model::act_quant::KERNELS[0],
    model::grouped_oproj::KERNELS[0],
    model::grouped_oproj::KERNELS[1],
    model::grouped_oproj::KERNELS[2],
    model::kv_compress::KERNELS[0],
    model::rope_table::PAIRS_AT_KERNELS[0],
    model::sparse_attn_sink::KERNELS[0],
];

/// `max |got - want| / max |want|`.
fn rel(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(f32::MIN_POSITIVE);
    got.iter().zip(want).fold(0.0f32, |m, (g, w)| m.max((g - w).abs())) / scale
}

fn idx_buf(g: &gpu_core::Gpu, v: &[i32]) -> gpu_core::DeviceBuffer {
    let b = g.storage(v.len() as u64);
    g.write(&b, &v.iter().map(|&i| i as u32).collect::<Vec<_>>());
    b
}

#[brain_testutil::test]
fn rope_pairs_at_is_its_host_reference_and_inverts() {
    let g = gpu_core::testgpu::dev(&KS);
    let mut rng = Lcg::new(random_seed());
    let (rows, heads, hd, rd) = (5u32, 3u32, 512u32, 64u32);
    let w = PairWindow::tail(heads, hd, rd);
    let yarn = model::yarn::YarnConfig::new(16.0, 65536);
    let table = inv_freq_table(&model::yarn::scaled_inv_freq(rd, 160_000.0, &yarn).0, 300);
    let pos = [0u32, 7, 299, 128, 64];
    let x = rng.vec((rows * heads * hd) as usize);
    let mut want = x.clone();
    w.apply_host(&mut want, &pos, &table, false);
    let rope = DeviceRope::upload(&g, &table);
    let (buf, pb) = (g.storage_init("x", &x), g.storage(rows as u64));
    g.write(&pb, &pos);
    let k = g.kernel_index("rope_pairs_at").unwrap();
    g.submit(&[], &[rope_pairs_at_step(&g, k, &buf, &pb, &rope, rows, w, false)]);
    let got = g.read(&buf, x.len());
    assert!(rel(&got, &want) <= 1e-6, "forward: {}", rel(&got, &want));
    let untouched = (0..x.len()).filter(|i| (*i as u32 % hd) < hd - rd);
    assert!(untouched.clone().all(|i| got[i] == x[i]), "channels before the rope tail pass through");
    g.submit(&[], &[rope_pairs_at_step(&g, k, &buf, &pb, &rope, rows, w, true)]);
    let back = g.read(&buf, x.len());
    assert!(rel(&back, &x) <= 1e-5, "inverse undoes forward: {}", rel(&back, &x));
    let mut host_back = want.clone();
    w.apply_host(&mut host_back, &pos, &table, true);
    assert!(rel(&back, &host_back) <= 1e-6, "inverse: {}", rel(&back, &host_back));
}

#[brain_testutil::test]
fn sparse_attn_sink_is_its_host_reference_in_both_numerics() {
    let g = gpu_core::testgpu::dev(&KS);
    let mut rng = Lcg::new(random_seed());
    let s = SparseShape { rows: 3, heads: 4, head_dim: 512, topk: 150, kv_rows: 200 };
    let q = rng.vec_scaled((s.rows * s.heads * s.head_dim) as usize, 0.5);
    let kv = rng.vec((s.kv_rows * s.head_dim) as usize);
    let sink = rng.vec_scaled(s.heads as usize, 2.0);
    let mut idx: Vec<i32> = (0..s.rows * s.topk).map(|_| (rng.next_u32() % s.kv_rows) as i32).collect();
    for (i, v) in idx.iter_mut().enumerate() {
        if i % 7 == 3 {
            *v = -1;
        }
    }
    idx[2 * s.topk as usize..].iter_mut().for_each(|v| *v = -1);
    let scale = (s.head_dim as f32).powf(-0.5);
    let (qb, kvb, sb, ib) = (g.storage_init("q", &q), g.storage_init("kv", &kv), g.storage_init("sink", &sink), idx_buf(&g, &idx));
    let out = g.storage(q.len() as u64);
    let k = g.kernel_index("sparse_attn_sink").unwrap();
    for numerics in [Numerics::Exact, Numerics::Bf16Probs] {
        let want = sparse_attn_sink_host(&q, &kv, &sink, &idx, s, scale, numerics);
        g.submit(&[], &[sparse_attn_sink_step(&g, k, &qb, &kvb, &sb, &ib, &out, s, scale, numerics).unwrap()]);
        let got = g.read(&out, q.len());
        let r = rel(&got, &want);
        // Bf16 outputs differ by one bf16 step (2^-8 relative) where the f32 values straddle a rounding boundary.
        let tol = if numerics == Numerics::Exact { 1e-5 } else { 2f32.powi(-8) };
        assert!(r <= tol, "{numerics:?}: {r}");
        let empty = &got[2 * (s.heads * s.head_dim) as usize..];
        assert!(empty.iter().all(|v| *v == 0.0), "{numerics:?}: a row with no valid index is zero");
    }
    let wide = SparseShape { head_dim: 576, ..s };
    assert!(sparse_attn_sink_step(&g, k, &qb, &kvb, &sb, &ib, &out, wide, scale, Numerics::Exact).is_err(), "heads wider than 512 are refused");
}

#[brain_testutil::test]
fn gated_pool_is_its_host_reference() {
    let g = gpu_core::testgpu::dev(&KS);
    let mut rng = Lcg::new(random_seed());
    for (groups, ratio, d) in [(7u32, 2u32, 512u32), (3, 4, 96)] {
        let n = (groups * ratio * d) as usize;
        let (kv, score) = (rng.vec(n), rng.vec_scaled(n, 8.0));
        let want = gated_pool_host(&kv, &score, groups as usize, ratio as usize, d as usize);
        let (kb, sb, out) = (g.storage_init("kv", &kv), g.storage_init("score", &score), g.storage((groups * d) as u64));
        g.submit(&[], &[gated_pool_step(&g, g.kernel_index("gated_pool").unwrap(), &kb, &sb, &out, groups, ratio, d)]);
        let r = rel(&g.read(&out, want.len()), &want);
        assert!(r <= 1e-6, "groups {groups} ratio {ratio}: {r}");
    }
}

#[brain_testutil::test]
fn grouped_oproj_steps_are_the_host_reference() {
    let g = gpu_core::testgpu::dev(&KS);
    let mut rng = Lcg::new(random_seed());
    let s = OprojShape { groups: 4, group_in: 256, rank: 64, out_dim: 96 };
    let rows = 3u32;
    let o = rng.vec((rows * s.groups * s.group_in) as usize);
    let wo_a = rng.vec_scaled((s.groups * s.rank * s.group_in) as usize, 0.06);
    let wo_b = rng.vec_scaled((s.out_dim * s.groups * s.rank) as usize, 0.06);
    let (ob, ab, bb) = (g.storage_init("o", &o), g.storage_init("wo_a", &wo_a), g.storage_init("wo_b", &wo_b));
    let (oq, r, rq) = (g.storage(o.len() as u64), g.storage((rows * s.groups * s.rank) as u64), g.storage((rows * s.groups * s.rank) as u64));
    let out = g.storage((rows * s.out_dim) as u64);
    for quant in [None, Some(FakeQuant::DEEPSEEK_E4M3)] {
        let (want_r, want) = grouped_oproj_host(&o, rows as usize, &wo_a, &wo_b, s, quant);
        let steps = grouped_oproj_steps(&g, &ob, &ab, &bb, &OprojScratch { oq: &oq, r: &r, rq: &rq }, &out, rows, s, quant).unwrap();
        g.submit(&[], &steps);
        let (got_r, got) = (g.read(&r, want_r.len()), g.read(&out, want.len()));
        assert!(rel(&got_r, &want_r) <= 1e-5, "{quant:?}: r {}", rel(&got_r, &want_r));
        assert!(rel(&got, &want) <= 1e-5, "{quant:?}: out {}", rel(&got, &want));
    }
}

/// Rows spanning many magnitudes, a zero row (the floors decide its scale), outliers that clip, and E2M1 ties.
fn quant_rows(rng: &mut Lcg, n: usize, k: usize) -> Vec<f32> {
    let mut x = Vec::with_capacity(n * k);
    for r in 0..n {
        let scale = 10f32.powf(rng.unit() * 12.0 - 8.0);
        let mut row: Vec<f32> = (0..k).map(|_| rng.signed() * scale).collect();
        match r % 4 {
            0 => row.iter_mut().for_each(|v| *v = 0.0),
            1 => row[rng.next_u32() as usize % k] = 300.0 * scale,
            2 => {
                let ties = [6.0, 2.5, 3.0, 1.0, 4.0, -0.75, 1.75, 0.25, 3.5, 1.25, -2.5, -3.5, 5.0, -5.0, 0.0, -0.0];
                row[..16].copy_from_slice(&ties);
            }
            _ => {}
        }
        x.extend(row);
    }
    x
}

#[brain_testutil::test]
fn the_fake_quant_schemes_are_their_host_references_exactly() {
    let g = gpu_core::testgpu::dev(&KS);
    let mut rng = Lcg::new(random_seed());
    for fq in [FakeQuant::DEEPSEEK_E4M3, FakeQuant::E4m3Pow2x32 { amax_floor: 0.0 }, FakeQuant::E2m1Ue8m0x32, FakeQuant::E2m1E4m3x16] {
        for k in [512usize, 64, 32] {
            let x = quant_rows(&mut rng, 41, k);
            let want = fq.host(&x, k);
            let (xb, out) = (g.storage_init("x", &x), g.storage(x.len() as u64));
            g.submit(&[], &[fake_quant_step(&g, fq, &xb, &out, (x.len() / k) as u32, k as u32).unwrap()]);
            let got = g.read(&out, x.len());
            let bad = got.iter().zip(&want).position(|(a, b)| a != b);
            assert!(bad.is_none(), "{fq:?} rows of {k}: element {bad:?}: {} vs {} (input {})", got[bad.unwrap()], want[bad.unwrap()], x[bad.unwrap()]);
            assert_ne!(want, x, "{fq:?}: the round trip rounds");
        }
    }
    let (xb, out) = (g.storage_init("x", &[0.0; 48]), g.storage(48));
    assert!(fake_quant_step(&g, FakeQuant::E2m1Ue8m0x32, &xb, &out, 1, 48).is_err(), "48 is not a whole number of 32-blocks");
}

/// Spec (the reference's quantizers, `kernel.py:150-172`): the floored E4M3 tier never zeroes a block; the UE8M0
/// FP4 scale is the power of two at or above `amax / 6`, so the block maximum is representable; the E4M3 FP4 scale
/// is rounded to NEAREST, so a block whose `amax / 6` rounds down clips its maximum at `6 * s`.
#[brain_testutil::test]
fn the_fake_quant_floors_and_the_e4m3_scale_clip() {
    let z = FakeQuant::DEEPSEEK_E4M3.host(&[0.0; 32], 32);
    assert!(z.iter().all(|v| *v == 0.0), "zeros stay zero under the 1e-4 floor");
    let mut blk = [0.0f32; 32];
    blk[0] = 1e-6;
    assert_eq!(FakeQuant::DEEPSEEK_E4M3.host(&blk, 32)[0], 4.0 * 2f32.powi(-22), "floor 1e-4: scale 2^-22, 1e-6 / 2^-22 = 4.19 -> 4");
    blk[0] = 3.0;
    blk[1] = 0.4;
    assert_eq!(&FakeQuant::E2m1Ue8m0x32.host(&blk, 32)[..2], &[3.0, 0.5], "scale 1/2 (3 * f32(1/6) rounds to exactly 1/2): 3 -> 6 * 1/2, 0.4 -> e2m1(0.8) = 1 -> 1/2");
    let mut b16 = [0.0f32; 16];
    // amax 6.2: amax/6 = 1.0333 rounds to e4m3 1.0 (step 0.125), so 6.2 clips to 6 * 1.0.
    b16[0] = 6.2;
    b16[1] = -1.1;
    assert_eq!(&FakeQuant::E2m1E4m3x16.host(&b16, 16)[..2], &[6.0, -1.0]);
}
