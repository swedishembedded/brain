// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! `gdn_chunk_fwd_train` with the fused tensor-core prefix (`GdnFastIds::tensor_core`)
//! against the portable whole-tensor path: the forward outputs, both histories and
//! every gradient of `gdn_chunk_bwd` agree to the TF32-split bound, the launch
//! replaces thirteen dispatches by one (the census says the fused kernel was
//! selected), and a caller that does not opt in, or a device without tensor cores
//! (the CPU and Vulkan backends here), keeps the portable sequence unchanged. The backward is two launches
//! (the reverse sweep and one kernel per (head, chunk) for everything else) in the tensor-core tier.
//!
//! Swedish Embedded AB implements tensor-core training kernels for linear-
//! attention language models for its clients. If your team needs expertise in
//! fusing the chunked forward of a recurrent layer without changing its
//! gradients beyond a stated bound, you can procure our services by sending an
//! email to info@swedishembedded.com.

use gpu_core::Gpu;
use model::gdn::{gdn_chunk_bwd, gdn_chunk_bwd_tokens, gdn_chunk_fwd_train, gdn_qk_bwd_tokens, GdnBwdIds, GdnBwdScratchBufs, GdnChunkMajorOut, GdnFastIds, GdnIds, GdnScratchTrainBufs, GdnShape};

const PIPES: &[(&str, &str)] = &[
    ("bmm", kernels::BMM),
    ("bmm_acc", kernels::BMM_ACC),
    ("gdn_chunk_cumsum_step", kernels::GDN_CHUNK_CUMSUM_STEP),
    ("gdn_decay_mask", kernels::GDN_DECAY_MASK),
    ("gdn_mask_strict_lower", kernels::GDN_MASK_STRICT_LOWER),
    ("gdn_ut_step", kernels::GDN_UT_STEP),
    ("gdn_add_identity", kernels::GDN_ADD_IDENTITY),
    ("scale_row", kernels::SCALE_ROW),
    ("gdn_row_scale_off", kernels::GDN_ROW_SCALE_OFF),
    ("gdn_decay_scale", kernels::GDN_DECAY_SCALE),
    ("gdn_state_decay", kernels::GDN_STATE_DECAY),
    ("exp", kernels::EXP),
    ("sub", kernels::SUB),
    ("mul", kernels::MUL),
    ("region_copy", kernels::REGION_COPY),
    ("gdn_ut_fwd", kernels::GDN_UT_FWD),
    ("bmm_tiled", kernels::BMM_TILED),
    ("splice_add", kernels::SPLICE_ADD),
    ("row_dot", kernels::ROW_DOT),
    ("scale_add", kernels::SCALE_ADD),
    ("gdn_chunk_reverse_cumsum_step", kernels::GDN_CHUNK_REVERSE_CUMSUM_STEP),
    ("gdn_ut_bwd_dattn0", kernels::GDN_UT_BWD_DATTN0),
    ("gdn_ut_bwd_dtmat", kernels::GDN_UT_BWD_DTMAT),
    ("gdn_mask_strict_lower_bwd", kernels::GDN_MASK_STRICT_LOWER_BWD),
    ("gdn_decay_mask_bwd", kernels::GDN_DECAY_MASK_BWD),
    ("gdn_decay_scale_bwd", kernels::GDN_DECAY_SCALE_BWD),
    ("gdn_decay_scale_bwd_last", kernels::GDN_DECAY_SCALE_BWD_LAST),
    ("gdn_state_decay_bwd_dscale", kernels::GDN_STATE_DECAY_BWD_DSCALE),
];

fn idx(g: &Gpu, name: &str) -> usize {
    g.kernel_index(name).unwrap_or_else(|| panic!("kernel '{name}' not registered"))
}

/// `Portable`: no fast kernels. `Fast`: the bit-identical fast kernels. `TensorCore`: those plus the fused prefix.
#[derive(Clone, Copy, PartialEq)]
enum Tier {
    Portable,
    Fast,
    TensorCore,
}

fn ids(g: &Gpu, tier: Tier) -> GdnIds {
    GdnIds {
        bmm: idx(g, "bmm"),
        bmm_acc: idx(g, "bmm_acc"),
        cumsum_step: idx(g, "gdn_chunk_cumsum_step"),
        decay_mask: idx(g, "gdn_decay_mask"),
        mask_strict_lower: idx(g, "gdn_mask_strict_lower"),
        ut_step: idx(g, "gdn_ut_step"),
        add_identity: idx(g, "gdn_add_identity"),
        row_scale: idx(g, "scale_row"),
        row_scale_off: idx(g, "gdn_row_scale_off"),
        decay_scale: idx(g, "gdn_decay_scale"),
        state_decay: idx(g, "gdn_state_decay"),
        exp: idx(g, "exp"),
        sub: idx(g, "sub"),
        mul: idx(g, "mul"),
        region_copy: idx(g, "region_copy"),
        fast: (tier != Tier::Portable).then(|| GdnFastIds { ut_fwd: idx(g, "gdn_ut_fwd"), bmm_tiled: idx(g, "bmm_tiled"), tensor_core: tier == Tier::TensorCore }),
    }
}

fn bwd_ids(g: &Gpu) -> GdnBwdIds {
    GdnBwdIds {
        splice_add: idx(g, "splice_add"),
        row_dot: idx(g, "row_dot"),
        scale_add: idx(g, "scale_add"),
        reverse_cumsum_step: idx(g, "gdn_chunk_reverse_cumsum_step"),
        ut_bwd_dattn0: idx(g, "gdn_ut_bwd_dattn0"),
        ut_bwd_dtmat: idx(g, "gdn_ut_bwd_dtmat"),
        mask_strict_lower_bwd: idx(g, "gdn_mask_strict_lower_bwd"),
        decay_mask_bwd: idx(g, "gdn_decay_mask_bwd"),
        decay_scale_bwd: idx(g, "gdn_decay_scale_bwd"),
        decay_scale_bwd_last: idx(g, "gdn_decay_scale_bwd_last"),
        state_decay_bwd_dscale: idx(g, "gdn_state_decay_bwd_dscale"),
    }
}

fn rand(seed: &mut u64, n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((*seed >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

/// What one training forward and backward produced.
struct Run {
    out: Vec<f32>,
    final_state: Vec<f32>,
    state_history: Vec<f32>,
    decay_hist: Vec<f32>,
    grads: Vec<(&'static str, Vec<f32>)>,
    steps: usize,
    bwd_steps: usize,
}

fn run(g: &Gpu, tier: Tier, shape: &GdnShape) -> Run {
    let (bhc, bh) = (shape.bhc() as usize, shape.bh() as usize);
    let (cn, dk, dv) = (shape.chunk as usize, shape.dk as usize, shape.dv as usize);
    let n_chunks = shape.n_chunks() as usize;
    let mut s = 99u64;
    let mut keys = rand(&mut s, bhc * cn * dk, 1.0);
    for row in keys.chunks_mut(dk) {
        let n = row.iter().map(|x| x * x).sum::<f32>().sqrt();
        row.iter_mut().for_each(|x| *x /= n);
    }
    let query = g.storage_init("q", &rand(&mut s, bhc * cn * dk, 1.0));
    let key = g.storage_init("k", &keys);
    let value = g.storage_init("v", &rand(&mut s, bhc * cn * dv, 1.0));
    let raw_g = g.storage_init("g", &rand(&mut s, bhc * cn, 0.2).iter().map(|x| -x.abs()).collect::<Vec<_>>());
    let beta = g.storage_init("beta", &rand(&mut s, bhc * cn, 0.5).iter().map(|x| x + 0.5).collect::<Vec<_>>());
    let initial_state = g.storage_init("s0", &rand(&mut s, bh * dk * dv, 0.1));
    let d_out = g.storage_init("d_out", &rand(&mut s, bhc * cn * dv, 1.0));
    let d_final = g.storage_init("d_final", &rand(&mut s, bh * dk * dv, 0.1));
    let scratch = GdnScratchTrainBufs::new(g, shape);
    let out = g.storage((bhc * cn * dv) as u64);
    let final_state = g.storage((bh * dk * dv) as u64);
    let (ids, bids) = (ids(g, tier), bwd_ids(g));
    let steps = gdn_chunk_fwd_train(g, &ids, &bids, shape, &query, &key, &value, &raw_g, &beta, &initial_state, &scratch.as_ref(), &out, &final_state);
    let n = steps.len();
    g.submit(&scratch.clears(), &steps);

    let bwd = GdnBwdScratchBufs::new_for(g, &ids, shape);
    let (d_query, d_key) = (g.storage((bhc * cn * dk) as u64), g.storage((bhc * cn * dk) as u64));
    let (d_value, d_raw_g, d_beta) = (g.storage((bhc * cn * dv) as u64), g.storage((bhc * cn) as u64), g.storage((bhc * cn) as u64));
    let d_init = g.storage((bh * dk * dv) as u64);
    let bsteps = gdn_chunk_bwd(g, &ids, &bids, shape, &query, &key, &value, &beta, &scratch.as_ref(), &d_out, &d_final, &bwd.as_ref(), &d_query, &d_key, &d_value, &d_raw_g, &d_beta, &d_init);
    let mut clears = bwd.clears();
    clears.extend([&d_query, &d_key, &d_beta]);
    let bwd_steps = bsteps.len();
    g.submit(&clears, &bsteps);

    let r = scratch.as_ref();
    Run {
        out: g.read(&out, bhc * cn * dv),
        final_state: g.read(&final_state, bh * dk * dv),
        state_history: g.read(r.state_history, (n_chunks + 1) * bh * dk * dv),
        decay_hist: g.read(r.decay_scale_hist, bhc * cn),
        grads: vec![
            ("d_query", g.read(&d_query, bhc * cn * dk)),
            ("d_key", g.read(&d_key, bhc * cn * dk)),
            ("d_value", g.read(&d_value, bhc * cn * dv)),
            ("d_raw_g", g.read(&d_raw_g, bhc * cn)),
            ("d_beta", g.read(&d_beta, bhc * cn)),
            ("d_initial_state", g.read(&d_init, bh * dk * dv)),
        ],
        steps: n,
        bwd_steps,
    }
}

/// Largest absolute difference relative to the larger of 1 and the reference's own magnitude.
fn rel_diff(a: &[f32], reference: &[f32]) -> f64 {
    let scale = reference.iter().fold(1.0f64, |m, v| m.max(v.abs() as f64));
    a.iter().zip(reference).fold(0.0f64, |m, (x, y)| m.max((*x as f64 - *y as f64).abs() / scale))
}

#[brain_testutil::test]
fn the_tensor_core_prefix_matches_the_portable_path_in_value_and_gradient_and_is_one_launch() {
    let Ok(g) = Gpu::try_new_cuda(PIPES) else {
        eprintln!("gdn_chunk_fwd_train_tc: no CUDA device on this box - nothing to run");
        return;
    };
    if !model::gdn::use_fast_kernels(&g) {
        eprintln!("gdn_chunk_fwd_train_tc: this device does not take the fast kernels - nothing to run");
        return;
    }
    if !gpu_core::provider::cuda::gdn_tensor_core_offered(&g) {
        brain_testutil::skip_unavailable("gdn_chunk_fwd_train_tc: this card is below the tensor-core GDN kernels' floor");
        return;
    }
    for (h, t, chunk) in [(6u32, 256u32, 64u32), (3, 96, 32), (2, 40, 8), (2, 40, 5), (3, 4, 1)] {
        let shape = GdnShape { b: 1, h, t, dk: 128, dv: 128, chunk };
        let (reference, fast, tc) = (run(&g, Tier::Portable, &shape), run(&g, Tier::Fast, &shape), run(&g, Tier::TensorCore, &shape));
        assert!(reference.out.iter().all(|x| x.is_finite()), "h={h} t={t} chunk={chunk}: the reference produced non-finite values");
        let tol = 2e-5;
        let check = |what: &str, a: &[f32], b: &[f32]| {
            let e = rel_diff(a, b);
            println!("h={h} t={t} chunk={chunk} {what}: {e:.2e}");
            assert!(e <= tol, "h={h} t={t} chunk={chunk}: {what} differs by {e:.3e} (bound {tol:.0e})");
        };
        check("out", &tc.out, &reference.out);
        check("final_state", &tc.final_state, &reference.final_state);
        check("state_history", &tc.state_history, &reference.state_history);
        check("decay_scale_hist", &tc.decay_hist, &reference.decay_hist);
        for ((name, got), (_, want)) in tc.grads.iter().zip(&reference.grads) {
            check(name, got, want);
        }
        // Selected, from the launch census: the prefix (7 row/mask steps, the UT solve, 3 + 2 products and
        // scalings, the intra scores = 14 with the fast UT kernel) is one step.
        assert_eq!(tc.bwd_steps, 2, "h={h} t={t} chunk={chunk}: the backward should be the sweep and one post kernel ({} steps; the portable one is {})", tc.bwd_steps, fast.bwd_steps);
        assert_eq!(fast.steps - tc.steps, 13, "h={h} t={t} chunk={chunk}: the fused prefix was not selected ({} -> {} steps)", fast.steps, tc.steps);
    }
}

/// Position of chunk-major row (`ci`, batch `b`, head `h`, row `r`) in the token-major layout.
fn tok_row(shape: &GdnShape, ci: usize, b: usize, h: usize, r: usize) -> usize {
    let (n_chunks, c, heads) = (shape.n_chunks() as usize, shape.chunk as usize, shape.h as usize);
    ((b * n_chunks + ci) * c + r) * heads + h
}

/// The token-major backward (`gdn_chunk_bwd_tokens` and `gdn_qk_bwd_tokens`) against the chunk-major one: with the
/// permutes folded into the kernels' loads and stores the arithmetic is the same, so `d_value`, `d_raw_g`, `d_beta`
/// agree to the order of a float atomic sum once permuted, `d_query` / `d_key` agree with the chunk-major gradient summed over each key
/// head's value heads and taken through the normalisation (a host transcription), and `d_initial_state` agrees.
#[brain_testutil::test]
fn the_token_major_backward_equals_the_chunk_major_one_with_the_permutes_folded() {
    let Ok(g) = Gpu::try_new_cuda(PIPES) else {
        eprintln!("gdn_chunk_fwd_train_tc: no CUDA device on this box - nothing to run");
        return;
    };
    if !model::gdn::use_fast_kernels(&g) {
        eprintln!("gdn_chunk_fwd_train_tc: this device does not take the fast kernels - nothing to run");
        return;
    }
    if !gpu_core::provider::cuda::gdn_tensor_core_offered(&g) {
        brain_testutil::skip_unavailable("gdn_chunk_fwd_train_tc: this card is below the tensor-core GDN kernels' floor");
        return;
    }
    // (batch, value heads, tokens, chunk rows, heads per key head)
    for (b, h, t, chunk, group) in [(1u32, 6u32, 256u32, 64u32, 3u32), (2, 6, 96, 32, 3), (1, 4, 40, 5, 1)] {
        let shape = GdnShape { b, h, t, dk: 128, dv: 128, chunk };
        let (bhc, bh) = (shape.bhc() as usize, shape.bh() as usize);
        let (cn, dk, dv) = (chunk as usize, 128usize, 128usize);
        let (heads, bsz) = (h as usize, b as usize);
        let nkh = heads / group as usize;
        let tokens = bsz * t as usize;
        let mut s = 5u64;
        let mut keys = rand(&mut s, bhc * cn * dk, 1.0);
        for row in keys.chunks_mut(dk) {
            let n = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            row.iter_mut().for_each(|x| *x /= n);
        }
        let query = g.storage_init("q", &rand(&mut s, bhc * cn * dk, 1.0));
        let key = g.storage_init("k", &keys);
        let value = g.storage_init("v", &rand(&mut s, bhc * cn * dv, 1.0));
        let raw_g = g.storage_init("g", &rand(&mut s, bhc * cn, 0.2).iter().map(|x| -x.abs()).collect::<Vec<_>>());
        let beta = g.storage_init("beta", &rand(&mut s, bhc * cn, 0.5).iter().map(|x| x + 0.5).collect::<Vec<_>>());
        let initial = g.storage_init("s0", &rand(&mut s, bh * dk * dv, 0.1));
        let d_out_cm_host = rand(&mut s, bhc * cn * dv, 1.0);
        let d_final = g.storage_init("d_final", &rand(&mut s, bh * dk * dv, 0.1));
        let (ids, bids) = (ids(&g, Tier::TensorCore), bwd_ids(&g));
        let scratch = GdnScratchTrainBufs::new(&g, &shape);
        let out = g.storage((bhc * cn * dv) as u64);
        let final_state = g.storage((bh * dk * dv) as u64);
        let fwd = gdn_chunk_fwd_train(&g, &ids, &bids, &shape, &query, &key, &value, &raw_g, &beta, &initial, &scratch.as_ref(), &out, &final_state);
        g.submit(&scratch.clears(), &fwd);

        // The chunk-major reference.
        let bwd = GdnBwdScratchBufs::new_for(&g, &ids, &shape);
        let d_out_cm = g.storage_init("d_out", &d_out_cm_host);
        let (d_query, d_key, d_value) = (g.storage((bhc * cn * dk) as u64), g.storage((bhc * cn * dk) as u64), g.storage((bhc * cn * dv) as u64));
        let (d_raw_g, d_beta, d_init) = (g.storage((bhc * cn) as u64), g.storage((bhc * cn) as u64), g.storage((bh * dk * dv) as u64));
        let steps = gdn_chunk_bwd(&g, &ids, &bids, &shape, &query, &key, &value, &beta, &scratch.as_ref(), &d_out_cm, &d_final, &bwd.as_ref(), &d_query, &d_key, &d_value, &d_raw_g, &d_beta, &d_init);
        assert_eq!(steps.len(), 2, "b={b} h={h} t={t} chunk={chunk}: the chunk-major tensor-core backward must be served");
        g.submit(&[], &steps);

        // The token-major form, fed d_out permuted on the host.
        let mut d_out_tok_host = vec![0f32; tokens * heads * dv];
        for blk in 0..bhc {
            let (ci, rem) = (blk / (bsz * heads), blk % (bsz * heads));
            let (bb, hh) = (rem / heads, rem % heads);
            for r in 0..cn {
                let at = tok_row(&shape, ci, bb, hh, r) * dv;
                d_out_tok_host[at..at + dv].copy_from_slice(&d_out_cm_host[(blk * cn + r) * dv..][..dv]);
            }
        }
        let d_out_tok = g.storage_init("d_out_tok", &d_out_tok_host);
        let (tq_cm, tk_cm) = (g.storage((bhc * cn * dk) as u64), g.storage((bhc * cn * dk) as u64));
        let (t_value, t_raw_g, t_beta) = (g.storage((tokens * heads * dv) as u64), g.storage((tokens * heads) as u64), g.storage((tokens * heads) as u64));
        let t_init = g.storage((bh * dk * dv) as u64);
        let cm = GdnChunkMajorOut { query_cm: &query, key_cm: &key, value_cm: &value, beta_cm: &beta };
        let tsteps = gdn_chunk_bwd_tokens(&g, &ids, &shape, &cm, &scratch.as_ref(), &d_out_tok, &d_final, &bwd.as_ref(), &tq_cm, &tk_cm, &t_value, &t_raw_g, &t_beta, &t_init)
            .unwrap_or_else(|| panic!("b={b} h={h} t={t} chunk={chunk}: the token-major tensor-core backward must be served"));
        assert_eq!(tsteps.len(), 2);
        g.submit(&[], &tsteps);

        let equal = |what: &str, a: &[f32], reference: &[f32]| {
            let e = rel_diff(a, reference);
            println!("b={b} h={h} t={t} chunk={chunk} {what}: {e:.2e}");
            // The row sums of the post kernel accumulate in shared memory with atomics, whose order varies run to run.
            assert!(e <= 2e-7, "b={b} h={h} t={t} chunk={chunk}: {what} differs by {e:.3e} between the layouts");
        };
        equal("d_initial_state", &g.read(&t_init, bh * dk * dv), &g.read(&d_init, bh * dk * dv));
        equal("d_query (chunk-major)", &g.read(&tq_cm, bhc * cn * dk), &g.read(&d_query, bhc * cn * dk));
        equal("d_key (chunk-major)", &g.read(&tk_cm, bhc * cn * dk), &g.read(&d_key, bhc * cn * dk));
        let (cm_value, cm_raw_g, cm_beta) = (g.read(&d_value, bhc * cn * dv), g.read(&d_raw_g, bhc * cn), g.read(&d_beta, bhc * cn));
        let (tok_value, tok_raw_g, tok_beta) = (g.read(&t_value, tokens * heads * dv), g.read(&t_raw_g, tokens * heads), g.read(&t_beta, tokens * heads));
        let (mut want_value, mut want_raw_g, mut want_beta) = (vec![0f32; tok_value.len()], vec![0f32; tok_raw_g.len()], vec![0f32; tok_beta.len()]);
        for blk in 0..bhc {
            let (ci, rem) = (blk / (bsz * heads), blk % (bsz * heads));
            let (bb, hh) = (rem / heads, rem % heads);
            for r in 0..cn {
                let row = tok_row(&shape, ci, bb, hh, r);
                want_value[row * dv..][..dv].copy_from_slice(&cm_value[(blk * cn + r) * dv..][..dv]);
                want_raw_g[row] = cm_raw_g[blk * cn + r];
                want_beta[row] = cm_beta[blk * cn + r];
            }
        }
        equal("d_value (token-major)", &tok_value, &want_value);
        equal("d_raw_g (token-major)", &tok_raw_g, &want_raw_g);
        equal("d_beta (token-major)", &tok_beta, &want_beta);

        // The query / key leg against a host transcription of the group sum and the normalisation adjoint.
        let raw_q = rand(&mut s, tokens * nkh * 128, 1.0);
        let raw_k = rand(&mut s, tokens * nkh * 128, 1.0);
        let (rq, rk) = (g.storage_init("raw_q", &raw_q), g.storage_init("raw_k", &raw_k));
        let (d_query_tok, d_key_tok) = (g.storage((tokens * nkh * 128) as u64), g.storage((tokens * nkh * 128) as u64));
        let qk = gdn_qk_bwd_tokens(&g, &ids, &shape, group, 1e-6, &tq_cm, &tk_cm, &rq, &rk, &d_query_tok, &d_key_tok).expect("the fused query/key backward must be served");
        g.submit(&[], &[qk]);
        for (what, cm_grad, raw, got) in [("d_query", g.read(&tq_cm, bhc * cn * dk), &raw_q, g.read(&d_query_tok, tokens * nkh * 128)), ("d_key", g.read(&tk_cm, bhc * cn * dk), &raw_k, g.read(&d_key_tok, tokens * nkh * 128))] {
            let mut want = vec![0f32; got.len()];
            for tok in 0..tokens {
                let (bb, ti) = (tok / t as usize, tok % t as usize);
                let (ci, r) = (ti / cn, ti % cn);
                for hs in 0..nkh {
                    let mut dn = vec![0f64; 128];
                    for gi in 0..group as usize {
                        let blk = ci * bsz * heads + bb * heads + hs * group as usize + gi;
                        for (e, slot) in dn.iter_mut().enumerate() {
                            *slot += cm_grad[(blk * cn + r) * 128 + e] as f64;
                        }
                    }
                    let x = &raw[(tok * nkh + hs) * 128..][..128];
                    let inv = 1.0 / (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() + 1e-6).sqrt();
                    let adotx: f64 = x.iter().zip(&dn).map(|(xv, d)| d * *xv as f64).sum();
                    for e in 0..128 {
                        want[(tok * nkh + hs) * 128 + e] = (inv * (dn[e] - x[e] as f64 * inv * inv * adotx)) as f32;
                    }
                }
            }
            let e = rel_diff(&got, &want);
            println!("b={b} h={h} t={t} chunk={chunk} {what} (token-major, normalised): {e:.2e}");
            assert!(e <= 1e-5, "b={b} h={h} t={t} chunk={chunk}: {what} differs by {e:.3e} from the host transcription");
        }
    }
}

/// The tensor-core recurrence writing its output token-major (`out_token_major`) gives the chunk-major result
/// permuted, for the training and the inference token-major forwards, and says so in the returned flag.
#[brain_testutil::test]
fn the_recurrence_output_can_be_written_token_major_and_matches_the_chunk_major_one() {
    let Ok(g) = Gpu::try_new_cuda(PIPES) else {
        eprintln!("gdn_chunk_fwd_train_tc: no CUDA device on this box - nothing to run");
        return;
    };
    if !model::gdn::use_fast_kernels(&g) {
        eprintln!("gdn_chunk_fwd_train_tc: this device does not take the fast kernels - nothing to run");
        return;
    }
    if !gpu_core::provider::cuda::gdn_tensor_core_offered(&g) {
        brain_testutil::skip_unavailable("gdn_chunk_fwd_train_tc: this card is below the tensor-core GDN kernels' floor");
        return;
    }
    use model::gdn::{gdn_chunk_fwd_tokens, gdn_chunk_fwd_train_tokens, GdnTokScratchBufs, GdnTokenInputs};
    for (b, h, t, chunk, group) in [(1u32, 6u32, 256u32, 64u32, 3u32), (2, 6, 96, 32, 3)] {
        let shape = GdnShape { b, h, t, dk: 128, dv: 128, chunk };
        let (bhc, bh) = (shape.bhc() as usize, shape.bh() as usize);
        let (cn, heads, bsz, nkh) = (chunk as usize, h as usize, b as usize, (h / group) as usize);
        let tokens = bsz * t as usize;
        let mut s = 21u64;
        let q = g.storage_init("q", &rand(&mut s, tokens * nkh * 128, 1.0));
        let k = g.storage_init("k", &rand(&mut s, tokens * nkh * 128, 1.0));
        let v = g.storage_init("v", &rand(&mut s, tokens * heads * 128, 1.0));
        let raw_g = g.storage_init("g", &rand(&mut s, tokens * heads, 0.2).iter().map(|x| -x.abs()).collect::<Vec<_>>());
        let beta = g.storage_init("beta", &rand(&mut s, tokens * heads, 0.5).iter().map(|x| x + 0.5).collect::<Vec<_>>());
        let initial = g.storage_init("s0", &rand(&mut s, bh * 128 * 128, 0.1));
        let (ids, bids) = (ids(&g, Tier::TensorCore), bwd_ids(&g));
        let tok = GdnTokenInputs { query: &q, key: &k, value: &v, raw_g: &raw_g, beta: &beta, group, l2_eps: 1e-6 };
        let len = bhc * cn * 128;
        let mut outs: Vec<Vec<f32>> = Vec::new();
        for train in [true, false] {
            for want_tok in [false, true] {
                let (qcm, kcm, vcm, bcm) = (g.storage(len as u64), g.storage(len as u64), g.storage(len as u64), g.storage((bhc * cn) as u64));
                let out = g.storage(len as u64);
                let fin = g.storage((bh * 128 * 128) as u64);
                let flag = if train {
                    let scratch = GdnScratchTrainBufs::new(&g, &shape);
                    let cm = GdnChunkMajorOut { query_cm: &qcm, key_cm: &kcm, value_cm: &vcm, beta_cm: &bcm };
                    let (steps, flag) = gdn_chunk_fwd_train_tokens(&g, &ids, &bids, &shape, &tok, &cm, &initial, &scratch.as_ref(), &out, &fin, want_tok).expect("served");
                    g.submit(&scratch.clears(), &steps);
                    flag
                } else {
                    let scratch = GdnTokScratchBufs::new(&g, &shape);
                    let (steps, flag) = gdn_chunk_fwd_tokens(&g, &ids, &shape, &tok, &qcm, &kcm, &initial, &scratch.as_ref(), &out, &fin, want_tok).expect("served");
                    g.submit(&[], &steps);
                    flag
                };
                assert_eq!(flag, want_tok, "b={b} train={train}: the tensor-core recurrence must honour the token-major request");
                let mut o = g.read(&out, len);
                if flag {
                    // Back to chunk-major on the host for the comparison.
                    let mut cm = vec![0f32; len];
                    let n_chunks = (t / chunk) as usize;
                    for blk in 0..bhc {
                        let (ci, rem) = (blk / (bsz * heads), blk % (bsz * heads));
                        let (bb, hh) = (rem / heads, rem % heads);
                        for r in 0..cn {
                            let row = ((bb * n_chunks + ci) * cn + r) * heads + hh;
                            cm[(blk * cn + r) * 128..][..128].copy_from_slice(&o[row * 128..][..128]);
                        }
                    }
                    o = cm;
                }
                outs.push(o);
            }
        }
        for (i, o) in outs.iter().enumerate() {
            let e = rel_diff(o, &outs[0]);
            println!("b={b} h={h} variant {i}: {e:.2e}");
            assert!(e == 0.0, "b={b}: variant {i} differs from the chunk-major training output by {e:.3e}");
        }
    }
}

/// The serving prefill forward in its bf16 form (`gdn_prefill` candidate `bf16`: bf16 operands, fp32 accumulation and state)
/// against the exact TF32 form, on a full chunk, on a short remainder chunk of an even and an odd length (the bf16
/// `intra` rows are not 16-byte aligned there), and with a non-zero initial state: both outputs agree within a few bf16
/// rounding steps (2^-9) of the output's rms, and the forward really runs the bf16 kernels.
#[brain_testutil::test]
fn the_bf16_prefill_form_matches_the_exact_form_within_a_few_bf16_steps() {
    let g = gpu_core::testgpu::dev(PIPES);
    if !model::gdn::use_fast_kernels(&g) || g.caps().arch.compute_capability.is_none_or(|cc| cc < (8, 0)) {
        brain_testutil::skip_unavailable("a device with bf16 tensor cores");
        return;
    }
    use model::gdn::{gdn_chunk_fwd_tokens, GdnTokScratchBufs, GdnTokenInputs};
    let ids = ids(&g, Tier::TensorCore);
    // (value heads, key-head group, tokens, chunk): 4 chunks of 64, then one chunk of 24 (even) and of 21 (odd).
    for (h, group, t, chunk) in [(6u32, 3u32, 256u32, 64u32), (6, 3, 24, 24), (4, 2, 21, 21)] {
        let shape = GdnShape { b: 1, h, t, dk: 128, dv: 128, chunk };
        let (bhc, bh) = (shape.bhc() as usize, shape.bh() as usize);
        let (heads, nkh, tokens) = (h as usize, (h / group) as usize, t as usize);
        let mut s = 5u64 + u64::from(t);
        let q = g.storage_init("q", &rand(&mut s, tokens * nkh * 128, 1.0));
        let k = g.storage_init("k", &rand(&mut s, tokens * nkh * 128, 1.0));
        let v = g.storage_init("v", &rand(&mut s, tokens * heads * 128, 1.0));
        let raw_g = g.storage_init("g", &rand(&mut s, tokens * heads, 0.2).iter().map(|x| -x.abs()).collect::<Vec<_>>());
        let beta = g.storage_init("beta", &rand(&mut s, tokens * heads, 0.5).iter().map(|x| x + 0.5).collect::<Vec<_>>());
        let initial = g.storage_init("s0", &rand(&mut s, bh * 128 * 128, 0.1));
        let tok = GdnTokenInputs { query: &q, key: &k, value: &v, raw_g: &raw_g, beta: &beta, group, l2_eps: 1e-6 };
        let len = bhc * chunk as usize * 128;
        let (qcm, kcm) = (g.storage(len as u64), g.storage(len as u64));
        let (out, fin) = (g.storage(len as u64), g.storage((bh * 128 * 128) as u64));
        let scratch = GdnTokScratchBufs::new(&g, &shape);
        let run = |form: &str| {
            let _pin = gpu_core::pin_candidate("gdn_prefill", form);
            let (steps, token_major) = gdn_chunk_fwd_tokens(&g, &ids, &shape, &tok, &qcm, &kcm, &initial, &scratch.as_ref(), &out, &fin, true).expect("served");
            assert!(token_major, "the recurrence writes token-major rows");
            g.reset_kernel_times();
            g.set_kernel_timing(true);
            g.submit(&[], &steps);
            g.poll_wait();
            let ran: Vec<String> = g.kernel_times().unwrap_or_default().into_iter().map(|r| r.0).collect();
            (g.read(&out, len), g.read(&fin, bh * 128 * 128), ran)
        };
        let (exact_out, exact_fin, exact_ran) = run("exact");
        let (bf_out, bf_fin, bf_ran) = run("bf16");
        assert!(exact_ran.iter().any(|k| k.contains("gdn_chunk_loop_tc")), "exact form ran {exact_ran:?}");
        assert!(bf_ran.iter().any(|k| k.contains("gdn_chunk_loop_bf16")) && bf_ran.iter().any(|k| k.contains("gdn_chunk_prep_tok_bf16")), "bf16 form ran {bf_ran:?}");
        let rms = |a: &[f32]| (a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / a.len() as f64).sqrt();
        let err = |a: &[f32], r: &[f32]| rms(&a.iter().zip(r).map(|(x, y)| x - y).collect::<Vec<_>>()) / rms(r);
        let (e_out, e_fin) = (err(&bf_out[..tokens * heads * 128], &exact_out[..tokens * heads * 128]), err(&bf_fin, &exact_fin));
        // Measured 3.1e-3 .. 4.0e-3 on these shapes: a few 2^-9 = 1.95e-3 steps (operands rounded to bf16, accumulation fp32).
        let bound = 4.0 / 512.0;
        println!("bf16 vs exact prefill, t={t} chunk={chunk}: output {e_out:.3e}, final state {e_fin:.3e}");
        assert!(e_out < bound && e_fin < bound, "t={t} chunk={chunk}: output error {e_out:.3e}, final state error {e_fin:.3e}, bound {bound:.3e}");
    }
}

/// The serving prefill forward at the production shape (48 value heads of 128, 8192 tokens, chunks of 64): a bench for
/// `ncu -k regex:<kernel> -c 1` on the kernel's own binary instead of a model server, and a wall-clock per-launch figure.
/// `cargo test --release -p brain-model --test gdn_chunk_fwd_train_tc -- --ignored --nocapture production_shape`.
#[brain_testutil::test]
#[ignore = "a bench at the production shape, run by hand"]
fn production_shape_prefill_forward_bench() {
    let g = gpu_core::testgpu::dev(PIPES);
    if !model::gdn::use_fast_kernels(&g) {
        return;
    }
    use model::gdn::{gdn_chunk_fwd_tokens, GdnTokScratchBufs, GdnTokenInputs};
    let (h, t, chunk, group) = (48u32, 8192u32, 64u32, 3u32);
    let shape = GdnShape { b: 1, h, t, dk: 128, dv: 128, chunk };
    let (bhc, bh) = (shape.bhc() as usize, shape.bh() as usize);
    let (heads, nkh) = (h as usize, (h / group) as usize);
    let tokens = t as usize;
    let mut s = 21u64;
    let q = g.storage_init("q", &rand(&mut s, tokens * nkh * 128, 1.0));
    let k = g.storage_init("k", &rand(&mut s, tokens * nkh * 128, 1.0));
    let v = g.storage_init("v", &rand(&mut s, tokens * heads * 128, 1.0));
    let raw_g = g.storage_init("g", &rand(&mut s, tokens * heads, 0.2).iter().map(|x| -x.abs()).collect::<Vec<_>>());
    let beta = g.storage_init("beta", &rand(&mut s, tokens * heads, 0.5).iter().map(|x| x + 0.5).collect::<Vec<_>>());
    let initial = g.storage_init("s0", &rand(&mut s, bh * 128 * 128, 0.1));
    let ids = ids(&g, Tier::TensorCore);
    let tok = GdnTokenInputs { query: &q, key: &k, value: &v, raw_g: &raw_g, beta: &beta, group, l2_eps: 1e-6 };
    let len = bhc * chunk as usize * 128;
    let (qcm, kcm) = (g.storage(len as u64), g.storage(len as u64));
    let out = g.storage(len as u64);
    let fin = g.storage((bh * 128 * 128) as u64);
    let scratch = GdnTokScratchBufs::new(&g, &shape);
    let run = || {
        let (steps, _) = gdn_chunk_fwd_tokens(&g, &ids, &shape, &tok, &qcm, &kcm, &initial, &scratch.as_ref(), &out, &fin, true).expect("served");
        g.submit(&[], &steps);
        g.poll_wait();
    };
    g.prepare_gdn_prefill();
    println!("measured selection: {:?}", g.gdn_prefill_choice());
    let reps = 5;
    let mut outs = Vec::new();
    for candidate in ["tc", "bf16"] {
        let _pin = gpu_core::pin_candidate("gdn_prefill", candidate);
        run();
        let start = std::time::Instant::now();
        for _ in 0..reps {
            run();
        }
        println!("gdn prefill forward ({candidate}), {t} tokens x {h} heads: {:.3} ms a layer", start.elapsed().as_secs_f64() * 1e3 / reps as f64);
        outs.push((g.read(&out, len), g.read(&fin, bh * 128 * 128)));
    }
    let rms = |a: &[f32]| (a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / a.len() as f64).sqrt();
    let err = |a: &[f32], r: &[f32]| (a.iter().zip(r).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>() / a.len() as f64).sqrt() / rms(r);
    println!("bf16 vs exact: out relative rms error {:.3e}, final state {:.3e}", err(&outs[1].0, &outs[0].0), err(&outs[1].1, &outs[0].1));
}

/// The warpgroup recurrence (`gdn_chunk_loop_wg`) against the `mma.sync` one (`gdn_chunk_loop_bf16`) on the same prepared
/// operands at the production shape: output and final state agree to bf16 resolution, and the device time of each.
/// `make test/one P=brain-model T=gdn_chunk_fwd_train_tc ARGS="--ignored --nocapture loop_wg"`.
#[brain_testutil::test]
#[ignore = "a bench at the production shape, run by hand"]
fn loop_wg_matches_the_mma_sync_recurrence_at_the_production_shape() {
    use gpu_core::provider::cuda::{self, GdnTokenLayout};
    let g = gpu_core::testgpu::dev(PIPES);
    if g.caps().arch.compute_capability.is_none_or(|cc| cc < (9, 0)) {
        brain_testutil::skip_unavailable("a Hopper device");
        return;
    }
    let (h, t, c, group) = (48u32, 8192u32, 64u32, 3u32);
    let n_chunks = t / c;
    let (bh, bhc) = (h, h * n_chunks);
    let (hs, ts, cs) = (h as usize, t as usize, c as usize);
    let scale = 1.0 / 128f32.sqrt();
    let layout = GdnTokenLayout { bhc, c_len: c, n_chunks, heads: h, group, head_dim: 128, scale, eps: 1e-6 };
    let mut s = 33u64;
    let nkh = hs / group as usize;
    let q = g.storage_init("q", &rand(&mut s, ts * nkh * 128, 1.0));
    let k = g.storage_init("k", &rand(&mut s, ts * nkh * 128, 1.0));
    let v = g.storage_init("v", &rand(&mut s, ts * hs * 128, 1.0));
    let raw_g = g.storage_init("g", &rand(&mut s, ts * hs, 0.2).iter().map(|x| -x.abs()).collect::<Vec<_>>());
    let beta = g.storage_init("beta", &rand(&mut s, ts * hs, 0.5).iter().map(|x| x + 0.5).collect::<Vec<_>>());
    let initial = g.storage_init("s0", &rand(&mut s, bh as usize * 128 * 128, 0.1));
    let len = bhc as usize * cs * 128;
    let (g_cs, exp_g_cs) = (g.storage(u64::from(bhc * c)), g.storage(u64::from(bhc * c)));
    let (u, w, intra) = (g.storage(len as u64), g.storage(len as u64), g.storage(u64::from(bhc * c * c)));
    let (qcm, kcm) = (g.storage(len as u64), g.storage(len as u64));
    let prep_bufs = [&q, &k, &v, &raw_g, &beta, &g_cs, &exp_g_cs, &u, &w, &intra, &qcm, &kcm];
    g.submit(&[], &[cuda::gdn_chunk_prep_tok_bf16_step(&g, &prep_bufs, layout).expect("prep")]);
    g.poll_wait();
    let run = |wg: bool| {
        let out = g.storage(len as u64);
        let fin = g.storage(bh as u64 * 128 * 128);
        let bufs = [&kcm, &qcm, &w, &u, &g_cs, &exp_g_cs, &intra, &initial, &out, &fin];
        let step = if wg { cuda::gdn_chunk_loop_wg_step(&g, &bufs, bh, c, 128, 128, n_chunks, scale, h) } else { cuda::gdn_chunk_loop_bf16_step(&g, &bufs, bh, c, 128, 128, n_chunks, scale, h) }.expect("loop");
        g.submit(&[], &[step]);
        g.poll_wait();
        g.set_kernel_timing(true);
        g.reset_kernel_times();
        let reps = 5;
        for _ in 0..reps {
            g.submit(&[], &[if wg { cuda::gdn_chunk_loop_wg_step(&g, &bufs, bh, c, 128, 128, n_chunks, scale, h) } else { cuda::gdn_chunk_loop_bf16_step(&g, &bufs, bh, c, 128, 128, n_chunks, scale, h) }.expect("loop")]);
            g.poll_wait();
        }
        let ms: f64 = g.kernel_times().unwrap_or_default().iter().filter(|r| r.0.contains("gdn_chunk_loop")).map(|r| r.1).sum::<f64>() / reps as f64;
        g.set_kernel_timing(false);
        (g.read(&out, len), g.read(&fin, bh as usize * 128 * 128), ms)
    };
    let (ref_out, ref_fin, ref_ms) = run(false);
    let (wg_out, wg_fin, wg_ms) = run(true);
    let rms = |a: &[f32]| (a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / a.len() as f64).sqrt();
    let err = |a: &[f32], r: &[f32]| (a.iter().zip(r).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>() / a.len() as f64).sqrt() / rms(r);
    println!("loop mma.sync {ref_ms:.3} ms, loop wgmma {wg_ms:.3} ms; output error {:.3e}, final state error {:.3e}", err(&wg_out, &ref_out), err(&wg_fin, &ref_fin));
    assert!(err(&wg_out, &ref_out) < 4.0 / 512.0 && err(&wg_fin, &ref_fin) < 4.0 / 512.0);
}
