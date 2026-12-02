// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! `model::gdn::gdn_chunk_fwd` vs. a host **f64** oracle, on a tiny synthetic
//! shape with pairwise-distinct `B,H,T,Dk,Dv,C` (a toy shape where dims
//! coincide can hide a head/width swap that a real port would carry into the
//! checkpoint). `B=1,H=2,T=8,Dk=3,Dv=4,C=4` gives TWO
//! chunks, so the sequential across-chunk state carry (step 10) is actually
//! exercised, not vacuously skipped.
//!
//! The oracle below is a plain nested-loop transcription of
//! `torch_chunk_gated_delta_rule` (`transformers/models/qwen3_5_moe/
//! modeling_qwen3_5_moe.py`), independently re-derived from the reference
//! source rather than mirroring `model::gdn`'s kernel decomposition — this is
//! the finite-difference-gradcheck-oracle exception in `AGENTS.md`, applied
//! to a forward oracle. It matches the reference LITERALLY, including the
//! easy-to-miss reassignment `value = attn @ v_beta` (step 8): every later
//! `value`/`v_i` in the reference (`v_new = v_i - v_prime`) means THIS
//! reassigned tensor, never the function's original `value` parameter.
//!
//! Run on both backends (a barrier-crossing bug can return silently-wrong
//! results on exactly one backend):
//!   cargo test -p brain-model --test gdn_chunk_fwd
//!   BRAIN_DEVICE=cpu cargo test -p brain-model --test gdn_chunk_fwd

use data::rng::{random_seed, Lcg};
use gpu_core::Gpu;
use model::gdn::{gdn_chunk_fwd, GdnIds, GdnScratch, GdnShape};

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
];

fn idx(g: &Gpu, name: &str) -> usize {
    g.kernel_index(name).unwrap_or_else(|| panic!("kernel '{name}' not registered"))
}

fn ids(g: &Gpu) -> GdnIds {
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
        fast: None,
    }
}

/// Host f64 oracle: `torch_chunk_gated_delta_rule`, one `(b,h)` at a time,
/// plain nested loops, natural `[b,h,t,d]` indexing (NOT this module's
/// chunk-major device layout -- the two are reconciled by the test's own
/// index-conversion helpers). Returns `(core_attn_out, final_state)`, both
/// natural-layout.
#[allow(clippy::too_many_arguments)]
fn host_oracle(
    bn: usize,
    hn: usize,
    tn: usize,
    dk: usize,
    dv: usize,
    cn: usize,
    q: &[f64],
    k: &[f64],
    v: &[f64],
    g_raw: &[f64],
    beta: &[f64],
    init_state: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let n_chunks = tn / cn;
    let scale = 1.0f64 / (dk as f64).sqrt();
    let iq = |b: usize, h: usize, t: usize, d: usize| ((b * hn + h) * tn + t) * dk + d;
    let iv = |b: usize, h: usize, t: usize, d: usize| ((b * hn + h) * tn + t) * dv + d;
    let ig = |b: usize, h: usize, t: usize| (b * hn + h) * tn + t;
    let ist = |b: usize, h: usize, dki: usize, dvi: usize| ((b * hn + h) * dk + dki) * dv + dvi;
    let iout = |b: usize, h: usize, t: usize, d: usize| ((b * hn + h) * tn + t) * dv + d;

    let mut out = vec![0f64; bn * hn * tn * dv];
    let mut state = init_state.to_vec();

    for b in 0..bn {
        for h in 0..hn {
            for c in 0..n_chunks {
                let mut qs = vec![vec![0f64; dk]; cn]; // query, GLOBALLY scaled (step 1)
                let mut kraw = vec![vec![0f64; dk]; cn];
                let mut kb = vec![vec![0f64; dk]; cn]; // k_beta
                let mut vb = vec![vec![0f64; dv]; cn]; // v_beta
                let mut gg = vec![0f64; cn];
                for i in 0..cn {
                    let t = c * cn + i;
                    let bt = beta[ig(b, h, t)];
                    for d in 0..dk {
                        let qv = q[iq(b, h, t, d)] * scale;
                        qs[i][d] = qv;
                        let kv = k[iq(b, h, t, d)];
                        kraw[i][d] = kv;
                        kb[i][d] = kv * bt;
                    }
                    for d in 0..dv {
                        vb[i][d] = v[iv(b, h, t, d)] * bt;
                    }
                    gg[i] = g_raw[ig(b, h, t)];
                }
                // g_cs: per-chunk cumsum.
                let mut gcs = vec![0f64; cn];
                gcs[0] = gg[0];
                for i in 1..cn {
                    gcs[i] = gcs[i - 1] + gg[i];
                }
                // decay_mask[i,j] = exp(gcs[i]-gcs[j]) for j<=i else 0.
                let mut dm = vec![vec![0f64; cn]; cn];
                for (i, row) in dm.iter_mut().enumerate() {
                    for (j, cell) in row.iter_mut().enumerate().take(i + 1) {
                        *cell = (gcs[i] - gcs[j]).exp();
                    }
                }
                // attn0[i,j] = -(k_beta[i].key[j])*decay_mask[i,j] for j<i else 0.
                let mut attn0 = vec![vec![0f64; cn]; cn];
                for i in 0..cn {
                    for j in 0..i {
                        let dot: f64 = (0..dk).map(|d| kb[i][d] * kraw[j][d]).sum();
                        attn0[i][j] = -dot * dm[i][j];
                    }
                }
                // UT-transform: forward substitution, then += I.
                let mut tmat = vec![vec![0f64; cn]; cn];
                for i in 1..cn {
                    for j in 0..i {
                        let mut acc = attn0[i][j];
                        for kk in (j + 1)..i {
                            acc += attn0[i][kk] * tmat[kk][j];
                        }
                        tmat[i][j] = acc;
                    }
                }
                for (i, row) in tmat.iter_mut().enumerate() {
                    row[i] += 1.0;
                }
                // u = T_mat @ v_beta -- REASSIGNS the reference's "value".
                let mut u = vec![vec![0f64; dv]; cn];
                for i in 0..cn {
                    for d in 0..dv {
                        u[i][d] = (0..cn).map(|j| tmat[i][j] * vb[j][d]).sum();
                    }
                }
                // k_cumdecay = T_mat @ (k_beta * exp(g_cs)).
                let mut kg = vec![vec![0f64; dk]; cn];
                for i in 0..cn {
                    let eg = gcs[i].exp();
                    for d in 0..dk {
                        kg[i][d] = kb[i][d] * eg;
                    }
                }
                let mut w = vec![vec![0f64; dk]; cn];
                for i in 0..cn {
                    for d in 0..dk {
                        w[i][d] = (0..cn).map(|j| tmat[i][j] * kg[j][d]).sum();
                    }
                }
                // intra_scores[i,j] = (q_i.k_j)*decay_mask[i,j] (q already scaled).
                let mut intra = vec![vec![0f64; cn]; cn];
                for (i, row) in intra.iter_mut().enumerate() {
                    for (j, cell) in row.iter_mut().enumerate() {
                        let dot: f64 = (0..dk).map(|d| qs[i][d] * kraw[j][d]).sum();
                        *cell = dot * dm[i][j];
                    }
                }
                // v_prime = k_cumdecay @ state (state BEFORE this chunk's update).
                let mut v_prime = vec![vec![0f64; dv]; cn];
                for i in 0..cn {
                    for d in 0..dv {
                        v_prime[i][d] = (0..dk).map(|dd| w[i][dd] * state[ist(b, h, dd, d)]).sum();
                    }
                }
                // v_new = u - v_prime  (NOT the original raw value -- see module doc).
                let mut v_new = vec![vec![0f64; dv]; cn];
                for i in 0..cn {
                    for d in 0..dv {
                        v_new[i][d] = u[i][d] - v_prime[i][d];
                    }
                }
                // attn_inter = (q * exp(g_cs)) @ state.
                let mut attn_inter = vec![vec![0f64; dv]; cn];
                for i in 0..cn {
                    let eg = gcs[i].exp();
                    for d in 0..dv {
                        attn_inter[i][d] = (0..dk).map(|dd| qs[i][dd] * eg * state[ist(b, h, dd, d)]).sum();
                    }
                }
                // core_out = attn_inter + intra_scores @ v_new.
                for i in 0..cn {
                    let t = c * cn + i;
                    for d in 0..dv {
                        let acc: f64 = (0..cn).map(|j| intra[i][j] * v_new[j][d]).sum();
                        out[iout(b, h, t, d)] = attn_inter[i][d] + acc;
                    }
                }
                // state = state*exp(g_cs[-1]) + (key*exp(g_cs[-1]-g_cs))^T @ v_new.
                let g_last = gcs[cn - 1];
                let decay = g_last.exp();
                let mut new_state = vec![0f64; dk * dv];
                for dd in 0..dk {
                    for d in 0..dv {
                        new_state[dd * dv + d] = state[ist(b, h, dd, d)] * decay;
                    }
                }
                for i in 0..cn {
                    let dscale = (g_last - gcs[i]).exp();
                    for dd in 0..dk {
                        let dkv = kraw[i][dd] * dscale;
                        for d in 0..dv {
                            new_state[dd * dv + d] += dkv * v_new[i][d];
                        }
                    }
                }
                for dd in 0..dk {
                    for d in 0..dv {
                        state[ist(b, h, dd, d)] = new_state[dd * dv + d];
                    }
                }
            }
        }
    }
    (out, state)
}

/// This module's own chunk-major device layout (see `model::gdn`'s doc):
/// `bhc = chunk*(B*H) + b*H + h` is the outermost flat batch axis.
fn to_chunk_major_d(b: usize, h: usize, c: usize, i: usize, d: usize, hn: usize, cn: usize, bh: usize, dd: usize) -> usize {
    let bhc = c * bh + b * hn + h;
    (bhc * cn + i) * dd + d
}
fn to_chunk_major(b: usize, h: usize, c: usize, i: usize, hn: usize, cn: usize, bh: usize) -> usize {
    let bhc = c * bh + b * hn + h;
    bhc * cn + i
}

/// Natural `[b,h,t,d]` host inputs -> `model::gdn`'s chunk-major device
/// layout, for the five per-token buffers `gdn_chunk_fwd` reads.
fn pack_chunk_major(shape: &GdnShape, q_h: &[f32], k_h: &[f32], v_h: &[f32], g_h: &[f32], beta_h: &[f32]) -> [Vec<f32>; 5] {
    let (bn, hn, tn) = (shape.b as usize, shape.h as usize, shape.t as usize);
    let (dk, dv, cn) = (shape.dk as usize, shape.dv as usize, shape.chunk as usize);
    let (bh, bhc) = (shape.bh() as usize, shape.bhc() as usize);
    let mut q_cm = vec![0f32; bhc * cn * dk];
    let mut k_cm = vec![0f32; bhc * cn * dk];
    let mut v_cm = vec![0f32; bhc * cn * dv];
    let mut g_cm = vec![0f32; bhc * cn];
    let mut beta_cm = vec![0f32; bhc * cn];
    for b in 0..bn {
        for h in 0..hn {
            for c in 0..tn / cn {
                for i in 0..cn {
                    let t = c * cn + i;
                    for d in 0..dk {
                        q_cm[to_chunk_major_d(b, h, c, i, d, hn, cn, bh, dk)] = q_h[((b * hn + h) * tn + t) * dk + d];
                        k_cm[to_chunk_major_d(b, h, c, i, d, hn, cn, bh, dk)] = k_h[((b * hn + h) * tn + t) * dk + d];
                    }
                    for d in 0..dv {
                        v_cm[to_chunk_major_d(b, h, c, i, d, hn, cn, bh, dv)] = v_h[((b * hn + h) * tn + t) * dv + d];
                    }
                    g_cm[to_chunk_major(b, h, c, i, hn, cn, bh)] = g_h[(b * hn + h) * tn + t];
                    beta_cm[to_chunk_major(b, h, c, i, hn, cn, bh)] = beta_h[(b * hn + h) * tn + t];
                }
            }
        }
    }
    [q_cm, k_cm, v_cm, g_cm, beta_cm]
}

/// Allocate this module's scratch at `shape`, run [`gdn_chunk_fwd`] over the
/// chunk-major inputs and read `(out, final_state)` back, along with the
/// dispatch count the step list came to (pinned by the caller).
///
/// Scratch buffer sizes are documented here at the point of allocation, per
/// `GdnScratch`'s own doc: `bhc = B*H*n_chunks`, `bh = B*H`, `c = chunk`.
fn run_chunk_fwd(g: &Gpu, ids: &GdnIds, shape: &GdnShape, cm: &[Vec<f32>; 5], init_state_h: &[f32]) -> (Vec<f32>, Vec<f32>, usize) {
    let (dk, dv, cn) = (shape.dk as usize, shape.dv as usize, shape.chunk as usize);
    let (bh, bhc) = (shape.bh() as usize, shape.bhc() as usize);

    let query = g.storage_init("query", &cm[0]);
    let key = g.storage_init("key", &cm[1]);
    let value = g.storage_init("value", &cm[2]);
    let raw_g = g.storage_init("raw_g", &cm[3]);
    let beta = g.storage_init("beta", &cm[4]);
    let initial_state = g.storage_init("initial_state", init_state_h);

    let g_cs = g.storage((bhc * cn) as u64);
    let exp_g_cs = g.storage((bhc * cn) as u64);
    let k_beta = g.storage((bhc * cn * dk) as u64);
    let v_beta = g.storage((bhc * cn * dv) as u64);
    let k_beta_decay = g.storage((bhc * cn * dk) as u64);
    let decay_mask = g.storage((bhc * cn * cn) as u64);
    let raw_attn0 = g.storage((bhc * cn * cn) as u64);
    let attn0 = g.storage((bhc * cn * cn) as u64);
    let t_mat = g.storage((bhc * cn * cn) as u64);
    let u = g.storage((bhc * cn * dv) as u64);
    let w = g.storage((bhc * cn * dk) as u64);
    let raw_intra = g.storage((bhc * cn * cn) as u64);
    let intra_scores = g.storage((bhc * cn * cn) as u64);
    let q_scaled = g.storage((bh * cn * dk) as u64);
    let decay_scale = g.storage((bh * cn) as u64);
    let decayed_k = g.storage((bh * cn * dk) as u64);
    let v_prime = g.storage((bh * cn * dv) as u64);
    let v_new = g.storage((bh * cn * dv) as u64);

    let scratch = GdnScratch {
        g_cs: &g_cs,
        exp_g_cs: &exp_g_cs,
        k_beta: &k_beta,
        v_beta: &v_beta,
        k_beta_decay: &k_beta_decay,
        decay_mask: &decay_mask,
        raw_attn0: &raw_attn0,
        attn0: &attn0,
        t_mat: &t_mat,
        u: &u,
        w: &w,
        raw_intra: &raw_intra,
        intra_scores: &intra_scores,
        q_scaled: &q_scaled,
        decay_scale: &decay_scale,
        decayed_k: &decayed_k,
        v_prime: &v_prime,
        v_new: &v_new,
    };

    let out = g.storage((bhc * cn * dv) as u64);
    let final_state = g.storage((bh * dk * dv) as u64);
    let steps = gdn_chunk_fwd(g, ids, shape, &query, &key, &value, &raw_g, &beta, &initial_state, &scratch, &out, &final_state);
    let n_steps = steps.len();
    // t_mat MUST be cleared before the UT-transform loop -- see gdn_chunk_fwd's doc.
    g.submit(&[&t_mat], &steps);

    (g.read(&out, bhc * cn * dv), g.read(&final_state, bh * dk * dv), n_steps)
}

/// Compare a device `(out, final_state)` against the host oracle's own
/// natural-layout result, converting the device's chunk-major `out` back.
///
/// Reports the WORST element, not the first one over `tol`: this comparison
/// guards a numerical-conditioning property, and a conditioning failure is
/// spread unevenly over the output (worst where the triangular solve's
/// intermediate terms are largest), so the first violation in index order can
/// be orders of magnitude milder than the real damage.
fn check(name: &str, shape: &GdnShape, got_out_cm: &[f32], got_state: &[f32], want_out: &[f64], want_state: &[f64], tol: f64) {
    let (bn, hn, tn) = (shape.b as usize, shape.h as usize, shape.t as usize);
    let (dv, cn, bh) = (shape.dv as usize, shape.chunk as usize, shape.bh() as usize);
    let mut worst = (0f64, String::new());
    let mut note = |delta: f64, what: String| {
        if delta > worst.0 {
            worst = (delta, what);
        }
    };
    for b in 0..bn {
        for h in 0..hn {
            for c in 0..tn / cn {
                for i in 0..cn {
                    let t = c * cn + i;
                    for d in 0..dv {
                        let got = got_out_cm[to_chunk_major_d(b, h, c, i, d, hn, cn, bh, dv)] as f64;
                        let want = want_out[((b * hn + h) * tn + t) * dv + d];
                        note((got - want).abs(), format!("out[b={b},h={h},t={t},d={d}]: got {got} want {want}"));
                    }
                }
            }
        }
    }
    for (i, (&got, &want)) in got_state.iter().zip(want_state).enumerate() {
        note((got as f64 - want).abs(), format!("final_state[{i}]: got {got} want {want}"));
    }
    let (delta, what) = worst;
    assert!(delta < tol, "{name}: worst |delta| = {delta:e} (tol {tol:e}) at {what}");
    eprintln!("{name}: worst |delta| = {delta:e}");
}

#[brain_testutil::test]
fn gdn_chunk_fwd_matches_host_oracle() {
    let g = gpu_core::testgpu::dev(PIPES);
    let ids = ids(&g);

    // Pairwise-distinct dims, 2 chunks so the across-chunk state carry is
    // actually exercised.
    let (bn, hn, tn, dk, dv, cn) = (1usize, 2usize, 8usize, 3usize, 4usize, 4usize);
    let n_chunks = tn / cn;
    let bh = bn * hn;
    let bhc = bh * n_chunks;

    let mut rng = Lcg::new(random_seed());
    let q_h: Vec<f32> = rng.vec_scaled(bn * hn * tn * dk, 1.0);
    let k_h: Vec<f32> = rng.vec_scaled(bn * hn * tn * dk, 1.0);
    let v_h: Vec<f32> = rng.vec_scaled(bn * hn * tn * dv, 1.0);
    // Log-decay: mildly negative on average (a real gate), some positive.
    let g_h: Vec<f32> = (0..bn * hn * tn).map(|_| rng.scaled(0.4) - 0.2).collect();
    // beta: already a sigmoid gate, i.e. in (0,1).
    let beta_h: Vec<f32> = (0..bn * hn * tn).map(|_| rng.unit()).collect();
    let init_state_h: Vec<f32> = rng.vec_scaled(bh * dk * dv, 0.5);

    // ---- host f64 oracle ----
    let to_f64 = |v: &[f32]| -> Vec<f64> { v.iter().map(|&x| x as f64).collect() };
    let (want_out, want_state) = host_oracle(
        bn,
        hn,
        tn,
        dk,
        dv,
        cn,
        &to_f64(&q_h),
        &to_f64(&k_h),
        &to_f64(&v_h),
        &to_f64(&g_h),
        &to_f64(&beta_h),
        &to_f64(&init_state_h),
    );

    // ---- device buffers, laid out chunk-major per model::gdn's contract ----
    let shape = GdnShape { b: bn as u32, h: hn as u32, t: tn as u32, dk: dk as u32, dv: dv as u32, chunk: cn as u32 };
    assert_eq!(shape.n_chunks() as usize, n_chunks);
    assert_eq!(shape.bh() as usize, bh);
    assert_eq!(shape.bhc() as usize, bhc);

    let cm = pack_chunk_major(&shape, &q_h, &k_h, &v_h, &g_h, &beta_h);
    let (got_out_cm, got_state, n_steps) = run_chunk_fwd(&g, &ids, &shape, &cm, &init_state_h);

    // Pins step 4's cumsum at ONE fused dispatch (was `c-1 = 3` separate
    // per-row-index dispatches before M5.8's fusion) so a future change
    // silently re-introducing that host loop is caught here rather than only
    // showing up as a latency regression in `qwen35_bench`. Step 7's
    // UT-transform is `(c-1)+1 = 4` dispatches at this `c=4` shape
    // (`gdn_ut_step`*3 + `gdn_add_identity`) -- see that step's own comment in
    // `gdn_chunk_fwd_prefix` for why it is a sequential forward substitution
    // and not the cheaper repeated-squaring Neumann series.
    assert_eq!(n_steps, 36, "gdn_chunk_fwd dispatch count regressed -- see step 4's cumsum fusion and step 7's UT-transform");

    check("gdn_chunk_fwd_matches_host_oracle", &shape, &got_out_cm, &got_state, &want_out, &want_state, 1e-4);
}

/// The same oracle comparison at the PRODUCTION chunk width (`c = 64`, what
/// [`model::gdn::gdn_chunk_size`] picks at every real prefill shape) with
/// **near-parallel keys**: every token's key points in almost the same
/// direction, which is what a real checkpoint's GDN layer actually produces
/// for repetitive natural-language text once its own L2-norm has run.
///
/// Why this shape and not the tiny one above: `attn0[i,j] =
/// -beta_i*(k_i.k_j)*decay` is what step 7 inverts, and its entries are only
/// large when the keys are CORRELATED. Independent random keys in `Dk`
/// dimensions are near-orthogonal (`k_i.k_j ~ 1/sqrt(Dk)`), so every
/// random-weight test - including the one above - leaves `|attn0| << 1`, where
/// any way of forming `(I-attn0)^-1` agrees. Near-parallel keys push
/// `|attn0|` towards `beta` (i.e. towards 1), and THAT is the regime where
/// the intermediate powers `attn0^k` of a Neumann-series evaluation reach
/// `~1e17` while the result they sum to stays `~1` - unrecoverable
/// cancellation in fp32, which on a real checkpoint corrupts the recurrent
/// state a chunked prefill carries into its next round. Forward substitution
/// never forms those powers and is accurate here to ~1e-7.
#[brain_testutil::test]
fn gdn_chunk_fwd_matches_host_oracle_with_near_parallel_keys() {
    let g = gpu_core::testgpu::dev(PIPES);
    let ids = ids(&g);

    let (bn, hn, tn, dk, dv, cn) = (1usize, 2usize, 128usize, 16usize, 8usize, 64usize);
    let bh = bn * hn;

    let mut rng = Lcg::new(random_seed());
    let q_h: Vec<f32> = rng.vec_scaled(bn * hn * tn * dk, 1.0);
    let v_h: Vec<f32> = rng.vec_scaled(bn * hn * tn * dv, 1.0);
    // Keys: one direction per (b,h), every token a small perturbation of it,
    // L2-normalized exactly as the GDN mixer normalizes its own keys.
    let mut k_h = vec![0f32; bn * hn * tn * dk];
    for bhi in 0..bh {
        let base: Vec<f32> = rng.vec(dk);
        for t in 0..tn {
            let row: Vec<f32> = (0..dk).map(|d| base[d] + rng.scaled(0.06)).collect();
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            for d in 0..dk {
                k_h[(bhi * tn + t) * dk + d] = row[d] / norm;
            }
        }
    }
    // Long-memory decay (a real GDN head's `-exp(A_log)*softplus(.)` is small
    // and negative) and a near-saturated `beta`, the regime that makes
    // `|attn0|` largest.
    let g_h: Vec<f32> = (0..bn * hn * tn).map(|_| rng.scaled(0.002) - 0.002).collect();
    let beta_h: Vec<f32> = (0..bn * hn * tn).map(|_| 0.97 + rng.scaled(0.02)).collect();
    let init_state_h: Vec<f32> = rng.vec_scaled(bh * dk * dv, 0.5);

    let to_f64 = |v: &[f32]| -> Vec<f64> { v.iter().map(|&x| x as f64).collect() };
    let (want_out, want_state) = host_oracle(bn, hn, tn, dk, dv, cn, &to_f64(&q_h), &to_f64(&k_h), &to_f64(&v_h), &to_f64(&g_h), &to_f64(&beta_h), &to_f64(&init_state_h));

    let shape = GdnShape { b: bn as u32, h: hn as u32, t: tn as u32, dk: dk as u32, dv: dv as u32, chunk: cn as u32 };
    let cm = pack_chunk_major(&shape, &q_h, &k_h, &v_h, &g_h, &beta_h);
    let (got_out_cm, got_state, _) = run_chunk_fwd(&g, &ids, &shape, &cm, &init_state_h);

    check("gdn_chunk_fwd_matches_host_oracle_with_near_parallel_keys", &shape, &got_out_cm, &got_state, &want_out, &want_state, 1e-4);
}
