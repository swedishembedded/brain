// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! `model::gdn::gdn_chunk_bwd_with`, in both local WY forms (the reference
//! and ReWY, `GdnWyBackward`), vs. a finite-difference gradient of a host
//! **f64** oracle: on the shape `crates/model/tests/it/gdn_chunk_fwd.rs` uses
//! (`B=1,H=2,T=8,Dk=3,Dv=4,C=4`, two chunks), on full square chunks, a
//! rectangular head with two sequences, a partial last chunk (zero padding, the
//! oracle running the real tokens alone in another chunk size) and the gate and
//! state boundaries (strong decay, beta at exactly 0 and 1, a zero initial
//! state, no final-state gradient). The host oracle here is `gdn_chunk_fwd.rs`'s own
//! `host_oracle` function, copied verbatim (test binaries are separate
//! crates, so it cannot be imported directly) rather than re-derived — this
//! is the finite-difference-gradcheck-oracle exception in `AGENTS.md`,
//! applied to a backward gradcheck rather than a forward one.
//!
//! `host_oracle` returns `(out, final_state)`, not a scalar, so it is wrapped
//! with `loss = sum(out) + sum(final_state)` — the simplest reduction that
//! makes EVERY output element (not just `out` or just `final_state` alone)
//! influence the scalar being perturbed around, which is what a
//! finite-difference check needs (a loss depending on `out` alone would never
//! exercise `d_final_state`'s seed into the reverse chunk sweep, and vice
//! versa). The DEVICE side seeds this same loss's gradient directly:
//! `d_out = 1` on every real token (0 on padding), `d_final_state` the case's
//! final-state weight everywhere (the gradient of a plain sum is uniform).
//!
//! Run on both backends (a barrier-crossing bug can return silently-wrong
//! results on exactly one backend):
//!   cargo test -p brain-model --test gdn_chunk_bwd
//!   BRAIN_DEVICE=cpu cargo test -p brain-model --test gdn_chunk_bwd

use data::rng::{random_seed, Lcg};
use gpu_core::Gpu;
use model::gdn::{gdn_chunk_bwd_with, gdn_chunk_fwd_train, GdnBwdIds, GdnBwdScratch, GdnIds, GdnScratchTrain, GdnShape, GdnWyBackward};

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
    // ---- backward-only kernels ----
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

/// `crates/model/tests/it/gdn_chunk_fwd.rs`'s own host f64 oracle, copied
/// verbatim (see this file's module doc for why). DO NOT hand-edit this
/// function without also updating the forward test's copy — they must stay
/// byte-identical, since the whole point is an INDEPENDENTLY re-derived
/// reference, not a copy that quietly diverges from the one the forward
/// gate already trusts.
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
                let mut qs = vec![vec![0f64; dk]; cn];
                let mut kraw = vec![vec![0f64; dk]; cn];
                let mut kb = vec![vec![0f64; dk]; cn];
                let mut vb = vec![vec![0f64; dv]; cn];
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
                let mut gcs = vec![0f64; cn];
                gcs[0] = gg[0];
                for i in 1..cn {
                    gcs[i] = gcs[i - 1] + gg[i];
                }
                let mut dm = vec![vec![0f64; cn]; cn];
                for (i, row) in dm.iter_mut().enumerate() {
                    for (j, cell) in row.iter_mut().enumerate().take(i + 1) {
                        *cell = (gcs[i] - gcs[j]).exp();
                    }
                }
                let mut attn0 = vec![vec![0f64; cn]; cn];
                for i in 0..cn {
                    for j in 0..i {
                        let dot: f64 = (0..dk).map(|d| kb[i][d] * kraw[j][d]).sum();
                        attn0[i][j] = -dot * dm[i][j];
                    }
                }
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
                let mut u = vec![vec![0f64; dv]; cn];
                for i in 0..cn {
                    for d in 0..dv {
                        u[i][d] = (0..cn).map(|j| tmat[i][j] * vb[j][d]).sum();
                    }
                }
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
                let mut intra = vec![vec![0f64; cn]; cn];
                for (i, row) in intra.iter_mut().enumerate() {
                    for (j, cell) in row.iter_mut().enumerate() {
                        let dot: f64 = (0..dk).map(|d| qs[i][d] * kraw[j][d]).sum();
                        *cell = dot * dm[i][j];
                    }
                }
                let mut v_prime = vec![vec![0f64; dv]; cn];
                for i in 0..cn {
                    for d in 0..dv {
                        v_prime[i][d] = (0..dk).map(|dd| w[i][dd] * state[ist(b, h, dd, d)]).sum();
                    }
                }
                let mut v_new = vec![vec![0f64; dv]; cn];
                for i in 0..cn {
                    for d in 0..dv {
                        v_new[i][d] = u[i][d] - v_prime[i][d];
                    }
                }
                let mut attn_inter = vec![vec![0f64; dv]; cn];
                for i in 0..cn {
                    let eg = gcs[i].exp();
                    for d in 0..dv {
                        attn_inter[i][d] = (0..dk).map(|dd| qs[i][dd] * eg * state[ist(b, h, dd, d)]).sum();
                    }
                }
                for i in 0..cn {
                    let t = c * cn + i;
                    for d in 0..dv {
                        let acc: f64 = (0..cn).map(|j| intra[i][j] * v_new[j][d]).sum();
                        out[iout(b, h, t, d)] = attn_inter[i][d] + acc;
                    }
                }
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

/// `loss = sum(out[real tokens]) + final_weight * sum(final_state)` over the first `real` tokens (the
/// rest are the zero padding of a partial last chunk, which the oracle never sees) - see this file's
/// module doc for why this reduction.
#[allow(clippy::too_many_arguments)]
fn loss(bn: usize, hn: usize, tn: usize, dk: usize, dv: usize, cn: usize, final_weight: f64, q: &[f64], k: &[f64], v: &[f64], g_raw: &[f64], beta: &[f64], init_state: &[f64]) -> f64 {
    let (out, state) = host_oracle(bn, hn, tn, dk, dv, cn, q, k, v, g_raw, beta, init_state);
    out.iter().sum::<f64>() + final_weight * state.iter().sum::<f64>()
}

/// Central-difference gradient of `loss_of` w.r.t. every element of `x`.
fn fd_grad(x: &mut [f64], eps: f64, loss_of: impl Fn(&[f64]) -> f64) -> Vec<f64> {
    let mut grad = vec![0.0; x.len()];
    for i in 0..x.len() {
        let orig = x[i];
        x[i] = orig + eps;
        let lp = loss_of(x);
        x[i] = orig - eps;
        let lm = loss_of(x);
        x[i] = orig;
        grad[i] = (lp - lm) / (2.0 * eps);
    }
    grad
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

/// One gradient-check configuration. `t` tokens are run on the device in chunks of `chunk`; only the first
/// `real` carry data (the rest are a partial last chunk's zero padding: zero query, key, value, gate and
/// beta, the padding a caller of `GdnShape` applies) and the oracle runs those alone, in chunks of
/// `oracle_chunk` (the recurrence does not depend on the chunk size, so this is an independent check).
struct Case {
    name: &'static str,
    b: usize,
    h: usize,
    t: usize,
    real: usize,
    dk: usize,
    dv: usize,
    chunk: usize,
    oracle_chunk: usize,
    /// Raw log-decay per token, drawn uniform in `[lo, hi]`.
    gate: (f32, f32),
    /// Force beta to the boundary values 0 and 1 on alternate tokens instead of drawing it.
    beta_boundary: bool,
    /// Initial state scale (0: a zero initial state).
    init_scale: f32,
    /// Seed of `d_final_state` (0: a caller that does not use the final state).
    final_weight: f32,
    seed: u64,
}

/// Run `form` on `case` against finite differences of the f64 oracle; panics on any gradient off by more
/// than `1e-3` absolute and relative. Returns the backward's dispatch count.
fn check_case(g: &Gpu, case: &Case, form: GdnWyBackward) -> usize {
    let ids_v = ids(g);
    let bids = bwd_ids(g);
    let Case { b: bn, h: hn, t: tn, real, dk, dv, chunk: cn, .. } = *case;
    let n_chunks = tn / cn;
    let bh = bn * hn;
    let bhc = bh * n_chunks;

    let mut rng = Lcg::new(case.seed);
    // Natural layout [b, h, real, d] for the oracle.
    let q_h: Vec<f32> = rng.vec_scaled(bh * real * dk, 1.0);
    let k_h: Vec<f32> = rng.vec_scaled(bh * real * dk, 1.0);
    let v_h: Vec<f32> = rng.vec_scaled(bh * real * dv, 1.0);
    let (lo, hi) = case.gate;
    let g_h: Vec<f32> = (0..bh * real).map(|_| lo + rng.unit() * (hi - lo)).collect();
    let beta_h: Vec<f32> = (0..bh * real).map(|i| if case.beta_boundary { (i % 2) as f32 } else { rng.unit() }).collect();
    let init_state_h: Vec<f32> = rng.vec_scaled(bh * dk * dv, 1.0).iter().map(|x| x * case.init_scale).collect();

    let to_f64 = |v: &[f32]| -> Vec<f64> { v.iter().map(|&x| x as f64).collect() };
    let (mut q64, mut k64, mut v64) = (to_f64(&q_h), to_f64(&k_h), to_f64(&v_h));
    let (mut g64, mut beta64, mut init64) = (to_f64(&g_h), to_f64(&beta_h), to_f64(&init_state_h));
    let (oc, fw) = (case.oracle_chunk, case.final_weight as f64);

    // ---- finite-difference gradients, host f64 oracle over the real tokens ----
    let eps = 1e-4;
    let d_query_fd = fd_grad(&mut q64, eps, |q| loss(bn, hn, real, dk, dv, oc, fw, q, &k64, &v64, &g64, &beta64, &init64));
    let d_key_fd = fd_grad(&mut k64, eps, |k| loss(bn, hn, real, dk, dv, oc, fw, &q64, k, &v64, &g64, &beta64, &init64));
    let d_value_fd = fd_grad(&mut v64, eps, |v| loss(bn, hn, real, dk, dv, oc, fw, &q64, &k64, v, &g64, &beta64, &init64));
    let d_raw_g_fd = fd_grad(&mut g64, eps, |gr| loss(bn, hn, real, dk, dv, oc, fw, &q64, &k64, &v64, gr, &beta64, &init64));
    let d_beta_fd = fd_grad(&mut beta64, eps, |be| loss(bn, hn, real, dk, dv, oc, fw, &q64, &k64, &v64, &g64, be, &init64));
    let d_init_fd = fd_grad(&mut init64, eps, |is| loss(bn, hn, real, dk, dv, oc, fw, &q64, &k64, &v64, &g64, &beta64, is));

    // ---- device buffers, chunk-major layout per model::gdn's contract; padding stays zero ----
    let mut q_cm = vec![0f32; bhc * cn * dk];
    let mut k_cm = vec![0f32; bhc * cn * dk];
    let mut v_cm = vec![0f32; bhc * cn * dv];
    let mut g_cm = vec![0f32; bhc * cn];
    let mut beta_cm = vec![0f32; bhc * cn];
    let mut d_out_cm = vec![0f32; bhc * cn * dv];
    for b in 0..bn {
        for h in 0..hn {
            for t in 0..real {
                let (c, i) = (t / cn, t % cn);
                for d in 0..dk {
                    q_cm[to_chunk_major_d(b, h, c, i, d, hn, cn, bh, dk)] = q_h[((b * hn + h) * real + t) * dk + d];
                    k_cm[to_chunk_major_d(b, h, c, i, d, hn, cn, bh, dk)] = k_h[((b * hn + h) * real + t) * dk + d];
                }
                for d in 0..dv {
                    v_cm[to_chunk_major_d(b, h, c, i, d, hn, cn, bh, dv)] = v_h[((b * hn + h) * real + t) * dv + d];
                    d_out_cm[to_chunk_major_d(b, h, c, i, d, hn, cn, bh, dv)] = 1.0;
                }
                g_cm[to_chunk_major(b, h, c, i, hn, cn, bh)] = g_h[(b * hn + h) * real + t];
                beta_cm[to_chunk_major(b, h, c, i, hn, cn, bh)] = beta_h[(b * hn + h) * real + t];
            }
        }
    }

    let query = g.storage_init("query", &q_cm);
    let key = g.storage_init("key", &k_cm);
    let value = g.storage_init("value", &v_cm);
    let raw_g = g.storage_init("raw_g", &g_cm);
    let beta = g.storage_init("beta", &beta_cm);
    let initial_state = g.storage_init("initial_state", &init_state_h);

    let shape = GdnShape { b: bn as u32, h: hn as u32, t: tn as u32, dk: dk as u32, dv: dv as u32, chunk: cn as u32 };

    // ---- GdnScratchTrain buffers ----
    let cells = |n: usize| g.storage(n as u64);
    let (g_cs, exp_g_cs, decay_scale_hist) = (cells(bhc * cn), cells(bhc * cn), cells(bhc * cn));
    let (k_beta, k_beta_decay, w_buf) = (cells(bhc * cn * dk), cells(bhc * cn * dk), cells(bhc * cn * dk));
    let (v_beta, u_buf) = (cells(bhc * cn * dv), cells(bhc * cn * dv));
    let (decay_mask, raw_attn0, attn0, t_mat) = (cells(bhc * cn * cn), cells(bhc * cn * cn), cells(bhc * cn * cn), cells(bhc * cn * cn));
    let (raw_intra, intra_scores) = (cells(bhc * cn * cn), cells(bhc * cn * cn));
    let (q_scaled, decayed_k) = (cells(bh * cn * dk), cells(bh * cn * dk));
    let decay_scale = cells(bh * cn);
    let (v_prime, v_new) = (cells(bh * cn * dv), cells(bh * cn * dv));
    let state_history = cells((n_chunks + 1) * bh * dk * dv);

    let scratch_train = GdnScratchTrain {
        g_cs: &g_cs,
        exp_g_cs: &exp_g_cs,
        k_beta: &k_beta,
        v_beta: &v_beta,
        k_beta_decay: &k_beta_decay,
        decay_mask: &decay_mask,
        raw_attn0: &raw_attn0,
        attn0: &attn0,
        t_mat: &t_mat,
        u: &u_buf,
        w: &w_buf,
        raw_intra: &raw_intra,
        intra_scores: &intra_scores,
        q_scaled: &q_scaled,
        decay_scale: &decay_scale,
        decayed_k: &decayed_k,
        v_prime: &v_prime,
        v_new: &v_new,
        decay_scale_hist: &decay_scale_hist,
        state_history: &state_history,
    };

    let out = cells(bhc * cn * dv);
    let final_state = cells(bh * dk * dv);

    let fwd_steps = gdn_chunk_fwd_train(g, &ids_v, &bids, &shape, &query, &key, &value, &raw_g, &beta, &initial_state, &scratch_train, &out, &final_state);
    g.submit(&[&t_mat, &decay_scale_hist, &state_history], &fwd_steps);

    // ---- cross-check: gdn_chunk_fwd_train's own out/final_state against the f64 host oracle (same
    // tolerance as gdn_chunk_fwd.rs) before trusting the backward gradcheck built on top of it ----
    let (want_out, want_state) = host_oracle(bn, hn, real, dk, dv, oc, &q64, &k64, &v64, &g64, &beta64, &init64);
    let got_out_cm = g.read(&out, bhc * cn * dv);
    let got_state = g.read(&final_state, bh * dk * dv);
    let mut worst_fwd = 0f64;
    for b in 0..bn {
        for h in 0..hn {
            for t in 0..real {
                for d in 0..dv {
                    let got = got_out_cm[to_chunk_major_d(b, h, t / cn, t % cn, d, hn, cn, bh, dv)] as f64;
                    worst_fwd = worst_fwd.max((got - want_out[((b * hn + h) * real + t) * dv + d]).abs());
                }
            }
        }
    }
    for (&got, &want) in got_state.iter().zip(&want_state) {
        worst_fwd = worst_fwd.max((got as f64 - want).abs());
    }
    assert!(worst_fwd < 1e-4, "{}: gdn_chunk_fwd_train forward cross-check: worst |delta| = {worst_fwd:e}", case.name);

    // ---- GdnBwdScratch buffers ----
    let (d_decayed_k, d_q_scaled, decayed_k_all, q_scaled_all) = (cells(bhc * cn * dk), cells(bhc * cn * dk), cells(bhc * cn * dk), cells(bhc * cn * dk));
    let (d_k_beta_decay, d_w, d_k_beta) = (cells(bhc * cn * dk), cells(bhc * cn * dk), cells(bhc * cn * dk));
    let (d_v_new, v_prime_all, v_new_all, d_v_beta, d_u) = (cells(bhc * cn * dv), cells(bhc * cn * dv), cells(bhc * cn * dv), cells(bhc * cn * dv), cells(bhc * cn * dv));
    let (d_decay_scale, d_g_cs, d_exp_g_cs, dot_scratch, mul_scratch) = (cells(bhc * cn), cells(bhc * cn), cells(bhc * cn), cells(bhc * cn), cells(bhc * cn));
    let state_a = cells(bh * dk * dv);
    let (d_raw_intra, d_raw_attn0, d_attn0, d_t_mat) = (cells(bhc * cn * cn), cells(bhc * cn * cn), cells(bhc * cn * cn), cells(bhc * cn * cn));
    let (d_intra_scores, d_decay_mask, mul_scratch_cc) = (cells(bhc * cn * cn), cells(bhc * cn * cn), cells(bhc * cn * cn));

    let bwd_scratch = GdnBwdScratch {
        d_decayed_k: &d_decayed_k,
        d_q_scaled: &d_q_scaled,
        d_v_new: &d_v_new,
        d_decay_scale: &d_decay_scale,
        v_prime_all: &v_prime_all,
        v_new_all: &v_new_all,
        decayed_k_all: &decayed_k_all,
        q_scaled_all: &q_scaled_all,
        state_a: &state_a,
        d_raw_intra: &d_raw_intra,
        d_k_beta_decay: &d_k_beta_decay,
        d_v_beta: &d_v_beta,
        d_raw_attn0: &d_raw_attn0,
        d_attn0: &d_attn0,
        d_g_cs: &d_g_cs,
        d_exp_g_cs: &d_exp_g_cs,
        d_t_mat: &d_t_mat,
        d_u: &d_u,
        d_w: &d_w,
        d_intra_scores: &d_intra_scores,
        d_decay_mask: &d_decay_mask,
        d_k_beta: &d_k_beta,
        dot_scratch: &dot_scratch,
        mul_scratch: &mul_scratch,
        mul_scratch_cc: &mul_scratch_cc,
        d_state_hist: None,
    };

    let d_out = g.storage_init("d_out", &d_out_cm);
    let d_final_state = g.storage_init("d_final_state", &vec![case.final_weight; bh * dk * dv]);

    let d_query = cells(bhc * cn * dk);
    let d_key = cells(bhc * cn * dk);
    let d_value = cells(bhc * cn * dv);
    let d_raw_g = cells(bhc * cn);
    let d_beta = cells(bhc * cn);
    let d_initial_state = cells(bh * dk * dv);

    let bwd_steps = gdn_chunk_bwd_with(
        form,
        g,
        &ids_v,
        &bids,
        &shape,
        &query,
        &key,
        &value,
        &beta,
        &scratch_train,
        &d_out,
        &d_final_state,
        &bwd_scratch,
        &d_query,
        &d_key,
        &d_value,
        &d_raw_g,
        &d_beta,
        &d_initial_state,
    );
    let dispatches = bwd_steps.len();
    g.submit(&[&d_g_cs, &d_exp_g_cs, &d_u, &d_decay_mask, &d_query, &d_key, &d_beta], &bwd_steps);

    let got_d_query = g.read(&d_query, bhc * cn * dk);
    let got_d_key = g.read(&d_key, bhc * cn * dk);
    let got_d_value = g.read(&d_value, bhc * cn * dv);
    let got_d_raw_g = g.read(&d_raw_g, bhc * cn);
    let got_d_beta = g.read(&d_beta, bhc * cn);
    let got_d_init = g.read(&d_initial_state, bh * dk * dv);

    // ---- compare the real tokens, converting the device's chunk-major layout back to natural [b,h,t,d] ----
    let mut worst_abs = 0f64;
    let mut worst_rel = 0f64;
    let mut check = |name: &str, got: f64, want: f64| {
        let d = (got - want).abs();
        let rel = d / want.abs().max(1e-6);
        worst_abs = worst_abs.max(d);
        worst_rel = worst_rel.max(rel);
        assert!(d < 1e-3 || rel < 1e-3, "{} {form:?} {name}: got {got} want {want} (abs {d:e}, rel {rel:e})", case.name);
    };
    for b in 0..bn {
        for h in 0..hn {
            for t in 0..real {
                let (c, i) = (t / cn, t % cn);
                for d in 0..dk {
                    let cm = to_chunk_major_d(b, h, c, i, d, hn, cn, bh, dk);
                    let nat = ((b * hn + h) * real + t) * dk + d;
                    check("d_query", got_d_query[cm] as f64, d_query_fd[nat]);
                    check("d_key", got_d_key[cm] as f64, d_key_fd[nat]);
                }
                for d in 0..dv {
                    let cm = to_chunk_major_d(b, h, c, i, d, hn, cn, bh, dv);
                    check("d_value", got_d_value[cm] as f64, d_value_fd[((b * hn + h) * real + t) * dv + d]);
                }
                let cm = to_chunk_major(b, h, c, i, hn, cn, bh);
                let nat = (b * hn + h) * real + t;
                check("d_raw_g", got_d_raw_g[cm] as f64, d_raw_g_fd[nat]);
                check("d_beta", got_d_beta[cm] as f64, d_beta_fd[nat]);
            }
        }
    }
    for (&got, &want) in got_d_init.iter().zip(&d_init_fd) {
        check("d_initial_state", got as f64, want);
    }
    eprintln!("{} {form:?}: forward worst {worst_fwd:e}, gradients worst abs {worst_abs:e}, worst rel {worst_rel:e}", case.name);
    dispatches
}

/// The original gate: `B=1,H=2,T=8,Dk=3,Dv=4,C=4` (gdn_chunk_fwd.rs's shape), a fresh random draw each run.
fn original_case() -> Case {
    Case { name: "original", b: 1, h: 2, t: 8, real: 8, dk: 3, dv: 4, chunk: 4, oracle_chunk: 4, gate: (-0.2, 0.2), beta_boundary: false, init_scale: 0.5, final_weight: 1.0, seed: random_seed() }
}

/// Full, rectangular, partial-chunk and gate/state-boundary configurations.
fn boundary_cases() -> [Case; 4] {
    [
        // seed: fixed inputs, so each case's tolerance is a property of these inputs and not of a draw
        Case { name: "full square chunks", b: 1, h: 2, t: 12, real: 12, dk: 4, dv: 4, chunk: 4, oracle_chunk: 4, gate: (-0.5, 0.0), beta_boundary: false, init_scale: 0.5, final_weight: 1.0, seed: 0x5eed_0001 },
        // seed: fixed inputs (see above)
        Case { name: "rectangular dk<dv, two sequences", b: 2, h: 1, t: 8, real: 8, dk: 3, dv: 6, chunk: 4, oracle_chunk: 2, gate: (-0.3, 0.0), beta_boundary: false, init_scale: 0.5, final_weight: 1.0, seed: 0x5eed_0002 },
        // seed: fixed inputs (see above)
        Case { name: "partial last chunk (6 of 8 tokens)", b: 1, h: 2, t: 8, real: 6, dk: 5, dv: 3, chunk: 4, oracle_chunk: 2, gate: (-0.4, 0.0), beta_boundary: false, init_scale: 0.5, final_weight: 1.0, seed: 0x5eed_0003 },
        // Strong decay (exp(g) down to e^-4 per token, so a chunk's cumulative decay spans e^-16), beta at
        // exactly 0 and 1, a zero initial state and no final-state gradient.
        // seed: fixed inputs (see above)
        Case { name: "gate and state boundaries", b: 1, h: 2, t: 12, real: 12, dk: 3, dv: 4, chunk: 4, oracle_chunk: 3, gate: (-4.0, 0.0), beta_boundary: true, init_scale: 0.0, final_weight: 0.0, seed: 0x5eed_0004 },
    ]
}

#[brain_testutil::test]
fn gdn_chunk_bwd_gradcheck() {
    let g = gpu_core::testgpu::dev(PIPES);
    let case = original_case();
    let n_chunks = case.t / case.chunk;
    let dispatches = check_case(&g, &case, GdnWyBackward::Reference);
    // 47 whole-tensor dispatches (the `d_state`-free recomputation and gradients of Phase 1, and all of
    // Phase 2: item 15's closed-form UT backward, M5.11, and item 19's fused reverse cumsum, M5.8) plus
    // the six the reverse sweep spends on each chunk.
    assert_eq!(dispatches, 47 + 6 * n_chunks, "gdn_chunk_bwd dispatch count regressed");
    for case in boundary_cases() {
        check_case(&g, &case, GdnWyBackward::Reference);
    }
}

/// ReWY (`GdnWyBackward::ReWy`): every gradient of every configuration against the same f64 oracle and
/// tolerance as the reference backward, in five fewer dispatches (seven local WY products and the `d_u`
/// copy become three products).
#[brain_testutil::test]
fn rewy_backward_matches_the_f64_oracle_on_every_chunk_shape() {
    let g = gpu_core::testgpu::dev(PIPES);
    let case = original_case();
    let n_chunks = case.t / case.chunk;
    let dispatches = check_case(&g, &case, GdnWyBackward::ReWy);
    assert_eq!(dispatches, 42 + 6 * n_chunks, "ReWY dispatch count");
    for case in boundary_cases() {
        check_case(&g, &case, GdnWyBackward::ReWy);
    }
}
