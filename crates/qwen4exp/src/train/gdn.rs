// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for training linear-time recurrent attention layers with exact gradients
// for its clients. If your team needs expertise in delta-rule recurrences and their backward then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The Gated DeltaNet token mixer (`Qwen4MoeTextGatedDeltaNet`) over one whole sequence from a zero state, forward and
//! backward, generic over [`Fp`]. The math is `model::gdn_mixer`'s, token by token (the recurrence is the reference's
//! `torch_recurrent_gated_delta_rule`, which the chunked device kernels compute in blocks):
//!
//! ```text
//! qkv, z, b, a  = in_proj_qkv(x), in_proj_z(x), in_proj_b(x), in_proj_a(x)
//! c             = silu(causal depthwise conv(qkv))           kernel K, last tap on the current row
//! q, k, v       = split(c); q, k L2-normalised per key head (eps 1e-6), q scaled by dk^-1/2
//! beta, g       = sigmoid(b), -exp(A_log) * softplus(a + dt_bias)
//! per value head h (key head h / (value heads / key heads)), state S [dk, dv] from zero:
//!   S = e^g S;  delta = beta (v - S^T k);  S += k delta^T;  o = S^T q
//! y             = rms(o; norm) * sigmoid(z)                  per value head; Qwen4's gate is the sigmoid
//! out           = out_proj(y)
//! ```
//!
//! The forward keeps the state after every token for the backward ([`GdnCache`]); a trainer that recomputes rebuilds it
//! from the layer input (`model::saved::BlockStack`).

use model::hostmath::scalar::Fp;

use super::math::{dsilu, linear, linear_bwd, rms, rms_bwd, sigmoid, silu, softplus};
use super::{Grads, View};
use crate::config::TextConfig;

/// The L2-normalisation epsilon of the query and key heads (`model::gdn_mixer`'s `l2norm_scale` dispatch).
const L2_EPS: f64 = 1e-6;

#[derive(Clone, Copy)]
struct Dims {
    d: usize,
    nkh: usize,
    nvh: usize,
    dk: usize,
    dv: usize,
    k: usize,
}

impl Dims {
    fn of(text: &TextConfig) -> Dims {
        let g = &text.gdn;
        Dims { d: text.hidden_size, nkh: g.num_key_heads, nvh: g.num_value_heads, dk: g.key_head_dim, dv: g.value_head_dim, k: g.conv_kernel_dim }
    }

    fn key_dim(&self) -> usize {
        self.nkh * self.dk
    }

    fn value_dim(&self) -> usize {
        self.nvh * self.dv
    }

    fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }

    fn group(&self) -> usize {
        self.nvh / self.nkh
    }
}

/// What the backward of one GDN mixer reads.
pub(crate) struct GdnCache<T> {
    x: Vec<T>,
    qkv: Vec<T>,
    /// The convolution's output before its SiLU `[n, conv_dim]`.
    pre: Vec<T>,
    /// Normalised query and key heads `[n, nkh, dk]` (the query before its `dk^-1/2`) and their L2 norms.
    qn: Vec<T>,
    kn: Vec<T>,
    q_norm: Vec<T>,
    k_norm: Vec<T>,
    /// The value rows `[n, value_dim]`.
    v: Vec<T>,
    b: Vec<T>,
    /// `a + dt_bias` `[n, nvh]` and the decay `g`.
    u: Vec<T>,
    g: Vec<T>,
    /// The state after every token, `[n + 1, nvh, dk, dv]` (the first is the zero state).
    states: Vec<T>,
    o: Vec<T>,
    o_inv: Vec<T>,
    z: Vec<T>,
    y: Vec<T>,
}

fn name(layer: usize, leaf: &str) -> String {
    format!("blocks.{layer}.linear_attn.{leaf}")
}

/// The mixer output `[n, hidden]` of decoder layer `layer` for its input `x [n, hidden]`.
pub(crate) fn forward<T: Fp>(text: &TextConfig, w: &View<T>, layer: usize, x: &[T]) -> Result<(Vec<T>, GdnCache<T>), String> {
    let dm = Dims::of(text);
    let n = x.len() / dm.d;
    let (kd, vd, cd, h) = (dm.key_dim(), dm.value_dim(), dm.conv_dim(), dm.nvh);
    let p = |leaf: &str| w.get(&name(layer, leaf));
    let qkv = linear(x, p("in_proj_qkv.weight")?, n, dm.d, cd);
    let z = linear(x, p("in_proj_z.weight")?, n, dm.d, vd);
    let b = linear(x, p("in_proj_b.weight")?, n, dm.d, h);
    let a = linear(x, p("in_proj_a.weight")?, n, dm.d, h);

    let cw = p("conv1d.weight")?;
    let mut pre = vec![T::ZERO; n * cd];
    for t in 0..n {
        for c in 0..cd {
            let mut acc = T::ZERO;
            for j in 0..dm.k {
                if let Some(src) = (t + j).checked_sub(dm.k - 1) {
                    acc += cw[c * dm.k + j] * qkv[src * cd + c];
                }
            }
            pre[t * cd + c] = acc;
        }
    }
    let act: Vec<T> = pre.iter().map(|&v| silu(v)).collect();
    let l2 = |off: usize| -> (Vec<T>, Vec<T>) {
        let (mut out, mut norms) = (Vec::with_capacity(n * kd), Vec::with_capacity(n * dm.nkh));
        for t in 0..n {
            for head in act[t * cd + off..t * cd + off + kd].chunks_exact(dm.dk) {
                let r = (head.iter().fold(T::ZERO, |s, &v| s + v * v) + T::from_f64(L2_EPS)).sqrt();
                norms.push(r);
                out.extend(head.iter().map(|&v| v / r));
            }
        }
        (out, norms)
    };
    let (qn, q_norm) = l2(0);
    let (kn, k_norm) = l2(kd);
    let v: Vec<T> = (0..n).flat_map(|t| act[t * cd + 2 * kd..(t + 1) * cd].iter().copied()).collect();

    let (a_log, dt_bias) = (p("A_log")?, p("dt_bias")?);
    let u: Vec<T> = a.iter().enumerate().map(|(i, &v)| v + dt_bias[i % h]).collect();
    let g: Vec<T> = u.iter().enumerate().map(|(i, &v)| -(a_log[i % h].exp()) * softplus(v)).collect();
    let beta: Vec<T> = b.iter().map(|&v| sigmoid(v)).collect();

    let scale = T::ONE / T::from_f64(dm.dk as f64).sqrt();
    let sz = dm.dk * dm.dv;
    let mut states = vec![T::ZERO; (n + 1) * h * sz];
    let mut o = vec![T::ZERO; n * vd];
    for t in 0..n {
        for hv in 0..h {
            let kh = hv / dm.group();
            let (q, k) = (&qn[(t * dm.nkh + kh) * dm.dk..][..dm.dk], &kn[(t * dm.nkh + kh) * dm.dk..][..dm.dk]);
            let vv = &v[t * vd + hv * dm.dv..][..dm.dv];
            let (decay, bt) = (g[t * h + hv].exp(), beta[t * h + hv]);
            let (prev, next) = states.split_at_mut((t + 1) * h * sz);
            let (sp, s) = (&prev[(t * h + hv) * sz..][..sz], &mut next[hv * sz..][..sz]);
            for (dst, &src) in s.iter_mut().zip(sp) {
                *dst = decay * src;
            }
            for j in 0..dm.dv {
                let kv = (0..dm.dk).fold(T::ZERO, |acc, i| acc + s[i * dm.dv + j] * k[i]);
                let delta = (vv[j] - kv) * bt;
                for i in 0..dm.dk {
                    s[i * dm.dv + j] += k[i] * delta;
                }
            }
            for j in 0..dm.dv {
                o[t * vd + hv * dm.dv + j] = (0..dm.dk).fold(T::ZERO, |acc, i| acc + s[i * dm.dv + j] * q[i]) * scale;
            }
        }
    }

    let eps = T::from_f64(text.rms_norm_eps);
    let (on, o_inv) = rms(&o, p("norm.weight")?, dm.dv, eps, false);
    let y: Vec<T> = on.iter().zip(&z).map(|(&a, &zv)| a * sigmoid(zv)).collect();
    let out = linear(&y, p("out_proj.weight")?, n, vd, dm.d);
    Ok((out, GdnCache { x: x.to_vec(), qkv, pre, qn, kn, q_norm, k_norm, v, b, u, g, states, o, o_inv, z, y }))
}

/// Backward of [`forward`] for the output gradient `dout [n, hidden]`: returns the input gradient, adds every trained
/// weight's gradient into `grads`.
pub(crate) fn backward<T: Fp>(text: &TextConfig, w: &View<T>, layer: usize, c: &GdnCache<T>, dout: &[T], grads: &mut Grads<T>) -> Result<Vec<T>, String> {
    let dm = Dims::of(text);
    let n = c.x.len() / dm.d;
    let (kd, vd, cd, h) = (dm.key_dim(), dm.value_dim(), dm.conv_dim(), dm.nvh);
    let p = |leaf: &str| w.get(&name(layer, leaf));

    let dy = linear_bwd(&c.y, p("out_proj.weight")?, dout, n, vd, dm.d, grads.slot(&name(layer, "out_proj.weight")));
    let norm_w = p("norm.weight")?;
    let eps = T::from_f64(text.rms_norm_eps);
    let (on, _) = rms(&c.o, norm_w, dm.dv, eps, false);
    let mut don = vec![T::ZERO; n * vd];
    let mut dz = vec![T::ZERO; n * vd];
    for i in 0..n * vd {
        let s = sigmoid(c.z[i]);
        don[i] = dy[i] * s;
        dz[i] = dy[i] * on[i] * s * (T::ONE - s);
    }
    let d_o = rms_bwd(&c.o, norm_w, &c.o_inv, &don, dm.dv, false, grads.slot(&name(layer, "norm.weight")));

    // The recurrence, last token first.
    let scale = T::ONE / T::from_f64(dm.dk as f64).sqrt();
    let sz = dm.dk * dm.dv;
    let (mut dqn, mut dkn, mut dv) = (vec![T::ZERO; n * kd], vec![T::ZERO; n * kd], vec![T::ZERO; n * vd]);
    let (mut dbeta, mut dg) = (vec![T::ZERO; n * h], vec![T::ZERO; n * h]);
    let mut sp = vec![T::ZERO; sz];
    for hv in 0..h {
        let kh = hv / dm.group();
        let mut ds = vec![T::ZERO; sz];
        for t in (0..n).rev() {
            let (q, k) = (&c.qn[(t * dm.nkh + kh) * dm.dk..][..dm.dk], &c.kn[(t * dm.nkh + kh) * dm.dk..][..dm.dk]);
            let vv = &c.v[t * vd + hv * dm.dv..][..dm.dv];
            let (s_prev, s_now) = (&c.states[(t * h + hv) * sz..][..sz], &c.states[((t + 1) * h + hv) * sz..][..sz]);
            let (decay, bt) = (c.g[t * h + hv].exp(), sigmoid(c.b[t * h + hv]));
            let dov = &d_o[t * vd + hv * dm.dv..][..dm.dv];
            let dq = &mut dqn[(t * dm.nkh + kh) * dm.dk..][..dm.dk];
            for i in 0..dm.dk {
                dq[i] += scale * (0..dm.dv).fold(T::ZERO, |acc, j| acc + s_now[i * dm.dv + j] * dov[j]);
                for j in 0..dm.dv {
                    ds[i * dm.dv + j] += scale * q[i] * dov[j];
                }
            }
            for (dst, &src) in sp.iter_mut().zip(s_prev) {
                *dst = decay * src;
            }
            let dk = &mut dkn[(t * dm.nkh + kh) * dm.dk..][..dm.dk];
            let mut dbt = T::ZERO;
            let mut dkv = vec![T::ZERO; dm.dv];
            for j in 0..dm.dv {
                let kv = (0..dm.dk).fold(T::ZERO, |acc, i| acc + sp[i * dm.dv + j] * k[i]);
                let delta = (vv[j] - kv) * bt;
                let ddelta = (0..dm.dk).fold(T::ZERO, |acc, i| acc + ds[i * dm.dv + j] * k[i]);
                for i in 0..dm.dk {
                    dk[i] += ds[i * dm.dv + j] * delta;
                }
                dv[t * vd + hv * dm.dv + j] += ddelta * bt;
                dkv[j] = -ddelta * bt;
                dbt += ddelta * (vv[j] - kv);
            }
            for i in 0..dm.dk {
                for j in 0..dm.dv {
                    ds[i * dm.dv + j] += k[i] * dkv[j];
                    dk[i] += sp[i * dm.dv + j] * dkv[j];
                }
            }
            let dal = ds.iter().zip(s_prev).fold(T::ZERO, |acc, (&a, &b)| acc + a * b);
            dg[t * h + hv] = dal * decay;
            dbeta[t * h + hv] = dbt;
            ds.iter_mut().for_each(|v| *v *= decay);
        }
    }

    // Gates.
    let a_log = p("A_log")?;
    let mut db = vec![T::ZERO; n * h];
    let mut da = vec![T::ZERO; n * h];
    for i in 0..n * h {
        let bt = sigmoid(c.b[i]);
        db[i] = dbeta[i] * bt * (T::ONE - bt);
        let du = dg[i] * (-(a_log[i % h].exp())) * sigmoid(c.u[i]);
        da[i] = du;
        if let Some(s) = grads.slot(&name(layer, "A_log")) {
            s[i % h] += dg[i] * c.g[i];
        }
        if let Some(s) = grads.slot(&name(layer, "dt_bias")) {
            s[i % h] += du;
        }
    }

    // L2 normalisation, then the SiLU and the convolution.
    let mut dact = vec![T::ZERO; n * cd];
    for t in 0..n {
        for (off, (xn, dxn, norms)) in [(0, (&c.qn, &dqn, &c.q_norm)), (kd, (&c.kn, &dkn, &c.k_norm))] {
            for kh in 0..dm.nkh {
                let at = (t * dm.nkh + kh) * dm.dk;
                let (yv, dyv, r) = (&xn[at..at + dm.dk], &dxn[at..at + dm.dk], norms[t * dm.nkh + kh]);
                let proj = yv.iter().zip(dyv).fold(T::ZERO, |s, (&a, &b)| s + a * b);
                for i in 0..dm.dk {
                    dact[t * cd + off + kh * dm.dk + i] = (dyv[i] - yv[i] * proj) / r;
                }
            }
        }
        dact[t * cd + 2 * kd..(t + 1) * cd].copy_from_slice(&dv[t * vd..(t + 1) * vd]);
    }
    let dpre: Vec<T> = dact.iter().zip(&c.pre).map(|(&g, &v)| g * dsilu(v)).collect();
    let cw = p("conv1d.weight")?;
    let mut dqkv = vec![T::ZERO; n * cd];
    let mut dcw = grads.slot(&name(layer, "conv1d.weight"));
    for t in 0..n {
        for ch in 0..cd {
            let g = dpre[t * cd + ch];
            for j in 0..dm.k {
                if let Some(src) = (t + j).checked_sub(dm.k - 1) {
                    dqkv[src * cd + ch] += cw[ch * dm.k + j] * g;
                    if let Some(dw) = dcw.as_deref_mut() {
                        dw[ch * dm.k + j] += g * c.qkv[src * cd + ch];
                    }
                }
            }
        }
    }

    let mut dx = linear_bwd(&c.x, p("in_proj_qkv.weight")?, &dqkv, n, dm.d, cd, grads.slot(&name(layer, "in_proj_qkv.weight")));
    for (leaf, dyv, out) in [("in_proj_z.weight", &dz, vd), ("in_proj_b.weight", &db, h), ("in_proj_a.weight", &da, h)] {
        let part = linear_bwd(&c.x, p(leaf)?, dyv, n, dm.d, out, grads.slot(&name(layer, leaf)));
        super::math::add_into(&mut dx, &part);
    }
    Ok(dx)
}
