// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for training through hashed N-gram memories served from tables far larger
// than memory for its clients. If your team needs expertise in conditional-memory layers then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The per-layer embedding (PLE) over one whole sequence, forward and backward, generic over [`Fp`]: the math of
//! [`crate::ple_layer`] (its hash, its rows, its engram gate and its dilated convolution branch) from a fresh state.
//!
//! The gradient flows through the gate and the convolution branch into the residual streams. The N-gram table is
//! frozen: the forward asks its [`Weights`] for the rows its tokens hash to and the backward never forms a row
//! gradient, so the table is never densified. The key/value projections, the three norms and the convolution train
//! only when a full fine-tune asks for them ([`super::FullTargets::ple`]).

use model::hostmath::scalar::Fp;

use super::math::{cast, dsilu, linear, linear_bwd, rms, rms_bwd, sigmoid, silu};
use super::{Grads, View};
use crate::config::TextConfig;
use crate::ple_layer::{sequence_row_ids, GATE_CLAMP};
use crate::weights::Weights;

pub(crate) struct PleCache<T> {
    x: Vec<T>,
    rows: Vec<T>,
    key: Vec<T>,
    value: Vec<T>,
    /// Per token and stream: the dot before the signed root, and the gate.
    dotv: Vec<T>,
    gate: Vec<T>,
    gated: Vec<T>,
    norm_inv: Vec<T>,
    normed: Vec<T>,
    pre: Vec<T>,
}

fn name(layer: usize, leaf: &str) -> String {
    format!("blocks.{layer}.ple.{leaf}")
}

struct Geometry {
    hc: usize,
    d: usize,
    embed: usize,
    taps: usize,
    dilation: usize,
}

impl Geometry {
    fn of(text: &TextConfig) -> Geometry {
        Geometry { hc: text.hc.count, d: text.hidden_size, embed: text.ple.embed_dim, taps: text.ple.conv_kernel_size, dilation: text.ple.ngram_size }
    }
}

/// `x [n, hc * hidden]` plus decoder layer `layer`'s PLE contribution for `tokens` (the `ple_index`-th PLE layer).
pub(crate) fn forward<T: Fp>(text: &TextConfig, w: &View<T>, table: &dyn Weights, layer: usize, ple_index: usize, tokens: &[u32], x: &[T]) -> Result<(Vec<T>, PleCache<T>), String> {
    let gm = Geometry::of(text);
    let (n, c, d, hc) = (tokens.len(), gm.hc * gm.d, gm.d, gm.hc);
    let ids = sequence_row_ids(text, ple_index, tokens)?;
    let ids: Vec<u64> = ids.iter().map(|&i| u64::try_from(i).map_err(|_| format!("ple layer {layer}: negative row id {i}"))).collect::<Result<_, _>>()?;
    let rows: Vec<T> = cast(&table.ple_rows(layer, &ids)?);
    let p = |leaf: &str| w.get(&name(layer, leaf));
    let key = linear(&rows, p("key_proj.weight")?, n, gm.embed, c);
    let value = linear(&rows, p("value_proj.weight")?, n, gm.embed, d);
    let (nq, nk) = (p("norm_query.weight")?, p("norm_key.weight")?);
    let eps = T::from_f64(text.rms_norm_eps);
    let scale = T::from_f64((d as f64).powf(-0.5));
    let clamp = T::from_f64(GATE_CLAMP as f64);
    let (mut dotv, mut gate) = (Vec::with_capacity(n * hc), Vec::with_capacity(n * hc));
    for t in 0..n {
        for g in 0..hc {
            let (xs, ks) = (&x[t * c + g * d..][..d], &key[t * c + g * d..][..d]);
            let (mut sxx, mut skk, mut s) = (T::ZERO, T::ZERO, T::ZERO);
            for i in 0..d {
                let wq = (T::ONE + nq[g * d + i]) * (T::ONE + nk[g * d + i]);
                sxx += xs[i] * xs[i];
                skk += ks[i] * ks[i];
                s += xs[i] * wq * ks[i];
            }
            let dn = T::from_f64(d as f64);
            let v = s * (T::ONE / (sxx / dn + eps).sqrt()) * (T::ONE / (skk / dn + eps).sqrt()) * scale;
            let mag = v.abs().max(clamp).sqrt();
            dotv.push(v);
            gate.push(sigmoid(if v < T::ZERO { -mag } else { mag }));
        }
    }
    let gated: Vec<T> = (0..n * c).map(|i| gate[i / d] * value[(i / c) * d + i % d]).collect();
    let (normed, norm_inv) = rms(&gated, p("norm_conv.weight")?, d, eps, true);
    let cw = p("conv1d.weight")?;
    let mut pre = vec![T::ZERO; n * c];
    for t in 0..n {
        for ch in 0..c {
            let mut acc = T::ZERO;
            for j in 0..gm.taps {
                if let Some(src) = t.checked_sub((gm.taps - 1 - j) * gm.dilation) {
                    acc += cw[ch * gm.taps + j] * normed[src * c + ch];
                }
            }
            pre[t * c + ch] = acc;
        }
    }
    let out: Vec<T> = (0..n * c).map(|i| x[i] + gated[i] + silu(pre[i])).collect();
    Ok((out, PleCache { x: x.to_vec(), rows, key, value, dotv, gate, gated, norm_inv, normed, pre }))
}

/// Backward of [`forward`] for the gradient `dout` of its output streams: the input gradient (the identity plus the
/// gate's path); the PLE tensors' gradients when they train. No table row gradient is formed.
pub(crate) fn backward<T: Fp>(text: &TextConfig, w: &View<T>, layer: usize, cache: &PleCache<T>, dout: &[T], grads: &mut Grads<T>) -> Result<Vec<T>, String> {
    let gm = Geometry::of(text);
    let (c, d, hc) = (gm.hc * gm.d, gm.d, gm.hc);
    let n = cache.x.len() / c;
    let p = |leaf: &str| w.get(&name(layer, leaf));
    let mut dx = dout.to_vec();

    // contribution = gated + silu(conv(rms(gated)))
    let dpre: Vec<T> = dout.iter().zip(&cache.pre).map(|(&g, &v)| g * dsilu(v)).collect();
    let cw = p("conv1d.weight")?;
    let mut dnormed = vec![T::ZERO; n * c];
    let mut dcw = grads.slot(&name(layer, "conv1d.weight"));
    for t in 0..n {
        for ch in 0..c {
            let g = dpre[t * c + ch];
            for j in 0..gm.taps {
                if let Some(src) = t.checked_sub((gm.taps - 1 - j) * gm.dilation) {
                    dnormed[src * c + ch] += cw[ch * gm.taps + j] * g;
                    if let Some(dw) = dcw.as_deref_mut() {
                        dw[ch * gm.taps + j] += g * cache.normed[src * c + ch];
                    }
                }
            }
        }
    }
    let mut dgated = rms_bwd(&cache.gated, p("norm_conv.weight")?, &cache.norm_inv, &dnormed, d, true, grads.slot(&name(layer, "norm_conv.weight")));
    super::math::add_into(&mut dgated, dout);

    // gated = gate * value
    let (nq, nk) = (p("norm_query.weight")?, p("norm_key.weight")?);
    let eps = T::from_f64(text.rms_norm_eps);
    let scale = T::from_f64((d as f64).powf(-0.5));
    let clamp = T::from_f64(GATE_CLAMP as f64);
    let two = T::from_f64(2.0);
    let dn = T::from_f64(d as f64);
    let mut dvalue = vec![T::ZERO; n * d];
    let mut dkey = vec![T::ZERO; n * c];
    let mut dwq = vec![T::ZERO; c];
    for t in 0..n {
        for g in 0..hc {
            let at = t * c + g * d;
            let p_ = cache.gate[t * hc + g];
            let mut dp = T::ZERO;
            for j in 0..d {
                dp += dgated[at + j] * cache.value[t * d + j];
                dvalue[t * d + j] += dgated[at + j] * p_;
            }
            let v = cache.dotv[t * hc + g];
            if v.abs() <= clamp {
                continue;
            }
            // gate = sigmoid(sign(v) sqrt|v|): d gate / dv = gate (1 - gate) / (2 sqrt|v|)
            let ddot = dp * p_ * (T::ONE - p_) / (two * v.abs().sqrt());
            let (xs, ks) = (&cache.x[at..at + d], &cache.key[at..at + d]);
            let (mut sxx, mut skk, mut s) = (T::ZERO, T::ZERO, T::ZERO);
            let wq: Vec<T> = (0..d).map(|i| (T::ONE + nq[g * d + i]) * (T::ONE + nk[g * d + i])).collect();
            for i in 0..d {
                sxx += xs[i] * xs[i];
                skk += ks[i] * ks[i];
                s += xs[i] * wq[i] * ks[i];
            }
            let (rx, rk) = (T::ONE / (sxx / dn + eps).sqrt(), T::ONE / (skk / dn + eps).sqrt());
            let ds = ddot * rx * rk * scale;
            let (drx, drk) = (ddot * s * rk * scale, ddot * s * rx * scale);
            for i in 0..d {
                dx[at + i] += ds * wq[i] * ks[i] - drx * rx * rx * rx * xs[i] / dn;
                dkey[at + i] += ds * wq[i] * xs[i] - drk * rk * rk * rk * ks[i] / dn;
                dwq[g * d + i] += ds * xs[i] * ks[i];
            }
        }
    }
    if let Some(s) = grads.slot(&name(layer, "norm_query.weight")) {
        (0..c).for_each(|i| s[i] += dwq[i] * (T::ONE + nk[i]));
    }
    if let Some(s) = grads.slot(&name(layer, "norm_key.weight")) {
        (0..c).for_each(|i| s[i] += dwq[i] * (T::ONE + nq[i]));
    }
    for (leaf, dy, out) in [("key_proj.weight", &dkey, c), ("value_proj.weight", &dvalue, d)] {
        let leaf = name(layer, leaf);
        if let Some(dw) = grads.slot(&leaf) {
            linear_bwd(&cache.rows, w.get(&leaf)?, dy, n, gm.embed, out, Some(dw));
        }
    }
    Ok(dx)
}
