// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Attention restricted to a [`Selection`]: the numerical oracle the device
//! sparse-attention kernels are gated against.
//!
//! Each query row reads exactly the positions its selection lists, with the
//! model's own q, k, v and scale, and one softmax over them. When every row
//! lists every causal position this *is* dense causal attention, which is the
//! anchor that says the sparse read adds no error of its own.

use super::Selection;
use crate::hostmath::scalar::Fp;

/// Shapes of the attention a selection is applied to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionShape {
    /// Query heads.
    pub n_heads: usize,
    /// Key/value heads; divides `n_heads`.
    pub n_kv_heads: usize,
    /// Channels per head.
    pub head_dim: usize,
}

/// Row geometry of a validated attention call.
struct Geometry {
    /// Values per query row, `n_heads * head_dim`.
    q_row: usize,
    /// Values per key/value row, `n_kv_heads * head_dim`.
    kv_row: usize,
    /// Query heads per KV head.
    group: usize,
}

/// Checks the buffer lengths against the shape and the selection; every selected position must be a cached key.
fn geometry(q_len: usize, k_len: usize, v_len: usize, shape: AttentionShape, selection: &Selection) -> Result<Geometry, String> {
    let AttentionShape { n_heads, n_kv_heads, head_dim } = shape;
    if n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
        return Err(format!("sparse attention: {n_heads} query heads do not group over {n_kv_heads} KV heads"));
    }
    let (q_row, kv_row) = (n_heads * head_dim, n_kv_heads * head_dim);
    if q_len != selection.rows() * q_row {
        return Err(format!("sparse attention: {q_len} query values for {} rows of {q_row}", selection.rows()));
    }
    if k_len != v_len || !k_len.is_multiple_of(kv_row) {
        return Err(format!("sparse attention: k ({k_len}) and v ({v_len}) are not equal whole rows of {kv_row}"));
    }
    let keys = k_len / kv_row;
    for r in 0..selection.rows() {
        if let Some(bad) = selection.row(r).iter().find(|&&j| j < 0 || j as usize >= keys) {
            return Err(format!("sparse attention: row {r} selects position {bad} outside the {keys} cached keys"));
        }
    }
    Ok(Geometry { q_row, kv_row, group: n_heads / n_kv_heads })
}

/// The unnormalised softmax weights `exp(scale * q.k_j - max)` of one head over its selected keys, left in `weights`;
/// returns their sum. Always f64, whatever the element type, so the f32 path rounds once at the output.
fn softmax_weights<T: Fp>(weights: &mut Vec<f64>, qh: &[T], k: &[T], ids: &[i32], kv_row: usize, kv_off: usize, scale: f64) -> f64 {
    weights.clear();
    weights.extend(ids.iter().map(|&j| scale * super::dot(qh, &k[j as usize * kv_row + kv_off..][..qh.len()])));
    let m = weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0f64;
    for w in weights.iter_mut() {
        *w = (*w - m).exp();
        total += *w;
    }
    total
}

/// Attention of each query over its selected keys.
///
/// `q` is `[rows, n_heads * head_dim]` (row `r` is the selection's row `r`),
/// `k` and `v` are `[T, n_kv_heads * head_dim]` indexed by logical position.
/// Scores are `scale * q . k`, accumulated in f64 for either element type, so
/// the `f32` result is the f64 result rounded once and the `f64` instantiation
/// is the finite-difference oracle of [`sparse_attention_backward`]; returns
/// `[rows, n_heads * head_dim]`. A position outside `k` is an error, not a
/// skipped key.
pub fn sparse_attention<T: Fp>(q: &[T], k: &[T], v: &[T], shape: AttentionShape, scale: T, selection: &Selection) -> Result<Vec<T>, String> {
    let AttentionShape { n_heads, head_dim, .. } = shape;
    let Geometry { q_row, kv_row, group } = geometry(q.len(), k.len(), v.len(), shape, selection)?;
    let scale = scale.to_f64();
    let mut out = vec![T::ZERO; q.len()];
    let mut weights: Vec<f64> = Vec::new();
    for r in 0..selection.rows() {
        let ids = selection.row(r);
        for h in 0..n_heads {
            let qh = &q[r * q_row + h * head_dim..][..head_dim];
            let kv_off = (h / group) * head_dim;
            let total = softmax_weights(&mut weights, qh, k, ids, kv_row, kv_off, scale);
            let o = &mut out[r * q_row + h * head_dim..][..head_dim];
            for c in 0..head_dim {
                let acc: f64 = ids.iter().zip(&weights).map(|(&j, w)| w * v[j as usize * kv_row + kv_off + c].to_f64()).sum();
                o[c] = T::from_f64(if total > 0.0 { acc / total } else { 0.0 });
            }
        }
    }
    Ok(out)
}

/// The gradients of a loss with respect to the inputs of [`sparse_attention`], laid out like `q`, `k` and `v`.
#[derive(Clone, Debug, PartialEq)]
pub struct AttentionGrads<T> {
    pub dq: Vec<T>,
    pub dk: Vec<T>,
    pub dv: Vec<T>,
}

/// Backward of [`sparse_attention`] for the loss gradient `dout` (laid out like its output), the selection held
/// fixed: selection is a discrete ranking and has no gradient. Keeps nothing from the forward: the softmax weights
/// are rebuilt from `q`, `k` and the selection, so there is no activation to save or recompute-policy to choose.
pub fn sparse_attention_backward<T: Fp>(
    q: &[T],
    k: &[T],
    v: &[T],
    dout: &[T],
    shape: AttentionShape,
    scale: T,
    selection: &Selection,
) -> Result<AttentionGrads<T>, String> {
    let AttentionShape { n_heads, head_dim, .. } = shape;
    let Geometry { q_row, kv_row, group } = geometry(q.len(), k.len(), v.len(), shape, selection)?;
    if dout.len() != q.len() {
        return Err(format!("sparse attention backward: {} output gradients for {} query values", dout.len(), q.len()));
    }
    let scale = scale.to_f64();
    let (mut dq, mut dk, mut dv) = (vec![0f64; q.len()], vec![0f64; k.len()], vec![0f64; v.len()]);
    let mut weights: Vec<f64> = Vec::new();
    let mut dp: Vec<f64> = Vec::new();
    for r in 0..selection.rows() {
        let ids = selection.row(r);
        for h in 0..n_heads {
            let at = r * q_row + h * head_dim;
            let (qh, doh) = (&q[at..][..head_dim], &dout[at..][..head_dim]);
            let kv_off = (h / group) * head_dim;
            let total = softmax_weights(&mut weights, qh, k, ids, kv_row, kv_off, scale);
            if total <= 0.0 {
                continue;
            }
            // p_j = w_j / total;  dp_j = dout . v_j;  ds_j = p_j (dp_j - sum_i p_i dp_i)
            dp.clear();
            dp.extend(ids.iter().map(|&j| super::dot(doh, &v[j as usize * kv_row + kv_off..][..head_dim])));
            let mean_dp: f64 = weights.iter().zip(&dp).map(|(w, d)| w / total * d).sum();
            for ((&j, w), d) in ids.iter().zip(&weights).zip(&dp) {
                let (p, row) = (w / total, j as usize * kv_row + kv_off);
                let ds = p * (d - mean_dp) * scale;
                for c in 0..head_dim {
                    dv[row + c] += p * doh[c].to_f64();
                    dq[at + c] += ds * k[row + c].to_f64();
                    dk[row + c] += ds * qh[c].to_f64();
                }
            }
        }
    }
    let narrow = |g: Vec<f64>| g.into_iter().map(T::from_f64).collect();
    Ok(AttentionGrads { dq: narrow(dq), dk: narrow(dk), dv: narrow(dv) })
}

/// The selection of dense causal attention: row `r` reads `0..=positions[r]`.
pub fn dense_selection(positions: &[u32]) -> Selection {
    let width = positions.iter().map(|&p| p as usize + 1).max().unwrap_or(0);
    let mut ids = vec![-1i32; positions.len() * width];
    for (r, &p) in positions.iter().enumerate() {
        for j in 0..=p as usize {
            ids[r * width + j] = j as i32;
        }
    }
    Selection { width, ids, lens: positions.iter().map(|&p| p + 1).collect() }
}
