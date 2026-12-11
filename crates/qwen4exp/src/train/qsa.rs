// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for training sparse attention whose read is chosen by a learned indexer for
// its clients. If your team needs expertise in budgeted attention and its backward then you can procure our services
// by sending an email to info@swedishembedded.com.

//! The Qwen Sparse Attention token mixer over one whole sequence, forward and backward, generic over [`Fp`].
//!
//! The selection (which key groups each query reads) is a discrete ranking with no gradient. It is made by
//! `model::qsa::QsaCache::extend`, the serving path's own code, from the f32 projections, or replayed from a record
//! ([`Selection`]); the indexer weights receive no gradient and stay frozen. Given the selection, the attention is
//! `model::qsa::attend` (its backward `model::lsa::attend::sparse_attention_backward`):
//!
//! ```text
//! q_full = q_proj(x), per head [query | gate];  q = rope(rms(query; 1 + q_norm));  k = rope(rms(k_proj(x); 1 + k_norm))
//! out    = o_proj(softmax over the selection(q k / sqrt(head_dim)) v_proj(x) * sigmoid(gate))
//! ```

use model::hostmath::scalar::Fp;
use model::lsa::attend::{sparse_attention, sparse_attention_backward, AttentionShape};
use model::lsa::Selection;
use model::qsa::{QsaCache, QsaNorms, QsaShape};
use model::rope_scaling::base_inv_freq;
use model::rope_table::inv_freq_rows;

use super::math::{cast, linear, linear_bwd, rms, rms_bwd, rope, sigmoid};
use super::{Grads, View};
use crate::config::TextConfig;

/// The layer's geometry, as the serving path builds it.
pub(crate) fn shape(text: &TextConfig) -> QsaShape {
    QsaShape {
        heads: text.num_attention_heads,
        kv_heads: text.num_key_value_heads,
        head_dim: text.head_dim,
        rope_half: text.rotary_dim() / 2,
        index_heads: text.indexer.n_heads,
        index_head_dim: text.indexer.head_dim,
        ratio: text.indexer.compress_ratio,
        budget: text.indexer.budget,
        eps: text.rms_norm_eps as f32,
    }
}

pub(crate) struct QsaCacheT<T> {
    x: Vec<T>,
    query: Vec<T>,
    gate: Vec<T>,
    q_inv: Vec<T>,
    kr: Vec<T>,
    k_inv: Vec<T>,
    q: Vec<T>,
    k: Vec<T>,
    v: Vec<T>,
    attn: Vec<T>,
    gated: Vec<T>,
    cos: Vec<T>,
    sin: Vec<T>,
    pub(crate) selection: Selection,
}

fn name(layer: usize, leaf: &str) -> String {
    format!("blocks.{layer}.self_attn.{leaf}")
}

/// The selection of every query of `x` (positions from 0), made by the serving path's cache from the f32 projections.
fn select<T: Fp>(sh: &QsaShape, w: &View<T>, layer: usize, x: &[T], d: usize, cos: &[f32], sin: &[f32]) -> Result<Selection, String> {
    index_selection(sh, &|leaf| Ok(cast(w.get(&name(layer, leaf))?)), &cast(x), d, cos, sin)
}

/// The QSA layers' indexer tensors (the leaves [`index_selection`] reads), each layer's under its `self_attn` scope.
pub(crate) const INDEXER_LEAVES: [&str; 4] = ["indexer.q_proj.weight", "indexer.k_proj.weight", "indexer.q_layernorm.weight", "indexer.k_layernorm.weight"];

/// The selection of every query of `x [n, d]` (positions from 0, rotary rows `cos`/`sin`), from the indexer alone:
/// `weight(leaf)` reads the layer's [`INDEXER_LEAVES`] in the stored convention. The attention's own projections
/// play no part, so a trainer that runs the attention on a device selects with this from its layer input.
pub(crate) fn index_selection(sh: &QsaShape, weight: &dyn Fn(&str) -> Result<Vec<f32>, String>, x: &[f32], d: usize, cos: &[f32], sin: &[f32]) -> Result<Selection, String> {
    let n = x.len() / d;
    let [iq, ik, iqn, ikn] = INDEXER_LEAVES;
    let mut iqk = weight(iq)?;
    iqk.extend(weight(ik)?);
    let index_qk = linear(x, &iqk, n, d, sh.index_qk_dim());
    let (iqn, ikn) = (weight(iqn)?, weight(ikn)?);
    // The attention norms are not read by the indexer; `extend_index` checks only the indexer's.
    let norms = QsaNorms { q_norm: &[], k_norm: &[], index_q_norm: &iqn, index_k_norm: &ikn };
    QsaCache::new().extend_index(sh, &norms, &index_qk, cos, sin, n)
}

/// The mixer output `[n, hidden]` of decoder layer `layer` for its input `x [n, hidden]` at positions `0..n`, reading
/// `replay`'s selection when given (it must have `n` rows), else selecting.
pub(crate) fn forward<T: Fp>(text: &TextConfig, w: &View<T>, layer: usize, x: &[T], replay: Option<&Selection>) -> Result<(Vec<T>, QsaCacheT<T>), String> {
    let sh = shape(text);
    sh.validate()?;
    let d = text.hidden_size;
    let n = x.len() / d;
    let (hd, half) = (sh.head_dim, sh.rope_half);
    let rope_rows = inv_freq_rows(&base_inv_freq(text.rotary_dim() as u32, text.rope.theta as f32), 0, n);
    let selection = match replay {
        Some(s) if s.rows() == n => s.clone(),
        Some(s) => return Err(format!("qsa layer {layer}: a replayed selection of {} rows for {n} tokens", s.rows())),
        None => select(&sh, w, layer, x, d, &rope_rows.cos, &rope_rows.sin)?,
    };
    let (cos, sin): (Vec<T>, Vec<T>) = (cast(&rope_rows.cos), cast(&rope_rows.sin));
    let p = |leaf: &str| w.get(&name(layer, leaf));
    let eps = T::from_f64(sh.eps as f64);

    let q_full = linear(x, p("q_proj.weight")?, n, d, sh.q_full_dim());
    let (mut query, mut gate) = (Vec::with_capacity(n * sh.out_dim()), Vec::with_capacity(n * sh.out_dim()));
    for head in q_full.chunks_exact(2 * hd) {
        query.extend_from_slice(&head[..hd]);
        gate.extend_from_slice(&head[hd..]);
    }
    let (mut q, q_inv) = rms(&query, p("q_norm.weight")?, hd, eps, true);
    rope(&mut q, sh.heads, hd, half, &cos, &sin, T::ONE);
    let kr = linear(x, p("k_proj.weight")?, n, d, sh.kv_dim());
    let (mut k, k_inv) = rms(&kr, p("k_norm.weight")?, hd, eps, true);
    rope(&mut k, sh.kv_heads, hd, half, &cos, &sin, T::ONE);
    let v = linear(x, p("v_proj.weight")?, n, d, sh.kv_dim());

    let att = AttentionShape { n_heads: sh.heads, n_kv_heads: sh.kv_heads, head_dim: hd };
    let attn = sparse_attention(&q, &k, &v, att, T::ONE / T::from_f64(hd as f64).sqrt(), &selection)?;
    let gated: Vec<T> = attn.iter().zip(&gate).map(|(&a, &g)| a * sigmoid(g)).collect();
    let out = linear(&gated, p("o_proj.weight")?, n, sh.out_dim(), d);
    Ok((out, QsaCacheT { x: x.to_vec(), query, gate, q_inv, kr, k_inv, q, k, v, attn, gated, cos, sin, selection }))
}

/// Backward of [`forward`] given its selection: returns the input gradient, adds every trained weight's gradient into
/// `grads`. The indexer is not in the derivative.
pub(crate) fn backward<T: Fp>(text: &TextConfig, w: &View<T>, layer: usize, c: &QsaCacheT<T>, dout: &[T], grads: &mut Grads<T>) -> Result<Vec<T>, String> {
    let sh = shape(text);
    let d = text.hidden_size;
    let n = c.x.len() / d;
    let (hd, half) = (sh.head_dim, sh.rope_half);
    let p = |leaf: &str| w.get(&name(layer, leaf));

    let dgated = linear_bwd(&c.gated, p("o_proj.weight")?, dout, n, sh.out_dim(), d, grads.slot(&name(layer, "o_proj.weight")));
    let (mut dattn, mut dgate) = (vec![T::ZERO; dgated.len()], vec![T::ZERO; dgated.len()]);
    for i in 0..dgated.len() {
        let s = sigmoid(c.gate[i]);
        dattn[i] = dgated[i] * s;
        dgate[i] = dgated[i] * c.attn[i] * s * (T::ONE - s);
    }
    let att = AttentionShape { n_heads: sh.heads, n_kv_heads: sh.kv_heads, head_dim: hd };
    let g = sparse_attention_backward(&c.q, &c.k, &c.v, &dattn, att, T::ONE / T::from_f64(hd as f64).sqrt(), &c.selection)?;

    let (mut dq, mut dk) = (g.dq, g.dk);
    rope(&mut dq, sh.heads, hd, half, &c.cos, &c.sin, -T::ONE);
    rope(&mut dk, sh.kv_heads, hd, half, &c.cos, &c.sin, -T::ONE);
    let dquery = rms_bwd(&c.query, p("q_norm.weight")?, &c.q_inv, &dq, hd, true, grads.slot(&name(layer, "q_norm.weight")));
    let dkr = rms_bwd(&c.kr, p("k_norm.weight")?, &c.k_inv, &dk, hd, true, grads.slot(&name(layer, "k_norm.weight")));
    let mut dq_full = Vec::with_capacity(n * sh.q_full_dim());
    for (dqh, dgh) in dquery.chunks_exact(hd).zip(dgate.chunks_exact(hd)) {
        dq_full.extend_from_slice(dqh);
        dq_full.extend_from_slice(dgh);
    }
    let mut dx = linear_bwd(&c.x, p("q_proj.weight")?, &dq_full, n, d, sh.q_full_dim(), grads.slot(&name(layer, "q_proj.weight")));
    for (leaf, dy) in [("k_proj.weight", &dkr), ("v_proj.weight", &g.dv)] {
        let part = linear_bwd(&c.x, p(leaf)?, dy, n, d, sh.kv_dim(), grads.slot(&name(layer, leaf)));
        super::math::add_into(&mut dx, &part);
    }
    Ok(dx)
}
