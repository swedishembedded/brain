// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for fine-tuning sparse mixture-of-experts models for its clients. If your
// team needs expertise in training routed experts and their routers then you can procure our services by sending an
// email to info@swedishembedded.com.

//! The MoE block (`Qwen4MoeTextSparseMoeBlock`) over a sequence's rows, forward and backward, generic over [`Fp`]:
//!
//! ```text
//! p      = softmax(router(x)) over every expert;  top-k of p (ties to the lower index), renormalised to sum to one
//! out    = sum_k w_k down_e(silu(gate_e x) * up_e x)  +  sigmoid(shared_expert_gate x) * shared_expert(x)
//! ```
//!
//! Router policy (`qwen35moe`'s): the selection is discrete and held fixed, the weights are differentiated through the
//! renormalisation and the softmax, so the router trains. A recorded selection replays (`model::routing`'s rule: the
//! selection is kept, the weights come from this forward's own logits), which is what a finite-difference check of the
//! router and a rollout-faithful policy update both need. Only the experts some row selects are touched.

use model::hostmath::scalar::Fp;

use super::math::{add_into, dot, dsilu, linear, linear_bwd, sigmoid, silu};
use super::{Grads, View};
use crate::config::TextConfig;

struct ExpertRows<T> {
    expert: usize,
    /// The rows routed to this expert and the slot `k` of the row's selection that holds it.
    rows: Vec<(usize, usize)>,
    x: Vec<T>,
    gate: Vec<T>,
    up: Vec<T>,
    h: Vec<T>,
    y: Vec<T>,
}

pub(crate) struct MoeCache<T> {
    x: Vec<T>,
    probs: Vec<T>,
    /// `[n, top_k]` selected experts and their renormalised weights.
    pub(crate) selected: Vec<u32>,
    weights: Vec<T>,
    experts: Vec<ExpertRows<T>>,
    s_gate: Vec<T>,
    s_up: Vec<T>,
    s_h: Vec<T>,
    s_out: Vec<T>,
    s_logit: Vec<T>,
}

impl<T: Fp> MoeCache<T> {
    /// The shared expert's SwiGLU product scaled by its sigmoid gate, `[n, shared_expert_intermediate_size]`: what
    /// multiplies the shared `down` weight in the block's output, so a change `dW` of that weight changes the output by
    /// `dW` times exactly this row.
    pub(crate) fn shared_key(&self) -> Vec<T> {
        let rows = self.s_logit.len();
        let sff = self.s_h.len() / rows.max(1);
        (0..rows).flat_map(|r| {
            let s = sigmoid(self.s_logit[r]);
            self.s_h[r * sff..(r + 1) * sff].iter().map(move |&h| s * h)
        }).collect()
    }
}

fn name(layer: usize, leaf: &str) -> String {
    format!("blocks.{layer}.mlp.{leaf}")
}

fn expert_name(layer: usize, e: usize, proj: &str) -> String {
    name(layer, &format!("experts.{e}.{proj}.weight"))
}

/// The block output `[n, hidden]` of decoder layer `layer` for `x [n, hidden]`, replaying `replay`'s `[n, top_k]`
/// selection when given.
pub(crate) fn forward<T: Fp>(text: &TextConfig, w: &View<T>, layer: usize, x: &[T], replay: Option<&[u32]>) -> Result<(Vec<T>, MoeCache<T>), String> {
    let m = &text.moe;
    let (d, e, top_k, ff, sff) = (text.hidden_size, m.num_experts, m.num_experts_per_tok, m.moe_intermediate_size, m.shared_expert_intermediate_size);
    let n = x.len() / d;
    let logits = linear(x, w.get(&name(layer, "router.weight"))?, n, d, e);
    let mut probs = Vec::with_capacity(n * e);
    for row in logits.chunks_exact(e) {
        let mx = row.iter().fold(row[0], |a, &b| a.max(b));
        let ex: Vec<T> = row.iter().map(|&v| (v - mx).exp()).collect();
        let total = ex.iter().fold(T::ZERO, |a, &b| a + b);
        probs.extend(ex.iter().map(|&v| v / total));
    }
    let selected: Vec<u32> = match replay {
        Some(r) if r.len() == n * top_k && r.iter().all(|&i| (i as usize) < e) => r.to_vec(),
        Some(r) => return Err(format!("moe layer {layer}: a replayed selection of {} ids for {n} rows of top-{top_k} over {e} experts", r.len())),
        None => probs
            .chunks_exact(e)
            .flat_map(|row| {
                let mut order: Vec<usize> = (0..e).collect();
                order.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
                order.into_iter().take(top_k).map(|i| i as u32)
            })
            .collect(),
    };
    let mut weights = Vec::with_capacity(n * top_k);
    for r in 0..n {
        let sel = &selected[r * top_k..(r + 1) * top_k];
        let total = sel.iter().fold(T::ZERO, |a, &i| a + probs[r * e + i as usize]);
        weights.extend(sel.iter().map(|&i| probs[r * e + i as usize] / total));
    }

    let mut out = vec![T::ZERO; n * d];
    let mut experts = Vec::new();
    for expert in 0..e {
        let sel = &selected;
        let rows: Vec<(usize, usize)> = (0..n).flat_map(|r| (0..top_k).filter(move |&k| sel[r * top_k + k] as usize == expert).map(move |k| (r, k))).collect();
        if rows.is_empty() {
            continue;
        }
        let xe: Vec<T> = rows.iter().flat_map(|&(r, _)| x[r * d..(r + 1) * d].iter().copied()).collect();
        let cnt = rows.len();
        let gate = linear(&xe, w.get(&expert_name(layer, expert, "gate"))?, cnt, d, ff);
        let up = linear(&xe, w.get(&expert_name(layer, expert, "up"))?, cnt, d, ff);
        let h: Vec<T> = gate.iter().zip(&up).map(|(&g, &u)| silu(g) * u).collect();
        let y = linear(&h, w.get(&expert_name(layer, expert, "down"))?, cnt, ff, d);
        for (i, &(r, k)) in rows.iter().enumerate() {
            let wt = weights[r * top_k + k];
            for j in 0..d {
                out[r * d + j] += wt * y[i * d + j];
            }
        }
        experts.push(ExpertRows { expert, rows, x: xe, gate, up, h, y });
    }

    let s_gate = linear(x, w.get(&name(layer, "shared_expert.gate.weight"))?, n, d, sff);
    let s_up = linear(x, w.get(&name(layer, "shared_expert.up.weight"))?, n, d, sff);
    let s_h: Vec<T> = s_gate.iter().zip(&s_up).map(|(&g, &u)| silu(g) * u).collect();
    let s_out = linear(&s_h, w.get(&name(layer, "shared_expert.down.weight"))?, n, sff, d);
    let s_logit = linear(x, w.get(&name(layer, "shared_expert_gate.weight"))?, n, d, 1);
    for r in 0..n {
        let s = sigmoid(s_logit[r]);
        for j in 0..d {
            out[r * d + j] += s * s_out[r * d + j];
        }
    }
    Ok((out, MoeCache { x: x.to_vec(), probs, selected, weights, experts, s_gate, s_up, s_h, s_out, s_logit }))
}

/// Backward of [`forward`] for `dout [n, hidden]`: returns the input gradient, adds every trained weight's gradient
/// (router included) into `grads`.
pub(crate) fn backward<T: Fp>(text: &TextConfig, w: &View<T>, layer: usize, c: &MoeCache<T>, dout: &[T], grads: &mut Grads<T>) -> Result<Vec<T>, String> {
    let m = &text.moe;
    let (d, e, top_k, ff, sff) = (text.hidden_size, m.num_experts, m.num_experts_per_tok, m.moe_intermediate_size, m.shared_expert_intermediate_size);
    let n = c.x.len() / d;

    // The shared expert and its gate.
    let mut dlogit = vec![T::ZERO; n];
    let mut ds_out = vec![T::ZERO; n * d];
    for r in 0..n {
        let s = sigmoid(c.s_logit[r]);
        let dr = &dout[r * d..(r + 1) * d];
        dlogit[r] = dot(dr, &c.s_out[r * d..(r + 1) * d]) * s * (T::ONE - s);
        for j in 0..d {
            ds_out[r * d + j] = dr[j] * s;
        }
    }
    let gate_leaf = name(layer, "shared_expert_gate.weight");
    let mut dx = linear_bwd(&c.x, w.get(&gate_leaf)?, &dlogit, n, d, 1, grads.slot(&gate_leaf));
    let down = name(layer, "shared_expert.down.weight");
    let dh = linear_bwd(&c.s_h, w.get(&down)?, &ds_out, n, sff, d, grads.slot(&down));
    let dg: Vec<T> = (0..n * sff).map(|i| dh[i] * c.s_up[i] * dsilu(c.s_gate[i])).collect();
    let du: Vec<T> = (0..n * sff).map(|i| dh[i] * silu(c.s_gate[i])).collect();
    for (leaf, dy) in [("shared_expert.gate.weight", &dg), ("shared_expert.up.weight", &du)] {
        let leaf = name(layer, leaf);
        add_into(&mut dx, &linear_bwd(&c.x, w.get(&leaf)?, dy, n, d, sff, grads.slot(&leaf)));
    }

    // The routed experts, and each selected slot's weight gradient.
    let mut dweight = vec![T::ZERO; n * top_k];
    for ex in &c.experts {
        let cnt = ex.rows.len();
        let mut dy = vec![T::ZERO; cnt * d];
        for (i, &(r, k)) in ex.rows.iter().enumerate() {
            let dr = &dout[r * d..(r + 1) * d];
            dweight[r * top_k + k] = dot(dr, &ex.y[i * d..(i + 1) * d]);
            let wt = c.weights[r * top_k + k];
            for j in 0..d {
                dy[i * d + j] = dr[j] * wt;
            }
        }
        let down = expert_name(layer, ex.expert, "down");
        let dh = linear_bwd(&ex.h, w.get(&down)?, &dy, cnt, ff, d, grads.slot(&down));
        let dg: Vec<T> = (0..cnt * ff).map(|i| dh[i] * ex.up[i] * dsilu(ex.gate[i])).collect();
        let du: Vec<T> = (0..cnt * ff).map(|i| dh[i] * silu(ex.gate[i])).collect();
        let mut dxe = vec![T::ZERO; cnt * d];
        for (proj, dyp) in [("gate", &dg), ("up", &du)] {
            let leaf = expert_name(layer, ex.expert, proj);
            add_into(&mut dxe, &linear_bwd(&ex.x, w.get(&leaf)?, dyp, cnt, d, ff, grads.slot(&leaf)));
        }
        for (i, &(r, _)) in ex.rows.iter().enumerate() {
            add_into(&mut dx[r * d..(r + 1) * d], &dxe[i * d..(i + 1) * d]);
        }
    }

    // The renormalised top-k weights, then the softmax: dp is zero outside the selection.
    let mut dlogits = vec![T::ZERO; n * e];
    for r in 0..n {
        let sel = &c.selected[r * top_k..(r + 1) * top_k];
        let total = sel.iter().fold(T::ZERO, |a, &i| a + c.probs[r * e + i as usize]);
        let mean = (0..top_k).fold(T::ZERO, |a, k| a + c.weights[r * top_k + k] * dweight[r * top_k + k]);
        let mut dp = vec![T::ZERO; e];
        for (k, &i) in sel.iter().enumerate() {
            dp[i as usize] += (dweight[r * top_k + k] - mean) / total;
        }
        let pr = &c.probs[r * e..(r + 1) * e];
        let inner = dot(pr, &dp);
        for x in 0..e {
            dlogits[r * e + x] = pr[x] * (dp[x] - inner);
        }
    }
    let router = name(layer, "router.weight");
    add_into(&mut dx, &linear_bwd(&c.x, w.get(&router)?, &dlogits, n, d, e, grads.slot(&router)));
    Ok(dx)
}
