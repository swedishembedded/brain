// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for training sparse mixture-of-experts models on accelerators for its
// clients. If your team needs expertise in routed experts, their routers and their device backward then you can
// procure our services by sending an email to info@swedishembedded.com.

//! The MoE block of one sequence on the device, forward and backward ([`crate::train`]'s `moe` math):
//!
//! ```text
//! p   = softmax(router(x)) over every expert; top-k, renormalised          router_gate (or router_gate_replay)
//! out = sum_k w_k down_e(silu(gate_e x) * up_e x)                           model::moe compacted expert rows
//!     + sigmoid(shared_expert_gate x) * shared_expert(x)                     the trainer's linears
//! ```
//!
//! The routed experts are `model::moe`'s training path: the gate is read back once to compact each expert's rows
//! (`MoeActs::compact`), `experts_fwd_train` runs and combines them, `moe_layer_bwd` differentiates the experts and the
//! router through the renormalised top-k and the softmax (the selection held fixed: `qwen35moe`'s router policy, the
//! host trainer's). A replayed selection is forced onto the router's own weights (`router_fwd_replay`). The shared
//! expert and its gate run through the trainer's linears, so an adapter on them trains.
//!
//! A build whose experts are adapted or held in their stored encoding runs each routed expert through the trainer's
//! linears instead ([`Experts::Linear`]): the expert's rows gathered (`embed`), its three projections as
//! `Ops` products of whatever tier the weight is held at (each with its adapter), the output scattered back
//! gate-scaled (`moe_scatter_scaled_add`); the backward is the same frame transposed (`scale_add_dgate` for the gate's
//! column, `scale_add_dexp`, `rows_scatter_add`) with the router's backward (`router_bwd`) before it.

use gpu_core::{f, DeviceBuffer};
use model::moe::{experts_fwd_train, moe_layer_bwd, router_bwd, router_fwd_kind, router_fwd_replay, ExpertBwdScratch, ExpertGrads, ExpertWeights, MoeIds, MoeIdsBwd, MoeShape, RouterBwdIds, RouterKind, RouterOverride};

use super::DeviceTrainer;

/// Qwen4's router: softmax over every expert, top-k renormalised, no auxiliary loss.
const ROUTER: RouterKind = RouterKind::Softmax { aux_coef: 0.0, z_coef: 0.0, norm_topk_prob: true, routed_scaling: 1.0 };

/// What a block's forward keeps.
pub(crate) struct MoeActs {
    logits: DeviceBuffer,
    gate: DeviceBuffer,
    fe: DeviceBuffer,
    experts: Experts,
    s_gate: DeviceBuffer,
    s_up: DeviceBuffer,
    s_h: DeviceBuffer,
    s_out: DeviceBuffer,
    s_logit: DeviceBuffer,
    s_scale: DeviceBuffer,
}

/// The routed experts' forward, as the backward reads it.
enum Experts {
    /// `model::moe`'s compacted path over f32 expert weights.
    Compact(model::moe::MoeActs),
    /// Expert by expert through the trainer's linears: every expert that routed a row.
    Linear(Vec<ExpertActs>),
}

/// One routed expert's rows and activations on the [`Experts::Linear`] path.
struct ExpertActs {
    e: u32,
    idx: DeviceBuffer,
    rows: u32,
    x: DeviceBuffer,
    gate: DeviceBuffer,
    up: DeviceBuffer,
    h: DeviceBuffer,
    out: DeviceBuffer,
}

impl MoeActs {
    /// `[rows, shared_expert_intermediate_size]`: the shared expert's SwiGLU product scaled by its sigmoid gate, what
    /// multiplies its `down` weight in the block's output (an edit's key; the host trainer's `shared_key`).
    pub(crate) fn shared_key(&self, t: &DeviceTrainer, rows: u32) -> Vec<f32> {
        let sff = t.text.moe.shared_expert_intermediate_size;
        let (h, scale) = (t.g.read(&self.s_h, rows as usize * sff), t.g.read(&self.s_scale, rows as usize));
        h.chunks_exact(sff).zip(scale).flat_map(|(row, s)| row.iter().map(move |&v| s * v)).collect()
    }
}

fn name(layer: usize, leaf: &str) -> String {
    format!("blocks.{layer}.mlp.{leaf}")
}

fn expert(layer: usize, e: usize, proj: &str) -> String {
    name(layer, &format!("experts.{e}.{proj}.weight"))
}

fn shape(t: &DeviceTrainer, rows: u32) -> MoeShape {
    let m = &t.text.moe;
    MoeShape { rows, d_model: t.text.hidden_size as u32, moe_ff: m.moe_intermediate_size as u32, n_experts: m.num_experts as u32, top_k: m.num_experts_per_tok as u32 }
}

fn slot(t: &DeviceTrainer, n: &str) -> usize {
    model::block::kernel_slot(&t.g, n)
}

/// The experts each row selected, `[rows, top_k]`, read off the dense gate in descending weight (ties to the lower
/// expert), the order the host's selection lists them in.
fn selected(gate: &[f32], e: usize, top_k: usize) -> Vec<u32> {
    gate.chunks_exact(e)
        .flat_map(|row| {
            let mut order: Vec<usize> = (0..e).filter(|&i| row[i] != 0.0).collect();
            order.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
            order.into_iter().take(top_k).map(|i| i as u32)
        })
        .collect()
}

/// The block output `[rows, hidden]` of decoder layer `layer` for `x [rows, hidden]`, and the selection `[rows,
/// top_k]` it routed (`replay`'s when given).
pub(crate) fn forward(t: &DeviceTrainer, layer: usize, x: &DeviceBuffer, rows: u32, replay: Option<&[u32]>) -> Result<(DeviceBuffer, MoeActs, Vec<u32>), String> {
    let g = &t.g;
    let sh = shape(t, rows);
    let (d, e, top_k) = (sh.d_model, sh.n_experts, sh.top_k);
    let ids = MoeIds { router_gate: slot(t, "router_gate"), linear_gated: slot(t, "moe_linear_gated"), silu_mul: slot(t, "silu_mul"), scale_add: slot(t, "scale_add") };
    let mut s = Vec::new();
    let logits = t.lin(&mut s, &name(layer, "router.weight"), x, rows);
    let gate = g.storage(u64::from(rows * e));
    s.push(router_fwd_kind(g, &ids, ROUTER, &sh, &logits, None, &gate, None));
    let forced = match replay {
        Some(r) if r.len() == (rows * top_k) as usize && r.iter().all(|&i| i < e) => {
            let buf = g.storage(r.len() as u64);
            g.write(&buf, r);
            Some(buf)
        }
        Some(r) => return Err(format!("moe layer {layer}: a replayed selection of {} ids for {rows} rows of top-{top_k} over {e} experts", r.len())),
        None => None,
    };
    if let Some(experts) = &forced {
        s.push(router_fwd_replay(g, RouterOverride { kernel: slot(t, "router_gate_replay"), experts }, ROUTER, &sh, &logits, None, &gate));
    }
    g.submit(&[], &s);
    let host_gate = g.read(&gate, (rows * e) as usize);
    let selection = selected(&host_gate, e as usize, top_k as usize);
    let acc = g.storage(u64::from(rows * d));
    let (experts, mut s) = if t.linear_experts() {
        linear_fwd(t, layer, &sh, x, &gate, &host_gate, &acc)
    } else {
        let acts = model::moe::MoeActs::compact(g, &sh, &host_gate);
        let s = experts_fwd_train(g, &ids, &sh, x, &gate, &expert_weights(t, layer), &acts, &acc);
        (Experts::Compact(acts), s)
    };

    let s_gate = t.lin(&mut s, &name(layer, "shared_expert.gate.weight"), x, rows);
    let s_up = t.lin(&mut s, &name(layer, "shared_expert.up.weight"), x, rows);
    let sff = t.shape_of(&name(layer, "shared_expert.gate.weight")).0;
    let s_h = g.storage(u64::from(rows * sff));
    s.push(g.step(slot(t, "silu_mul"), &[&s_gate, &s_up, &s_h], &[rows * sff], rows * sff));
    let s_out = t.lin(&mut s, &name(layer, "shared_expert.down.weight"), &s_h, rows);
    let s_logit = t.lin(&mut s, &name(layer, "shared_expert_gate.weight"), x, rows);
    let s_scale = g.storage(u64::from(rows));
    s.push(g.step(slot(t, "sigmoid"), &[&s_logit, &s_scale], &[rows], rows));
    let scaled = g.storage(u64::from(rows * d));
    s.push(g.step(t.slots.scale_row, &[&s_out, &s_scale, &scaled], &[rows * d, d], rows * d));
    let (out, step) = t.add(&acc, &scaled, rows * d);
    s.push(step);
    g.submit(&[], &s);
    Ok((out, MoeActs { logits, gate, fe: g.storage(u64::from(e)), experts, s_gate, s_up, s_h, s_out, s_logit, s_scale }, selection))
}

/// The routed experts of [`Experts::Linear`]: each expert's rows of `x` gathered, its gated product through the
/// trainer's linears, its output added into `acc` scaled by its gate.
fn linear_fwd(t: &DeviceTrainer, layer: usize, sh: &MoeShape, x: &DeviceBuffer, gate: &DeviceBuffer, host_gate: &[f32], acc: &DeviceBuffer) -> (Experts, Vec<gpu_core::Step>) {
    let g = &t.g;
    let (d, ne) = (sh.d_model, sh.n_experts);
    let (gather, scatter, silu_mul) = (slot(t, "embed"), slot(t, "moe_scatter_scaled_add"), slot(t, "silu_mul"));
    let (combined, regions) = model::moe::route_rows(sh, host_gate);
    let mut s = Vec::new();
    let mut acts = Vec::new();
    for (e, &(start, rows)) in regions.iter().enumerate().filter(|(_, r)| r.1 > 0) {
        let idx = g.storage(u64::from(rows));
        g.write(&idx, &combined[start as usize..(start + rows) as usize]);
        let xe = g.storage(u64::from(rows * d));
        s.push(g.step(gather, &[&idx, x, &xe], &[d, rows], rows * d));
        let gate_e = t.lin(&mut s, &expert(layer, e, "gate"), &xe, rows);
        let up_e = t.lin(&mut s, &expert(layer, e, "up"), &xe, rows);
        let ff = t.shape_of(&expert(layer, e, "gate")).0;
        let h = g.storage(u64::from(rows * ff));
        s.push(g.step(silu_mul, &[&gate_e, &up_e, &h], &[rows * ff], rows * ff));
        let out = t.lin(&mut s, &expert(layer, e, "down"), &h, rows);
        s.push(g.step(scatter, &[&idx, gate, &out, acc], &[rows, d, ne, e as u32, 1], rows * d));
        acts.push(ExpertActs { e: e as u32, idx, rows, x: xe, gate: gate_e, up: up_e, h, out });
    }
    (Experts::Linear(acts), s)
}

/// The backward of [`linear_fwd`] for the layer output's gradient `dout`, as two step lists: the gate's gradient
/// `d_gate` (zeros in, one column per expert written), which the router's backward reads, then every expert's input
/// gradient added into `dx` with each trained weight's and adapter's gradient.
#[allow(clippy::too_many_arguments)]
fn linear_bwd(t: &DeviceTrainer, layer: usize, sh: &MoeShape, acts: &[ExpertActs], gate: &DeviceBuffer, dout: &DeviceBuffer, d_gate: &DeviceBuffer, dx: &DeviceBuffer) -> (Vec<gpu_core::Step>, Vec<gpu_core::Step>) {
    let g = &t.g;
    let (d, ne) = (sh.d_model, sh.n_experts);
    let (gather, scatter_add) = (slot(t, "embed"), slot(t, "rows_scatter_add"));
    let (dgate, dexp, da, db) = (slot(t, "scale_add_dgate"), slot(t, "scale_add_dexp"), slot(t, "silu_bwd_da"), slot(t, "silu_bwd_db"));
    let (mut s, mut b) = (Vec::new(), Vec::new());
    for a in acts {
        let (rows, e) = (a.rows, a.e);
        let (dacc, gate_c, dgate_c) = (g.storage(u64::from(rows * d)), g.storage(u64::from(rows * ne)), g.storage(u64::from(rows * ne)));
        s.push(g.step(gather, &[&a.idx, dout, &dacc], &[d, rows], rows * d));
        s.push(g.step(gather, &[&a.idx, gate, &gate_c], &[ne, rows], rows * ne));
        s.push(g.step(dgate, &[&a.out, &dacc, &dgate_c], &[rows, d, ne, e], rows));
        s.push(g.step(scatter_add, &[&a.idx, &dgate_c, d_gate], &[rows, 1, ne, ne, e], rows));
        let dy = g.storage(u64::from(rows * d));
        b.push(g.step(dexp, &[&gate_c, &dacc, &dy], &[rows, d, ne, e], rows * d));
        let ff = t.shape_of(&expert(layer, e as usize, "gate")).0;
        let dh = g.storage(u64::from(rows * ff));
        t.lin_bwd(&mut b, &expert(layer, e as usize, "down"), &a.h, &dy, rows, Some((&dh, false)));
        let (dg, du) = (g.storage(u64::from(rows * ff)), g.storage(u64::from(rows * ff)));
        b.push(g.step(da, &[&a.gate, &a.up, &dh, &dg], &[rows * ff], rows * ff));
        b.push(g.step(db, &[&a.gate, &dh, &du], &[rows * ff], rows * ff));
        let dxe = g.storage(u64::from(rows * d));
        t.lin_bwd(&mut b, &expert(layer, e as usize, "up"), &a.x, &du, rows, Some((&dxe, false)));
        t.lin_bwd(&mut b, &expert(layer, e as usize, "gate"), &a.x, &dg, rows, Some((&dxe, true)));
        b.push(g.step(scatter_add, &[&a.idx, &dxe, dx], &[rows, d, d, d, 0], rows * d));
    }
    (s, b)
}

fn expert_weights(t: &DeviceTrainer, layer: usize) -> Vec<ExpertWeights> {
    (0..t.text.moe.num_experts)
        .map(|e| ExpertWeights { gate_w: t.w(&expert(layer, e, "gate")).clone(), up_w: t.w(&expert(layer, e, "up")).clone(), down_w: t.w(&expert(layer, e, "down")).clone(), w_off: 0 })
        .collect()
}

/// The backward of [`forward`] for `dout [rows, hidden]`: the input gradient; every trained weight's gradient (the
/// router's included) added.
pub(crate) fn backward(t: &DeviceTrainer, layer: usize, a: &MoeActs, x: &DeviceBuffer, dout: &DeviceBuffer, rows: u32) -> DeviceBuffer {
    let g = &t.g;
    let sh = shape(t, rows);
    let (d, e, ff) = (sh.d_model, sh.n_experts, sh.moe_ff);
    let dx = g.storage(u64::from(rows * d));
    let (d_router_logits, d_gate) = (g.storage(u64::from(rows * e)), g.storage(u64::from(rows * e)));
    let mut router_weight_bwd = Vec::new();
    t.lin_bwd(&mut router_weight_bwd, &name(layer, "router.weight"), x, &d_router_logits, rows, Some((&dx, false)));
    let router_ids = RouterBwdIds { router_bwd: slot(t, "router_bwd"), expert_counts: Some(slot(t, "expert_counts")) };
    match &a.experts {
        Experts::Compact(acts) => {
            let names: Vec<[String; 3]> = (0..e as usize).map(|i| [expert(layer, i, "gate"), expert(layer, i, "up"), expert(layer, i, "down")]).collect();
            let grads: Vec<ExpertGrads> = names.iter().map(|[gn, un, dn]| ExpertGrads { gate_w: t.grad(gn), up_w: t.grad(un), down_w: t.grad(dn) }).collect();
            let (d_expert_out, d_h, d_gate_pre, d_up) = (g.storage(u64::from(rows * d)), g.storage(u64::from(rows * ff)), g.storage(u64::from(rows * ff)), g.storage(u64::from(rows * ff)));
            let sb = ExpertBwdScratch { d_expert_out: &d_expert_out, d_h: &d_h, d_gate_pre: &d_gate_pre, d_up: &d_up };
            let expert_ids = MoeIdsBwd {
                scale_add_dexp: slot(t, "scale_add_dexp"),
                scale_add_dgate: slot(t, "scale_add_dgate"),
                silu_da: slot(t, "silu_bwd_da"),
                silu_db: slot(t, "silu_bwd_db"),
                linear_dx: slot(t, "moe_linear_gated_dx"),
                linear_dw: slot(t, "moe_linear_gated_dw"),
                linear_gated: true,
            };
            let steps = moe_layer_bwd(
                g,
                &router_ids,
                &expert_ids,
                ROUTER,
                &sh,
                &a.logits,
                &a.gate,
                Some(&a.fe),
                &d_gate,
                &d_router_logits,
                &router_weight_bwd,
                x,
                &expert_weights(t, layer),
                &grads,
                acts,
                &sb,
                dout,
                &dx,
            );
            g.submit(&[], &steps);
        }
        Experts::Linear(acts) => {
            // The gate's columns, the router's backward and the router weight's (the first write of `dx`), then
            // every expert's input gradient added.
            let (mut steps, experts) = linear_bwd(t, layer, &sh, acts, &a.gate, dout, &d_gate, &dx);
            steps.extend(router_bwd(g, &router_ids, ROUTER, &sh, &a.logits, &a.gate, &d_gate, &d_router_logits, Some(&a.fe)));
            steps.extend(router_weight_bwd);
            steps.extend(experts);
            g.submit(&[], &steps);
        }
    }

    // The shared expert under its sigmoid gate: out += s * shared(x), s = sigmoid(gate . x).
    let sff = t.shape_of(&name(layer, "shared_expert.gate.weight")).0;
    let (d_s_out, d_scale, d_logit) = (g.storage(u64::from(rows * d)), g.storage(u64::from(rows)), g.storage(u64::from(rows)));
    let mut s = vec![
        g.step(t.slots.scale_row, &[dout, &a.s_scale, &d_s_out], &[rows * d, d], rows * d),
        g.step(slot(t, "row_dot"), &[dout, &a.s_out, &d_scale], &[rows, d, 0, 0, f(1.0)], rows),
        g.step(slot(t, "sigmoid_bwd"), &[&a.s_logit, &d_scale, &d_logit], &[rows], rows),
    ];
    t.lin_bwd(&mut s, &name(layer, "shared_expert_gate.weight"), x, &d_logit, rows, Some((&dx, true)));
    let d_h = g.storage(u64::from(rows * sff));
    t.lin_bwd(&mut s, &name(layer, "shared_expert.down.weight"), &a.s_h, &d_s_out, rows, Some((&d_h, false)));
    let (d_sg, d_su) = (g.storage(u64::from(rows * sff)), g.storage(u64::from(rows * sff)));
    s.push(g.step(slot(t, "silu_bwd_da"), &[&a.s_gate, &a.s_up, &d_h, &d_sg], &[rows * sff], rows * sff));
    s.push(g.step(slot(t, "silu_bwd_db"), &[&a.s_gate, &d_h, &d_su], &[rows * sff], rows * sff));
    t.lin_bwd(&mut s, &name(layer, "shared_expert.up.weight"), x, &d_su, rows, Some((&dx, true)));
    t.lin_bwd(&mut s, &name(layer, "shared_expert.gate.weight"), x, &d_sg, rows, Some((&dx, true)));
    g.submit(&[], &s);
    dx
}
