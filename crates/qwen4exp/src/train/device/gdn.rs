// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for training linear-time recurrent attention layers on accelerators for its
// clients. If your team needs expertise in delta-rule recurrences and their device backward then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The Gated DeltaNet token mixer of one sequence on the device, forward and backward: the four in-projections and
//! `out_proj` through the trainer's linears (adapted or trained), the convolution, delta rule and gated norm as
//! `model::gdn_mixer`'s portable chain from a zero state, which takes Qwen4's sigmoid output gate (the native fused
//! kernels are SiLU-only, `GdnMixerShape::native_gate`). Its backward is `model::gdn_mixer::gdn_layer_bwd`.

use gpu_core::DeviceBuffer;
use model::gdn::{gdn_chunk_size, GdnShape};
use model::gdn_mixer::{gdn_layer_bwd, gdn_mixer_fwd, GdnLayerActs, GdnLayerBwd, GdnMixerGrads, GdnMixerIds, GdnMixerShape, GdnMixerWeights, GdnOutputGate, GdnSaved};

use super::DeviceTrainer;
use crate::config::OutputGateType;

/// What a layer's forward keeps.
pub(crate) struct GdnActs {
    acts: GdnLayerActs,
}

fn name(layer: usize, leaf: &str) -> String {
    format!("blocks.{layer}.linear_attn.{leaf}")
}

fn shape(t: &DeviceTrainer, rows: u32) -> GdnMixerShape {
    let c = &t.text.gdn;
    let gdn = GdnShape { b: 1, h: c.num_value_heads as u32, t: rows, dk: c.key_head_dim as u32, dv: c.value_head_dim as u32, chunk: gdn_chunk_size(rows) };
    let out_gate = match t.text.output_gate_type {
        OutputGateType::Sigmoid => GdnOutputGate::Sigmoid,
    };
    GdnMixerShape { gdn, nkh: c.num_key_heads as u32, conv_kernel: c.conv_kernel_dim as u32, rms_eps: t.text.rms_norm_eps as f32, out_gate }
}

/// The mixer's own weights (the norm as applied), and the all-ones scale of the query/key L2 norm.
fn weights<'w>(t: &'w DeviceTrainer, layer: usize, norm: &'w DeviceBuffer) -> GdnMixerWeights<'w> {
    GdnMixerWeights { conv1d_weight: t.w(&name(layer, "conv1d.weight")), a_log: t.w(&name(layer, "A_log")), dt_bias: t.w(&name(layer, "dt_bias")), norm_weight: norm, ones_khd: &t.ones }
}

/// The mixer output `[rows, hidden]` of decoder layer `layer` for its input `x [rows, hidden]` from a zero state.
pub(crate) fn forward(t: &DeviceTrainer, layer: usize, x: &DeviceBuffer, rows: u32) -> (DeviceBuffer, GdnActs) {
    let ids = GdnMixerIds::resolve(&t.g);
    let sh = shape(t, rows);
    let mut s = Vec::new();
    let qkv = t.lin(&mut s, &name(layer, "in_proj_qkv.weight"), x, rows);
    let z = t.lin(&mut s, &name(layer, "in_proj_z.weight"), x, rows);
    let b = t.lin(&mut s, &name(layer, "in_proj_b.weight"), x, rows);
    let a = t.lin(&mut s, &name(layer, "in_proj_a.weight"), x, rows);
    let norm = t.gain(&mut s, &name(layer, "norm.weight"));
    t.g.submit(&[], &s);
    let (gated, acts) = gdn_mixer_fwd(&t.g, &ids, &sh, &weights(t, layer, &norm), &qkv, &b, &a, &z, rows, true);
    let acts = acts.expect("a training forward keeps its activations");
    let mut s = Vec::new();
    let out = t.lin(&mut s, &name(layer, "out_proj.weight"), &gated, rows);
    t.g.submit(&[], &s);
    (out, GdnActs { acts: GdnLayerActs { saved: GdnSaved::Full(Box::new(acts)), gated } })
}

/// The backward of [`forward`] for `dout [rows, hidden]`: the input gradient; every trained weight's gradient added.
pub(crate) fn backward(t: &DeviceTrainer, layer: usize, a: &GdnActs, x: &DeviceBuffer, dout: &DeviceBuffer, rows: u32) -> DeviceBuffer {
    let ids = GdnMixerIds::resolve(&t.g);
    let mut s = Vec::new();
    let norm = t.gain(&mut s, &name(layer, "norm.weight"));
    t.g.submit(&[], &s);
    let grads = GdnMixerGrads::by_leaf(|leaf| t.grad(&name(layer, leaf)));
    let dx = t.g.storage(u64::from(rows) * t.text.hidden_size as u64);
    let bwd = GdnLayerBwd { shape: shape(t, rows), wy_backward: model::gdn::GdnWyBackward::Reference, weights: weights(t, layer, &norm), grads, acts: &a.acts, xn1: x, d_out: dout, d_xn1: &dx, d_model: t.text.hidden_size as u32, n: rows };
    gdn_layer_bwd(&t.g, &ids, &bwd, &mut |s, proj, req| t.lin_bwd(s, &name(layer, proj.weight()), req.x, req.d_out, req.m, Some((req.dx, req.accumulate))));
    dx
}
