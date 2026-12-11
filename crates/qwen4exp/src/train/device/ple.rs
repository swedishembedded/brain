// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for training through hashed N-gram memories served from tables far larger
// than memory, on accelerators, for its clients. If your team needs expertise in conditional-memory layers and their
// device backward then you can procure our services by sending an email to info@swedishembedded.com.

//! The per-layer embedding of one sequence on the device, forward and backward ([`crate::train`]'s `ple` math):
//!
//! ```text
//! rows    = table rows of the tokens' N-gram hash            host: the hash, the rows read from the Weights
//! key, v  = key_proj(rows), value_proj(rows)
//! gated   = gate(x, key) * v per stream                      engram_gate (dot, gate), engram_gated_value
//! out     = x + gated + silu(conv(rms(gated; 1 + norm_conv)))   rmsnorm_streams, dilated short convolution
//! ```
//!
//! The backward is the engram gate's (`model::engram::engram_gate_bwd`, which passes its `dy` to `dx` and adds the
//! gate's path; this layer's identity path is its own, so the norm and convolution branch's share is taken back out),
//! the short convolution's (`model::short_conv::short_conv_bwd`, the dilation as the forward's) and the per-stream
//! norm's. The table is frozen and never densified; the projections, norms and convolution train only when the run
//! names them ([`crate::train::FullTargets::ple`]).

use gpu_core::DeviceBuffer;
use model::engram::{engram_gate_bwd, engram_gate_fwd, EngramGateShape, EngramIds};
use model::short_conv::{short_conv_bwd, short_conv_fwd, BaseLayout, ShortConvIds, ShortConvShape};

use super::DeviceTrainer;
use crate::ple_layer::{sequence_row_ids, GATE_CLAMP};

/// What the layer's forward keeps.
pub(crate) struct PleActs {
    x: DeviceBuffer,
    rows: DeviceBuffer,
    kv: DeviceBuffer,
    gate_w: DeviceBuffer,
    mask: DeviceBuffer,
    gated: DeviceBuffer,
    normed: DeviceBuffer,
    branch: DeviceBuffer,
}

fn name(layer: usize, leaf: &str) -> String {
    format!("blocks.{layer}.ple.{leaf}.weight")
}

struct Geometry {
    hc: u32,
    d: u32,
    taps: u32,
    dilation: u32,
}

impl Geometry {
    fn of(t: &DeviceTrainer) -> Geometry {
        Geometry { hc: t.text.hc.count as u32, d: t.text.hidden_size as u32, taps: t.text.ple.conv_kernel_size as u32, dilation: t.text.ple.ngram_size as u32 }
    }

    fn channels(&self) -> u32 {
        self.hc * self.d
    }

    fn conv(&self, n: u32) -> ShortConvShape {
        ShortConvShape::static_taps(n, self.channels(), self.taps, BaseLayout::ChannelMajor).dilated(self.dilation)
    }
}

/// The gate weight `(1 + norm_query) * (1 + norm_key)` as applied, appended to `s`.
fn gate_weight(t: &DeviceTrainer, s: &mut Vec<gpu_core::Step>, layer: usize, c: u32) -> (DeviceBuffer, DeviceBuffer, DeviceBuffer) {
    let (q, k) = (t.gain(s, &name(layer, "norm_query")), t.gain(s, &name(layer, "norm_key")));
    let (w, step) = t.mul(&q, &k, c);
    s.push(step);
    (w, q, k)
}

/// `x [n, hc * hidden]` plus decoder layer `layer`'s PLE contribution for `tokens` (the `ple_index`-th PLE layer).
pub(crate) fn forward(t: &DeviceTrainer, layer: usize, ple_index: usize, tokens: &[u32], x: &DeviceBuffer) -> Result<(DeviceBuffer, PleActs), String> {
    let g = &t.g;
    let gm = Geometry::of(t);
    let (n, c, d) = (tokens.len() as u32, gm.channels(), gm.d);
    let ids = sequence_row_ids(&t.text, ple_index, tokens)?;
    let ids: Vec<u64> = ids.iter().map(|&i| u64::try_from(i).map_err(|_| format!("ple layer {layer}: negative row id {i}"))).collect::<Result<_, _>>()?;
    let rows = g.storage_init("ple_train_rows", &t.table.ple_rows(layer, &ids)?);
    let mut s = Vec::new();
    let key = t.lin(&mut s, &name(layer, "key_proj"), &rows, n);
    let value = t.lin(&mut s, &name(layer, "value_proj"), &rows, n);
    let kv = g.storage(u64::from(n * (c + d)));
    s.push(t.copy_rows(&key, &kv, n, c, (c, 0), (c + d, 0)));
    s.push(t.copy_rows(&value, &kv, n, d, (d, 0), (c + d, c)));
    let (gate_w, _, _) = gate_weight(t, &mut s, layer, c);
    let mask = g.storage_init("ple_train_mask", &vec![1.0; n as usize]);
    let (gated_x, stat) = (g.storage(u64::from(n * c)), g.storage(u64::from(n * gm.hc * 2)));
    let shape = EngramGateShape::new(n, gm.hc, d, t.text.rms_norm_eps as f32, GATE_CLAMP);
    let engram = EngramIds::by_name(g)?;
    s.push(engram_gate_fwd(g, &engram, &shape, x, &kv, &gate_w, &mask, &gated_x, &stat));
    let gated = g.storage(u64::from(n * c));
    s.push(g.step(model::block::kernel_slot(g, "engram_gated_value"), &[&kv, &stat, &gated], &[n, gm.hc, d], n * c));
    let norm = t.gain(&mut s, &name(layer, "norm_conv"));
    let (normed, step) = t.rms_streams(&gated, &norm, n, gm.hc, d);
    s.push(step);
    let branch = g.storage(u64::from(n * c));
    s.push(short_conv_fwd(g, &ShortConvIds::resolve(g), &gm.conv(n), &normed, None, t.w(&name(layer, "conv1d")), None, None, &branch));
    let (activated, step) = t.silu(&branch, n * c);
    s.push(step);
    let (sum, step) = t.add(&gated, &activated, n * c);
    s.push(step);
    let (out, step) = t.add(x, &sum, n * c);
    s.push(step);
    g.submit(&[], &s);
    Ok((out, PleActs { x: x.clone(), rows, kv, gate_w, mask, gated, normed, branch }))
}

/// The backward of [`forward`] for the gradient `dout` of its output streams: the input gradient; the PLE tensors'
/// gradients when they train. No table row gradient is formed.
pub(crate) fn backward(t: &DeviceTrainer, layer: usize, a: &PleActs, dout: &DeviceBuffer, n: u32) -> DeviceBuffer {
    let g = &t.g;
    let gm = Geometry::of(t);
    let (c, d) = (gm.channels(), gm.d);
    let mut s = Vec::new();
    let (dbranch, step) = t.silu_bwd(&a.branch, dout, n * c);
    s.push(step);
    let conv = name(layer, "conv1d");
    let (dnormed, scratch) = (g.storage(u64::from(n * c)), g.storage(u64::from(c * gm.taps)));
    let dconv = t.grad(&conv).unwrap_or(&scratch);
    s.extend(short_conv_bwd(g, &ShortConvIds::resolve(g), &gm.conv(n), &a.normed, &dbranch, None, t.w(&conv), None, &dnormed, dconv, None));
    let norm = name(layer, "norm_conv");
    let gain = t.gain(&mut s, &norm);
    let dgated_branch = t.rms_streams_bwd(&mut s, &norm, &a.gated, &gain, &dnormed, n, gm.hc, d);
    let (dgated, step) = t.add(&dgated_branch, dout, n * c);
    s.push(step);
    let shape = EngramGateShape::new(n, gm.hc, d, t.text.rms_norm_eps as f32, GATE_CLAMP);
    let engram = EngramIds::by_name(g).expect("the engram kernels are registered with the forward's");
    let (coef, dx, dkv, dw) = (g.storage(u64::from(n * gm.hc * 3)), g.storage(u64::from(n * c)), g.storage(u64::from(n * (c + d))), g.storage(u64::from(c)));
    s.extend(engram_gate_bwd(g, &engram, &shape, &a.x, &a.kv, &a.gate_w, &a.mask, &dgated, &coef, &dx, &dkv, &dw));
    // The engram gate passes its whole `dy` to `dx`; this layer's identity path carries `dout` only.
    s.push(t.axpy(&dx, &dgated_branch, -1.0, n * c));
    let (nq, nk) = (name(layer, "norm_query"), name(layer, "norm_key"));
    if let (Some(gq), Some(gk)) = (t.grad(&nq), t.grad(&nk)) {
        let (_, q, k) = gate_weight(t, &mut s, layer, c);
        let (dq, step) = t.mul(&dw, &k, c);
        s.push(step);
        s.push(t.axpy(gq, &dq, 1.0, c));
        let (dk, step) = t.mul(&dw, &q, c);
        s.push(step);
        s.push(t.axpy(gk, &dk, 1.0, c));
    }
    let (kp, vp) = (name(layer, "key_proj"), name(layer, "value_proj"));
    if t.grad(&kp).is_some() || t.grad(&vp).is_some() {
        let (dkey, dvalue) = (g.storage(u64::from(n * c)), g.storage(u64::from(n * d)));
        s.push(t.copy_rows(&dkv, &dkey, n, c, (c + d, 0), (c, 0)));
        s.push(t.copy_rows(&dkv, &dvalue, n, d, (c + d, c), (d, 0)));
        t.lin_bwd(&mut s, &kp, &a.rows, &dkey, n, None);
        t.lin_bwd(&mut s, &vp, &a.rows, &dvalue, n, None);
    }
    g.submit(&[], &s);
    dx
}
