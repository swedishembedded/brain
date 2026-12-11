// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for linear-time recurrent attention layers that prefill in chunks and
// decode token by token from one state for its clients. If your team needs expertise in model porting and GPU
// inference engineering then you can procure our services by sending an email to info@swedishembedded.com.

//! A Gated DeltaNet token mixer on the device: the four input projections and the output projection through the op
//! façade, `model::gdn_mixer`'s chunked convolution, delta rule and gated norm between them, the sequence's recurrent
//! state and convolution window resident.
//!
//! The gated norm's gate is the configuration's (a sigmoid in the release). The native fused GDN kernels serve only
//! the SiLU gate; `model::gdn_mixer` declines them for any other (`GdnMixerShape::native_gate`) and runs the portable
//! kernel chain, so a sigmoid-gated layer is correct on every device without a model-side branch.

use gpu_core::{DeviceBuffer, Gpu};
use model::gdn::{gdn_chunk_size, GdnShape};
use model::gdn_mixer::{gdn_mixer_stream_fwd, GdnMixerIds, GdnMixerShape, GdnMixerWeights, GdnOutputGate, GdnStream};
use model::ops::Weight;

use super::{Ctx, Upload};
use crate::config::{OutputGateType, TextConfig};
use crate::trace::Trace;

/// The recurrent state and the convolution input window of one sequence in one GDN layer, on the device.
pub struct GdnState {
    state: DeviceBuffer,
    hist: DeviceBuffer,
}

/// [`GdnState`] read back: `recurrent [value_heads, key_head_dim, value_head_dim]`, `window [conv_dim, kernel - 1]`
/// (channel-major, oldest first), the layouts of the host model's `Qwen4Model::gdn_state`.
pub struct GdnStateView {
    pub recurrent: Vec<f32>,
    pub window: Vec<f32>,
}

/// One GDN layer's weights on the device and its geometry.
pub(crate) struct GdnLayer {
    qkv: Weight,
    z: Weight,
    b: Weight,
    a: Weight,
    out: Weight,
    conv1d: DeviceBuffer,
    a_log: DeviceBuffer,
    dt_bias: DeviceBuffer,
    norm: DeviceBuffer,
    ones: DeviceBuffer,
    nkh: u32,
    nvh: u32,
    dk: u32,
    dv: u32,
    kernel: u32,
    eps: f32,
    gate: GdnOutputGate,
    ids: GdnMixerIds,
}

impl GdnLayer {
    /// The layer's projections.
    pub(crate) fn weights(&self) -> [&Weight; 5] {
        [&self.qkv, &self.z, &self.b, &self.a, &self.out]
    }

    pub(crate) fn upload(up: &Upload, text: &TextConfig, layer: usize) -> Result<GdnLayer, String> {
        let c = &text.gdn;
        let name = |leaf: &str| format!("blocks.{layer}.linear_attn.{leaf}");
        let d = text.hidden_size;
        let (key_dim, value_dim) = (c.num_key_heads * c.key_head_dim, c.num_value_heads * c.value_head_dim);
        let conv_dim = 2 * key_dim + value_dim;
        let gate = match text.output_gate_type {
            OutputGateType::Sigmoid => GdnOutputGate::Sigmoid,
        };
        Ok(GdnLayer {
            qkv: up.linear(&name("in_proj_qkv.weight"), conv_dim, d)?,
            z: up.linear(&name("in_proj_z.weight"), value_dim, d)?,
            b: up.linear(&name("in_proj_b.weight"), c.num_value_heads, d)?,
            a: up.linear(&name("in_proj_a.weight"), c.num_value_heads, d)?,
            out: up.linear(&name("out_proj.weight"), d, value_dim)?,
            conv1d: up.tensor(&name("conv1d.weight"))?,
            a_log: up.tensor(&name("A_log"))?,
            dt_bias: up.tensor(&name("dt_bias"))?,
            norm: up.tensor(&name("norm.weight"))?,
            ones: up.g.storage_init("gdn_ones", &vec![1.0; c.key_head_dim]),
            nkh: c.num_key_heads as u32,
            nvh: c.num_value_heads as u32,
            dk: c.key_head_dim as u32,
            dv: c.value_head_dim as u32,
            kernel: c.conv_kernel_dim as u32,
            eps: text.rms_norm_eps as f32,
            gate,
            ids: GdnMixerIds::resolve_forward(up.g),
        })
    }

    fn shape(&self, rows: u32) -> GdnMixerShape {
        let gdn = GdnShape { b: 1, h: self.nvh, t: rows, dk: self.dk, dv: self.dv, chunk: gdn_chunk_size(rows) };
        GdnMixerShape { gdn, nkh: self.nkh, conv_kernel: self.kernel, rms_eps: self.eps, out_gate: self.gate }
    }

    fn state_len(&self) -> usize {
        (self.nvh * self.dk * self.dv) as usize
    }

    fn window_len(&self) -> usize {
        (self.shape(1).conv_dim() * (self.kernel - 1)) as usize
    }

    pub(crate) fn fresh_state(&self, c: &Ctx) -> GdnState {
        let zeros = |g: &Gpu, label: &str, n: usize| g.storage_init(label, &vec![0.0; n]);
        GdnState { state: zeros(&c.g, "gdn_state", self.state_len()), hist: zeros(&c.g, "gdn_hist", self.window_len()) }
    }

    /// A copy of `s` on the device.
    pub(crate) fn fork_state(&self, c: &Ctx, s: &GdnState) -> GdnState {
        let copy = |src: &DeviceBuffer, len: usize| {
            let dst = c.g.storage(len as u64);
            c.g.submit(&[], &[c.copy_rows(src, &dst, 1, len as u32, (len as u32, 0), (len as u32, 0))]);
            dst
        };
        GdnState { state: copy(&s.state, self.state_len()), hist: copy(&s.hist, self.window_len()) }
    }

    pub(crate) fn read_state(&self, c: &Ctx, s: &GdnState) -> GdnStateView {
        GdnStateView { recurrent: c.g.read(&s.state, self.state_len()), window: c.g.read(&s.hist, self.window_len()) }
    }

    /// The mixer output `[rows, hidden]` of decoder layer `layer` for its input `x [rows, hidden]`, advancing `s`.
    pub(crate) fn forward(&self, c: &Ctx, layer: usize, s: &GdnState, x: &DeviceBuffer, rows: u32, trace: &mut Option<&mut Trace>) -> DeviceBuffer {
        let sh = self.shape(rows);
        let mut steps = Vec::new();
        let qkv = c.linear(&mut steps, &self.qkv, x, rows);
        let z = c.linear(&mut steps, &self.z, x, rows);
        let b = c.linear(&mut steps, &self.b, x, rows);
        let a = c.linear(&mut steps, &self.a, x, rows);
        c.g.submit(&[], &steps);
        let weights = GdnMixerWeights { conv1d_weight: &self.conv1d, a_log: &self.a_log, dt_bias: &self.dt_bias, norm_weight: &self.norm, ones_khd: &self.ones };
        let stream = GdnStream { state: &s.state, hist: &s.hist };
        let (gated, _) = gdn_mixer_stream_fwd(&c.g, &self.ids, &sh, &weights, &qkv, &b, &a, &z, rows, false, Some(stream));
        let mut steps = Vec::new();
        let out = c.linear(&mut steps, &self.out, &gated, rows);
        c.g.submit(&[], &steps);
        let tap = |leaf: &'static str| move || format!("layers.{layer}.linear_attn.{leaf}");
        c.tap(trace, tap("norm.out"), &gated, (rows * sh.value_dim()) as usize);
        c.tap(trace, tap("out"), &out, rows as usize * c.text.hidden_size);
        out
    }
}
