// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for linear-time recurrent attention layers that prefill in chunks and
// decode token by token from one state for its clients. If your team needs expertise in model porting and inference
// engineering then you can procure our services by sending an email to info@swedishembedded.com.

//! One Gated DeltaNet token mixer of Qwen4 (`Qwen4MoeTextGatedDeltaNet`): the four input projections on the host, then
//! `model::gdn_mixer`'s chunked convolution, delta rule and gated norm on the device with the sequence's persistent
//! state ([`GdnState`]), then the output projection. The layer is Qwen3.5's tensor for tensor; the one difference is
//! the gated norm's gate, a sigmoid where Qwen3.5 has SiLU (`output_gate_type`). A prefill chunk and a single decoded
//! token are the same call: the state continues across calls.

use gpu_core::{DeviceBuffer, Gpu};
use model::gdn::{gdn_chunk_size, GdnShape};
use model::gdn_mixer::{gdn_mixer_stream_fwd, GdnMixerIds, GdnMixerShape, GdnMixerWeights, GdnOutputGate, GdnStream};
use model::hostmath::linear_rows;

use crate::config::{OutputGateType, TextConfig};
use crate::trace::Trace;
use crate::weights::Run;

/// The recurrent state `[value_heads, key_head_dim, value_head_dim]` and the convolution's input window
/// `[conv_dim, kernel - 1]` (channel-major, oldest first) of one sequence, on the device.
pub struct GdnState {
    pub(crate) state: DeviceBuffer,
    pub(crate) hist: DeviceBuffer,
}

/// The geometry of a GDN layer of `text`.
pub(crate) struct GdnGeometry {
    hidden: usize,
    nkh: u32,
    nvh: u32,
    dk: u32,
    dv: u32,
    kernel: u32,
    eps: f32,
    gate: GdnOutputGate,
    ids: GdnMixerIds,
}

impl GdnGeometry {
    /// The geometry of `text`'s GDN layers, dispatching on `g` (whose pipeline list holds
    /// `model::gdn_mixer::FORWARD_KERNELS`).
    pub(crate) fn new(text: &TextConfig, g: &Gpu) -> GdnGeometry {
        let c = &text.gdn;
        let gate = match text.output_gate_type {
            OutputGateType::Sigmoid => GdnOutputGate::Sigmoid,
        };
        GdnGeometry {
            hidden: text.hidden_size,
            nkh: c.num_key_heads as u32,
            nvh: c.num_value_heads as u32,
            dk: c.key_head_dim as u32,
            dv: c.value_head_dim as u32,
            kernel: c.conv_kernel_dim as u32,
            eps: text.rms_norm_eps as f32,
            gate,
            ids: GdnMixerIds::resolve_forward(g),
        }
    }

    fn shape(&self, rows: u32) -> GdnMixerShape {
        let gdn = GdnShape { b: 1, h: self.nvh, t: rows, dk: self.dk, dv: self.dv, chunk: gdn_chunk_size(rows) };
        GdnMixerShape { gdn, nkh: self.nkh, conv_kernel: self.kernel, rms_eps: self.eps, out_gate: self.gate }
    }

    /// The zero state of a fresh sequence.
    pub(crate) fn fresh_state(&self, g: &Gpu) -> GdnState {
        let sh = self.shape(1);
        let state = g.storage_init("gdn_state", &vec![0.0; (self.nvh * self.dk * self.dv) as usize]);
        let hist = g.storage_init("gdn_hist", &vec![0.0; (sh.conv_dim() * (self.kernel - 1)) as usize]);
        GdnState { state, hist }
    }

    /// The recurrent state and the convolution window of `s`, read back.
    pub(crate) fn read_state(&self, g: &Gpu, s: &GdnState) -> (Vec<f32>, Vec<f32>) {
        let sh = self.shape(1);
        (g.read(&s.state, (self.nvh * self.dk * self.dv) as usize), g.read(&s.hist, (sh.conv_dim() * (self.kernel - 1)) as usize))
    }

    /// The mixer output `[rows, hidden]` of decoder layer `layer` for its input `x [rows, hidden]`, advancing `s`.
    pub(crate) fn forward(&self, run: Run, layer: usize, s: &GdnState, x: &[f32], trace: &mut Trace) -> Result<Vec<f32>, String> {
        let (g, w) = (run.g, run.w);
        let rows = x.len() / self.hidden;
        let sh = self.shape(rows as u32);
        let (d, conv_dim, value_dim, nvh) = (self.hidden, sh.conv_dim() as usize, sh.value_dim() as usize, self.nvh as usize);
        let name = |leaf: &str| format!("blocks.{layer}.linear_attn.{leaf}");
        let tap = |leaf: &'static str| move || format!("layers.{layer}.linear_attn.{leaf}");

        let project = |leaf: &str, out: usize| -> Result<Vec<f32>, String> { Ok(linear_rows(x, &w.tensor(&name(leaf))?, rows, d, out)) };
        let qkv = project("in_proj_qkv.weight", conv_dim)?;
        let z = project("in_proj_z.weight", value_dim)?;
        let b = project("in_proj_b.weight", nvh)?;
        let a = project("in_proj_a.weight", nvh)?;
        for (leaf, v) in [("in_proj_qkv.out", &qkv), ("in_proj_z.out", &z), ("in_proj_b.out", &b), ("in_proj_a.out", &a)] {
            trace.put(tap(leaf), v);
        }

        let upload = |label: &str, v: &[f32]| g.storage_init(label, v);
        let (conv1d, a_log, dt_bias, norm) = (upload("gdn_conv1d", &w.tensor(&name("conv1d.weight"))?), upload("gdn_a_log", &w.tensor(&name("A_log"))?), upload("gdn_dt_bias", &w.tensor(&name("dt_bias"))?), upload("gdn_norm", &w.tensor(&name("norm.weight"))?));
        let ones = upload("gdn_ones", &vec![1.0; self.dk as usize]);
        let weights = GdnMixerWeights { conv1d_weight: &conv1d, a_log: &a_log, dt_bias: &dt_bias, norm_weight: &norm, ones_khd: &ones };
        let (qkv_d, z_d, b_d, a_d) = (upload("gdn_qkv", &qkv), upload("gdn_z", &z), upload("gdn_b", &b), upload("gdn_a", &a));
        let stream = GdnStream { state: &s.state, hist: &s.hist };
        let (gated, _) = gdn_mixer_stream_fwd(g, &self.ids, &sh, &weights, &qkv_d, &b_d, &a_d, &z_d, rows as u32, false, Some(stream));
        let gated = g.read(&gated, rows * value_dim);
        trace.put(tap("norm.out"), &gated);

        let out = linear_rows(&gated, &w.tensor(&name("out_proj.weight"))?, rows, value_dim, d);
        trace.put(tap("out_proj.out"), &out);
        trace.put(tap("out"), &out);
        Ok(out)
    }
}
