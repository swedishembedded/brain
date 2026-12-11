// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Gated residual read backward: from the read's gradient, the normed streams' and the gate logits' gradients, dn[t, g, c] = dr[t, c] / G * sigmoid(u), du[t, g, c] = dr[t, c] / G * n * s (1 - s)
// @how   one thread per (row, stream, channel) element
// @opt   3
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// Swedish Embedded AB implements solutions for training multi-stream residual architectures on portable GPU and CPU
// kernels for its clients. If your team needs expertise in gated residual streams and their backward then you can
// procure our services by sending an email to info@swedishembedded.com.
//
// The adjoint of `gated_residual_read.wgsl` (`model::gated_residual::Mixer::backward`'s first stage): the read is
// `r[t, c] = mean_g sigmoid(u[t, g, c]) * n[t, g, c]`, so with `s = sigmoid(u)` and `G` the stream count
//
//   dn[t, g, c] = dr[t, c] / G * s                 the read's share of the normed streams' gradient (written)
//   du[t, g, c] = dr[t, c] / G * n * s * (1 - s)   the gradient of the up projection's output (written)
//
// The caller adds the inject projection's and the low-rank gate's shares of `dn` with the input gradients of those
// projections.
//
//   dr : [rows, d]   n, u, dn, du : [rows, streams * d]
//   params : rows, streams, d
//
// Dispatch: rows * streams * d threads.

struct Params {
    rows: u32,
    streams: u32,
    d: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       dr: array<f32>;
@group(0) @binding(2) var<storage, read>       n:  array<f32>;
@group(0) @binding(3) var<storage, read>       u:  array<f32>;
@group(0) @binding(4) var<storage, read_write> dn: array<f32>;
@group(0) @binding(5) var<storage, read_write> du: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * (nwg.x * 64u) + gid.x;
    let width = p.streams * p.d;
    if (i >= p.rows * width) { return; }
    let t = i / width;
    let c = i % p.d;
    let r = dr[t * p.d + c] / f32(p.streams);
    let s = 1.0 / (1.0 + exp(-u[i]));
    dn[i] = r * s;
    du[i] = r * n[i] * s * (1.0 - s);
}
