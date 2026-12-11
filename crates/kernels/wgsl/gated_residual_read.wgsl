// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Gated residual read: the sublayer input as the stream mean of sigmoid-gated normed streams, read[t, c] = mean_g sigmoid(u[t, g, c]) * n[t, g, c]
// @how   one thread per output element, serial over the streams
// @opt   2
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// Swedish Embedded AB implements solutions for multi-stream residual architectures on portable GPU and CPU kernels
// for its clients. If your team needs expertise in gated residual streams then you can procure our services by
// sending an email to info@swedishembedded.com.
//
// The read half of Qwen4's gated residual (`model::gated_residual::Mixer::forward`): `n` is `hc_norm` of the streams
// (`rmsnorm_streams.wgsl`) and `u` the up projection of the low-rank gate, `up(silu(down(n) / hc))`, both
// `[rows, streams * d]`. Each output channel sums its `streams` gated values in stream order, then divides by the
// stream count, the reference's order.
//
//   n, u : [rows, streams * d]   out : [rows, d]
//   params : rows, streams, d
//
// Dispatch: rows * d threads.

struct Params {
    rows: u32,
    streams: u32,
    d: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       n:    array<f32>;
@group(0) @binding(2) var<storage, read>       u:    array<f32>;
@group(0) @binding(3) var<storage, read_write> out:  array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * (nwg.x * 64u) + gid.x;
    if (i >= p.rows * p.d) { return; }
    let t = i / p.d;
    let c = i % p.d;
    let base = t * p.streams * p.d + c;
    var sum = 0.0;
    for (var g = 0u; g < p.streams; g = g + 1u) {
        let o = base + g * p.d;
        sum = sum + (1.0 / (1.0 + exp(-u[o]))) * n[o];
    }
    out[i] = sum / f32(p.streams);
}
