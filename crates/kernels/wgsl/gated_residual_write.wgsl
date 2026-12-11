// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Gated residual write: every stream plus the sublayer output under its own inject gate, y[t, g, c] = x[t, g, c] + 2 sigmoid(q[t, g]) * b[t, c]
// @how   one thread per output element
// @opt   3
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
// The write half of Qwen4's gated residual (`model::gated_residual::write`): `q` is the inject projection of the
// normed streams already divided by the stream count (`W n / hc`), one logit per stream; the gate `2 sigmoid(q)` is
// formed here, in the reference's order, and scales the sublayer output `b` into its stream.
//
//   x, y : [rows, streams * d]   b : [rows, d]   q : [rows, streams]
//   params : rows, streams, d
//
// Dispatch: rows * streams * d threads.

struct Params {
    rows: u32,
    streams: u32,
    d: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       x: array<f32>;
@group(0) @binding(2) var<storage, read>       b: array<f32>;
@group(0) @binding(3) var<storage, read>       q: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * (nwg.x * 64u) + gid.x;
    let width = p.streams * p.d;
    if (i >= p.rows * width) { return; }
    let t = i / width;
    let g = (i % width) / p.d;
    let c = i % p.d;
    let gate = 2.0 * (1.0 / (1.0 + exp(-q[t * p.streams + g])));
    y[i] = x[i] + gate * b[t * p.d + c];
}
