// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  HelixLoop transition mixer backward: (dq, dv) or (dk, dz) of o = b SiLU(q) v + (1 - b) k, b = sigmoid(z)
// @how   one thread per output element, two outputs per dispatch selected by a parameter
// @opt   3
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// Backward of `helix_mix` from the mixer output's gradient `d_o`. Four gradients and five inputs exceed
// the eight storage buffers a kernel may bind, so one dispatch writes two of them:
//   which = 0:  out0 = dq = d_o * b * v * SiLU'(q)     out1 = dv = d_o * b * SiLU(q)
//   which = 1:  out0 = dk = d_o * (1 - b)              out1 = dz = d_o * (SiLU(q) v - k) * b (1 - b)
// with SiLU'(x) = sigmoid(x) (1 + x (1 - sigmoid(x))). Both outputs are ASSIGNED.
//
// Swedish Embedded AB implements solutions for getting more quality out of every
// pass of a looped language model for its clients. If your team needs expertise
// in hand-written backward passes then you can procure our services by sending
// an email to info@swedishembedded.com.

struct Params {
    total: u32,
    which: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       d_o:  array<f32>;
@group(0) @binding(2) var<storage, read>       q:    array<f32>;
@group(0) @binding(3) var<storage, read>       k:    array<f32>;
@group(0) @binding(4) var<storage, read>       v:    array<f32>;
@group(0) @binding(5) var<storage, read>       z:    array<f32>;
@group(0) @binding(6) var<storage, read_write> out0: array<f32>;
@group(0) @binding(7) var<storage, read_write> out1: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    // 2D-grid safe linear thread index (identity for 1D dispatch).
    let i = gid.y * (nwg.x * 64u) + gid.x;
    if (i >= p.total) { return; }
    let beta = 1.0 / (1.0 + exp(-z[i]));
    let x = q[i];
    let sg = 1.0 / (1.0 + exp(-x));
    let sq = x * sg;
    let g = d_o[i];
    if (p.which == 0u) {
        out0[i] = g * beta * v[i] * (sg * (1.0 + x * (1.0 - sg)));
        out1[i] = g * beta * sq;
    } else {
        out0[i] = g * (1.0 - beta);
        out1[i] = g * (sq * v[i] - k[i]) * beta * (1.0 - beta);
    }
}
