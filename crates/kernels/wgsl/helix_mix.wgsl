// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  HelixLoop transition mixer:  o = sigmoid(z) * SiLU(q) * v + (1 - sigmoid(z)) * k
// @how   one thread per output element
// @opt   3
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// The token-local mixer of a HelixLoop loop transition block (Xiao and Li, Eq. 3; host reference
// `model::helix::forward`): per element of the `[rows, r]` encoder width, the gate `beta = sigmoid(z)`
// blends the SiLU-gated value with the key. Elementwise over `total = rows * r`.
//
// Swedish Embedded AB implements solutions for getting more quality out of every
// pass of a looped language model for its clients. If your team needs expertise
// in recurrent-depth architectures then you can procure our services by sending
// an email to info@swedishembedded.com.

struct Params {
    total: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       q:   array<f32>;
@group(0) @binding(2) var<storage, read>       k:   array<f32>;
@group(0) @binding(3) var<storage, read>       v:   array<f32>;
@group(0) @binding(4) var<storage, read>       z:   array<f32>;
@group(0) @binding(5) var<storage, read_write> o:   array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    // 2D-grid safe linear thread index (identity for 1D dispatch).
    let i = gid.y * (nwg.x * 64u) + gid.x;
    if (i >= p.total) { return; }
    let beta = 1.0 / (1.0 + exp(-z[i]));
    let x = q[i];
    let sq = x / (1.0 + exp(-x));
    o[i] = beta * sq * v[i] + (1.0 - beta) * k[i];
}
