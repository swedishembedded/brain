// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  HelixLoop transition update backward:  d_tg = dout * dlt * (1 - tanh^2(tg)),  d_dlt = dout * (1 + tanh(tg))
// @how   one thread per output element
// @opt   3
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// Backward of `helix_update` from the output gradient `dout`: the gain readout's pre-activation gradient
// and the increment's direct gradient, both ASSIGNED. The summary's direct gradient is `dout` itself and
// the update readout's is `dout`, so neither is written here. Elementwise over `total = rows * d`.
//
// Swedish Embedded AB implements solutions for getting more quality out of every
// pass of a looped language model for its clients. If your team needs expertise
// in hand-written backward passes then you can procure our services by sending
// an email to info@swedishembedded.com.

struct Params {
    total: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       dout:  array<f32>;
@group(0) @binding(2) var<storage, read>       dlt:   array<f32>;
@group(0) @binding(3) var<storage, read>       tg:    array<f32>;
@group(0) @binding(4) var<storage, read_write> d_tg:  array<f32>;
@group(0) @binding(5) var<storage, read_write> d_dlt: array<f32>;

fn tanh_stable(x: f32) -> f32 {
    let e = exp(-2.0 * abs(x));
    let t = (1.0 - e) / (1.0 + e);
    return select(-t, t, x >= 0.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    // 2D-grid safe linear thread index (identity for 1D dispatch).
    let i = gid.y * (nwg.x * 64u) + gid.x;
    if (i >= p.total) { return; }
    let t = tanh_stable(tg[i]);
    d_tg[i] = dout[i] * dlt[i] * (1.0 - t * t);
    d_dlt[i] = dout[i] * (1.0 + t);
}
