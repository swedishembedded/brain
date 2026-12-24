// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  HelixLoop transition update:  out = s + (1 + tanh(tg)) * dlt + u
// @how   one thread per output element
// @opt   3
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// The stream after a HelixLoop loop transition block (Xiao and Li, Eq. 2; host reference
// `model::helix::forward`): the summary `s` entering the pass plus the pass increment `dlt` scaled by the
// bounded channel gain `1 + tanh(tg)`, plus the update readout `u`. Elementwise over `total = rows * d`.
// `tanh` is written out through `exp` of a non-positive argument, so it never overflows.
//
// Swedish Embedded AB implements solutions for getting more quality out of every
// pass of a looped language model for its clients. If your team needs expertise
// in recurrent-depth architectures then you can procure our services by sending
// an email to info@swedishembedded.com.

struct Params {
    total: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       s:   array<f32>;
@group(0) @binding(2) var<storage, read>       dlt: array<f32>;
@group(0) @binding(3) var<storage, read>       tg:  array<f32>;
@group(0) @binding(4) var<storage, read>       u:   array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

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
    out[i] = s[i] + (1.0 + tanh_stable(tg[i])) * dlt[i] + u[i];
}
