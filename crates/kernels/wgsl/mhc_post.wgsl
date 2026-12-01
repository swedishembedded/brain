// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Hyper-connection expand: post-gained sublayer output plus the Sinkhorn-mixed residual copies
// @how   one thread per output element, serial sum over the hc source copies
// @opt   2
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// DeepSeek V4 `Block.hc_post`: y[row, k, e] = post[row, k] * f[row, e] + sum_j C[row, j, k] * x[row, j, e] (j ascending),
// f [rows, d] the sublayer output, x [rows, hc, d] the residual copies, post and C read from the mixer's packed maps
// [rows, (2 + hc) * hc] (`mhc_maps`). Host reference: `model::mhc::host::post`.
// Params: rows, hc, d. Dispatch: rows * hc * d threads.

struct Params { rows: u32, hc: u32, d: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       f:    array<f32>;
@group(0) @binding(2) var<storage, read>       x:    array<f32>;
@group(0) @binding(3) var<storage, read>       maps: array<f32>;
@group(0) @binding(4) var<storage, read_write> y:    array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * (nwg.x * 64u) + gid.x;
    let hc = p.hc;
    if (idx >= p.rows * hc * p.d) { return; }
    let e = idx % p.d;
    let rk = idx / p.d;
    let k = rk % hc;
    let row = rk / hc;
    let b = row * (2u + hc) * hc;
    var acc = 0.0;
    for (var j = 0u; j < hc; j = j + 1u) {
        acc = acc + maps[b + 2u * hc + j * hc + k] * x[(row * hc + j) * p.d + e];
    }
    y[idx] = maps[b + hc + k] * f[row * p.d + e] + acc;
}
