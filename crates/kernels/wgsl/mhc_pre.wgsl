// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Hyper-connection collapse: the pre-weighted sum of a row's hc residual copies
// @how   one thread per output element, serial sum over the hc copies
// @opt   2
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// DeepSeek V4 `Block.hc_pre`: u[row, e] = sum_j pre[row, j] * x[row, j, e] (j ascending), x [rows, hc, d]. The gains
// are read from a row-strided buffer, pre[row, j] = maps[row * stride + off + j], so a mixer's packed maps (stride
// mix, off 0) or a separate [rows, hc] gain buffer (stride hc, off 0) both serve; which mixer's gains collapse which
// sublayer is the caller's one-sublayer lag (`model::mhc`). Host reference: `model::mhc::host::pre`.
// Params: rows, hc, d, stride, off. Dispatch: rows * d threads.

struct Params { rows: u32, hc: u32, d: u32, stride: u32, off: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       x:    array<f32>;
@group(0) @binding(2) var<storage, read>       maps: array<f32>;
@group(0) @binding(3) var<storage, read_write> u:    array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * (nwg.x * 64u) + gid.x;
    if (idx >= p.rows * p.d) { return; }
    let row = idx / p.d;
    let e = idx % p.d;
    var acc = 0.0;
    for (var j = 0u; j < p.hc; j = j + 1u) {
        acc = acc + maps[row * p.stride + p.off + j] * x[(row * p.hc + j) * p.d + e];
    }
    u[idx] = acc;
}
