// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Hyper-connection collapse backward: d(residual copies) and d(pre gains)
// @how   one thread per (row, copy), serial loop over the row's d features
// @opt   1
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// The backward of `mhc_pre` (u[row, e] = sum_j pre[row, j] x[row, j, e]):
//   dx[row, j, e]  = pre[row, j] * du[row, e]          (acc = 1 adds into dx, 0 overwrites it)
//   dpre[row, j]   = sum_e du[row, e] * x[row, j, e]   (always overwritten)
// pre is read as maps[row * stride + off + j] and dpre written to dmaps at the same place, so the gain gradient of a
// mixer's packed maps lands in that mixer's packed gradient.
// Params: rows, hc, d, stride, off, acc. Dispatch: rows * hc threads.

struct Params { rows: u32, hc: u32, d: u32, stride: u32, off: u32, acc: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       du:    array<f32>;
@group(0) @binding(2) var<storage, read>       x:     array<f32>;
@group(0) @binding(3) var<storage, read>       maps:  array<f32>;
@group(0) @binding(4) var<storage, read_write> dx:    array<f32>;
@group(0) @binding(5) var<storage, read_write> dmaps: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * (nwg.x * 64u) + gid.x;
    if (idx >= p.rows * p.hc) { return; }
    let row = idx / p.hc;
    let j = idx % p.hc;
    let pre = maps[row * p.stride + p.off + j];
    let xb = (row * p.hc + j) * p.d;
    var dp = 0.0;
    for (var e = 0u; e < p.d; e = e + 1u) {
        let g = du[row * p.d + e];
        dp = dp + g * x[xb + e];
        var v = pre * g;
        if (p.acc != 0u) { v = v + dx[xb + e]; }
        dx[xb + e] = v;
    }
    dmaps[row * p.stride + p.off + j] = dp;
}
