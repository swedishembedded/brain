// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Hyper-connection expand backward, activation side: d(sublayer output) and d(residual copies)
// @how   one thread per (row, feature), serial sums over the hc copies
// @opt   2
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// The backward of `mhc_post` (y[row, k, e] = post[k] f[e] + sum_j C[j, k] x[j, e]):
//   df[row, e]    = sum_k post[row, k] * dy[row, k, e]       (acc_f = 1 adds into df)
//   dx[row, j, e] = sum_k C[row, j, k] * dy[row, k, e]       (acc_x = 1 adds into dx)
// Params: rows, hc, d, acc_f, acc_x. Dispatch: rows * d threads.

struct Params { rows: u32, hc: u32, d: u32, acc_f: u32, acc_x: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       dy:   array<f32>;
@group(0) @binding(2) var<storage, read>       maps: array<f32>;
@group(0) @binding(3) var<storage, read_write> df:   array<f32>;
@group(0) @binding(4) var<storage, read_write> dx:   array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * (nwg.x * 64u) + gid.x;
    if (idx >= p.rows * p.d) { return; }
    let row = idx / p.d;
    let e = idx % p.d;
    let hc = p.hc;
    let b = row * (2u + hc) * hc;
    var sf = 0.0;
    for (var k = 0u; k < hc; k = k + 1u) { sf = sf + maps[b + hc + k] * dy[(row * hc + k) * p.d + e]; }
    if (p.acc_f != 0u) { sf = sf + df[idx]; }
    df[idx] = sf;
    for (var j = 0u; j < hc; j = j + 1u) {
        var s = 0.0;
        for (var k = 0u; k < hc; k = k + 1u) { s = s + maps[b + 2u * hc + j * hc + k] * dy[(row * hc + k) * p.d + e]; }
        let o = (row * hc + j) * p.d + e;
        if (p.acc_x != 0u) { s = s + dx[o]; }
        dx[o] = s;
    }
}
