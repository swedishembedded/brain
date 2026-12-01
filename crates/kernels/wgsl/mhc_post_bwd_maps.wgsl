// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Hyper-connection expand backward, map side: d(post gains) and d(Sinkhorn matrix) of each row
// @how   one thread per (row, map slot), serial loop over the row's d features
// @opt   1
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// The backward of `mhc_post` into the mixer's packed map gradient dmaps [rows, (2 + hc) * hc]:
//   dpost[row, k]  = sum_e dy[row, k, e] * f[row, e]       -> dmaps[row, hc + k]
//   dC[row, j, k]  = sum_e dy[row, k, e] * x[row, j, e]    -> dmaps[row, 2hc + j*hc + k]
// (slot s < hc is post gain s, slot hc + j*hc + k is C[j, k]: both land at dmaps[row, hc + s]). Always overwritten;
// the pre part of dmaps is written by `mhc_pre_bwd` of the sublayer the pre gains collapse.
// Params: rows, hc, d. Dispatch: rows * (hc + hc * hc) threads.

struct Params { rows: u32, hc: u32, d: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       dy:    array<f32>;
@group(0) @binding(2) var<storage, read>       f:     array<f32>;
@group(0) @binding(3) var<storage, read>       x:     array<f32>;
@group(0) @binding(4) var<storage, read_write> dmaps: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * (nwg.x * 64u) + gid.x;
    let hc = p.hc;
    let slots = hc + hc * hc;
    if (idx >= p.rows * slots) { return; }
    let row = idx / slots;
    let s = idx % slots;
    var acc = 0.0;
    if (s < hc) {
        let yb = (row * hc + s) * p.d;
        for (var e = 0u; e < p.d; e = e + 1u) { acc = acc + dy[yb + e] * f[row * p.d + e]; }
    } else {
        let jk = s - hc;
        let j = jk / hc;
        let k = jk % hc;
        let yb = (row * hc + k) * p.d;
        let xb = (row * hc + j) * p.d;
        for (var e = 0u; e < p.d; e = e + 1u) { acc = acc + dy[yb + e] * x[xb + e]; }
    }
    dmaps[row * (2u + hc) * hc + hc + s] = acc;
}
