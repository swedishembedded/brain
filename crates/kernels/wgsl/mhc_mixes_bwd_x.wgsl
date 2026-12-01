// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Hyper-connection mixing logits backward, input side: d(flattened residual) from the pre-activation gradient
// @how   one thread per input element, serial sums over the mix outputs
// @opt   1
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// The input gradient of `mhc_mixes`. With g[j] = dz[row, j] * scale[group(j)] (the gradient of mixes[row, j]),
// m = mixes, r = rs[row] and W = width:
//   dx[row, i] = r * sum_j g[j] * w[j, i]  -  (r^2 / W) * x[row, i] * sum_j g[j] * m[row, j]
// acc = 1 adds into dx, 0 overwrites it.
// Params: rows, width, hc, acc. Dispatch: rows * width threads.

struct Params { rows: u32, width: u32, hc: u32, acc: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       dz:    array<f32>;
@group(0) @binding(2) var<storage, read>       scale: array<f32>;
@group(0) @binding(3) var<storage, read>       mixes: array<f32>;
@group(0) @binding(4) var<storage, read>       rs:    array<f32>;
@group(0) @binding(5) var<storage, read>       x:     array<f32>;
@group(0) @binding(6) var<storage, read>       w:     array<f32>;
@group(0) @binding(7) var<storage, read_write> dx:    array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * (nwg.x * 64u) + gid.x;
    if (idx >= p.rows * p.width) { return; }
    let row = idx / p.width;
    let i = idx % p.width;
    let hc = p.hc;
    let mix = (2u + hc) * hc;
    var t1 = 0.0;
    var t2 = 0.0;
    for (var j = 0u; j < mix; j = j + 1u) {
        let gsel = select(select(2u, 1u, j < 2u * hc), 0u, j < hc);
        let gj = dz[row * mix + j] * scale[gsel];
        t1 = t1 + gj * w[j * p.width + i];
        t2 = t2 + gj * mixes[row * mix + j];
    }
    let r = rs[row];
    var v = r * t1 - (r * r / f32(p.width)) * x[idx] * t2;
    if (p.acc != 0u) { v = v + dx[idx]; }
    dx[idx] = v;
}
