// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Hyper-connection mixing logits backward, weight side: d(mixer weights) summed over the rows
// @how   one thread per weight, serial sum over the rows
// @opt   1
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// The weight gradient of `mhc_mixes`: dw[j, i] = sum_rows dz[row, j] * scale[group(j)] * rs[row] * x[row, i].
// acc = 1 adds into dw, 0 overwrites it.
// Params: rows, width, hc, acc. Dispatch: mix * width threads.

struct Params { rows: u32, width: u32, hc: u32, acc: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       dz:    array<f32>;
@group(0) @binding(2) var<storage, read>       scale: array<f32>;
@group(0) @binding(3) var<storage, read>       rs:    array<f32>;
@group(0) @binding(4) var<storage, read>       x:     array<f32>;
@group(0) @binding(5) var<storage, read_write> dw:    array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * (nwg.x * 64u) + gid.x;
    let hc = p.hc;
    let mix = (2u + hc) * hc;
    if (idx >= mix * p.width) { return; }
    let j = idx / p.width;
    let i = idx % p.width;
    let gsel = select(select(2u, 1u, j < 2u * hc), 0u, j < hc);
    let sc = scale[gsel];
    var s = 0.0;
    for (var r = 0u; r < p.rows; r = r + 1u) { s = s + dz[r * mix + j] * sc * rs[r] * x[r * p.width + i]; }
    if (p.acc != 0u) { s = s + dw[idx]; }
    dw[idx] = s;
}
