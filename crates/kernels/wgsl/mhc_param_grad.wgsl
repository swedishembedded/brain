// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Hyper-connection gain parameter gradients: d(base) and d(scale) summed over the rows
// @how   one thread per parameter, serial sum over the rows
// @opt   1
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// With dz [rows, mix] the gradient of the pre-activation a = m * scale[group] + base (`mhc_maps_bwd`):
//   dbase[j]  = sum_rows dz[row, j]
//   dscale[g] = sum_rows sum_{j in group g} dz[row, j] * m[row, j]   (groups: pre 0..hc, post hc..2hc, comb 2hc..mix)
// acc = 1 adds into dbase / dscale (gradient accumulation), 0 overwrites them.
// Params: rows, hc, acc. Dispatch: mix + 3 threads.

struct Params { rows: u32, hc: u32, acc: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       dz:     array<f32>;
@group(0) @binding(2) var<storage, read>       mixes:  array<f32>;
@group(0) @binding(3) var<storage, read_write> dbase:  array<f32>;
@group(0) @binding(4) var<storage, read_write> dscale: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let o = gid.y * (nwg.x * 64u) + gid.x;
    let hc = p.hc;
    let mix = (2u + hc) * hc;
    if (o >= mix + 3u) { return; }
    if (o < mix) {
        var s = 0.0;
        for (var r = 0u; r < p.rows; r = r + 1u) { s = s + dz[r * mix + o]; }
        if (p.acc != 0u) { s = s + dbase[o]; }
        dbase[o] = s;
        return;
    }
    let gi = o - mix;
    let lo = select(select(2u * hc, hc, gi == 1u), 0u, gi == 0u);
    let hi = select(select(mix, 2u * hc, gi == 1u), hc, gi == 0u);
    var s = 0.0;
    for (var r = 0u; r < p.rows; r = r + 1u) {
        for (var j = lo; j < hi; j = j + 1u) { s = s + dz[r * mix + j] * mixes[r * mix + j]; }
    }
    if (p.acc != 0u) { s = s + dscale[gi]; }
    dscale[gi] = s;
}
