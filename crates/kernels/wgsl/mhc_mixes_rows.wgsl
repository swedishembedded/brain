// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Hyper-connection mixing logits, one WORKGROUP per (row, mix output) - the cooperative twin of mhc_mixes
// @how   64 lanes split the flattened row, strided coalesced loads, 1 barrier, ordered fold
// @opt   4
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// `mhc_mixes.wgsl`'s contract (same `Params`, bindings and outputs):
//   mixes[row, j] = (sum_i x[row, i] * w[j, i]) * r[row],   r[row] = 1 / sqrt(sum_i x[row, i]^2 / width + eps)
// and `rs[row] = r[row]`. The reference gives one thread each (row, j) and walks the `hc * d` wide row serially: at a
// decode step that is `mix` (24) threads reading 80 KiB each. Here the 64 lanes of a workgroup take the elements
// `lane, lane + 64, ...` of the row (coalesced), each summing its products and squares in ascending order, then lane 0
// folds the 64 partial sums in ascending lane order. The same value as the reference up to the order of those two sums.
//
// Dispatch: `rows * mix` workgroups of 64. Selected by `select::Op::HcMixes` where the device has workgroup reductions
// (`model::mhc::mixer_steps`). One top-level barrier, so the CPU JIT runs it too.

struct Params { rows: u32, width: u32, mix: u32, eps: f32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       x:     array<f32>;
@group(0) @binding(2) var<storage, read>       w:     array<f32>;
@group(0) @binding(3) var<storage, read_write> mixes: array<f32>;
@group(0) @binding(4) var<storage, read_write> rs:    array<f32>;

var<workgroup> pdot: array<f32, 64>;
var<workgroup> pss: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let o = wg.y * nwg.x + wg.x;
    var dot = 0.0;
    var ss = 0.0;
    if (o < p.rows * p.mix) {
        let xb = (o / p.mix) * p.width;
        let wb = (o % p.mix) * p.width;
        for (var i = li.x; i < p.width; i = i + 64u) {
            let v = x[xb + i];
            dot = dot + v * w[wb + i];
            ss = ss + v * v;
        }
    }
    pdot[li.x] = dot;
    pss[li.x] = ss;
    workgroupBarrier();
    // After the barrier the output is located again, not carried across it (the CPU JIT re-initialises locals there).
    let o2 = wg.y * nwg.x + wg.x;
    if (li.x == 0u && o2 < p.rows * p.mix) {
        var d = 0.0;
        var q = 0.0;
        for (var l = 0u; l < 64u; l = l + 1u) {
            d = d + pdot[l];
            q = q + pss[l];
        }
        let r = 1.0 / sqrt(q / f32(p.width) + p.eps);
        mixes[o2] = d * r;
        if (o2 % p.mix == 0u) { rs[o2 / p.mix] = r; }
    }
}
