// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Hyper-connection mixing logits: the flattened residual copies times the mixer weights, scaled by rsqrt(mean(x^2) + eps)
// @how   one thread per (row, mix output), serial reduction over the flattened row
// @opt   1
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// Manifold-constrained hyper-connections (DeepSeek V4 `Block.hc_mixes`): per token row the hc copies of the residual
// stream are flattened into x [rows, width] (width = hc * d) and
//   mixes[row, j] = (sum_i x[row, i] * w[j, i]) * r[row],   r[row] = 1 / sqrt(sum_i x[row, i]^2 / width + eps)
// with w [mix, width] the mixer weights (no norm gain). r is also written to rs [rows] for the backward
// (`mhc_mixes_bwd_x`, `mhc_mixes_bwd_w`). Host reference: `model::mhc::host::mixes`.
// Params: rows, width, mix, eps. Dispatch: rows * mix threads.

struct Params { rows: u32, width: u32, mix: u32, eps: f32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       x:     array<f32>;
@group(0) @binding(2) var<storage, read>       w:     array<f32>;
@group(0) @binding(3) var<storage, read_write> mixes: array<f32>;
@group(0) @binding(4) var<storage, read_write> rs:    array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * (nwg.x * 64u) + gid.x;
    if (idx >= p.rows * p.mix) { return; }
    let row = idx / p.mix;
    let j = idx % p.mix;
    let xb = row * p.width;
    let wb = j * p.width;
    var dot = 0.0;
    var ss = 0.0;
    for (var i = 0u; i < p.width; i = i + 1u) {
        let v = x[xb + i];
        dot = dot + v * w[wb + i];
        ss = ss + v * v;
    }
    let r = 1.0 / sqrt(ss / f32(p.width) + p.eps);
    mixes[idx] = dot * r;
    if (j == 0u) { rs[row] = r; }
}
