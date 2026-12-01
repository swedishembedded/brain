// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Hyper-connection maps: sigmoid pre/post gains and the Sinkhorn-normalised residual mixing matrix of each row
// @how   one thread per row, function-scope array of 64 (hc <= 8)
// @opt   1
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// DeepSeek V4 `hc_split_sinkhorn` (reference `kernel.py:406-474`), one row of mix = (2 + hc) * hc logits m:
//   pre[j]    = sigmoid(m[j] * scale[0] + base[j]) + eps                         j < hc
//   post[j]   = 2 * sigmoid(m[hc + j] * scale[1] + base[hc + j])                 j < hc
//   C[j, k]   = m[2hc + j*hc + k] * scale[2] + base[2hc + j*hc + k]             (row j = source copy, column k = destination)
//   C = softmax over k (each row) + eps;  C = C / (column sum + eps)
//   repeat iters - 1 times: C = C / (row sum + eps); C = C / (column sum + eps)
// written as maps [rows, mix] = pre | post | C (row-major). Host reference: `model::mhc::host::maps`.
// Params: rows, hc, iters, eps. Dispatch: rows threads.

struct Params { rows: u32, hc: u32, iters: u32, eps: f32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       mixes: array<f32>;
@group(0) @binding(2) var<storage, read>       scale: array<f32>;
@group(0) @binding(3) var<storage, read>       base:  array<f32>;
@group(0) @binding(4) var<storage, read_write> maps:  array<f32>;

fn sigmoid(v: f32) -> f32 { return 1.0 / (1.0 + exp(-v)); }

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let row = gid.y * (nwg.x * 64u) + gid.x;
    if (row >= p.rows) { return; }
    let hc = p.hc;
    let mix = (2u + hc) * hc;
    let b = row * mix;
    for (var j = 0u; j < hc; j = j + 1u) {
        maps[b + j] = sigmoid(mixes[b + j] * scale[0] + base[j]) + p.eps;
        maps[b + hc + j] = 2.0 * sigmoid(mixes[b + hc + j] * scale[1] + base[hc + j]);
    }
    let cb = 2u * hc;
    let nn = hc * hc;
    var c: array<f32, 64>;
    for (var i = 0u; i < nn; i = i + 1u) { c[i] = mixes[b + cb + i] * scale[2] + base[cb + i]; }
    // softmax over each row, then + eps
    for (var j = 0u; j < hc; j = j + 1u) {
        var mx = c[j * hc];
        for (var k = 1u; k < hc; k = k + 1u) { mx = max(mx, c[j * hc + k]); }
        var s = 0.0;
        for (var k = 0u; k < hc; k = k + 1u) {
            let e = exp(c[j * hc + k] - mx);
            c[j * hc + k] = e;
            s = s + e;
        }
        for (var k = 0u; k < hc; k = k + 1u) { c[j * hc + k] = c[j * hc + k] / s + p.eps; }
    }
    // 2 * iters - 1 normalisations: column first, then alternating row / column
    let n_norm = 2u * p.iters - 1u;
    for (var t = 0u; t < n_norm; t = t + 1u) {
        if (t % 2u == 0u) {
            for (var k = 0u; k < hc; k = k + 1u) {
                var s = 0.0;
                for (var j = 0u; j < hc; j = j + 1u) { s = s + c[j * hc + k]; }
                for (var j = 0u; j < hc; j = j + 1u) { c[j * hc + k] = c[j * hc + k] / (s + p.eps); }
            }
        } else {
            for (var j = 0u; j < hc; j = j + 1u) {
                var s = 0.0;
                for (var k = 0u; k < hc; k = k + 1u) { s = s + c[j * hc + k]; }
                for (var k = 0u; k < hc; k = k + 1u) { c[j * hc + k] = c[j * hc + k] / (s + p.eps); }
            }
        }
    }
    for (var i = 0u; i < nn; i = i + 1u) { maps[b + cb + i] = c[i]; }
}
