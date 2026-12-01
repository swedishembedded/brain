// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Softmax-gated pooling of each group of `ratio` consecutive rows into one row, per channel: out[j,c] = sum_i softmax_i(score[j*ratio+i, c]) * kv[j*ratio+i, c]
// @how   one thread per output element, serial over the group
// @opt   2
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// The pooling step of DeepSeek V4's KV `Compressor` (`inference/model.py:461-485`, ratio > 1): `ratio` consecutive
// tokens' projected KV rows collapse into one latent, each channel weighted by the softmax over the group of that
// channel's gate score. Computed as the reference's `(kv * score.softmax(dim)).sum(dim)`: the max, `e^{s - max}`,
// their sum, each weight `e / sum`, then the weighted sum in group order. A decode step pools its `ratio`-row state
// buffer as one group. Host reference: `model::kv_compress::gated_pool_host`, to f32 rounding of exp.
//
//   kv, score : [groups * ratio, d]   out : [groups, d]
//   params : [groups, ratio, d]

struct Params {
    groups: u32,
    ratio: u32,
    d: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       kv:    array<f32>;
@group(0) @binding(2) var<storage, read>       score: array<f32>;
@group(0) @binding(3) var<storage, read_write> out:   array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * (nwg.x * 64u) + gid.x;
    if (idx >= p.groups * p.d) { return; }
    let c = idx % p.d;
    let j = idx / p.d;
    let base = j * p.ratio * p.d + c;
    var mx = score[base];
    for (var i = 1u; i < p.ratio; i = i + 1u) { mx = max(mx, score[base + i * p.d]); }
    var sum = 0.0;
    for (var i = 0u; i < p.ratio; i = i + 1u) { sum = sum + exp(score[base + i * p.d] - mx); }
    var acc = 0.0;
    for (var i = 0u; i < p.ratio; i = i + 1u) {
        let at = base + i * p.d;
        acc = acc + kv[at] * (exp(score[at] - mx) / sum);
    }
    out[idx] = acc;
}
