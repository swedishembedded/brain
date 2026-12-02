// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Backward of gated_pool: the gradients of the pooled rows and of their gate scores from the pooled output's gradient
// @how   one thread per (group, channel), serial over the group
// @opt   2
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// The adjoint of `gated_pool.wgsl`: with w_i = softmax_i(score[j*ratio+i, c]) and out[j,c] = sum_i w_i kv[j*ratio+i, c],
//   dkv[j*ratio+i, c]   = w_i * dout[j,c]
//   dscore[j*ratio+i, c] = w_i * (kv[j*ratio+i, c] - out[j,c]) * dout[j,c]
// both written (the forward reads every row of each group once). Host reference:
// `model::kv_compress::gated_pool_bwd_host`.
//
//   kv, score, dkv, dscore : [groups * ratio, d]   dout : [groups, d]
//   params : [groups, ratio, d]

struct Params {
    groups: u32,
    ratio: u32,
    d: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       kv:     array<f32>;
@group(0) @binding(2) var<storage, read>       score:  array<f32>;
@group(0) @binding(3) var<storage, read>       dout:   array<f32>;
@group(0) @binding(4) var<storage, read_write> dkv:    array<f32>;
@group(0) @binding(5) var<storage, read_write> dscore: array<f32>;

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
    var o = 0.0;
    for (var i = 0u; i < p.ratio; i = i + 1u) {
        let at = base + i * p.d;
        o = o + kv[at] * (exp(score[at] - mx) / sum);
    }
    let g = dout[idx];
    for (var i = 0u; i < p.ratio; i = i + 1u) {
        let at = base + i * p.d;
        let w = exp(score[at] - mx) / sum;
        dkv[at] = w * g;
        dscore[at] = w * (kv[at] - o) * g;
    }
}
