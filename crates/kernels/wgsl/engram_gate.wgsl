// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements conditional-memory layers for language models for its clients. If your team needs
// expertise in hashed n-gram memories written into a residual stream then you can procure our services by sending an
// email to info@swedishembedded.com.

// @what  Engram gated write: per (token, stream copy) a normalised key/stream dot, signed-sqrt sigmoid gate, y = x + gate * value
// @how   one thread per (token, copy), serial reductions over the model width
// @opt   1
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// The write of an n-gram memory lookup into a residual stream of `copies` parallel copies (DeepSeek-V4's Engram over
// its hyper-connection stream, `model.py` `Engram.forward`). The lookup has already been projected into one key per
// copy and one value shared by the copies (`kv`, the output of the memory's `wkv` projection). Per token t and copy k,
// over d < dim:
//
//   rstd  = rsqrt(mean_d x[t,k,d]^2 + eps) * rsqrt(mean_d key[t,k,d]^2 + eps)      (per copy, not jointly)
//   dot   = (sum_d x[t,k,d] * w[k,d] * key[t,k,d]) * rstd * scale                    (scale = dim^-1/2, given)
//   gate  = sigmoid(sign(dot) * sqrt(max(|dot|, clamp)))                             (0 where mask[t] == 0)
//   y[t,k,d] = x[t,k,d] + gate * value[t,d]
//
// `w` is the product of the reference's two learned per-copy vectors (q_weight * k_weight, which it only ever uses as a
// product). The backward is engram_gate_bwd_rows.wgsl + engram_gate_bwd_cols.wgsl.
//
//   params : tokens, copies, dim, eps (f32), clamp (f32), scale (f32)
//   x      : [tokens, copies, dim]          kv   : [tokens, (copies + 1) * dim]   key of copy k at k * dim, value last
//   w      : [copies, dim]                  mask : [tokens]  1 = live, 0 = the gate is shut (the stream passes through)
//   y      : [tokens, copies, dim]          stat : [tokens, copies, 2]  (dot, gate), saved for inspection and backward
//
// Dispatch: tokens * copies invocations.

struct Params {
    tokens: u32,
    copies: u32,
    dim: u32,
    eps: f32,
    clamp: f32,
    scale: f32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       x:    array<f32>;
@group(0) @binding(2) var<storage, read>       kv:   array<f32>;
@group(0) @binding(3) var<storage, read>       w:    array<f32>;
@group(0) @binding(4) var<storage, read>       mask: array<f32>;
@group(0) @binding(5) var<storage, read_write> y:    array<f32>;
@group(0) @binding(6) var<storage, read_write> stat: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * (nwg.x * 64u) + gid.x;
    if (i >= p.tokens * p.copies) { return; }
    let t = i / p.copies;
    let k = i % p.copies;
    let D = p.dim;
    let xb = i * D;
    let kb = t * (p.copies + 1u) * D + k * D;
    let vb = t * (p.copies + 1u) * D + p.copies * D;
    let wb = k * D;
    var sxx = 0.0;
    var skk = 0.0;
    var s = 0.0;
    for (var d: u32 = 0u; d < D; d = d + 1u) {
        let xv = x[xb + d];
        let kv_ = kv[kb + d];
        sxx = sxx + xv * xv;
        skk = skk + kv_ * kv_;
        s = s + xv * w[wb + d] * kv_;
    }
    let rstd = inverseSqrt(sxx / f32(D) + p.eps) * inverseSqrt(skk / f32(D) + p.eps);
    let dot = s * rstd * p.scale;
    let mag = sqrt(max(abs(dot), p.clamp));
    var z = mag;
    if (dot < 0.0) { z = -mag; }
    var gate = 1.0 / (1.0 + exp(-z));
    if (mask[t] == 0.0) { gate = 0.0; }
    stat[i * 2u] = dot;
    stat[i * 2u + 1u] = gate;
    for (var d: u32 = 0u; d < D; d = d + 1u) {
        y[xb + d] = x[xb + d] + gate * kv[vb + d];
    }
}
