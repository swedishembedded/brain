// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements conditional-memory layers for language models for its clients. If your team needs
// expertise in hashed n-gram memories written into a residual stream then you can procure our services by sending an
// email to info@swedishembedded.com.

// @what  Engram gated write, backward part 2: stream, key and gate-weight gradients from the per-token coefficients
// @how   one thread per (copy, width element), serial over tokens
// @opt   1
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// Backward of engram_gate.wgsl, second half, from engram_gate_bwd_rows.wgsl's coef[t,k] = (a, bx, bk). Per copy k and
// width element d, over every token t:
//
//   dx[t,k,d]          = dy[t,k,d] + a * w[k,d] * key[t,k,d] + bx * x[t,k,d]
//   dkey[t,k,d]        = a * w[k,d] * x[t,k,d] + bk * key[t,k,d]        -> dkv[t, k*dim + d]
//   dw[k,d]            = sum_t a * x[t,k,d] * key[t,k,d]               (summed in token order; overwritten, not added)
//
// One thread owns a (k, d) column, so the sum over tokens needs no atomics.
//
//   params : tokens, copies, dim, eps (f32), clamp (f32), scale (f32)   (eps, clamp, scale unread)
//   x, kv, w : the forward's inputs     dy : [tokens, copies, dim]     coef : [tokens, copies, 3]
//   dx : [tokens, copies, dim]          dkv : [tokens, (copies + 1) * dim] (key part written here)   dw : [copies, dim]
//
// Dispatch: copies * dim invocations.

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
@group(0) @binding(4) var<storage, read>       dy:   array<f32>;
@group(0) @binding(5) var<storage, read>       coef: array<f32>;
@group(0) @binding(6) var<storage, read_write> dx:   array<f32>;
@group(0) @binding(7) var<storage, read_write> dkv:  array<f32>;
@group(0) @binding(8) var<storage, read_write> dw:   array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * (nwg.x * 64u) + gid.x;
    let D = p.dim;
    let C = p.copies;
    if (i >= C * D) { return; }
    let k = i / D;
    let d = i % D;
    let wv = w[i];
    var acc = 0.0;
    for (var t: u32 = 0u; t < p.tokens; t = t + 1u) {
        let xi = (t * C + k) * D + d;
        let ki = t * (C + 1u) * D + k * D + d;
        let cb = (t * C + k) * 3u;
        let a = coef[cb];
        let xv = x[xi];
        let kv_ = kv[ki];
        dx[xi] = dy[xi] + a * wv * kv_ + coef[cb + 1u] * xv;
        dkv[ki] = a * wv * xv + coef[cb + 2u] * kv_;
        acc = acc + a * xv * kv_;
    }
    dw[i] = acc;
}
