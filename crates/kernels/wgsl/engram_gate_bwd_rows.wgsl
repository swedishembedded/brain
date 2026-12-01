// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements conditional-memory layers for language models for its clients. If your team needs
// expertise in hashed n-gram memories written into a residual stream then you can procure our services by sending an
// email to info@swedishembedded.com.

// @what  Engram gated write, backward part 1: per-token gate coefficients and the value gradient
// @how   one thread per token, serial over copies and the model width
// @opt   1
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// Backward of engram_gate.wgsl (same params and layouts), first half. From the forward's inputs and dy, per token t
// and copy k (recomputing the forward's reductions):
//
//   dg    = sum_d dy[t,k,d] * value[t,d]
//   dz    = dg * gate * (1 - gate)
//   ddot  = dz / (2 sqrt|dot|) where |dot| >= clamp, else 0          (the clamp and the sign pass no gradient)
//   a     = ddot * rx * rk * scale                                   (the gradient of the raw sum S = sum x w key)
//   bx    = -ddot * S * rk * scale * rx^3 / dim                      (through rx = rsqrt(mean x^2 + eps))
//   bk    = -ddot * S * rx * scale * rk^3 / dim                      (through rk = rsqrt(mean key^2 + eps))
//   coef[t,k] = (a, bx, bk), all 0 where mask[t] == 0 (a shut gate is a constant)
//   dvalue[t,d] = sum_k gate[t,k] * dy[t,k,d]       -> dkv[t, copies*dim + d]
//
// engram_gate_bwd_cols.wgsl turns the coefficients into dx, dkey and dw.
//
//   params : tokens, copies, dim, eps (f32), clamp (f32), scale (f32)
//   x, kv, w, mask : the forward's inputs       dy : [tokens, copies, dim]
//   coef : [tokens, copies, 3] (written)        dkv : [tokens, (copies + 1) * dim] (value part written here)
//
// Dispatch: tokens invocations.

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
@group(0) @binding(5) var<storage, read>       dy:   array<f32>;
@group(0) @binding(6) var<storage, read_write> coef: array<f32>;
@group(0) @binding(7) var<storage, read_write> dkv:  array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let t = gid.y * (nwg.x * 64u) + gid.x;
    if (t >= p.tokens) { return; }
    let D = p.dim;
    let C = p.copies;
    let row = t * (C + 1u) * D;
    let vb = row + C * D;
    let live = mask[t] != 0.0;
    for (var d: u32 = 0u; d < D; d = d + 1u) { dkv[vb + d] = 0.0; }
    for (var k: u32 = 0u; k < C; k = k + 1u) {
        let xb = (t * C + k) * D;
        let kb = row + k * D;
        let wb = k * D;
        var sxx = 0.0;
        var skk = 0.0;
        var s = 0.0;
        var dg = 0.0;
        for (var d: u32 = 0u; d < D; d = d + 1u) {
            let xv = x[xb + d];
            let kv_ = kv[kb + d];
            sxx = sxx + xv * xv;
            skk = skk + kv_ * kv_;
            s = s + xv * w[wb + d] * kv_;
            dg = dg + dy[xb + d] * kv[vb + d];
        }
        let rx = inverseSqrt(sxx / f32(D) + p.eps);
        let rk = inverseSqrt(skk / f32(D) + p.eps);
        let dot = s * (rx * rk) * p.scale;
        let mag = sqrt(max(abs(dot), p.clamp));
        var z = mag;
        if (dot < 0.0) { z = -mag; }
        var gate = 1.0 / (1.0 + exp(-z));
        var a = 0.0;
        var bx = 0.0;
        var bk = 0.0;
        if (live) {
            let dz = dg * gate * (1.0 - gate);
            var ddot = 0.0;
            if (abs(dot) >= p.clamp) { ddot = dz / (2.0 * sqrt(abs(dot))); }
            a = ddot * rx * rk * p.scale;
            bx = -ddot * s * rk * p.scale * rx * rx * rx / f32(D);
            bk = -ddot * s * rx * p.scale * rk * rk * rk / f32(D);
        } else {
            gate = 0.0;
        }
        let cb = (t * C + k) * 3u;
        coef[cb] = a;
        coef[cb + 1u] = bx;
        coef[cb + 2u] = bk;
        for (var d: u32 = 0u; d < D; d = d + 1u) {
            dkv[vb + d] = dkv[vb + d] + gate * dy[xb + d];
        }
    }
}
