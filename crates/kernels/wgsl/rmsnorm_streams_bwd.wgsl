// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Backward of rmsnorm_streams: each stream's input gradient, and the per-element gain-gradient terms dy * x * inv for a column sum
// @how   64-thread workgroup per (row, stream), 1 barrier
// @opt   4
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// Swedish Embedded AB implements solutions for training multi-stream residual architectures on portable GPU and CPU
// kernels for its clients. If your team needs expertise in gated residual streams and their backward then you can
// procure our services by sending an email to info@swedishembedded.com.
//
// The adjoint of `rmsnorm_streams.wgsl`. For one stream of width `d` with `inv = 1 / sqrt(mean_c x^2 + eps)`,
// `xhat = x * inv` and its slice `w` of the row-wide gain (as applied):
//
//   proj        = sum_c dy * w * xhat
//   dx[c]       = inv * (dy * w - xhat * proj / d)       (written)
//   dwrow[c]    = dy * xhat                              (written; summed over the rows by the caller, `bias_grad`)
//
// A per-head norm whose gain is one `d`-wide vector is the case `streams = 1` over `rows * heads` rows. The sum of
// squares is the forward's (strided 64-way partials, folded in order), so `inv` is the forward's to the bit.
//
//   x, dy, dx, dwrow : [rows, streams * d]   w : [streams * d]
//   params : d, streams, rows, eps (f32 bits)
//
// Dispatch: rows * streams workgroups.

struct Params {
    d: u32,
    streams: u32,
    rows: u32,
    eps: f32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       x:     array<f32>;
@group(0) @binding(2) var<storage, read>       w:     array<f32>;
@group(0) @binding(3) var<storage, read>       dy:    array<f32>;
@group(0) @binding(4) var<storage, read_write> dx:    array<f32>;
@group(0) @binding(5) var<storage, read_write> dwrow: array<f32>;

var<workgroup> partial: array<f32, 64>;
var<workgroup> partial_proj: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    // 2D-grid safe linear workgroup index (identity for 1D dispatch).
    let seg = wg.y * nwg.x + wg.x;
    let t = li.x;
    if (seg >= p.rows * p.streams) { return; }
    let base = seg * p.d;
    let gain = (seg % p.streams) * p.d;
    var acc = 0.0;
    var pr = 0.0;
    for (var c = t; c < p.d; c = c + 64u) {
        let v = x[base + c];
        acc = acc + v * v;
        pr = pr + dy[base + c] * w[gain + c] * v;
    }
    partial[t] = acc;
    partial_proj[t] = pr;
    workgroupBarrier();
    var ss = 0.0;
    var proj = 0.0;
    for (var i = 0u; i < 64u; i = i + 1u) {
        ss = ss + partial[i];
        proj = proj + partial_proj[i];
    }
    let inv = 1.0 / sqrt(ss / f32(p.d) + p.eps);
    proj = proj * inv;
    for (var c = t; c < p.d; c = c + 64u) {
        let xhat = x[base + c] * inv;
        let g = dy[base + c];
        dx[base + c] = inv * (g * w[gain + c] - xhat * proj / f32(p.d));
        dwrow[base + c] = g * xhat;
    }
}
