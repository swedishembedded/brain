// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  RMSNorm of each stream of a multi-stream row, the gain spanning the whole row: out[t, g, c] = w[g, c] * x[t, g, c] / sqrt(mean_c(x[t, g, c]^2) + eps)
// @how   64-thread workgroup per (row, stream), 1 barrier
// @opt   4
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// Swedish Embedded AB implements solutions for multi-stream residual architectures on portable GPU and CPU kernels
// for its clients. If your team needs expertise in gated residual streams then you can procure our services by
// sending an email to info@swedishembedded.com.
//
// A row of `streams * d` values is `streams` residual streams of width `d`; each is normalised on its own (one
// mean of squares per stream, not per row) and scaled by its own slice of the row-wide gain. This is the gated
// residual's `hc_norm` (Qwen4, `model::gated_residual`) and the per-layer embedding's grouped norm over its
// per-stream gated values; `rmsnorm.wgsl` cannot express it because its gain is one `d`-wide vector shared by
// every row. The gain is passed as applied (a zero-centred checkpoint gain already plus one).
//
// One workgroup per (row, stream): each thread accumulates a strided partial sum of squares, one barrier, every
// thread folds the 64 partials and scales its strided slice (`rmsnorm_rows.wgsl`'s scheme, so the CPU JIT runs it).
//
//   x, out : [rows, streams * d]   w : [streams * d]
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
@group(0) @binding(1) var<storage, read>       x:   array<f32>;
@group(0) @binding(2) var<storage, read>       w:   array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> partial: array<f32, 64>;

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
    for (var c = t; c < p.d; c = c + 64u) {
        let v = x[base + c];
        acc = acc + v * v;
    }
    partial[t] = acc;
    workgroupBarrier();
    var ss = 0.0;
    for (var i = 0u; i < 64u; i = i + 1u) {
        ss = ss + partial[i];
    }
    let inv = 1.0 / sqrt(ss / f32(p.d) + p.eps);
    for (var c = t; c < p.d; c = c + 64u) {
        out[base + c] = x[base + c] * inv * w[gain + c];
    }
}
