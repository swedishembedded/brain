// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  QSA indexer key pooling: each complete group's mean raw key, RMS-normed with its gain, rotate-half RoPE on the partial rotary width at the group's first token
// @how   64-thread workgroup per group, 1 barrier
// @opt   4
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// Swedish Embedded AB implements solutions for long-context attention whose cost is set by a token budget for its
// clients. If your team needs expertise in sparse attention indexers then you can procure our services by sending an
// email to info@swedishembedded.com.
//
// The pooled index keys of Qwen Sparse Attention (`model::qsa::QsaCache`): group `j` covers tokens
// `j * ratio .. (j + 1) * ratio`; its key is the mean of their raw index keys (summed in token order, then divided by
// `ratio`), normalised by `x * rsqrt(mean(x^2) + eps) * w`, and its first `2 * half` channels rotated in halves
// (`y1 = x1 cos - x2 sin`, `y2 = x2 cos + x1 sin`, channel `c` paired with `c + half`) by the rotary row of the
// group's FIRST token. Groups `first .. first + groups` are pooled into the same rows of `pooled`; earlier rows are
// left as they are, so a decode step pools only the group it completed.
//
// One workgroup per group: strided partial sums of the mean's squares, one barrier, every thread folds the 64
// partials, then rotates its strided slice (each rotated channel recomputes its partner's mean, so no value crosses
// the barrier but the partials).
//
//   keys   : [tokens, d]            raw index keys by token position
//   w      : [d]                    norm gain as applied
//   cos_t, sin_t : [table rows, half]  table row r is token position table_first + r
//   pooled : [groups total, d]      out, rows first .. first + groups
//   params : first, groups, ratio, d, half, table_first, eps (f32 bits)
//
// Dispatch: groups workgroups.

struct Params {
    first: u32,
    groups: u32,
    ratio: u32,
    d: u32,
    half: u32,
    table_first: u32,
    eps: f32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       keys:   array<f32>;
@group(0) @binding(2) var<storage, read>       w:      array<f32>;
@group(0) @binding(3) var<storage, read>       cos_t:  array<f32>;
@group(0) @binding(4) var<storage, read>       sin_t:  array<f32>;
@group(0) @binding(5) var<storage, read_write> pooled: array<f32>;

var<workgroup> partial: array<f32, 64>;

// The mean raw key of group `j`, channel `c`: summed in token order, then divided.
fn mean_key(j: u32, c: u32) -> f32 {
    var sum = 0.0;
    for (var i = 0u; i < p.ratio; i = i + 1u) {
        sum = sum + keys[(j * p.ratio + i) * p.d + c];
    }
    return sum / f32(p.ratio);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    // 2D-grid safe linear workgroup index (identity for 1D dispatch).
    let k = wg.y * nwg.x + wg.x;
    let t = li.x;
    if (k >= p.groups) { return; }
    let j = p.first + k;
    var acc = 0.0;
    for (var c = t; c < p.d; c = c + 64u) {
        let m = mean_key(j, c);
        acc = acc + m * m;
    }
    partial[t] = acc;
    workgroupBarrier();
    var ss = 0.0;
    for (var i = 0u; i < 64u; i = i + 1u) {
        ss = ss + partial[i];
    }
    let inv = 1.0 / sqrt(ss / f32(p.d) + p.eps);
    let row = j * p.ratio - p.table_first;
    for (var c = t; c < p.d; c = c + 64u) {
        let v = mean_key(j, c) * inv * w[c];
        var y = v;
        if (c < p.half) {
            let x2 = mean_key(j, c + p.half) * inv * w[c + p.half];
            y = v * cos_t[row * p.half + c] - x2 * sin_t[row * p.half + c];
        } else if (c < 2u * p.half) {
            let i = c - p.half;
            let x1 = mean_key(j, i) * inv * w[i];
            y = v * cos_t[row * p.half + i] + x1 * sin_t[row * p.half + i];
        }
        pooled[j * p.d + c] = y;
    }
}
