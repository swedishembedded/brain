// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Grouped expert weight gradient, dW[e] += dy[rows of e]^T x[rows of e]: every expert's dW over its own compacted rows in one dispatch (the backward of matmul_reg3_grouped)
// @how   4x4 register block per thread, ascending fold over the expert's rows, no barrier
// @opt   2
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// The weight gradient of `matmul_reg3_grouped.wgsl` (`y = x @ W[e]^T` over expert `e`'s compacted rows):
// `dW[e][nn, kk] = sum over the rows of e of dy[row, nn] * x[row, kk]`, added into the gradient bank, which has the
// weight bank's layout `[n_experts, n, k]`. Each output element is one ascending fold over the expert's rows (in
// compacted order, which is token order within an expert), then added: `moe_linear_gated_dw.wgsl`'s arithmetic for one
// expert of the per-expert path, bit for bit. An expert without rows adds 0 and leaves its gradient as it was.
//
// The fold's length is the expert's row count, read from storage; the kernel has no barrier, so a per-thread loop
// bound read from a buffer is legal everywhere (the CPU JIT included). A reference, not a roofline kernel.
//
//   params : u32 [k, n, n_experts, rows]   rows is the compacted total, for the cost registry only
//   dy : [compacted, n]   x : [compacted, k]   dw : [n_experts, n, k]
//   group_row_start, group_row_count : [n_experts] u32
// Dispatch: one thread per 4x4 block of every expert's dW, n_experts * ceil(n / 4) * ceil(k / 4).

struct Params { k: u32, n: u32, n_experts: u32, rows: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       dy:              array<f32>;
@group(0) @binding(2) var<storage, read>       x:               array<f32>;
@group(0) @binding(3) var<storage, read_write> dw:              array<f32>;
@group(0) @binding(4) var<storage, read>       group_row_start: array<u32>;
@group(0) @binding(5) var<storage, read>       group_row_count: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    // 2D-grid safe linear thread index (identity for 1D dispatch).
    let gidx = gid.y * (nwg.x * 64u) + gid.x;
    let tn = (p.n + 3u) / 4u;
    let tk = (p.k + 3u) / 4u;
    if (gidx >= p.n_experts * tn * tk) { return; }
    let e = gidx / (tn * tk);
    let rem = gidx % (tn * tk);
    let n0 = (rem / tk) * 4u;
    let k0 = (rem % tk) * 4u;
    let start = group_row_start[e];
    let end = start + group_row_count[e];

    var acc: array<f32, 16>;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) { acc[i] = 0.0; }
    var xv: array<f32, 4>;
    for (var row: u32 = start; row < end; row = row + 1u) {
        for (var j: u32 = 0u; j < 4u; j = j + 1u) {
            if (k0 + j < p.k) { xv[j] = x[row * p.k + k0 + j]; } else { xv[j] = 0.0; }
        }
        for (var i: u32 = 0u; i < 4u; i = i + 1u) {
            var a = 0.0;
            if (n0 + i < p.n) { a = dy[row * p.n + n0 + i]; }
            for (var j: u32 = 0u; j < 4u; j = j + 1u) {
                acc[i * 4u + j] = acc[i * 4u + j] + a * xv[j];
            }
        }
    }
    let base = e * p.n * p.k;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        if (n0 + i >= p.n) { continue; }
        for (var j: u32 = 0u; j < 4u; j = j + 1u) {
            if (k0 + j >= p.k) { continue; }
            let o = base + (n0 + i) * p.k + k0 + j;
            dw[o] = dw[o] + acc[i * 4u + j];
        }
    }
}
