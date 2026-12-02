// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Grouped expert GEMM through the untransposed bank, out = x @ W[e]: every expert's input gradient over its compacted rows in one dispatch (the backward of matmul_reg3_grouped)
// @how   8x4 register block per thread over a 128x64 workgroup tile, operands read from global memory, no barrier, per-workgroup expert-group lookup
// @opt   3
// @cpu   yes
// @gpu   yes-wg256
// @npu   no
// @quant none
// @dtype f32
//
// The input gradient of `matmul_reg3_grouped.wgsl` (`y = x @ W[e]^T`, W[e] `[n_fwd, k_fwd]`) is `dx = dy @ W[e]`: the
// same per-expert bank read untransposed, contracting over the bank's rows. Here `k` is the contraction (the forward's
// `n`) and `n` the output width (the forward's `k`), so `W[e]` is `[k, n]` row-major at `w[e * k * n + kk * n + col]`
// and the forward's bank binds unchanged (no transposed copy of a frozen bank).
//
// Rows are tiled exactly as the forward tiles them: 128-row tiles per expert from the same `group_row_start` /
// `group_row_count` / `group_tile_start` tables (`moe_group_counts.wgsl` with bm = 128), the same expert lookup and the
// same host-computable worst-case grid `(n_experts + ceil(rows / 128)) * ceil(n / 64)` workgroups, a workgroup past
// every real tile doing nothing. Each output element is one ascending fold over `kk`, `acc = acc + dy * w`, as
// `moe_linear_gated_dx.wgsl` computes it for one expert of the per-expert path; `accumulate` then adds it to `out`
// (the second projection of a separate gate/up layout) instead of writing it.
//
// No shared memory and no barrier: a reference that runs everywhere (the CPU JIT included), not a roofline kernel.
// The weight loads are coalesced across the 16 column lanes; the row loads are shared by them. A faster provider is a
// candidate beside it, gated against it.
//
// The weight index is 32-bit like the forward's: a bank past 2^32 values is bound in pieces (knowledge #640).

struct Params { k: u32, n: u32, n_experts: u32, rows: u32, accumulate: u32 };

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       x:                array<f32>; // [compacted_rows, k]
@group(0) @binding(2) var<storage, read>       w:                array<f32>; // [n_experts, k, n] concatenated
@group(0) @binding(3) var<storage, read_write> out:              array<f32>; // [compacted_rows, n]
@group(0) @binding(4) var<storage, read>       group_row_start:  array<u32>; // n_experts
@group(0) @binding(5) var<storage, read>       group_row_count:  array<u32>; // n_experts
@group(0) @binding(6) var<storage, read>       group_tile_start: array<u32>; // n_experts

const BM: u32 = 128u;
const BN: u32 = 64u;
const LN: u32 = 16u;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wgid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let tid = lid.x;
    let ty = tid / LN;
    let tx = tid % LN;
    let wg = wgid.y * nwg.x + wgid.x;
    let tiles_n = (p.n + BN - 1u) / BN;
    let row_tile_idx = wg / tiles_n;
    let col0 = (wg % tiles_n) * BN;

    var e: u32 = 0u;
    for (var i: u32 = 0u; i < p.n_experts; i = i + 1u) {
        if (group_tile_start[i] <= row_tile_idx) { e = i; } else { break; }
    }
    let row0 = group_row_start[e] + (row_tile_idx - group_tile_start[e]) * BM;
    let m_end = group_row_start[e] + group_row_count[e];
    if (row0 >= m_end) { return; }
    let w_base = e * p.k * p.n;

    var acc: array<f32, 32>;
    for (var i: u32 = 0u; i < 32u; i = i + 1u) { acc[i] = 0.0; }
    var b: array<f32, 4>;
    for (var kk: u32 = 0u; kk < p.k; kk = kk + 1u) {
        for (var j: u32 = 0u; j < 4u; j = j + 1u) {
            let col = col0 + tx + j * LN;
            if (col < p.n) { b[j] = w[w_base + kk * p.n + col]; } else { b[j] = 0.0; }
        }
        for (var i: u32 = 0u; i < 8u; i = i + 1u) {
            let row = row0 + ty + i * LN;
            var a = 0.0;
            if (row < m_end) { a = x[row * p.k + kk]; }
            for (var j: u32 = 0u; j < 4u; j = j + 1u) {
                acc[i * 4u + j] = acc[i * 4u + j] + a * b[j];
            }
        }
    }
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let row = row0 + ty + i * LN;
        if (row >= m_end) { continue; }
        for (var j: u32 = 0u; j < 4u; j = j + 1u) {
            let col = col0 + tx + j * LN;
            if (col >= p.n) { continue; }
            let o = row * p.n + col;
            if (p.accumulate != 0u) { out[o] = out[o] + acc[i * 4u + j]; } else { out[o] = acc[i * 4u + j]; }
        }
    }
}
