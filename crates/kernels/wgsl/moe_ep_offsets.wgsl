// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Expert-parallel MoE: a rank's per-local-expert row count, row offset and tile offset from the received counts
// @how   one thread per local expert, serial sums over the sending ranks and the experts before it
// @opt   2
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// Expert parallelism (`model::moe::ep`): every rank of an expert group
// receives, from every rank `s`, `counts[s * experts + e]` rows for each of
// its local experts `e` (the per-expert row counts each sender computed with
// `moe_group_counts`, exchanged as a small fixed-size all-to-all). The grouped
// GEMM (`matmul_reg3_grouped`) wants each local expert's rows contiguous, so
// this writes the layout of that expert-ordered block: `row_count[e]` (rows
// from every sender), `row_start[e]` (exclusive prefix over the experts before
// `e`) and `tile_start[e]` (exclusive prefix of `ceil(row_count / bm)`), the
// same three arrays `moe_group_counts` plus its two scans produce on one
// device. Expert counts are a few hundred at most, so a serial prefix per
// thread replaces the scan dispatches.

struct Params {
    ranks: u32,
    experts: u32,
    bm: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       counts:     array<u32>; // [ranks, experts]
@group(0) @binding(2) var<storage, read_write> row_count:  array<u32>; // [experts]
@group(0) @binding(3) var<storage, read_write> row_start:  array<u32>; // [experts]
@group(0) @binding(4) var<storage, read_write> tile_start: array<u32>; // [experts]

fn expert_rows(e: u32) -> u32 {
    var n = 0u;
    for (var s: u32 = 0u; s < p.ranks; s = s + 1u) {
        n = n + counts[s * p.experts + e];
    }
    return n;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    // 2D-grid safe linear thread index (identity for 1D dispatch).
    let e = gid.y * (nwg.x * 64u) + gid.x;
    if (e >= p.experts) { return; }
    var start = 0u;
    var tiles = 0u;
    for (var f: u32 = 0u; f < e; f = f + 1u) {
        let n = expert_rows(f);
        start = start + n;
        tiles = tiles + (n + p.bm - 1u) / p.bm;
    }
    row_count[e] = expert_rows(e);
    row_start[e] = start;
    tile_start[e] = tiles;
}
