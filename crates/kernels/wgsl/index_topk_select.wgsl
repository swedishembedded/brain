// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Sparse index top-k membership: flag the k highest scores of each row (ties to the higher position)
// @how   one thread per (row, position), rank by counting over the row
// @opt   1
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// rank(j) = #{j' : score[j'] > score[j]} + #{j' > j : score[j'] == score[j]};  sel[row, j] = 1.0 if rank(j) < k else 0.0.
// Exactly k positions of every row are flagged (k <= ncols), -inf ones included when fewer are finite, as torch.topk
// returns k indices whatever their score; `index_topk_list` turns the unreachable ones into -1. Ties go to the higher
// position: what the reference's CPU torch.topk picked on every exact tie in its goldens (scores of exactly 0 where
// every head's relu clipped, and equal fake-quantized keys); torch leaves the order unspecified.
// Params: rows, ncols, k. Dispatch: rows * ncols threads.

struct Params { rows: u32, ncols: u32, k: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       score: array<f32>;
@group(0) @binding(2) var<storage, read_write> sel:   array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * (nwg.x * 64u) + gid.x;
    if (idx >= p.rows * p.ncols) { return; }
    let s = idx / p.ncols;
    let j = idx % p.ncols;
    let v = score[idx];
    var rank = 0u;
    for (var j2 = 0u; j2 < p.ncols; j2 = j2 + 1u) {
        let o = score[s * p.ncols + j2];
        if (o > v || (o == v && j2 > j)) { rank = rank + 1u; }
    }
    sel[idx] = select(0.0, 1.0, rank < p.k);
}
