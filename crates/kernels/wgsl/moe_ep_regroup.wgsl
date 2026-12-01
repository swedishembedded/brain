// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Expert-parallel MoE: the permutation between received rows (sender order) and expert order, both ways
// @how   one thread per expert-ordered row, serial search over the local experts and the sending ranks
// @opt   2
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// Expert parallelism (`model::moe::ep`): the rows a rank receives arrive
// sender by sender, and within one sender's block expert by expert (each
// sender orders its rows by expert, then by token). The grouped GEMM wants
// every local expert's rows contiguous across the senders: expert, then
// sender, then the sender's order. Row `m` of that expert-ordered block is
// received row `fwd[m]`; `inv` is the inverse (`inv[fwd[m]] = m`), which puts
// the expert outputs back in received order for the return exchange.
// `row_start`/`row_count` are `moe_ep_offsets`'s output for the same counts.
// Every thread writes its own `fwd[m]` and a distinct `inv` entry (a
// permutation), so the kernel needs no atomics and its result does not depend
// on thread order.

struct Params {
    ranks: u32,
    experts: u32,
    rows: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       counts:    array<u32>; // [ranks, experts]
@group(0) @binding(2) var<storage, read>       row_start: array<u32>; // [experts]
@group(0) @binding(3) var<storage, read>       row_count: array<u32>; // [experts]
@group(0) @binding(4) var<storage, read_write> fwd:       array<u32>; // [rows]
@group(0) @binding(5) var<storage, read_write> inv:       array<u32>; // [rows]

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    // 2D-grid safe linear thread index (identity for 1D dispatch).
    let m = gid.y * (nwg.x * 64u) + gid.x;
    if (m >= p.rows) { return; }
    var e = 0u;
    while (e + 1u < p.experts && m >= row_start[e] + row_count[e]) {
        e = e + 1u;
    }
    var j = m - row_start[e];
    var base = 0u; // the first received row of sender s
    for (var s: u32 = 0u; s < p.ranks; s = s + 1u) {
        let c = counts[s * p.experts + e];
        var before = 0u; // sender s's rows for the experts before e
        var all = 0u;    // all of sender s's rows
        for (var f: u32 = 0u; f < p.experts; f = f + 1u) {
            let n = counts[s * p.experts + f];
            if (f < e) { before = before + n; }
            all = all + n;
        }
        if (j < c) {
            let r = base + before + j;
            fwd[m] = r;
            inv[r] = m;
            return;
        }
        j = j - c;
        base = base + all;
    }
}
