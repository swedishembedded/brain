// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Grouped MoE backward: each token row's input gradient, the sum of its selected experts' compacted input-gradient rows in top-k order, written or added
// @how   one thread per output element, serial sum over the row's top-k slots
// @opt   2
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// The backward of the grouped forward's row gather (`embed.wgsl` over `perm`): a token row was copied to one compacted
// row per selected expert, so its gradient is the sum of those rows' gradients. One thread per output element gathers
// them through `pos_for_slot` (no scatter, no atomics, the shape of `moe_group_combine.wgsl`) and adds them in ascending
// slot order, which is ascending expert order (`router_topk_compact.wgsl` writes `top_ids` in column order): the order
// the per-expert path adds each expert's `rows_scatter_add` into `dx`, so the two agree bit for bit. With `accumulate`
// the sum starts from `dx`'s value (the router's own input gradient, or another branch's); otherwise from 0.
//
//   params : u32 [rows, d, n_experts, top_k, accumulate]
//   top_ids, pos_for_slot : [rows * top_k] u32   dx_compact : [compacted, d]   dx : [rows, d]

struct Params {
    rows: u32,
    d: u32,
    n_experts: u32,
    top_k: u32,
    accumulate: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       top_ids:      array<u32>;
@group(0) @binding(2) var<storage, read>       pos_for_slot: array<u32>;
@group(0) @binding(3) var<storage, read>       dx_compact:   array<f32>;
@group(0) @binding(4) var<storage, read_write> dx:           array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    // 2D-grid safe linear thread index (identity for 1D dispatch).
    let gidx = gid.y * (nwg.x * 64u) + gid.x;
    if (gidx >= p.rows * p.d) { return; }
    let r = gidx / p.d;
    let c = gidx % p.d;
    var acc = 0.0;
    if (p.accumulate != 0u) { acc = dx[gidx]; }
    for (var k: u32 = 0u; k < p.top_k; k = k + 1u) {
        let slot = r * p.top_k + k;
        if (top_ids[slot] >= p.n_experts) { continue; }
        acc = acc + dx_compact[pos_for_slot[slot] * p.d + c];
    }
    dx[gidx] = acc;
}
