// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Grouped MoE, weight-first: scale each compacted row of an expert-major activation by its routing weight, in place
// @how   one thread per (row, top-k slot, column)
// @opt   1
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// The grouped forward's activation `h [compacted_rows, width]` (rows in expert order, `moe_group_perm_emit.wgsl`'s
// layout) multiplied row by row by the routing weight of the (row, expert) pair it belongs to, before the down
// projection, for routers whose reference applies the weight there (DeepSeek V4's `w2(w * h)`):
//   h[pos, c] = gate[r, e] * h[pos, c],   e = top_ids[r * top_k + k],  pos = pos_for_slot[r * top_k + k]
// Every compacted row belongs to exactly one (r, k), so each address has one writer. A slot whose id is not an expert
// (`e >= n_experts`, the top-k sentinel) is skipped. The product is the one multiply `scale_add.wgsl` makes in the
// per-expert weight-first path.

struct Params {
    rows: u32,
    width: u32,
    n_experts: u32,
    top_k: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       gate:         array<f32>;
@group(0) @binding(2) var<storage, read>       top_ids:      array<u32>;
@group(0) @binding(3) var<storage, read>       pos_for_slot: array<u32>;
@group(0) @binding(4) var<storage, read_write> h:            array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let t = gid.y * (nwg.x * 64u) + gid.x;
    if (t >= p.rows * p.top_k * p.width) { return; }
    let c = t % p.width;
    let slot = t / p.width;
    let r = slot / p.top_k;
    let e = top_ids[slot];
    if (e >= p.n_experts) { return; }
    let pos = pos_for_slot[slot];
    h[pos * p.width + c] = gate[r * p.n_experts + e] * h[pos * p.width + c];
}
