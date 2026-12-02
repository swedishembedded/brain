// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Grouped MoE backward: gradient of the compacted expert outputs, d_expert_out[pos(r, e)] = gate[r, e] * d_out[r] for every selected (row, expert)
// @how   one thread per (row, top-k slot, column), scattered to the slot's distinct compacted row
// @opt   2
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// The backward of `moe_group_combine.wgsl` with respect to the expert outputs. Every compacted row belongs to exactly
// one (row, slot) pair (`pos_for_slot` is the inverse of the forward's permutation), so each thread writes an address
// no other thread writes: a scatter without atomics. The product is `scale_add_dexp.wgsl`'s for one expert of the
// per-expert path, `gate * d_out`, bit for bit. A slot holding the router's sentinel (`top_ids >= n_experts`, a row
// with fewer than `top_k` positive weights) has no compacted row and writes nothing.
//
//   params : u32 [rows, d, n_experts, top_k]
//   gate : [rows, n_experts]   top_ids, pos_for_slot : [rows * top_k] u32   d_out : [rows, d]
//   d_expert_out : [compacted, d]

struct Params {
    rows: u32,
    d: u32,
    n_experts: u32,
    top_k: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       gate:         array<f32>;
@group(0) @binding(2) var<storage, read>       top_ids:      array<u32>;
@group(0) @binding(3) var<storage, read>       pos_for_slot: array<u32>;
@group(0) @binding(4) var<storage, read>       d_out:        array<f32>;
@group(0) @binding(5) var<storage, read_write> d_expert_out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    // 2D-grid safe linear thread index (identity for 1D dispatch).
    let gidx = gid.y * (nwg.x * 64u) + gid.x;
    if (gidx >= p.rows * p.top_k * p.d) { return; }
    let slot = gidx / p.d;
    let c = gidx % p.d;
    let r = slot / p.top_k;
    let e = top_ids[slot];
    if (e >= p.n_experts) { return; }
    let pos = pos_for_slot[slot];
    d_expert_out[pos * p.d + c] = gate[r * p.n_experts + e] * d_out[r * p.d + c];
}
