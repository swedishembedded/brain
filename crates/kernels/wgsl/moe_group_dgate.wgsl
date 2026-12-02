// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Grouped MoE backward: gradient of the routing weights, d_gate[r, e] = <expert_out[pos(r, e)], d_out[r]> at each selected expert, 0 elsewhere
// @how   one thread per (row, expert), serial dot over d_model
// @opt   2
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// The backward of `moe_group_combine.wgsl` with respect to its weights. The combine computes
// `out[r, :] = sum_k gate[r, e_k] * expert_out[pos_k, :]` over the row's selected experts `e_k` (`top_ids`) at their
// compacted rows `pos_k` (`pos_for_slot`), so `d_gate[r, e_k] = sum_c expert_out[pos_k, c] * d_out[r, c]`, summed in
// ascending `c` exactly as `scale_add_dgate.wgsl` does for one expert of the per-expert path. Every entry of the dense
// `[rows, n_experts]` gradient is written: an expert the row did not select gets 0 (the per-expert path leaves such an
// entry at the zero the caller cleared it to), so the caller needs no clear.
//
//   params : u32 [rows, d, n_experts, top_k]
//   top_ids, pos_for_slot : [rows * top_k] u32 (the grouped forward's routing)
//   expert_out : [compacted, d]   d_out : [rows, d]   d_gate : [rows, n_experts]

struct Params {
    rows: u32,
    d: u32,
    n_experts: u32,
    top_k: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       top_ids:      array<u32>;
@group(0) @binding(2) var<storage, read>       pos_for_slot: array<u32>;
@group(0) @binding(3) var<storage, read>       expert_out:   array<f32>;
@group(0) @binding(4) var<storage, read>       d_out:        array<f32>;
@group(0) @binding(5) var<storage, read_write> d_gate:       array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    // 2D-grid safe linear thread index (identity for 1D dispatch).
    let gidx = gid.y * (nwg.x * 64u) + gid.x;
    if (gidx >= p.rows * p.n_experts) { return; }
    let r = gidx / p.n_experts;
    let e = gidx % p.n_experts;
    var acc = 0.0;
    for (var k: u32 = 0u; k < p.top_k; k = k + 1u) {
        if (top_ids[r * p.top_k + k] != e) { continue; }
        let src = pos_for_slot[r * p.top_k + k] * p.d;
        let dy = r * p.d;
        for (var c: u32 = 0u; c < p.d; c = c + 1u) {
            acc = acc + expert_out[src + c] * d_out[dy + c];
        }
        break;
    }
    d_gate[gidx] = acc;
}
