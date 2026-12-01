// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Two-level sparse index, level two: restrict a dependent layer's index scores to the source's candidate mask
// @how   one thread per element
// @opt   2
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// score[i] = -inf where cand[i] < 0.5 (`index_score.masked_fill(~candidates, -inf)`, reference `model.py:574-576`),
// unchanged elsewhere. cand is the candidate source's `index_candidate_blocks` output, published to every layer that
// uses it (`model::index_share`). Params: total. Dispatch: total threads.

struct Params { total: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       cand:  array<f32>;
@group(0) @binding(2) var<storage, read_write> score: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * (nwg.x * 64u) + gid.x;
    if (idx >= p.total) { return; }
    if (cand[idx] < 0.5) {
        var bits = 0xff800000u;
        score[idx] = bitcast<f32>(bits);
    }
}
