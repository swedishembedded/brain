// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Two-level sparse index, level one: keep each query's top-scoring blocks of compressed positions as a mask
// @how   one thread per (query, block), block maxima recomputed per comparison (rank by counting)
// @opt   1
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// DeepSeek V4 `select_candidate_blocks` (reference `model.py:584-611`). score [rows, ncols] holds the candidate
// source's visibility-masked index scores (-inf where unreachable). Blocks of `block` consecutive positions score
// their maximum (the last one is padded with -inf). The block holding query s's newest visible position
// (len - 1) / block, len = (start + s + 1) / ratio, is forced to +inf when len >= 1. The top min(topk_blocks, n_blocks)
// blocks are kept if their score is above -inf; ties rank the higher block first (as `index_topk_select`). cand [rows, ncols] is 1.0 on every
// position of a kept block, 0.0 elsewhere. Host reference: `model::lightning_index::host::candidate_blocks`.
// Params: rows, ncols, block, topk_blocks, ratio, start. Dispatch: rows * ceil(ncols / block) threads.

struct Params { rows: u32, ncols: u32, block: u32, topk_blocks: u32, ratio: u32, start: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       score: array<f32>;
@group(0) @binding(2) var<storage, read_write> cand:  array<f32>;

fn pos_inf() -> f32 {
    var bits = 0x7f800000u;
    return bitcast<f32>(bits);
}

fn neg_inf() -> f32 {
    var bits = 0xff800000u;
    return bitcast<f32>(bits);
}

fn block_key(s: u32, b: u32, forced: u32) -> f32 {
    if (b == forced) { return pos_inf(); }
    var mx = neg_inf();
    let lo = b * p.block;
    let hi = min(lo + p.block, p.ncols);
    for (var j = lo; j < hi; j = j + 1u) { mx = max(mx, score[s * p.ncols + j]); }
    return mx;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * (nwg.x * 64u) + gid.x;
    let nb = (p.ncols + p.block - 1u) / p.block;
    if (idx >= p.rows * nb) { return; }
    let s = idx / nb;
    let b = idx % nb;
    let len = (p.start + s + 1u) / p.ratio;
    // no visible position: no forced block (an index no block has)
    let forced = select(nb, (len - 1u) / p.block, len >= 1u);
    let mine = block_key(s, b, forced);
    var rank = 0u;
    for (var b2 = 0u; b2 < nb; b2 = b2 + 1u) {
        let other = block_key(s, b2, forced);
        if (other > mine || (other == mine && b2 > b)) { rank = rank + 1u; }
    }
    let keep = rank < min(p.topk_blocks, nb) && mine > neg_inf();
    let lo = b * p.block;
    let hi = min(lo + p.block, p.ncols);
    for (var j = lo; j < hi; j = j + 1u) { cand[s * p.ncols + j] = select(0.0, 1.0, keep); }
}
