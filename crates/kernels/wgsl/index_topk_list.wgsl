// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Sparse index list: each row's flagged positions in ascending order, unreachable ones as -1, the rest offset
// @how   one thread per row, serial scan of the row
// @opt   1
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// The tail of DeepSeek V4 `Indexer.forward` (reference `model.py:579-581`): the top-k positions sorted ascending, then
//   idx[row, c] = j + offset   if j < len,  len = (start + row + 1) / ratio (the query's visible compressed length)
//               = -1           otherwise
// so the -1 entries sit at the end of a row. sel [rows, ncols] is `index_topk_select`'s membership; idx [rows, k] is
// an i32 index list (offset = where the compressed rows start in the attention's concatenated KV). Rows with fewer
// than k flags (never, when k <= ncols) are padded with -1.
// Params: rows, ncols, k, ratio, start, offset. Dispatch: rows threads.

struct Params { rows: u32, ncols: u32, k: u32, ratio: u32, start: u32, offset: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       sel: array<f32>;
@group(0) @binding(2) var<storage, read_write> idx: array<i32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let s = gid.y * (nwg.x * 64u) + gid.x;
    if (s >= p.rows) { return; }
    let len = (p.start + s + 1u) / p.ratio;
    var c = 0u;
    for (var j = 0u; j < p.ncols; j = j + 1u) {
        if (sel[s * p.ncols + j] > 0.5 && c < p.k) {
            idx[s * p.k + c] = select(-1, i32(j + p.offset), j < len);
            c = c + 1u;
        }
    }
    for (; c < p.k; c = c + 1u) { idx[s * p.k + c] = -1; }
}
