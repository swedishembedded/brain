// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Lightning indexer scores over compressed positions, with the per-query visibility mask
// @how   one thread per (query, compressed position), serial reduction over heads and head dim
// @opt   2
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// DeepSeek V4 `Indexer.forward` (reference `model.py:555-567`): for query row s at absolute position start + s and
// compressed position j < ncols,
//   score[s, j] = sum_h relu(q[s, h, :] . k[j, :]) * w[s, h]      if j < (start + s + 1) / ratio
//               = -inf                                           otherwise (not yet compressed for this query)
// q [rows, heads * dim] (already rotated and fake-quantized), k [>= ncols, dim] the index keys (one shared head),
// w [rows, heads] the already scaled head weights. The same visibility rule serves a whole prefill (start = 0) and a
// single decode query (rows = 1, start = its position). Host reference: `model::lightning_index::host::scores`.
// Params: rows, heads, dim, ncols, ratio, start. Dispatch: rows * ncols threads.

struct Params { rows: u32, heads: u32, dim: u32, ncols: u32, ratio: u32, start: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       q:     array<f32>;
@group(0) @binding(2) var<storage, read>       k:     array<f32>;
@group(0) @binding(3) var<storage, read>       w:     array<f32>;
@group(0) @binding(4) var<storage, read_write> score: array<f32>;

fn neg_inf() -> f32 {
    var bits = 0xff800000u;
    return bitcast<f32>(bits);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * (nwg.x * 64u) + gid.x;
    if (idx >= p.rows * p.ncols) { return; }
    let s = idx / p.ncols;
    let j = idx % p.ncols;
    if (j >= (p.start + s + 1u) / p.ratio) {
        score[idx] = neg_inf();
        return;
    }
    var acc = 0.0;
    for (var h = 0u; h < p.heads; h = h + 1u) {
        let qb = (s * p.heads + h) * p.dim;
        var dot = 0.0;
        for (var e = 0u; e < p.dim; e = e + 1u) { dot = dot + q[qb + e] * k[j * p.dim + e]; }
        acc = acc + max(dot, 0.0) * w[s * p.heads + h];
    }
    score[idx] = acc;
}
