// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Sparse multi-query attention with a sink logit, one WORKGROUP per (query, head) - the cooperative twin of sparse_attn_sink
// @how   64 lanes split head_dim, a block's 64 scores staged in workgroup memory, online softmax over 64-index blocks, ordered folds
// @opt   4
// @cpu   no
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// `sparse_attn_sink.wgsl`'s contract (same `Params`, bindings and output), computed by the 64 lanes of a workgroup
// instead of one thread per (query, head). The reference thread holds a 512-wide accumulator in local memory and walks
// every index's key row serially, so a decode step runs `heads` threads at a few percent of the memory bandwidth; here
// lane `l` owns channels `l, l + 64, ...` of the query, the accumulator and every key row it reads (coalesced across
// the lanes).
//
// Per block of 64 indices (the reference's softmax block): every lane forms its partial dot product with each of the
// block's key rows (its channels in ascending order) into workgroup memory, 32 rows at a time; lane `i` folds row `i`'s
// 64 partials in ascending lane order into the score `s_i = scale * <q, kv[idx_i]>`. Then, as the reference: the block
// maximum over the valid indices, the rescale of the accumulators and the running sum by `e^{M - M'}`, and, in index
// order, `p_n = e^{s_n - M'}` into the block sum and `p_n * kv[idx_n]` into each lane's channels (`mode` 1 rounds `p_n`
// to bf16 for the product and the output to bf16, as the reference kernel does). Only the dot products' summation
// order differs from the reference tier (64 lane partials folded), so the two agree to f32 rounding of those sums.
//
// Dispatch: `rows * heads` workgroups of 64. Selected by `select::Op::SparseAttention` where the device has workgroup
// reductions (`model::sparse_attn_sink::sparse_attn_sink_step`).
//
//   q   : [rows, heads, head_dim]   kv : [kv_rows, head_dim]   sink : [heads]   idx : [rows, topk] i32
//   out : [rows, heads, head_dim]
//   params : [rows, heads, head_dim, topk, kv_rows, scale (f32 bits), mode]

struct Params {
    rows: u32,
    heads: u32,
    head_dim: u32,
    topk: u32,
    kv_rows: u32,
    scale: f32,
    mode: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       q:    array<f32>;
@group(0) @binding(2) var<storage, read>       kv:   array<f32>;
@group(0) @binding(3) var<storage, read>       sink: array<f32>;
@group(0) @binding(4) var<storage, read>       idx:  array<i32>;
@group(0) @binding(5) var<storage, read_write> out:  array<f32>;

const LANES: u32 = 64u;
const BLOCK: u32 = 64u;
const HALF: u32 = 32u;
// Channels a lane owns: head_dim <= 512 = 8 * LANES.
const CH: u32 = 8u;

var<workgroup> part: array<f32, 2048>;   // [HALF block rows][LANES] partial dot products
var<workgroup> score: array<f32, 64>;    // the block's scores
var<workgroup> rowv: array<i32, 64>;     // the block's KV rows (-1 masked)

fn bf16_round(v: f32) -> f32 {
    let b = bitcast<u32>(v);
    return bitcast<f32>((b + 0x7FFFu + ((b >> 16u) & 1u)) & 0xFFFF0000u);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let t = wg.y * nwg.x + wg.x;
    if (t >= p.rows * p.heads) { return; }
    let lane = li.x;
    let h = t % p.heads;
    let m = t / p.heads;
    let hd = p.head_dim;
    let qb = t * hd;

    var qv: array<f32, 8>;
    var acc: array<f32, 8>;
    for (var j = 0u; j < CH; j = j + 1u) {
        let c = lane + j * LANES;
        qv[j] = 0.0;
        if (c < hd) { qv[j] = q[qb + c]; }
        acc[j] = 0.0;
    }
    var mx = -1e30;
    var sum = 0.0;

    for (var b0 = 0u; b0 < p.topk; b0 = b0 + BLOCK) {
        var r = -1;
        if (b0 + lane < p.topk) {
            r = idx[m * p.topk + b0 + lane];
            if (r >= i32(p.kv_rows)) { r = -1; }
        }
        rowv[lane] = r;
        workgroupBarrier();
        for (var half = 0u; half < 2u; half = half + 1u) {
            for (var i = 0u; i < HALF; i = i + 1u) {
                let rr = rowv[half * HALF + i];
                var d = 0.0;
                if (rr >= 0) {
                    let kb = u32(rr) * hd;
                    for (var j = 0u; j < CH; j = j + 1u) {
                        let c = lane + j * LANES;
                        if (c < hd) { d = d + qv[j] * kv[kb + c]; }
                    }
                }
                part[i * LANES + lane] = d;
            }
            workgroupBarrier();
            if (lane < HALF) {
                var dot = 0.0;
                for (var l = 0u; l < LANES; l = l + 1u) { dot = dot + part[lane * LANES + l]; }
                score[half * HALF + lane] = dot * p.scale;
            }
            workgroupBarrier();
        }
        var bmax = mx;
        for (var i = 0u; i < BLOCK; i = i + 1u) {
            if (rowv[i] >= 0) { bmax = max(bmax, score[i]); }
        }
        let alpha = exp(mx - bmax);
        mx = bmax;
        var bsum = 0.0;
        for (var j = 0u; j < CH; j = j + 1u) { acc[j] = acc[j] * alpha; }
        for (var i = 0u; i < BLOCK; i = i + 1u) {
            let rr = rowv[i];
            if (rr < 0) { continue; }
            let pn = exp(score[i] - mx);
            bsum = bsum + pn;
            var pv = pn;
            if (p.mode == 1u) { pv = bf16_round(pn); }
            let kb = u32(rr) * hd;
            for (var j = 0u; j < CH; j = j + 1u) {
                let c = lane + j * LANES;
                if (c < hd) { acc[j] = acc[j] + pv * kv[kb + c]; }
            }
        }
        sum = sum * alpha + bsum;
        // every lane has read this block's rows and scores before the next block writes them
        workgroupBarrier();
    }
    sum = sum + exp(sink[h] - mx);
    for (var j = 0u; j < CH; j = j + 1u) {
        let c = lane + j * LANES;
        if (c < hd) {
            var o = acc[j] / sum;
            if (p.mode == 1u) { o = bf16_round(o); }
            out[qb + c] = o;
        }
    }
}
