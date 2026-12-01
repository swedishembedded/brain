// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Sparse multi-query attention over an index list per query (negative = masked), one shared K==V row set, a per-head sink logit in the denominator, head_dim <= 512
// @how   one thread per (query, head), online softmax over 64-index blocks, no barrier
// @opt   1
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// DeepSeek V4's `sparse_attn` (`inference/kernel.py` `sparse_attn_kernel`), computed the way that kernel computes it:
// every query row m has `topk` indices into ONE set of KV rows that serve as both keys and values (multi-query, K ==
// V), every head h of the query attends the same gathered rows, and a learned per-head sink logit joins only the
// denominator:
//   s_n = scale * <q[m,h], kv[idx[m,n]]>            (idx < 0 or >= kv_rows: masked, it takes no part)
//   o[m,h] = sum_n e^{s_n - M} kv[idx[m,n]] / (sum_n e^{s_n - M} + e^{sink[h] - M})
// The running max starts at -1e30 (finite: a row with no valid index gives 0, not NaN) and advances per block of 64
// indices, as the reference's online softmax does: per block M' = max(M, max s), the accumulators rescale by
// e^{M - M'}, p_n = e^{s_n - M'} feeds the denominator in f32.
// `mode` 0 is the exact f32 form. `mode` 1 reproduces the reference's bf16 numerics: p_n is rounded to bf16 (nearest,
// ties to even) before the PV product (`acc_s_cast`, kernel.py:377-380) while the denominator keeps the f32 p_n, and
// the output is rounded to bf16 (the kernel writes `o` as bf16). Host reference:
// `model::sparse_attn_sink::sparse_attn_sink_host`, to f32 rounding of exp.
//
// Reference tier: one invocation walks every index and holds the head_dim accumulator in a function-scope array
// (local memory for head_dim 512), so it is slow by construction and runs on every backend including the CPU JIT.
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

const MAX_HD: u32 = 512u;
const BLOCK: u32 = 64u;

fn bf16_round(v: f32) -> f32 {
    let b = bitcast<u32>(v);
    return bitcast<f32>((b + 0x7FFFu + ((b >> 16u) & 1u)) & 0xFFFF0000u);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let t = gid.y * (nwg.x * 64u) + gid.x;
    if (t >= p.rows * p.heads) { return; }
    let h = t % p.heads;
    let m = t / p.heads;
    let hd = p.head_dim;
    let qb = t * hd;

    var acc: array<f32, 512>;
    for (var d = 0u; d < MAX_HD; d = d + 1u) { acc[d] = 0.0; }
    var s: array<f32, 64>;
    var rowv: array<i32, 64>;
    var mx = -1e30;
    var sum = 0.0;

    for (var b0 = 0u; b0 < p.topk; b0 = b0 + BLOCK) {
        var bmax = mx;
        for (var i = 0u; i < BLOCK; i = i + 1u) {
            var r = -1;
            if (b0 + i < p.topk) {
                r = idx[m * p.topk + b0 + i];
                if (r >= i32(p.kv_rows)) { r = -1; }
            }
            rowv[i] = r;
            s[i] = 0.0;
            if (r >= 0) {
                let kb = u32(r) * hd;
                var dot = 0.0;
                for (var d = 0u; d < hd; d = d + 1u) { dot = dot + q[qb + d] * kv[kb + d]; }
                s[i] = dot * p.scale;
                bmax = max(bmax, s[i]);
            }
        }
        let alpha = exp(mx - bmax);
        mx = bmax;
        var bsum = 0.0;
        for (var d = 0u; d < hd; d = d + 1u) { acc[d] = acc[d] * alpha; }
        for (var i = 0u; i < BLOCK; i = i + 1u) {
            let r = rowv[i];
            if (r < 0) { continue; }
            let pn = exp(s[i] - mx);
            bsum = bsum + pn;
            var pv = pn;
            if (p.mode == 1u) { pv = bf16_round(pn); }
            let kb = u32(r) * hd;
            for (var d = 0u; d < hd; d = d + 1u) { acc[d] = acc[d] + pv * kv[kb + d]; }
        }
        sum = sum * alpha + bsum;
    }
    sum = sum + exp(sink[h] - mx);
    for (var d = 0u; d < hd; d = d + 1u) {
        var o = acc[d] / sum;
        if (p.mode == 1u) { o = bf16_round(o); }
        out[qb + d] = o;
    }
}
