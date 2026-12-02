// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Backward of sparse_attn_sink for the queries: each (query, head)'s probabilities and score gradients over its index list, dq, and the sink logit's gradient per row
// @how   one thread per (query, head), three serial passes over the index list, no barrier
// @opt   1
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// The adjoint of `sparse_attn_sink.wgsl` in its exact f32 form (mode 0). With s_n = scale * <q, kv[idx[n]]> over the
// valid indices, M = max(-1e30, max_n s_n), Z = sum_n e^{s_n - M} + e^{sink - M}, p_n = e^{s_n - M} / Z and
// o = sum_n p_n kv[idx[n]] (the sink adds no value):
//   dp_n = <do, kv[idx[n]]>,  D = sum_n p_n dp_n (= <do, o>),  ds_n = p_n (dp_n - D)
//   dq = scale * sum_n ds_n kv[idx[n]]                      (written)
//   dsink_row[m, h] = -(e^{sink - M} / Z) * D               (one value per row and head; the caller sums the rows)
// A row with no valid index has output 0 whatever its inputs, so every gradient of it is 0.
//   pds[m, h, n] = (p_n, ds_n)                              (0 at a masked slot), read by `sparse_attn_sink_bwd_kv`
// The forward's running maximum per 64-index block and this single maximum give the same p_n to f32 rounding.
// Host reference: `model::sparse_attn_sink::sparse_attn_sink_bwd_host`.
//
//   q, do, dq : [rows, heads, head_dim]   kv : [kv_rows, head_dim]   sink : [heads]   idx : [rows, topk] i32
//   pds : [rows, heads, topk, 2]   dsink : [rows, heads]
//   params : [rows, heads, head_dim, topk, kv_rows, scale (f32 bits)]

struct Params {
    rows: u32,
    heads: u32,
    head_dim: u32,
    topk: u32,
    kv_rows: u32,
    scale: f32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       q:     array<f32>;
@group(0) @binding(2) var<storage, read>       kv:    array<f32>;
@group(0) @binding(3) var<storage, read>       sink:  array<f32>;
@group(0) @binding(4) var<storage, read>       idx:   array<i32>;
@group(0) @binding(5) var<storage, read>       dout:  array<f32>;
@group(0) @binding(6) var<storage, read_write> pds:   array<f32>;
@group(0) @binding(7) var<storage, read_write> dq:    array<f32>;
@group(0) @binding(8) var<storage, read_write> dsink: array<f32>;

fn row_of(m: u32, n: u32) -> i32 {
    let r = idx[m * p.topk + n];
    if (r >= i32(p.kv_rows)) { return -1; }
    return r;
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
    let pb = t * p.topk;

    // scores (held in the p slot until the probabilities replace them) and their maximum
    var mx = -1e30;
    var valid = 0u;
    for (var n = 0u; n < p.topk; n = n + 1u) {
        let r = row_of(m, n);
        var sc = 0.0;
        if (r >= 0) {
            valid = valid + 1u;
            let kb = u32(r) * hd;
            var dot = 0.0;
            for (var d = 0u; d < hd; d = d + 1u) { dot = dot + q[qb + d] * kv[kb + d]; }
            sc = dot * p.scale;
            mx = max(mx, sc);
        }
        pds[2u * (pb + n)] = sc;
    }
    if (valid == 0u) {
        // the forward's output is 0 whatever q, kv and the sink are
        for (var n = 0u; n < p.topk; n = n + 1u) {
            pds[2u * (pb + n)] = 0.0;
            pds[2u * (pb + n) + 1u] = 0.0;
        }
        for (var d = 0u; d < hd; d = d + 1u) { dq[qb + d] = 0.0; }
        dsink[t] = 0.0;
        return;
    }
    var z = 0.0;
    for (var n = 0u; n < p.topk; n = n + 1u) {
        if (row_of(m, n) >= 0) { z = z + exp(pds[2u * (pb + n)] - mx); }
    }
    let es = exp(sink[h] - mx);
    z = z + es;
    // probabilities, dp and D
    var dd = 0.0;
    for (var n = 0u; n < p.topk; n = n + 1u) {
        let r = row_of(m, n);
        var pn = 0.0;
        var dp = 0.0;
        if (r >= 0) {
            pn = exp(pds[2u * (pb + n)] - mx) / z;
            let kb = u32(r) * hd;
            for (var d = 0u; d < hd; d = d + 1u) { dp = dp + dout[qb + d] * kv[kb + d]; }
            dd = dd + pn * dp;
        }
        pds[2u * (pb + n)] = pn;
        pds[2u * (pb + n) + 1u] = dp;
    }
    for (var d = 0u; d < hd; d = d + 1u) { dq[qb + d] = 0.0; }
    for (var n = 0u; n < p.topk; n = n + 1u) {
        let r = row_of(m, n);
        if (r < 0) { continue; }
        let pn = pds[2u * (pb + n)];
        let ds = pn * (pds[2u * (pb + n) + 1u] - dd);
        pds[2u * (pb + n) + 1u] = ds;
        let kb = u32(r) * hd;
        let c = p.scale * ds;
        for (var d = 0u; d < hd; d = d + 1u) { dq[qb + d] = dq[qb + d] + c * kv[kb + d]; }
    }
    dsink[t] = -(es / z) * dd;
}
