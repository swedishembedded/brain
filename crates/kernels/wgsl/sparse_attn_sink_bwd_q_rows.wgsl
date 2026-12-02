// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Backward of sparse_attn_sink for the queries, one WORKGROUP per (query, head) - the cooperative twin of sparse_attn_sink_bwd_q
// @how   64 lanes split head_dim; per block of 64 indices both dot products as lane partials folded in workgroup memory, ordered folds of the max and sums
// @opt   4
// @cpu   no
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// `sparse_attn_sink_bwd_q.wgsl`'s contract (same `Params`, bindings and outputs: `pds`, `dq`, `dsink`), computed by the
// 64 lanes of a workgroup instead of one thread per (query, head), which walks every index's key row serially three
// times at a few percent of the memory bandwidth. Lane `l` owns channels `l, l + 64, ...` of the query, `do`, `dq` and
// every key row read (coalesced across the lanes), and the index slots `n` with `n % 64 == l` (their `pds` entries,
// which only it writes and reads back).
//
// Pass 1, per block of 64 indices, 16 rows at a time: every lane's partials of `<q, kv[idx_n]>` and `<do, kv[idx_n]>`
// into workgroup memory; lane `i` folds row `i`'s 64 partials in ascending lane order into `s_n = scale * <q, kv>` and
// `dp_n = <do, kv>` (held in `pds`) and keeps the maximum of its valid scores. The maximum `M` over the lanes, then
// `Z = sum_n e^{s_n - M} + e^{sink - M}` and `D = sum_n p_n dp_n` from per-lane sums folded in ascending lane order.
// Pass 2, per block: `p_n = e^{s_n - M} / Z`, `ds_n = p_n (dp_n - D)` into `pds`, the block's `ds` staged in workgroup
// memory, and `dq += scale * ds_n * kv[idx_n]` over the block in index order on every lane's channels. Only the sums'
// order differs from the reference tier, so the two agree to f32 rounding of those sums.
// Host reference: `model::sparse_attn_sink::sparse_attn_sink_bwd_host`.
//
// Dispatch: `rows * heads` workgroups of 64. Selected by `select::Op::SparseAttention` where the device has workgroup
// reductions (`model::sparse_attn_sink::sparse_attn_sink_bwd_steps`).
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

const LANES: u32 = 64u;
const BLOCK: u32 = 64u;
// Block rows whose partials are staged at a time (workgroup memory: 2 x SUB x LANES words).
const SUB: u32 = 16u;
// Channels a lane owns: head_dim <= 512 = 8 * LANES.
const CH: u32 = 8u;

var<workgroup> part_s: array<f32, 1024>;  // [SUB block rows][LANES] partials of <q, kv>
var<workgroup> part_d: array<f32, 1024>;  // [SUB block rows][LANES] partials of <do, kv>
var<workgroup> rowv: array<i32, 64>;      // the block's KV rows (-1 masked)
var<workgroup> dsb: array<f32, 64>;       // the block's ds
var<workgroup> red: array<f32, 128>;      // per-lane values to fold

fn row_at(m: u32, n: u32) -> i32 {
    if (n >= p.topk) { return -1; }
    let r = idx[m * p.topk + n];
    if (r >= i32(p.kv_rows)) { return -1; }
    return r;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let t = wg.y * nwg.x + wg.x;
    // uniform per workgroup: the whole workgroup leaves together
    if (t >= p.rows * p.heads) { return; }
    let lane = li.x;
    let h = t % p.heads;
    let m = t / p.heads;
    let hd = p.head_dim;
    let qb = t * hd;
    let pb = t * p.topk;

    var qv: array<f32, 8>;
    var dv: array<f32, 8>;
    for (var j = 0u; j < CH; j = j + 1u) {
        let c = lane + j * LANES;
        qv[j] = 0.0;
        dv[j] = 0.0;
        if (c < hd) { qv[j] = q[qb + c]; dv[j] = dout[qb + c]; }
    }

    // pass 1: scores and dp of the lane's own slots, the lane's maximum and count of valid slots
    var mx = -1e30;
    var valid = 0.0;
    for (var b0 = 0u; b0 < p.topk; b0 = b0 + BLOCK) {
        rowv[lane] = row_at(m, b0 + lane);
        workgroupBarrier();
        for (var sub = 0u; sub < BLOCK / SUB; sub = sub + 1u) {
            for (var i = 0u; i < SUB; i = i + 1u) {
                let rr = rowv[sub * SUB + i];
                var ps = 0.0;
                var pd = 0.0;
                if (rr >= 0) {
                    let kb = u32(rr) * hd;
                    for (var j = 0u; j < CH; j = j + 1u) {
                        let c = lane + j * LANES;
                        if (c < hd) {
                            let kvc = kv[kb + c];
                            ps = ps + qv[j] * kvc;
                            pd = pd + dv[j] * kvc;
                        }
                    }
                }
                part_s[i * LANES + lane] = ps;
                part_d[i * LANES + lane] = pd;
            }
            workgroupBarrier();
            // lane `sub * SUB + i` folds block row `sub * SUB + i`: every lane owns block row `lane`
            if (lane >= sub * SUB && lane < (sub + 1u) * SUB) {
                let i = lane - sub * SUB;
                let n = b0 + lane;
                if (n < p.topk) {
                    var sc = 0.0;
                    var dp = 0.0;
                    if (rowv[lane] >= 0) {
                        var dot = 0.0;
                        var dotd = 0.0;
                        for (var l = 0u; l < LANES; l = l + 1u) {
                            dot = dot + part_s[i * LANES + l];
                            dotd = dotd + part_d[i * LANES + l];
                        }
                        sc = dot * p.scale;
                        dp = dotd;
                        mx = max(mx, sc);
                        valid = valid + 1.0;
                    }
                    pds[2u * (pb + n)] = sc;
                    pds[2u * (pb + n) + 1u] = dp;
                }
            }
            workgroupBarrier();
        }
    }

    // the maximum and the count over the lanes
    red[lane] = mx;
    red[LANES + lane] = valid;
    workgroupBarrier();
    var gm = -1e30;
    var nv = 0.0;
    for (var l = 0u; l < LANES; l = l + 1u) {
        gm = max(gm, red[l]);
        nv = nv + red[LANES + l];
    }
    workgroupBarrier();
    // a row with no valid slot (`nv == 0`) runs on without a branch around the barriers below: its slots and `dq` come
    // out 0 (no valid slot contributes) and its sink gradient is written 0 at the end

    // Z and sum_n e^{s_n - M} dp_n over the lane's slots, folded over the lanes in order
    var z = 0.0;
    var w = 0.0;
    for (var n = lane; n < p.topk; n = n + LANES) {
        if (row_at(m, n) >= 0) {
            let e = exp(pds[2u * (pb + n)] - gm);
            z = z + e;
            w = w + e * pds[2u * (pb + n) + 1u];
        }
    }
    red[lane] = z;
    red[LANES + lane] = w;
    workgroupBarrier();
    var zt = 0.0;
    var wt = 0.0;
    for (var l = 0u; l < LANES; l = l + 1u) {
        zt = zt + red[l];
        wt = wt + red[LANES + l];
    }
    let es = exp(sink[h] - gm);
    zt = zt + es;
    let dd = wt / zt;

    // pass 2: p and ds of the lane's slots, dq over each block in index order
    var acc: array<f32, 8>;
    for (var j = 0u; j < CH; j = j + 1u) { acc[j] = 0.0; }
    for (var b0 = 0u; b0 < p.topk; b0 = b0 + BLOCK) {
        let n = b0 + lane;
        let r = row_at(m, n);
        var dsn = 0.0;
        if (n < p.topk) {
            var pn = 0.0;
            if (r >= 0) {
                pn = exp(pds[2u * (pb + n)] - gm) / zt;
                dsn = pn * (pds[2u * (pb + n) + 1u] - dd);
            }
            pds[2u * (pb + n)] = pn;
            pds[2u * (pb + n) + 1u] = dsn;
        }
        rowv[lane] = r;
        dsb[lane] = dsn;
        workgroupBarrier();
        for (var i = 0u; i < BLOCK; i = i + 1u) {
            let rr = rowv[i];
            if (rr < 0) { continue; }
            let c0 = p.scale * dsb[i];
            let kb = u32(rr) * hd;
            for (var j = 0u; j < CH; j = j + 1u) {
                let c = lane + j * LANES;
                if (c < hd) { acc[j] = acc[j] + c0 * kv[kb + c]; }
            }
        }
        // every lane has read this block's rows and ds before the next block writes them
        workgroupBarrier();
    }
    for (var j = 0u; j < CH; j = j + 1u) {
        let c = lane + j * LANES;
        if (c < hd) { dq[qb + c] = acc[j]; }
    }
    if (lane == 0u) {
        if (nv == 0.0) {
            // the forward's output is 0 whatever q, kv and the sink are
            dsink[t] = 0.0;
        } else {
            dsink[t] = -(es / zt) * dd;
        }
    }
}
