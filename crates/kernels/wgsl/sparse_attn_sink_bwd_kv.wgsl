// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Backward of sparse_attn_sink for the shared K==V rows: each KV row's gradient gathered over the (query, slot) pairs that index it
// @how   one thread per KV element, serial over the row's inverse index list and the heads, no atomics
// @opt   1
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// The KV half of the adjoint of `sparse_attn_sink.wgsl` (mode 0): a KV row serves every head of every query whose list
// holds it, as a key (through the score) and as a value, so
//   dkv[r] = sum_{(m, n): idx[m, n] = r} sum_h ( p[m,h,n] * do[m,h] + scale * ds[m,h,n] * q[m,h] )
// with (p, ds) from `sparse_attn_sink_bwd_q` (`pds`). The pairs that index row r are its inverse list, built by the
// caller from the index list (`model::sparse_attn_sink::inverse_lists`: `inv_off[r] .. inv_off[r + 1]` of `inv_ent`,
// each entry `m * topk + n`), so the sum is a gather and needs no atomics. `acc` 1 adds into `dkv`, 0 writes it.
//
//   q, do : [rows, heads, head_dim]   pds : [rows, heads, topk, 2]   inv_off : [kv_rows + 1] u32   inv_ent : u32
//   dkv : [kv_rows, head_dim]
//   params : [rows, heads, head_dim, topk, kv_rows, scale (f32 bits), acc]

struct Params {
    rows: u32,
    heads: u32,
    head_dim: u32,
    topk: u32,
    kv_rows: u32,
    scale: f32,
    acc: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       q:       array<f32>;
@group(0) @binding(2) var<storage, read>       dout:    array<f32>;
@group(0) @binding(3) var<storage, read>       pds:     array<f32>;
@group(0) @binding(4) var<storage, read>       inv_off: array<u32>;
@group(0) @binding(5) var<storage, read>       inv_ent: array<u32>;
@group(0) @binding(6) var<storage, read_write> dkv:     array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let t = gid.y * (nwg.x * 64u) + gid.x;
    let hd = p.head_dim;
    if (t >= p.kv_rows * hd) { return; }
    let r = t / hd;
    let c = t % hd;
    var acc = 0.0;
    for (var e = inv_off[r]; e < inv_off[r + 1u]; e = e + 1u) {
        let ent = inv_ent[e];
        let m = ent / p.topk;
        let n = ent % p.topk;
        for (var h = 0u; h < p.heads; h = h + 1u) {
            let b = m * p.heads + h;
            let i = 2u * (b * p.topk + n);
            acc = acc + pds[i] * dout[b * hd + c] + p.scale * pds[i + 1u] * q[b * hd + c];
        }
    }
    if (p.acc == 1u) {
        dkv[t] = dkv[t] + acc;
    } else {
        dkv[t] = acc;
    }
}
