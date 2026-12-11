// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Paged attention over a per-query list of selected key positions (sparse attention read), the reference tier
// @how   one thread per (query row, head), online softmax over the listed keys, no barrier
// @opt   1
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// Swedish Embedded AB implements attention that reads only the keys a query needs out of a paged KV cache, for
// clients whose contexts outgrow dense attention. If your team needs expertise in sparse GPU attention kernels, you
// can procure our services by sending an email to info@swedishembedded.com.
//
// `paged_sparse_flash_decode.wgsl`'s contract (same `Params`, same bindings, same selection rows) computed by one
// invocation per (query row, head), so it runs on every backend including the CPU JIT, which cannot run the flash
// kernel's five barriers. Query row `r`'s selection row is `sel[r * sel_width ..]` = `[count, table_row, live,
// pos_0, pos_1, ...]`; it reads exactly the `count` listed logical positions through block-table row `table_row`,
// a position at or past `live` masked out. Per head:
//
//   s_j = <q[r, h], k[pos_j, h / group]> / sqrt(head_dim)
//   ctx[r, h] = sum_j e^{s_j - M} v[pos_j, h / group] / sum_j e^{s_j - M}      (0 when nothing is read)
//
// as an online softmax in list order (the running max and the accumulators rescale when a larger score arrives).
// Where `select::Op::SparseAttention` picks the cooperative form on a device, the flash kernel runs instead (its
// twin in `gpu_core::upgrade`); the two agree to f32 rounding of the dot products and sums.
//
//   q            : [rows, n_heads * head_dim]
//   pool_k/pool_v: [num_blocks * block_size, n_kv_heads * head_dim]  (paged pool)
//   block_tables : [n_tables, max_bt]  physical block per logical block
//   sel          : [rows, sel_width]   3-word header, then logical positions
//   ctx          : [rows, n_heads * head_dim]
//
// Dispatch: rows * n_heads threads. The head-wide accumulator is a function-scope array (head_dim <= 256, the
// widest head a model reads through this tier: Qwen4's QSA heads are 256 wide).

const HD: u32 = 256u;

struct Params {
    rows: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,     // <= 128
    group: u32,        // n_heads / n_kv_heads
    block_size: u32,
    max_bt: u32,       // block_tables row stride (blocks per sequence)
    sel_width: u32,    // sel row stride, header included
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       q:            array<f32>;
@group(0) @binding(2) var<storage, read>       pool_k:       array<f32>;
@group(0) @binding(3) var<storage, read>       pool_v:       array<f32>;
@group(0) @binding(4) var<storage, read>       block_tables: array<u32>;
@group(0) @binding(5) var<storage, read>       sel:          array<u32>;
@group(0) @binding(6) var<storage, read_write> ctx:          array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let t = gid.y * (nwg.x * 64u) + gid.x;
    if (t >= p.rows * p.n_heads) { return; }
    let h = t % p.n_heads;
    let r = t / p.n_heads;
    let hd = p.head_dim;
    let scale = inverseSqrt(f32(hd));
    let kv_row = p.n_kv_heads * hd;
    let q_base = t * hd;
    let hkv = (h / p.group) * hd;
    let count = sel[r * p.sel_width];
    let table = sel[r * p.sel_width + 1u] * p.max_bt;
    let live = sel[r * p.sel_width + 2u];
    let sel_base = r * p.sel_width + 3u;

    var acc: array<f32, HD>;
    for (var c = 0u; c < hd; c = c + 1u) { acc[c] = 0.0; }
    var m = -3.4e38;
    var l = 0.0;
    for (var i = 0u; i < count; i = i + 1u) {
        let j = sel[sel_base + i];
        if (j >= live) { continue; }
        let physical = block_tables[table + j / p.block_size];
        let slot = (physical * p.block_size + j % p.block_size) * kv_row + hkv;
        var dot = 0.0;
        for (var c = 0u; c < hd; c = c + 1u) { dot = dot + q[q_base + c] * pool_k[slot + c]; }
        let s = dot * scale;
        let m_new = max(m, s);
        let corr = exp(m - m_new);
        let e = exp(s - m_new);
        l = l * corr + e;
        m = m_new;
        for (var c = 0u; c < hd; c = c + 1u) { acc[c] = acc[c] * corr + e * pool_v[slot + c]; }
    }
    let inv = select(0.0, 1.0 / l, l > 0.0);
    for (var c = 0u; c < hd; c = c + 1u) { ctx[q_base + c] = acc[c] * inv; }
}
