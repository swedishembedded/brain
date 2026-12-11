// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  QSA selection rows: each query's selected key groups expanded to their tokens, then its open group's tokens, as sparse attention selection rows
// @how   one thread per output word, binary search for the row's selected-group count
// @opt   3
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype n/a
//
// Swedish Embedded AB implements solutions for long-context attention whose cost is set by a token budget for its
// clients. If your team needs expertise in sparse attention indexers then you can procure our services by sending an
// email to info@swedishembedded.com.
//
// Qwen Sparse Attention's read (`model::qsa::QsaCache::select`) as the rows the paged sparse attention kernels read
// (`paged_sparse_attn.wgsl`, `paged_sparse_flash_decode.wgsl`). Query row `r` sits at position `pos = start + r`;
// `complete = (pos + 1) / ratio` groups are pooled for it. Its group list `idx[r]` (`index_topk_list.wgsl`: `k`
// ascending group ids, `-1` padding at the end) gives `v` selected groups; its row is
//
//   [count, table_row = 0, live = pos + 1, tokens of the v groups in list order, complete * ratio .. pos]
//
// with `count = v * ratio + pos + 1 - complete * ratio`. Words past `count` are written 0 and never read. `k` may be
// 0 (no group is complete for any row of the call): every row is then its open tokens only, and `idx` is not read.
//
//   idx : [rows, k] i32 words (read as u32)   sel : [rows, width] u32 (width includes the 3-word header)
//   params : rows, k, ratio, start, width
//
// Dispatch: rows * width threads.

struct Params {
    rows: u32,
    k: u32,
    ratio: u32,
    start: u32,
    width: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       idx: array<u32>;
@group(0) @binding(2) var<storage, read_write> sel: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * (nwg.x * 64u) + gid.x;
    if (i >= p.rows * p.width) { return; }
    let r = i / p.width;
    let s = i % p.width;
    let pos = p.start + r;
    let open_first = (pos + 1u) / p.ratio * p.ratio;
    // The selected groups are a prefix of the row (`-1` only trails): find its length.
    var lo = 0u;
    var hi = p.k;
    while (lo < hi) {
        let mid = (lo + hi) / 2u;
        if (bitcast<i32>(idx[r * p.k + mid]) >= 0) { lo = mid + 1u; } else { hi = mid; }
    }
    let picked = lo * p.ratio;
    let count = picked + pos + 1u - open_first;
    var word = 0u;
    if (s == 0u) {
        word = count;
    } else if (s == 2u) {
        word = pos + 1u;
    } else if (s >= 3u && s - 3u < count) {
        let slot = s - 3u;
        if (slot < picked) {
            word = idx[r * p.k + slot / p.ratio] * p.ratio + slot % p.ratio;
        } else {
            word = open_first + slot - picked;
        }
    }
    sel[i] = word;
}
