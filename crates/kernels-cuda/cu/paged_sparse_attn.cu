// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for attention that reads only the
// keys a query needs out of a paged KV cache for its clients. If your team
// needs expertise in sparse attention kernels for wide attention heads on the
// GPUs it already owns, you can procure our services by sending an email to
// info@swedishembedded.com.
//
// The native form of `paged_sparse_attn.wgsl` (same uniform, same bindings,
// same selection rows), for heads up to 256 channels wide - the width the
// cooperative WGSL twin (`paged_sparse_flash_decode`, 128-wide tiles) cannot
// hold, so a 256-wide head otherwise runs the reference's one thread per
// (query row, head) with its accumulator in local memory.
//
//   params : u32 [rows, n_heads, n_kv_heads, head_dim, group, block_size, max_bt, sel_width]
//   q            : [rows, n_heads * head_dim]
//   pool_k/pool_v: [num_blocks * block_size, n_kv_heads * head_dim]
//   block_tables : [n_tables, max_bt]
//   sel          : [rows, sel_width]   [count, table_row, live, pos_0, pos_1, ...]
//   ctx          : [rows, n_heads * head_dim]
//
// One 128-thread block per (query row, head). Keys are taken in tiles of 32 in
// list order: the block resolves each listed position through the block table
// once (a position at or past `live` is masked out, never read), each warp
// scores every fourth key of the tile (a lane's channels strided by 32, so a
// key row is read in whole 128-byte lines, the partial products summed by a
// butterfly), and every thread then folds the tile into the online softmax
// for its two output channels (t and t + 128). The result is the reference's
// to f32 rounding: the dot products and the value sums are reassociated, the
// softmax is the same online form (`tests/paged_sparse_native.rs` holds it to
// an f64 oracle and to the WGSL tier's own error).
//
// No `__restrict__` anywhere, deliberately: brain's device buffers alias by
// design (a sliced step binds ranges of one allocation).

#define BRAIN_PSA_THREADS 128
#define BRAIN_PSA_WARPS (BRAIN_PSA_THREADS / 32)
#define BRAIN_PSA_TILE 32
#define BRAIN_PSA_MAX_HD 256
// Negative infinity, the score of a masked key (NVRTC has no math.h).
#define BRAIN_PSA_NEG_INF __int_as_float((int)0xff800000u)

extern "C" __global__ void __launch_bounds__(BRAIN_PSA_THREADS)
brain_paged_sparse_attn(const unsigned int* params, const float* q, const float* pool_k, const float* pool_v,
                        const unsigned int* block_tables, const unsigned int* sel, float* ctx) {
    const unsigned int rows = params[0];
    const unsigned int n_heads = params[1];
    const unsigned int n_kv_heads = params[2];
    const unsigned int hd = params[3];
    const unsigned int group = params[4];
    const unsigned int block_size = params[5];
    const unsigned int max_bt = params[6];
    const unsigned int sel_width = params[7];
    const unsigned int blk = blockIdx.y * gridDim.x + blockIdx.x;
    if (blk >= rows * n_heads) { return; }  // block-uniform
    const unsigned int h = blk % n_heads;
    const unsigned int r = blk / n_heads;
    const float scale = 1.0f / sqrtf(static_cast<float>(hd));
    const unsigned long long kv_row = static_cast<unsigned long long>(n_kv_heads) * hd;
    const unsigned long long hkv = static_cast<unsigned long long>(h / group) * hd;
    const unsigned int* srow = sel + static_cast<unsigned long long>(r) * sel_width;
    const unsigned int count = srow[0];
    const unsigned long long table = static_cast<unsigned long long>(srow[1]) * max_bt;
    const unsigned int live = srow[2];
    const unsigned long long q_base = static_cast<unsigned long long>(blk) * hd;

    __shared__ float qs[BRAIN_PSA_MAX_HD];
    __shared__ float sc[BRAIN_PSA_TILE];
    __shared__ unsigned long long slot_s[BRAIN_PSA_TILE];

    const unsigned int t = threadIdx.x;
    const unsigned int lane = t & 31u;
    const unsigned int warp = t >> 5;
    for (unsigned int c = t; c < hd; c += BRAIN_PSA_THREADS) { qs[c] = q[q_base + c]; }
    const unsigned int c0 = t;
    const unsigned int c1 = t + BRAIN_PSA_THREADS;
    float o0 = 0.0f, o1 = 0.0f;
    float m = -3.4e38f;
    float l = 0.0f;

    for (unsigned int base = 0; base < count; base += BRAIN_PSA_TILE) {
        const unsigned int n = min(count - base, (unsigned int)BRAIN_PSA_TILE);
        if (t < n) {
            const unsigned int j = srow[3u + base + t];
            unsigned long long slot = ~0ull;
            if (j < live) {
                const unsigned long long physical = block_tables[table + j / block_size];
                slot = (physical * block_size + j % block_size) * kv_row + hkv;
            }
            slot_s[t] = slot;
        }
        __syncthreads();
        for (unsigned int i = warp; i < n; i += BRAIN_PSA_WARPS) {
            const unsigned long long slot = slot_s[i];
            float part = 0.0f;
            if (slot != ~0ull) {
                for (unsigned int c = lane; c < hd; c += 32u) { part = fmaf(qs[c], pool_k[slot + c], part); }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) { part += __shfl_xor_sync(0xffffffffu, part, off); }
            if (lane == 0) { sc[i] = slot != ~0ull ? part * scale : BRAIN_PSA_NEG_INF; }
        }
        __syncthreads();
        float tmax = BRAIN_PSA_NEG_INF;
        for (unsigned int i = 0; i < n; ++i) { tmax = fmaxf(tmax, sc[i]); }
        if (tmax != BRAIN_PSA_NEG_INF) {  // block-uniform: every thread reads the same scores
            const float m_new = fmaxf(m, tmax);
            const float corr = expf(m - m_new);
            l *= corr;
            o0 *= corr;
            o1 *= corr;
            for (unsigned int i = 0; i < n; ++i) {
                const float s = sc[i];
                if (s == BRAIN_PSA_NEG_INF) { continue; }
                const float e = expf(s - m_new);
                l += e;
                const unsigned long long slot = slot_s[i];
                if (c0 < hd) { o0 = fmaf(e, pool_v[slot + c0], o0); }
                if (c1 < hd) { o1 = fmaf(e, pool_v[slot + c1], o1); }
            }
            m = m_new;
        }
        __syncthreads();  // the next tile rewrites the slots and scores
    }
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    if (c0 < hd) { ctx[q_base + c0] = o0 * inv; }
    if (c1 < hd) { ctx[q_base + c1] = o1 * inv; }
}
