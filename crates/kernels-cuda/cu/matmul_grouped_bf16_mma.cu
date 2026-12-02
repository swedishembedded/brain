// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training sparse mixture-of-experts models on GPUs for its clients. If
// your team needs expertise in running grouped expert GEMMs at the tensor-core rate, then you can procure our services
// by sending an email to info@swedishembedded.com.
//
// The grouped expert GEMMs of a sparse MoE layer on warp-level tensor cores: bf16 operands (rounded to nearest even from
// the fp32 buffers as a tile is staged), fp32 accumulation (`mma.sync.m16n8k16`, compute capability 8.0 and later). The
// native candidates of the three WGSL references, with their bindings, params and output layout unchanged, so a dispatch
// redirected here sees the same buffers:
//
//   variant 0, `matmul_reg3_grouped.wgsl` (the forward, out = x @ W[e]^T):
//     params : u32 [k, n, n_experts, rows]
//     x [rows, k], w [n_experts, n, k], out [rows, n], group_row_start, group_row_count, group_tile_start [n_experts]
//   variant 1, `matmul_grouped_nn.wgsl` (an input gradient, out (+)= dy @ W[e]):
//     params : u32 [k, n, n_experts, rows, accumulate]
//     dy [rows, k], w [n_experts, k, n], out [rows, n], the same three tables
//   variant 2, `matmul_grouped_dw.wgsl` (a weight gradient, dW[e] += dy[rows of e]^T x[rows of e]):
//     params : u32 [k, n, n_experts, rows]
//     dy [rows, n], x [rows, k], dw [n_experts, n, k], group_row_start, group_row_count
//
// Rows are the forward's compacted, expert-ordered rows and its per-expert 128-row tiles: variants 0 and 1 take the same
// host-computable worst-case grid (`n_experts + ceil(rows / 128)` row tiles, here by `ceil(n / 128)` column tiles), find
// their expert by a binary search of `group_tile_start` (the largest expert whose first tile is at or before the block's,
// the expert the reference's linear scan finds) and do nothing past its rows; variant 2 gives every expert
// `ceil(n / 128) * ceil(k / 128)` blocks and folds the expert's rows. Nothing is copied: the operands are read where the
// references read them, and the expert offset is 64-bit arithmetic (no 2^32 wrap, unlike the WGSL index, #640).
//
// Tiling: a block computes a 128 x 128 output tile with 8 warps (2 along M x 4 along N, a 64 x 32 warp tile, 4 x 4 MMA
// tiles of m16n8). The contraction runs in 32-deep k-tiles through two shared-memory buffers: each thread loads its
// share of the next k-tile as fp32 into registers (four 16-byte vectors an operand) while the warps multiply the current
// one, then rounds it to bf16 into the other buffer; one barrier a k-tile. An operand contiguous along the contraction
// (x and the forward's bank, `[rows][k]`) is held as 128 rows of 64 bytes and read with `ldmatrix`; one contiguous along
// the output (the untransposed bank `[k][n]`, and both operands of the weight gradient, `[rows][n]`, `[rows][k]`) as 32
// rows of 256 bytes, read with `ldmatrix.trans`. Both layouts XOR-swizzle their 16-byte chunks so the eight row
// addresses of an `ldmatrix` hit eight different bank groups. Tails (rows past an expert's, columns past n, contraction
// past k) are zero-filled as they are staged and dropped at the store; a dimension that is not a multiple of 4 is staged
// element by element.
//
// Numerics: each output is the fp32 sum of products of bf16-rounded operands, in the tensor cores' order. It is not the
// references' fp32 arithmetic: the tuner admits it against the f64 product within its bf16 input resolution
// (`gpu_core::native_tune`), and a caller that needs the reference's bits dispatches the slot that has no such candidate.

#ifndef BRAIN_GG_VARIANT
#define BRAIN_GG_VARIANT 0
#endif
#ifndef BRAIN_GG_MIN_BLOCKS
#define BRAIN_GG_MIN_BLOCKS 1
#endif
#ifndef BRAIN_GG_ENTRY
#define BRAIN_GG_ENTRY brain_matmul_grouped_bf16_nt
#endif
#define BRAIN_GG_THREADS 256
#define BRAIN_GG_BM 128
#define BRAIN_GG_BN 128
#define BRAIN_GG_BK 32
// One operand tile: 128 x 32 bf16 values, whichever way it is laid out.
#define BRAIN_GG_TILE_BYTES (BRAIN_GG_BM * BRAIN_GG_BK * 2)

__device__ __forceinline__ unsigned int brain_gg_smem(const void* p) {
    return static_cast<unsigned int>(__cvta_generic_to_shared(p));
}

// Two fp32 values -> one bf16x2 word, `lo` in the low half (the lower address), each rounded to nearest even.
__device__ __forceinline__ unsigned int brain_gg_pack(float lo, float hi) {
    unsigned int d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
    return d;
}

__device__ __forceinline__ void brain_gg_ldsm4(unsigned int addr, unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void brain_gg_ldsm4_t(unsigned int addr, unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void brain_gg_mma(float* c, const unsigned int* a, unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Byte offset of 16-byte chunk `c` (8 values) of row `r` in a tile contiguous along the contraction: 128 rows of 64 bytes.
__device__ __forceinline__ unsigned int brain_gg_swz_k(unsigned int r, unsigned int c) {
    return r * 64u + ((c ^ ((r >> 1) & 3u)) << 4);
}

// Byte offset of 16-byte chunk `c` of contraction row `r` in a tile contiguous along M or N: 32 rows of 256 bytes.
__device__ __forceinline__ unsigned int brain_gg_swz_mn(unsigned int r, unsigned int c) {
    return r * 256u + ((c ^ (r & 7u)) << 4);
}

// One operand of the product, as a view of its fp32 buffer. `kmajor`: element (i, kc) - i along M (or N), kc along the
// contraction - sits at `ptr[i * ld + kc]`; otherwise at `ptr[kc * ld + i]`. Indices `i` from `beg` are valid below
// `lim`; contraction indices below `kend`.
struct BrainGgOperand {
    const float* ptr;
    unsigned long long ld;
    unsigned int beg;
    unsigned int lim;
    bool kmajor;
    bool vec;  // whole 16-byte loads: `ld` a multiple of 4 and the buffer 16-byte aligned
};

// Four consecutive values of a row whose valid length is `lim` (the inner index starts at `inner`, a multiple of 4),
// zero where the row or a column is out of range.
__device__ __forceinline__ float4 brain_gg_ld4(const float* p, bool ok, unsigned int inner, unsigned int lim, bool vec) {
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (!ok || inner >= lim) { return v; }
    if (vec && inner + 4u <= lim) { return __ldg(reinterpret_cast<const float4*>(p)); }
    v.x = __ldg(p);
    if (inner + 1u < lim) { v.y = __ldg(p + 1); }
    if (inner + 2u < lim) { v.z = __ldg(p + 2); }
    if (inner + 3u < lim) { v.w = __ldg(p + 3); }
    return v;
}

// The thread's four vectors of the k-tile starting at contraction index `k0` (thread `tid`, vector j = tid + 256 j).
__device__ __forceinline__ void brain_gg_fetch(const BrainGgOperand& o, unsigned int k0, unsigned int kend, unsigned int tid, float4* r) {
#pragma unroll
    for (unsigned int j = 0; j < 4u; ++j) {
        const unsigned int i = tid + 256u * j;
        if (o.kmajor) {
            const unsigned int row = o.beg + (i >> 3), kc = k0 + (i & 7u) * 4u;
            r[j] = brain_gg_ld4(o.ptr + row * o.ld + kc, row < o.lim, kc, kend, o.vec);
        } else {
            const unsigned int kc = k0 + (i >> 5), col = o.beg + (i & 31u) * 4u;
            r[j] = brain_gg_ld4(o.ptr + kc * o.ld + col, kc < kend, col, o.lim, o.vec);
        }
    }
}

// The fetched vectors rounded to bf16 into the tile at shared address `tile`.
__device__ __forceinline__ void brain_gg_stage(bool kmajor, unsigned int tile, unsigned int tid, const float4* r) {
#pragma unroll
    for (unsigned int j = 0; j < 4u; ++j) {
        const unsigned int i = tid + 256u * j;
        unsigned int addr;
        if (kmajor) {
            const unsigned int q = i & 7u;
            addr = tile + brain_gg_swz_k(i >> 3, q >> 1) + (q & 1u) * 8u;
        } else {
            const unsigned int q = i & 31u;
            addr = tile + brain_gg_swz_mn(i >> 5, q >> 1) + (q & 1u) * 8u;
        }
        const unsigned int lo = brain_gg_pack(r[j].x, r[j].y), hi = brain_gg_pack(r[j].z, r[j].w);
        asm volatile("st.shared.v2.b32 [%0], {%1, %2};\n" ::"r"(addr), "r"(lo), "r"(hi) : "memory");
    }
}

// The 128 x 128 tile of out(m, n) (+)= sum over kc in [kbeg, kend) of A(m, kc) * B(n, kc), stored at
// `out[m * ldo + n]` for the valid rows and columns. Block-uniform arguments only: every barrier is reached by all.
__device__ __forceinline__ void brain_gg_tile(const BrainGgOperand& a, const BrainGgOperand& b, unsigned int kbeg, unsigned int kend, float* out,
                                              unsigned long long ldo, bool accumulate) {
    __shared__ __align__(128) unsigned char brain_gg_tiles[2][2][BRAIN_GG_TILE_BYTES];
    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    const unsigned int wm = warp >> 2;  // M rows 64 wm .. 64 wm + 63 of the tile
    const unsigned int wn = warp & 3u;  // N columns 32 wn .. 32 wn + 31
    const unsigned int base = brain_gg_smem(&brain_gg_tiles[0][0][0]);
    const unsigned int ntiles = (kend - kbeg + BRAIN_GG_BK - 1u) / BRAIN_GG_BK;

    float acc[4][4][4];
#pragma unroll
    for (int x = 0; x < 4; ++x)
#pragma unroll
        for (int y = 0; y < 4; ++y)
#pragma unroll
            for (int z = 0; z < 4; ++z) acc[x][y][z] = 0.0f;

    float4 ra[4], rb[4];
    if (ntiles > 0u) {
        brain_gg_fetch(a, kbeg, kend, tid, ra);
        brain_gg_fetch(b, kbeg, kend, tid, rb);
        brain_gg_stage(a.kmajor, base, tid, ra);
        brain_gg_stage(b.kmajor, base + BRAIN_GG_TILE_BYTES, tid, rb);
    }
    __syncthreads();
    for (unsigned int t = 0; t < ntiles; ++t) {
        const bool more = t + 1u < ntiles;
        if (more) {
            const unsigned int k1 = kbeg + (t + 1u) * BRAIN_GG_BK;
            brain_gg_fetch(a, k1, kend, tid, ra);
            brain_gg_fetch(b, k1, kend, tid, rb);
        }
        const unsigned int at = base + (t & 1u) * 2u * BRAIN_GG_TILE_BYTES;
        const unsigned int bt = at + BRAIN_GG_TILE_BYTES;
#pragma unroll
        for (unsigned int ks = 0; ks < BRAIN_GG_BK / 16u; ++ks) {
            unsigned int af[4][4];
#pragma unroll
            for (unsigned int mt = 0; mt < 4u; ++mt) {
                if (a.kmajor) {
                    const unsigned int r = wm * 64u + mt * 16u + (lane & 15u);
                    const unsigned int c = ks * 2u + (lane >> 4);
                    brain_gg_ldsm4(at + brain_gg_swz_k(r, c), af[mt][0], af[mt][1], af[mt][2], af[mt][3]);
                } else {
                    const unsigned int r = ks * 16u + ((lane >> 4) << 3) + (lane & 7u);
                    const unsigned int c = (wm * 64u + mt * 16u) / 8u + ((lane >> 3) & 1u);
                    brain_gg_ldsm4_t(at + brain_gg_swz_mn(r, c), af[mt][0], af[mt][1], af[mt][2], af[mt][3]);
                }
            }
            unsigned int bf[4][2];
#pragma unroll
            for (unsigned int np = 0; np < 2u; ++np) {
                if (b.kmajor) {
                    const unsigned int r = wn * 32u + np * 16u + (lane & 7u) + ((lane >> 4) << 3);
                    const unsigned int c = ks * 2u + ((lane >> 3) & 1u);
                    brain_gg_ldsm4(bt + brain_gg_swz_k(r, c), bf[2 * np][0], bf[2 * np][1], bf[2 * np + 1][0], bf[2 * np + 1][1]);
                } else {
                    const unsigned int r = ks * 16u + (((lane >> 3) & 1u) << 3) + (lane & 7u);
                    const unsigned int c = (wn * 32u + np * 16u) / 8u + (lane >> 4);
                    brain_gg_ldsm4_t(bt + brain_gg_swz_mn(r, c), bf[2 * np][0], bf[2 * np][1], bf[2 * np + 1][0], bf[2 * np + 1][1]);
                }
            }
#pragma unroll
            for (unsigned int mt = 0; mt < 4u; ++mt)
#pragma unroll
                for (unsigned int nt = 0; nt < 4u; ++nt) brain_gg_mma(acc[mt][nt], af[mt], bf[nt][0], bf[nt][1]);
        }
        if (more) {
            // The other buffer's readers all passed the previous k-tile's barrier.
            const unsigned int nt0 = base + ((t + 1u) & 1u) * 2u * BRAIN_GG_TILE_BYTES;
            brain_gg_stage(a.kmajor, nt0, tid, ra);
            brain_gg_stage(b.kmajor, nt0 + BRAIN_GG_TILE_BYTES, tid, rb);
        }
        __syncthreads();
    }

    // Store: c0, c1 at (row g, cols 2t, 2t+1) and c2, c3 at row g + 8 of each m16n8 tile.
    const unsigned int g = lane >> 2, t4 = lane & 3u;
    const bool pair = (ldo & 1ull) == 0ull;
#pragma unroll
    for (unsigned int mt = 0; mt < 4u; ++mt) {
#pragma unroll
        for (unsigned int nt = 0; nt < 4u; ++nt) {
            const unsigned int col = b.beg + wn * 32u + nt * 8u + 2u * t4;
            if (col >= b.lim) { continue; }
#pragma unroll
            for (unsigned int half = 0; half < 2u; ++half) {
                const unsigned int row = a.beg + wm * 64u + mt * 16u + g + 8u * half;
                if (row >= a.lim) { continue; }
                float* o = out + row * ldo + col;
                float v0 = acc[mt][nt][2 * half], v1 = acc[mt][nt][2 * half + 1];
                if (pair && col + 1u < b.lim) {
                    float2* o2 = reinterpret_cast<float2*>(o);
                    if (accumulate) {
                        const float2 old = *o2;
                        v0 += old.x;
                        v1 += old.y;
                    }
                    *o2 = make_float2(v0, v1);
                } else {
                    o[0] = accumulate ? o[0] + v0 : v0;
                    if (col + 1u < b.lim) { o[1] = accumulate ? o[1] + v1 : v1; }
                }
            }
        }
    }
}

__device__ __forceinline__ bool brain_gg_aligned(const float* p, unsigned long long ld) {
    return (ld & 3ull) == 0ull && (reinterpret_cast<unsigned long long>(p) & 15ull) == 0ull;
}

// The expert whose row tiles contain row tile `idx`: the largest e with tile_start[e] <= idx (tile_start is non-decreasing
// and starts at 0), so an expert without rows never owns a tile.
__device__ __forceinline__ unsigned int brain_gg_expert(const unsigned int* tile_start, unsigned int experts, unsigned int idx) {
    unsigned int lo = 0u, hi = experts;
    while (hi - lo > 1u) {
        const unsigned int mid = (lo + hi) >> 1;
        if (tile_start[mid] <= idx) { lo = mid; } else { hi = mid; }
    }
    return lo;
}

#if BRAIN_GG_VARIANT == 2
extern "C" __global__ void __launch_bounds__(BRAIN_GG_THREADS, BRAIN_GG_MIN_BLOCKS)
BRAIN_GG_ENTRY(const unsigned int* params, const float* dy, const float* x, float* dw, const unsigned int* row_start, const unsigned int* row_count) {
    const unsigned int K = params[0], N = params[1], E = params[2];
    const unsigned int tn = (N + BRAIN_GG_BM - 1u) / BRAIN_GG_BM, tk = (K + BRAIN_GG_BN - 1u) / BRAIN_GG_BN;
    const unsigned int blk = blockIdx.y * gridDim.x + blockIdx.x;
    if (tn == 0u || tk == 0u || blk >= E * tn * tk) { return; }
    const unsigned int e = blk / (tn * tk);
    const unsigned int rem = blk - e * tn * tk;
    const unsigned int start = row_start[e], count = row_count[e];
    // An expert without rows adds nothing.
    if (count == 0u) { return; }
    // dW[e](nn, kk) += sum over rows of dy[row, nn] x[row, kk]: A = dy^T (M = nn), B = x^T (N = kk), both contiguous along
    // their output index.
    BrainGgOperand a{dy, N, (rem / tk) * BRAIN_GG_BM, N, false, brain_gg_aligned(dy, N)};
    BrainGgOperand b{x, K, (rem % tk) * BRAIN_GG_BN, K, false, brain_gg_aligned(x, K)};
    brain_gg_tile(a, b, start, start + count, dw + static_cast<unsigned long long>(e) * N * K, K, true);
}
#else
extern "C" __global__ void __launch_bounds__(BRAIN_GG_THREADS, BRAIN_GG_MIN_BLOCKS)
BRAIN_GG_ENTRY(const unsigned int* params, const float* x, const float* w, float* out, const unsigned int* row_start, const unsigned int* row_count,
               const unsigned int* tile_start) {
    const unsigned int K = params[0], N = params[1], E = params[2];
    const unsigned int tiles_n = (N + BRAIN_GG_BN - 1u) / BRAIN_GG_BN;
    if (tiles_n == 0u || E == 0u || K == 0u) { return; }
    const unsigned int blk = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned int row_tile = blk / tiles_n;
    const unsigned int col0 = (blk - row_tile * tiles_n) * BRAIN_GG_BN;
    const unsigned int e = brain_gg_expert(tile_start, E, row_tile);
    const unsigned int row0 = row_start[e] + (row_tile - tile_start[e]) * BRAIN_GG_BM;
    const unsigned int m_end = row_start[e] + row_count[e];
    // Past every real tile of the expert (the slack of the worst-case grid): nothing to do.
    if (row0 >= m_end) { return; }
    const float* we = w + static_cast<unsigned long long>(e) * K * N;
    BrainGgOperand a{x, K, row0, m_end, true, brain_gg_aligned(x, K)};
#if BRAIN_GG_VARIANT == 0
    // out = x @ W[e]^T: W[e] is [N][K], contiguous along the contraction.
    BrainGgOperand b{we, K, col0, N, true, brain_gg_aligned(we, K)};
    brain_gg_tile(a, b, 0u, K, out, N, false);
#else
    // out (+)= dy @ W[e]: W[e] is [K][N], contiguous along the output.
    BrainGgOperand b{we, N, col0, N, false, brain_gg_aligned(we, N)};
    brain_gg_tile(a, b, 0u, K, out, N, params[4] != 0u);
#endif
}
#endif
