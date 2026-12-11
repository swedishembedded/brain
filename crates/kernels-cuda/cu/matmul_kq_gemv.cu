// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for serving GGUF K-quant models at
// the speed of the memory system for its clients. If your team needs expertise
// in native CUDA kernels for 4-bit LLM decode on the GPUs it already owns,
// you can procure our services by sending an email to info@swedishembedded.com.
//
// Skinny-M affine K-quant matmul (GGUF Q4_K / Q5_K, `model::kquant`'s device
// layout) - the native CUDA form of `matmul_kq_gemv.wgsl`, and with the same
// block over the slots of one expert the native form of `moe_kq_grouped.wgsl`
// (`brain_moe_kq4_grouped`, `brain_moe_kq8_grouped`) and over one slot the
// native form of `moe_kq_gemv_gather.wgsl` (`brain_moe_kq4_gather`,
// `brain_moe_kq8_gather`), described at their block functions. The GEMV's buffer layout and uniform:
//
//   params : u32 [m, k, n]       the RAW logical K, a multiple of 32
//   xq     : [M, K/4] u32        activations, 4 signed int8 per word
//   wq     : [N, K*BITS/32] u32  unsigned codes, K-contiguous, low bits first
//                                (code b of word w is element w*(32/BITS) + b)
//   sx     : [M, K/32] f32       per-group activation scale
//   wsm    : [N, ceil(K/64)] u32 per-group (sc, m) byte pairs, two groups a
//                                word: group g at bits 16*(g%2), sc low byte
//   wd     : [N, ceil(K/256)] u32 per-super-block (d, dmin) f16 pair, d low
//   xgs    : [M, K/32] f32       activation group sums (bound, not read: the
//                                kernel sums the same int8 bytes itself)
//   out    : [M, N] f32          out[m, n] = sum_g sx[m,g] * ( ds*A[m,n,g] - dm*S[m,g] )
//
// with ds = d*sc and dm = dmin*m of weight row n's group g, A the int8 dot of
// the group's 32 activations with its 32 codes, and S the sum of the group's
// 32 activations.
//
// Decode reads every weight byte once per token, so the kernel is built to
// keep the memory system busy: each lane loads one whole 32-element group of
// codes per 16 (Q4_K) or 32 (Q5_K) bytes with `ld.global.nc` vector loads,
// sixteen lanes share a weight row, sixteen weight rows share a block and the
// slice of x every row reads is staged once per block in shared memory,
// double-buffered (the structure of `matmul_q4_gemv.cu`).
//
// Arithmetic: A and S of a group are exact int32 sums (dp4a; S as a dp4a
// against a word of ones), so a group costs two roundings - `fma(ds, A, acc)`
// then `fma(-dm, S, acc)` - where the WGSL kernel rounds once per 4-element
// quad. The two tiers therefore agree to the fp32 summation bound, not
// bitwise; the gate is `tests/kq_native.rs`, against an f64 oracle.
//
// No `__restrict__` anywhere, deliberately: brain's device buffers alias by
// design (a sliced step binds ranges of one allocation).

// Threads per weight row (each owns every 16th group of it) and threads per
// block; a thread carries C weight rows, so a block covers 16 * C of them.
#define BRAIN_KQG_LANES 16
#define BRAIN_KQG_THREADS 256
#define BRAIN_KQG_COL_THREADS (BRAIN_KQG_THREADS / BRAIN_KQG_LANES)
// Weight-scale groups per `wd` entry (a 256-element super-block).
#define BRAIN_KQG_GPS 8
// The two block shapes, as `ROWS` of x, `UNROLL` groups per thread per
// stage, `C` weight rows per thread and blocks per SM the registers allow.
// Up to 8 rows: one weight row a thread, deep prefetch - the weights'
// bandwidth is the limit. Past 8: each staged vector of x and its sum serve
// four weight rows from registers - the math and shared reads per row are the
// limit there, and more row tiles of one weight tile run together (L2).
#define BRAIN_KQG_ROWS 8
#define BRAIN_KQG_UNROLL 2
#define BRAIN_KQG_MIN_BLOCKS 3
#define BRAIN_KQG_WIDE_ROWS 8
#define BRAIN_KQG_WIDE_UNROLL 1
#define BRAIN_KQG_WIDE_C 4
#define BRAIN_KQG_WIDE_MIN_BLOCKS 2

// 16-byte load that does not allocate in L1 where the part has the qualifier
// (the weights stream through once), plain read-only load elsewhere.
__device__ __forceinline__ uint4 brain_kqg_ld_stream(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint4 v;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

template <bool VEC>
__device__ __forceinline__ uint4 brain_kqg_load_w(const unsigned int* p) {
    if (VEC) { return brain_kqg_ld_stream(reinterpret_cast<const uint4*>(p)); }
    return make_uint4(__ldg(p), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
}

template <bool VEC>
__device__ __forceinline__ uint4 brain_kqg_load_x(const unsigned int* p) {
    if (VEC) { return *reinterpret_cast<const uint4*>(p); }
    return make_uint4(p[0], p[1], p[2], p[3]);
}

// One group's codes: 32 elements of BITS bits, BITS/4 vectors of 16 bytes.
template <int BITS>
struct BrainKqCodes {
    uint4 v[BITS / 4];
};

// What one thread has in flight for `UNROLL` groups of each of its C weight
// rows: the codes and the two words their scales are packed in.
template <int BITS, int UNROLL, int C>
struct BrainKqStage {
    BrainKqCodes<BITS> w[UNROLL][C];
    unsigned int sm[UNROLL][C];
    unsigned int d[UNROLL][C];
};

// A group's 32 codes as the eight dp4a operands x's eight words meet: operand
// j holds elements 4j..4j+3. A 4-bit word's eight nibbles (element 8c + b at
// bits 4b) split into its even and odd nibbles and interleave by two byte
// permutes; an 8-bit word already is an operand. Codes are unsigned and below
// 128, so dp4a's signed reading of a byte is the code.
template <int BITS>
__device__ __forceinline__ void brain_kqg_operands(const BrainKqCodes<BITS>& c, unsigned int (&op)[8]) {
    if (BITS == 4) {
        const unsigned int words[4] = {c.v[0].x, c.v[0].y, c.v[0].z, c.v[0].w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned int even = words[j] & 0x0f0f0f0fu;
            const unsigned int odd = (words[j] >> 4) & 0x0f0f0f0fu;
            op[2 * j] = __byte_perm(even, odd, 0x5140u);
            op[2 * j + 1] = __byte_perm(even, odd, 0x7362u);
        }
    } else {
        const uint4& a = c.v[0];
        const uint4& b = c.v[BITS / 4 - 1];
        op[0] = a.x; op[1] = a.y; op[2] = a.z; op[3] = a.w;
        op[4] = b.x; op[5] = b.y; op[6] = b.z; op[7] = b.w;
    }
}

// An f16 bit pattern as f32 (exact).
__device__ __forceinline__ float brain_kqg_f16(unsigned int bits) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(static_cast<unsigned short>(bits)));
    return f;
}

// `(ds, dm)` of group `g`, from its `wsm` and `wd` words.
__device__ __forceinline__ float2 brain_kqg_scales(unsigned int g, unsigned int sm, unsigned int dw) {
    const unsigned int shift = (g & 1u) * 16u;
    const float d = brain_kqg_f16(dw & 0xffffu);
    const float dmin = brain_kqg_f16(dw >> 16);
    return make_float2(__fmul_rn(d, static_cast<float>((sm >> shift) & 0xffu)), __fmul_rn(dmin, static_cast<float>((sm >> (shift + 8u)) & 0xffu)));
}

// Four-way signed 8-bit dot product with a 32-bit accumulator: native
// `__dp4a` at compute capability 6.1+, else the identical (exact) integer sum
// written out - see `matmul_i8_gemv.cu`'s copy for why the sources each
// inline this and why the result is bit-identical below the floor.
__device__ __forceinline__ int brain_kqg_dp4a(unsigned int a, unsigned int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(static_cast<int>(a), static_cast<int>(b), c);
#else
    int acc = c;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc += static_cast<int>(static_cast<signed char>(a >> (8 * i))) * static_cast<int>(static_cast<signed char>(b >> (8 * i)));
    }
    return acc;
#endif
}

// The int8 dot of 32 activations (two 16-byte vectors) with a group's codes.
__device__ __forceinline__ int brain_kqg_dot(const unsigned int (&x)[8], const unsigned int (&op)[8]) {
    int a = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) { a = brain_kqg_dp4a(x[j], op[j], a); }
    return a;
}

// The staged x of a block: `[2][ROWS][XVECS]` 16-byte vectors (two buffers,
// `2 * UNROLL` per lane of a stage).
template <int ROWS, int UNROLL>
struct BrainKqXShared {
    static constexpr int XVECS = 2 * UNROLL * BRAIN_KQG_LANES;
    uint4 x[2][ROWS][XVECS];
};

// Which rows a tile reads and writes. Tile row r of a dense product reads x
// row `m0 + r` and writes output row `m0 + r`; tile row r of a grouped expert
// product is a routed slot: it reads the activation row of its token and
// writes the slot's own output row, both staged in shared memory by the block.
struct BrainKqgDenseRows {
    unsigned int m0;
    __device__ __forceinline__ unsigned int x(unsigned int r) const { return m0 + r; }
    __device__ __forceinline__ unsigned int o(unsigned int r) const { return m0 + r; }
};

struct BrainKqgSlotRows {
    const unsigned int* xrow;
    const unsigned int* orow;
    __device__ __forceinline__ unsigned int x(unsigned int r) const { return xrow[r]; }
    __device__ __forceinline__ unsigned int o(unsigned int r) const { return orow[r]; }
};

// `MR` rows of x (of a block of ROWS) against C weight rows per thread,
// sixteen threads per weight row; lane j owns groups j, j + 16, ... of its
// rows. Weight row c of col-thread t is `col0 + c * 16 + t`.
template <int BITS, int ROWS, int UNROLL, int C, int MR, bool VEC, class Rows>
__device__ __forceinline__ void brain_kqg_tile(BrainKqXShared<ROWS, UNROLL>& xs, const unsigned int* xq, const unsigned int* wq, const float* sx,
                                               const unsigned int* wsm, const unsigned int* wd, float* out, unsigned int mrows,
                                               Rows rows, unsigned int k, unsigned int n, unsigned int col0) {
    constexpr int XVECS = BrainKqXShared<ROWS, UNROLL>::XVECS;
    static_assert(MR <= ROWS, "the shared tile is sized for the block's rows");
    const unsigned int lane = threadIdx.x % BRAIN_KQG_LANES;
    const unsigned int t = threadIdx.x / BRAIN_KQG_LANES;
    const unsigned int groups = k >> 5;
    const unsigned int xvecs = groups * 2u;
    const unsigned int iters = (groups + BRAIN_KQG_LANES - 1) / BRAIN_KQG_LANES;
    bool live[C];
    const unsigned int* wrow[C];
    const unsigned int* smrow[C];
    const unsigned int* drow[C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        const unsigned int col = col0 + c * BRAIN_KQG_COL_THREADS + t;
        live[c] = col < n;
        const unsigned long long row = live[c] ? col : 0u;
        wrow[c] = wq + row * ((unsigned long long)k * BITS / 32u);
        smrow[c] = wsm + row * ((groups + 1u) / 2u);
        drow[c] = wd + row * ((groups + BRAIN_KQG_GPS - 1u) / BRAIN_KQG_GPS);
    }

    float acc[MR][C];
#pragma unroll
    for (int r = 0; r < MR; ++r) {
#pragma unroll
        for (int c = 0; c < C; ++c) { acc[r][c] = 0.0f; }
    }

    int buf = 0;
    for (unsigned int i0 = 0; i0 < iters; i0 += UNROLL, buf ^= 1) {
        // Issue every weight load of the stage before any is consumed.
        BrainKqStage<BITS, UNROLL, C> st;
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const unsigned int g = (i0 + u) * BRAIN_KQG_LANES + lane;
#pragma unroll
            for (int c = 0; c < C; ++c) {
                if (live[c] && g < groups) {
#pragma unroll
                    for (int v = 0; v < BITS / 4; ++v) { st.w[u][c].v[v] = brain_kqg_load_w<VEC>(wrow[c] + (unsigned long long)g * BITS + 4u * v); }
                    st.sm[u][c] = __ldg(smrow[c] + g / 2u);
                    st.d[u][c] = __ldg(drow[c] + g / BRAIN_KQG_GPS);
                }
            }
        }
        // Rows of x past `mrows` are not loaded: their outputs are discarded.
#pragma unroll
        for (int e0 = 0; e0 < MR * XVECS; e0 += BRAIN_KQG_THREADS) {
            const int e = e0 + threadIdx.x;
            const int r = e / XVECS;
            const int v = e - r * XVECS;
            const unsigned int gv = 2u * i0 * BRAIN_KQG_LANES + v;
            if (r < MR && static_cast<unsigned int>(r) < mrows && gv < xvecs) {
                xs.x[buf][r][v] = brain_kqg_load_x<VEC>(xq + (unsigned long long)rows.x(r) * (k >> 2) + 4ull * gv);
            }
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const unsigned int g = (i0 + u) * BRAIN_KQG_LANES + lane;
            if (g < groups) {
                const int v = 2 * (u * BRAIN_KQG_LANES + static_cast<int>(lane));
                unsigned int op[C][8];
                float2 s[C];
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    brain_kqg_operands<BITS>(st.w[u][c], op[c]);
                    s[c] = brain_kqg_scales(g, st.sm[u][c], st.d[u][c]);
                }
#pragma unroll
                for (int r = 0; r < MR; ++r) {
                    const uint4 xa = xs.x[buf][r][v];
                    const uint4 xb = xs.x[buf][r][v + 1];
                    const unsigned int x[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                    int sum = 0;
#pragma unroll
                    for (int j = 0; j < 8; ++j) { sum = brain_kqg_dp4a(x[j], 0x01010101, sum); }
                    const float sf = static_cast<float>(sum);
                    // Rows past `mrows` fold zeros and are never stored.
                    const float ax = static_cast<unsigned int>(r) < mrows ? __ldg(sx + (unsigned long long)rows.x(r) * groups + g) : 0.0f;
#pragma unroll
                    for (int c = 0; c < C; ++c) {
                        const float term = __fmaf_rn(-s[c].y, sf, __fmul_rn(s[c].x, static_cast<float>(brain_kqg_dot(x, op[c]))));
                        acc[r][c] = __fmaf_rn(term, ax, acc[r][c]);
                    }
                }
            }
        }
    }
    // Fold each weight row's sixteen lanes; every lane runs the shuffles.
#pragma unroll
    for (int c = 0; c < C; ++c) {
        const unsigned int col = col0 + c * BRAIN_KQG_COL_THREADS + t;
#pragma unroll
        for (int r = 0; r < MR; ++r) {
            float total = acc[r][c];
#pragma unroll
            for (int off = BRAIN_KQG_LANES / 2; off > 0; off >>= 1) { total += __shfl_xor_sync(0xffffffffu, total, off, BRAIN_KQG_LANES); }
            if (lane == 0 && live[c] && static_cast<unsigned int>(r) < mrows) { out[(unsigned long long)rows.o(r) * n + col] = total; }
        }
    }
}

template <int BITS, int ROWS, int UNROLL, int C, bool VEC, class Rows>
__device__ __forceinline__ void brain_kqg_select(BrainKqXShared<ROWS, UNROLL>& xs, const unsigned int* xq, const unsigned int* wq, const float* sx,
                                                 const unsigned int* wsm, const unsigned int* wd, float* out, unsigned int mrows,
                                                 Rows rows, unsigned int k, unsigned int n, unsigned int col0) {
    if (ROWS > 8) {
        if (mrows <= 12u) { brain_kqg_tile<BITS, ROWS, UNROLL, C, (ROWS > 12 ? 12 : ROWS), VEC>(xs, xq, wq, sx, wsm, wd, out, mrows, rows, k, n, col0); }
        else              { brain_kqg_tile<BITS, ROWS, UNROLL, C, ROWS, VEC>(xs, xq, wq, sx, wsm, wd, out, mrows, rows, k, n, col0); }
    } else if (mrows <= 1u) { brain_kqg_tile<BITS, ROWS, UNROLL, C, 1, VEC>(xs, xq, wq, sx, wsm, wd, out, mrows, rows, k, n, col0); }
    else if (mrows <= 2u) { brain_kqg_tile<BITS, ROWS, UNROLL, C, 2, VEC>(xs, xq, wq, sx, wsm, wd, out, mrows, rows, k, n, col0); }
    else if (mrows <= 4u) { brain_kqg_tile<BITS, ROWS, UNROLL, C, 4, VEC>(xs, xq, wq, sx, wsm, wd, out, mrows, rows, k, n, col0); }
    else                  { brain_kqg_tile<BITS, ROWS, UNROLL, C, ROWS, VEC>(xs, xq, wq, sx, wsm, wd, out, mrows, rows, k, n, col0); }
}

// One block's share: the `tile_m`-th group of up to ROWS rows of x against
// the `tile_n`-th group of 16 * C weight rows.
template <int BITS, int ROWS, int UNROLL, int C>
__device__ __forceinline__ void brain_kqg_block(const unsigned int* params, const unsigned int* xq, const unsigned int* wq, const float* sx,
                                                const unsigned int* wsm, const unsigned int* wd, float* out) {
    const unsigned int m = params[0];
    const unsigned int k = params[1];
    const unsigned int n = params[2];
    // Flat 1-D block count the host may wrap into a second grid dimension.
    const unsigned int blk = blockIdx.y * gridDim.x + blockIdx.x;
    // Row tiles of one weight tile are adjacent in launch order, so they
    // run together and the weights they share are read from memory once.
    const unsigned int tiles_m = (m + ROWS - 1u) / ROWS;
    if (tiles_m == 0u || n == 0u) { return; }
    const unsigned int tile_n = blk / tiles_m;
    const unsigned int tile_m = blk - tile_n * tiles_m;
    const unsigned int m0 = tile_m * ROWS;
    if (m0 >= m) { return; }  // block-uniform
    const unsigned int mrows = min(m - m0, (unsigned int)ROWS);
    const unsigned int col0 = tile_n * BRAIN_KQG_COL_THREADS * C;

    __shared__ BrainKqXShared<ROWS, UNROLL> xs;
    const bool aligned = ((reinterpret_cast<unsigned long long>(xq) | reinterpret_cast<unsigned long long>(wq)) & 15ull) == 0ull;
    const BrainKqgDenseRows rows{m0};
    if (aligned) {
        brain_kqg_select<BITS, ROWS, UNROLL, C, true>(xs, xq, wq, sx, wsm, wd, out, mrows, rows, k, n, col0);
    } else {
        brain_kqg_select<BITS, ROWS, UNROLL, C, false>(xs, xq, wq, sx, wsm, wd, out, mrows, rows, k, n, col0);
    }
}

// The grouped sparse-MoE form (`moe_kq_grouped.wgsl`'s contract): one block is
// one tile of the router's tables (up to 8 slots of one expert, ordered by
// `moe_route_*`) against 16 * C rows of that expert's matrix in the fused bank,
// so an expert's codes are streamed and decoded once per tile of its slots
// instead of once per slot. Slot s reads activation row s / xdiv and writes
// output row s.
//
//   params : u32 [tiles, k, n, xdiv, ne]   k the RAW K; tiles the grid's bound
//            of the tables' tile count (`ne + ceil(slots / 8)`)
//   xq [rows, k/4], sx [rows, k/32], tab [2 * (ne + 1)], perm [slots],
//   wq / wsm / wd the bank's planes ([ne * n, ..]), out [slots, n]
//
// Blocks are numbered tile fastest: the tiles of one expert are adjacent and
// read the same weight rows, so those rows come from L2 after the first.
template <int BITS, int UNROLL, int C>
__device__ __forceinline__ void brain_kqg_grouped_block(const unsigned int* params, const unsigned int* xq, const float* sx, const unsigned int* tab,
                                                        const unsigned int* perm, const unsigned int* wq, const unsigned int* wsm,
                                                        const unsigned int* wd, float* out) {
    const unsigned int tiles = params[0];
    const unsigned int k = params[1];
    const unsigned int n = params[2];
    const unsigned int xdiv = params[3];
    const unsigned int ne = params[4];
    const unsigned int blk = blockIdx.y * gridDim.x + blockIdx.x;
    if (tiles == 0u || n == 0u) { return; }
    const unsigned int tile = blk % tiles;
    const unsigned int tile_n = blk / tiles;
    if (tile >= __ldg(tab + 2u * ne + 1u)) { return; }  // block-uniform: past the tables' real tile count
    // The expert whose tile range holds `tile`: the last e with tile_start[e] <= tile.
    unsigned int lo = 0u, hi = ne;
    while (hi - lo > 1u) {
        const unsigned int mid = (lo + hi) / 2u;
        if (__ldg(tab + ne + 1u + mid) <= tile) { lo = mid; } else { hi = mid; }
    }
    const unsigned int e = lo;
    const unsigned int first = __ldg(tab + e) + (tile - __ldg(tab + ne + 1u + e)) * BRAIN_KQG_ROWS;
    const unsigned int mrows = min(__ldg(tab + e + 1u) - first, (unsigned int)BRAIN_KQG_ROWS);
    const unsigned int col0 = tile_n * BRAIN_KQG_COL_THREADS * C;

    __shared__ BrainKqXShared<BRAIN_KQG_ROWS, UNROLL> xs;
    __shared__ unsigned int xrow[BRAIN_KQG_ROWS];
    __shared__ unsigned int orow[BRAIN_KQG_ROWS];
    if (threadIdx.x < mrows) {
        const unsigned int slot = __ldg(perm + first + threadIdx.x);
        orow[threadIdx.x] = slot;
        xrow[threadIdx.x] = slot / xdiv;
    }
    __syncthreads();
    // Expert e's matrix: rows e * n .. (e + 1) * n of every plane.
    const unsigned long long w0 = (unsigned long long)e * n;
    const unsigned int groups = k >> 5;
    const unsigned int* wq_e = wq + w0 * ((unsigned long long)k * BITS / 32u);
    const unsigned int* wsm_e = wsm + w0 * ((groups + 1u) / 2u);
    const unsigned int* wd_e = wd + w0 * ((groups + BRAIN_KQG_GPS - 1u) / BRAIN_KQG_GPS);
    const BrainKqgSlotRows rows{xrow, orow};
    const bool aligned = ((reinterpret_cast<unsigned long long>(xq) | reinterpret_cast<unsigned long long>(wq_e)) & 15ull) == 0ull;
    if (aligned) {
        brain_kqg_select<BITS, BRAIN_KQG_ROWS, UNROLL, C, true>(xs, xq, wq_e, sx, wsm_e, wd_e, out, mrows, rows, k, n, col0);
    } else {
        brain_kqg_select<BITS, BRAIN_KQG_ROWS, UNROLL, C, false>(xs, xq, wq_e, sx, wsm_e, wd_e, out, mrows, rows, k, n, col0);
    }
}

// The gather sparse-MoE form (`moe_kq_gemv_gather.wgsl`'s contract): one block
// is one routed slot against 16 rows of its expert's matrix in the fused bank,
// through the same tile code as the grouped form with a one-slot tile. A
// slot's output is a function of its own activation row and expert only (the
// accumulation order and roundings of `brain_kqg_tile` do not depend on the
// tile's rows, weight rows per thread or unroll), so the gather a decode step
// dispatches and the grouped product a wider call dispatches write the same
// bits for it: a sequence's numbers do not depend on the batch it rides in.
//
//   params : u32 [slots, k, n, xdiv]   k the RAW K
//   xq [rows, k/4], sx [rows, k/32], ids [slots], wq / wsm / wd the bank's
//   planes ([ne * n, ..]), xgs (bound, not read: the tile sums the same int8
//   bytes itself), out [slots, n]
//
// Blocks are numbered slot fastest: the slots of one weight tile run together.
template <int BITS>
__device__ __forceinline__ void brain_kqg_gather_block(const unsigned int* params, const unsigned int* xq, const float* sx, const unsigned int* ids,
                                                       const unsigned int* wq, const unsigned int* wsm, const unsigned int* wd, float* out) {
    const unsigned int slots = params[0];
    const unsigned int k = params[1];
    const unsigned int n = params[2];
    const unsigned int xdiv = params[3];
    if (slots == 0u || n == 0u) { return; }
    const unsigned int blk = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned int slot = blk % slots;
    const unsigned int col0 = (blk / slots) * BRAIN_KQG_COL_THREADS;
    if (col0 >= n) { return; }  // block-uniform: past the grid's real extent
    const unsigned int xrow[1] = {slot / xdiv};
    const unsigned int orow[1] = {slot};
    // Expert ids[slot]'s matrix: rows e * n .. (e + 1) * n of every plane.
    const unsigned long long w0 = (unsigned long long)__ldg(ids + slot) * n;
    const unsigned int groups = k >> 5;
    const unsigned int* wq_e = wq + w0 * ((unsigned long long)k * BITS / 32u);
    const unsigned int* wsm_e = wsm + w0 * ((groups + 1u) / 2u);
    const unsigned int* wd_e = wd + w0 * ((groups + BRAIN_KQG_GPS - 1u) / BRAIN_KQG_GPS);
    __shared__ BrainKqXShared<1, BRAIN_KQG_UNROLL> xs;
    const BrainKqgSlotRows rows{xrow, orow};
    const bool aligned = ((reinterpret_cast<unsigned long long>(xq) | reinterpret_cast<unsigned long long>(wq_e)) & 15ull) == 0ull;
    if (aligned) {
        brain_kqg_tile<BITS, 1, BRAIN_KQG_UNROLL, 1, 1, true>(xs, xq, wq_e, sx, wsm_e, wd_e, out, 1u, rows, k, n, col0);
    } else {
        brain_kqg_tile<BITS, 1, BRAIN_KQG_UNROLL, 1, 1, false>(xs, xq, wq_e, sx, wsm_e, wd_e, out, 1u, rows, k, n, col0);
    }
}

// Programmatic dependent launch (compute capability 9.0): wait for the kernel
// before this one, then let the one after it become resident. A no-op below
// 9.0 and on a launch without the attribute.
#ifndef BRAIN_PDL_ENTRY
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define BRAIN_PDL_ENTRY() do { asm volatile("griddepcontrol.wait;\n" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); } while (0)
#else
#define BRAIN_PDL_ENTRY() do {} while (0)
#endif
#endif

// Q4_K: 4-bit codes, up to 8 rows of x a block.
extern "C" __global__ void __launch_bounds__(BRAIN_KQG_THREADS, BRAIN_KQG_MIN_BLOCKS)
brain_matmul_kq4_gemv(const unsigned int* params, const unsigned int* xq, const unsigned int* wq, const float* sx,
                      const unsigned int* wsm, const unsigned int* wd, const float* xgs, float* out) {
    BRAIN_PDL_ENTRY();
    (void)xgs;
    brain_kqg_block<4, BRAIN_KQG_ROWS, BRAIN_KQG_UNROLL, 1>(params, xq, wq, sx, wsm, wd, out);
}

// Q5_K: 5-bit codes held in 8-bit slots, up to 8 rows of x a block.
extern "C" __global__ void __launch_bounds__(BRAIN_KQG_THREADS, BRAIN_KQG_MIN_BLOCKS)
brain_matmul_kq8_gemv(const unsigned int* params, const unsigned int* xq, const unsigned int* wq, const float* sx,
                      const unsigned int* wsm, const unsigned int* wd, const float* xgs, float* out) {
    BRAIN_PDL_ENTRY();
    (void)xgs;
    brain_kqg_block<8, BRAIN_KQG_ROWS, BRAIN_KQG_UNROLL, 1>(params, xq, wq, sx, wsm, wd, out);
}

// The wide blocks: four weight rows a thread, for 9 to 32 rows of x.
extern "C" __global__ void __launch_bounds__(BRAIN_KQG_THREADS, BRAIN_KQG_WIDE_MIN_BLOCKS)
brain_matmul_kq4_gemv_wide(const unsigned int* params, const unsigned int* xq, const unsigned int* wq, const float* sx,
                           const unsigned int* wsm, const unsigned int* wd, const float* xgs, float* out) {
    BRAIN_PDL_ENTRY();
    (void)xgs;
    brain_kqg_block<4, BRAIN_KQG_WIDE_ROWS, BRAIN_KQG_WIDE_UNROLL, BRAIN_KQG_WIDE_C>(params, xq, wq, sx, wsm, wd, out);
}

extern "C" __global__ void __launch_bounds__(BRAIN_KQG_THREADS, BRAIN_KQG_WIDE_MIN_BLOCKS)
brain_matmul_kq8_gemv_wide(const unsigned int* params, const unsigned int* xq, const unsigned int* wq, const float* sx,
                           const unsigned int* wsm, const unsigned int* wd, const float* xgs, float* out) {
    BRAIN_PDL_ENTRY();
    (void)xgs;
    brain_kqg_block<8, BRAIN_KQG_WIDE_ROWS, BRAIN_KQG_WIDE_UNROLL, BRAIN_KQG_WIDE_C>(params, xq, wq, sx, wsm, wd, out);
}

// The grouped expert products: Q4_K and Q5_K banks, up to 8 slots of one expert a block.
extern "C" __global__ void __launch_bounds__(BRAIN_KQG_THREADS, BRAIN_KQG_WIDE_MIN_BLOCKS)
brain_moe_kq4_grouped(const unsigned int* params, const unsigned int* xq, const float* sx, const unsigned int* tab, const unsigned int* perm,
                      const unsigned int* wq, const unsigned int* wsm, const unsigned int* wd, float* out) {
    brain_kqg_grouped_block<4, BRAIN_KQG_WIDE_UNROLL, BRAIN_KQG_WIDE_C>(params, xq, sx, tab, perm, wq, wsm, wd, out);
}

// The gathered expert products: Q4_K and Q5_K banks, one slot a block.
extern "C" __global__ void __launch_bounds__(BRAIN_KQG_THREADS, BRAIN_KQG_MIN_BLOCKS)
brain_moe_kq4_gather(const unsigned int* params, const unsigned int* xq, const float* sx, const unsigned int* ids, const unsigned int* wq,
                     const unsigned int* wsm, const unsigned int* wd, const float* xgs, float* out) {
    (void)xgs;
    brain_kqg_gather_block<4>(params, xq, sx, ids, wq, wsm, wd, out);
}

extern "C" __global__ void __launch_bounds__(BRAIN_KQG_THREADS, BRAIN_KQG_MIN_BLOCKS)
brain_moe_kq8_gather(const unsigned int* params, const unsigned int* xq, const float* sx, const unsigned int* ids, const unsigned int* wq,
                     const unsigned int* wsm, const unsigned int* wd, const float* xgs, float* out) {
    (void)xgs;
    brain_kqg_gather_block<8>(params, xq, sx, ids, wq, wsm, wd, out);
}

extern "C" __global__ void __launch_bounds__(BRAIN_KQG_THREADS, BRAIN_KQG_WIDE_MIN_BLOCKS)
brain_moe_kq8_grouped(const unsigned int* params, const unsigned int* xq, const float* sx, const unsigned int* tab, const unsigned int* perm,
                      const unsigned int* wq, const unsigned int* wsm, const unsigned int* wd, float* out) {
    brain_kqg_grouped_block<8, BRAIN_KQG_WIDE_UNROLL, BRAIN_KQG_WIDE_C>(params, xq, sx, tab, perm, wq, wsm, wd, out);
}
