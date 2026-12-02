// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for serving and training sparse mixture-of-experts models from their
// quantised checkpoints for its clients. If your team needs expertise in running FP4 and FP8 expert banks on tensor
// cores without ever expanding them to full precision, then you can procure our services by sending an email to
// info@swedishembedded.com.
//
// The grouped expert GEMMs of a sparse MoE layer over expert banks held as the checkpoint stores them, on warp-level
// bf16 tensor cores (`mma.sync.m16n8k16`, fp32 accumulation, compute capability 8.0): the weights are decoded to bf16 in
// registers or shared memory as they are used and never exist in a wider form. One family serves batched decode, prefill
// and the frozen-expert backward:
//
//   direction 0 (forward, BRAIN_GQ_DIR 0):  out[r, c] = sum_k x[r, k] * W[e(r)][c, k]
//   direction 1 (input gradient):            out[r, j] (+)= sum_c dy[r, c] * W[e(r)][c, j]
//
//   params : u32 [k, n, n_experts, rows, fmt, accumulate]   W[e] is n x k (the checkpoint's [out, in]); k % 128 == 0,
//            n % 32 == 0; fmt names the weight format the build reads (checked by the dispatch); accumulate (direction 1)
//   x / dy : [rows, k] / [rows, n] bf16, two to a word (16-byte aligned): the compacted, expert-ordered rows
//   w      : the bank, expert e at e * n rows
//            fmt 0 MXFP4: [E n, k / 8] u32, eight E2M1 codes a word, element 2i in the low nibble of byte i
//            fmt 1 FP8:   [E n, k / 4] u32, four E4M3 bytes a word
//   s      : fmt 0: [E n, k / 128] u32, four E8M0 bytes a word (one per 32 weights of a row, the first in the low byte)
//            fmt 1: [E n / 32, k / 32] f32, one scale per 32 x 32 tile (DeepSeek V4.1's UE8M0 tiles, exact in f32)
//   out    : [rows, n] (direction 0) or [rows, k] (direction 1) f32
//   row_start, row_count, tile_start : [n_experts] u32, the grouped forward's per-expert compacted rows and first 128-row tile
//
// The value of a weight is decode(code) * scale exactly (E2M1 and E4M3 times a power of two are exact in bf16, so the
// decoded weight is the stored weight bit for bit); the activations a quantised linear of DeepSeek V4.1 consumes are E4M3
// values times a power-of-two scale per 32, exact in bf16 too. So with fp32 accumulation the product is the reference's
// arithmetic up to the order of the sum. A non-power-of-two FP8 tile scale is rounded to bf16 once with the product.
//
// Grid: the forward's 128-row tile tables (`moe_group_counts`), split in `128 / BX` sub-tiles of BX rows: `(n_experts +
// ceil(rows / 128)) * (128 / BX) * ceil(width / 128)` blocks (width = n forward, k backward), output-column tile fastest
// so the blocks running together share their rows. A block finds its expert by a binary search of `tile_start` and does
// nothing past the expert's rows (the slack of the worst-case grid). Addresses are 64-bit: no 2^32 wrap of a large bank.
//
// Direction 0: weights in registers
// ---------------------------------
// The weights are the MMA's A operand (16 weight rows a tile) and the rows of x its B operand (8 a tile), so a few rows a
// block (a decode step) cost no wasted weight reads: a block is 128 weight rows by BX rows of x (8 to 128). Raw weight
// bytes, scales and the bf16 rows of x are copied with `cp.async` into a ring of BRAIN_GQ_STAGES stages, one barrier a
// k-tile; each warp `ldmatrix`es the raw bytes of its weight rows and decodes them into the A fragment.
//
// The MMA's reduction does not care which true k a position of its 16 stands for as long as A and B agree, so a thread
// takes the eight consecutive k its `ldmatrix` word holds. MXFP4: one 16-byte chunk of a row is 32 codes (one scale
// block); thread (g, t) holds codes 8t..8t+7 of rows g and g + 8, which feed two k16 steps: positions (2t, 2t+1) and
// (2t+8, 2t+9) take codes (3, 7) and (2, 6) in the first, (1, 5) and (0, 4) in the second. Codes i and i + 4 sit at the
// same place of the two 16-bit halves of the word, so one shift puts both at their bf16 positions: E2M1 bits s e1 e0 m
// as bf16 bits 15 and 8..6 are the value times 2^-126 exactly (0.5, the one subnormal code, included), and one bf16x2
// multiply by 2^(e - 1) (E8M0 byte e) gives the value times its scale. The B operand is the matching x values: the
// thread's 16-byte load of x[8t .. 8t + 7] is permuted into the same pairs with `prmt`. FP8: as `matmul_fp8_dq_mma.cu`
// (a 16-byte chunk is one k16 step, a word four consecutive k decoded with `prmt`, shift and mask to the value times
// 2^-120, times bf16(scale * 2^120)).
//
// A scale that does not fit the single multiply (E8M0 past 128: a block of weights above 12) takes a second multiply; a
// NaN scale (E8M0 255) gives NaN as the reference does.
//
// Direction 1: weights decoded into shared memory
// -----------------------------------------------
// The input gradient contracts over the weight rows, so a thread would need codes of four rows for one fragment. The
// block (BRAIN_GQ_NBM rows of dy, 128 to 16, by 128 weight columns, 8 warps) copies 32 raw weight rows a k-tile into the ring, decodes
// them once to a bf16 tile (two buffers, one barrier each) and reads it with `ldmatrix.trans`, as
// `matmul_grouped_bf16_mma.cu` reads an untransposed bank; dy is the A operand through `ldmatrix`.
//
// No `__restrict__`: brain's device buffers alias by design.

#ifndef BRAIN_GQ_FMT
#define BRAIN_GQ_FMT 0
#endif
#ifndef BRAIN_GQ_DIR
#define BRAIN_GQ_DIR 0
#endif
#ifndef BRAIN_GQ_STAGES
#define BRAIN_GQ_STAGES 3
#endif
#ifndef BRAIN_GQ_MIN_BLOCKS
#define BRAIN_GQ_MIN_BLOCKS 1
#endif
// Direction 0's warp layout: BRAIN_GQ_WW warps along the 128 weight rows (MT = 128 / (16 WW) m16 tiles each), BRAIN_GQ_WX
// along the rows of x (NT n8 tiles each).
#ifndef BRAIN_GQ_WW
#define BRAIN_GQ_WW 2
#endif
#ifndef BRAIN_GQ_WX
#define BRAIN_GQ_WX 2
#endif
#ifndef BRAIN_GQ_NT
#define BRAIN_GQ_NT 8
#endif
#ifndef BRAIN_GQ_ENTRY
#define BRAIN_GQ_ENTRY brain_matmul_grouped_dq_nt
#endif

// Output tile edge of the grouped tables: every expert's rows are in 128-row tiles.
#define BRAIN_GQ_TILE 128

__device__ __forceinline__ unsigned int brain_gq_smem(const void* p) {
    return static_cast<unsigned int>(__cvta_generic_to_shared(p));
}

// 16 bytes global -> shared, asynchronously; `bytes` of them read (0 or 16), the rest zero-filled.
__device__ __forceinline__ void brain_gq_cp16(unsigned int dst, const void* src, unsigned int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}

// 4 bytes global -> shared, asynchronously; `bytes` of them read (0 or 4).
__device__ __forceinline__ void brain_gq_cp4(unsigned int dst, const void* src, unsigned int bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}

__device__ __forceinline__ void brain_gq_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void brain_gq_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ unsigned int brain_gq_mul2(unsigned int a, unsigned int b) {
    unsigned int d;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
    return d;
}

__device__ __forceinline__ unsigned int brain_gq_prmt(unsigned int a, unsigned int b, unsigned int sel) {
    unsigned int d;
    asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

__device__ __forceinline__ void brain_gq_ldsm4(unsigned int addr, unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void brain_gq_ldsm4_t(unsigned int addr, unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void brain_gq_lds128(unsigned int addr, unsigned int& a, unsigned int& b, unsigned int& c, unsigned int& d) {
    asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}

__device__ __forceinline__ void brain_gq_lds64(unsigned int addr, unsigned int& a, unsigned int& b) {
    asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr));
}

__device__ __forceinline__ unsigned int brain_gq_lds32(unsigned int addr) {
    unsigned int a;
    asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(a) : "r"(addr));
    return a;
}

__device__ __forceinline__ void brain_gq_sts128(unsigned int addr, unsigned int a, unsigned int b, unsigned int c, unsigned int d) {
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(addr), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}

__device__ __forceinline__ void brain_gq_mma(float* c, unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3, unsigned int b0, unsigned int b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// The scale multiply of one block of weights: `lo` in both bf16 lanes, and `hi` (1.0 unless the scale needs a second
// multiply). For MXFP4 the decoded codes are the value times 2^-126, for FP8 times 2^-120.
struct BrainGqScale {
    unsigned int lo;
    unsigned int hi;
};

// E8M0 byte e: the codes times 2^-126 times 2^(e - 1) is the value times 2^(e - 127). One bf16 holds 2^(e - 1) up to e =
// 128; past it the second factor is 2^(e - 128) after 2^127; 255 is NaN.
__device__ __forceinline__ BrainGqScale brain_gq_e8m0(unsigned int e) {
    BrainGqScale s;
    if (e <= 128u) {
        s.lo = ((e + 126u) << 7) * 0x10001u;
        s.hi = 0x3F803F80u;
    } else if (e == 255u) {
        s.lo = 0x7FC07FC0u;
        s.hi = 0x3F803F80u;
    } else {
        s.lo = 0x7F007F00u;
        s.hi = ((e - 1u) << 7) * 0x10001u;
    }
    return s;
}

// An f32 tile scale: the codes times 2^-120 times bf16(scale * 2^120); a scale past 2^7 (whose product would overflow)
// takes 2^127 and then bf16(scale * 2^-7).
__device__ __forceinline__ BrainGqScale brain_gq_f32scale(float sc) {
    BrainGqScale s;
    const float big = sc * 1.329227995784916e36f;  // 2^120
    unsigned int lo, hi;
    if (fabsf(sc) <= 128.0f || sc != sc) {
        asm("cvt.rn.bf16x2.f32 %0, %1, %1;\n" : "=r"(lo) : "f"(big));
        hi = 0x3F803F80u;
    } else {
        lo = 0x7F007F00u;
        const float rest = sc * 0.0078125f;  // 2^-7
        asm("cvt.rn.bf16x2.f32 %0, %1, %1;\n" : "=r"(hi) : "f"(rest));
    }
    s.lo = lo;
    s.hi = hi;
    return s;
}

__device__ __forceinline__ unsigned int brain_gq_apply(unsigned int pattern, BrainGqScale s) {
    unsigned int v = brain_gq_mul2(pattern, s.lo);
    if (s.hi != 0x3F803F80u) { v = brain_gq_mul2(v, s.hi); }
    return v;
}

// E2M1 codes i (low lane) and i + 4 (high lane) of `word` as the bf16 pattern of their value times 2^-126.
template <int I>
__device__ __forceinline__ unsigned int brain_gq_fp4_pair(unsigned int word) {
    const unsigned int sign = (word << (12 - 4 * I)) & 0x80008000u;
    const unsigned int mag = (I < 2 ? (word << ((6 - 4 * I) & 31)) : (word >> ((4 * I - 6) & 31))) & 0x01C001C0u;
    return sign | mag;
}

// E4M3 bytes (0, 1) and (2, 3) of `word` as the bf16 patterns of their values times 2^-120 (`matmul_fp8_dq_mma.cu`).
__device__ __forceinline__ void brain_gq_fp8_pairs(unsigned int word, unsigned int& p01, unsigned int& p23) {
    const unsigned int s01 = brain_gq_prmt(word, 0u, 0x9180u);
    const unsigned int s23 = brain_gq_prmt(word, 0u, 0xB3A2u);
    p01 = (s01 << 4) & 0x87F087F0u;
    p23 = (s23 << 4) & 0x87F087F0u;
}

// The expert whose row tiles contain row tile `idx`: the largest e with tile_start[e] <= idx (tile_start is non-decreasing
// and starts at 0), so an expert without rows never owns a tile.
__device__ __forceinline__ unsigned int brain_gq_expert(const unsigned int* tile_start, unsigned int experts, unsigned int idx) {
    unsigned int lo = 0u, hi = experts;
    while (hi - lo > 1u) {
        const unsigned int mid = (lo + hi) >> 1;
        if (__ldg(tile_start + mid) <= idx) { lo = mid; } else { hi = mid; }
    }
    return lo;
}

// Direction 0's k-tile: 64 deep, so a weight row's raw bytes a k-tile are 32 (MXFP4) or 64 (FP8).
#define BRAIN_GQ_BK 64
#if BRAIN_GQ_FMT == 0
#define BRAIN_GQ_WROWB 32
#else
#define BRAIN_GQ_WROWB 64
#endif

#if BRAIN_GQ_DIR == 0

#define BRAIN_GQ_THREADS (32 * BRAIN_GQ_WW * BRAIN_GQ_WX)
#define BRAIN_GQ_MT (BRAIN_GQ_TILE / (16 * BRAIN_GQ_WW))
#define BRAIN_GQ_BX (BRAIN_GQ_WX * BRAIN_GQ_NT * 8)
// A k-tile's bytes: the bf16 rows of x (BK values, 128 bytes, each), the 128 raw weight rows, the scales.
#define BRAIN_GQ_XROW (BRAIN_GQ_BK * 2)
#define BRAIN_GQ_X_BYTES (BRAIN_GQ_BX * BRAIN_GQ_XROW)
#define BRAIN_GQ_W_BYTES (BRAIN_GQ_TILE * BRAIN_GQ_WROWB)
#if BRAIN_GQ_FMT == 0
#define BRAIN_GQ_S_BYTES (BRAIN_GQ_TILE * 4)
#else
#define BRAIN_GQ_S_BYTES 128
#endif
#define BRAIN_GQ_STAGE_BYTES (BRAIN_GQ_X_BYTES + BRAIN_GQ_W_BYTES + BRAIN_GQ_S_BYTES)

// The chunk a raw weight row's chunk `q` is stored at, so the eight rows of an `ldmatrix` matrix hit eight bank groups:
// MXFP4 rows of 32 bytes flip bit 0 every four rows, FP8 rows of 64 bytes take `matmul_fp8_dq_mma.cu`'s (r >> 1) & 3.
__device__ __forceinline__ unsigned int brain_gq_wchunk(unsigned int r, unsigned int q) {
#if BRAIN_GQ_FMT == 0
    return q ^ ((r >> 2) & 1u);
#else
    return q ^ ((r >> 1) & 3u);
#endif
}

// The 16-byte chunk an x row's logical chunk `q` is stored at (rows of 128 bytes, eight chunks). MXFP4 flips bit 2 on odd
// rows, so the eight lanes of a quarter warp's 16-byte loads (rows g, g + 1 at chunks 4c + t) hit eight bank groups; FP8
// takes `matmul_fp8_dq_mma.cu`'s permutation for its 8-byte loads.
__device__ __forceinline__ unsigned int brain_gq_xchunk(unsigned int r, unsigned int q) {
#if BRAIN_GQ_FMT == 0
    return q ^ ((r & 1u) << 2);
#else
    return q ^ (((r & 3u) << 1) | ((r >> 2) & 1u));
#endif
}

extern "C" __global__ void __launch_bounds__(BRAIN_GQ_THREADS, BRAIN_GQ_MIN_BLOCKS)
BRAIN_GQ_ENTRY(const unsigned int* params, const unsigned int* xb, const unsigned int* wq, const unsigned int* sw, float* out, const unsigned int* row_start,
               const unsigned int* row_count, const unsigned int* tile_start) {
    extern __shared__ __align__(128) unsigned char brain_gq_raw[];
    const unsigned int K = params[0], N = params[1], E = params[2];
    const unsigned int tiles_n = (N + BRAIN_GQ_TILE - 1u) / BRAIN_GQ_TILE;
    const unsigned int subs = BRAIN_GQ_TILE / BRAIN_GQ_BX;
    const unsigned int ktiles = K / BRAIN_GQ_BK;
    if (tiles_n == 0u || E == 0u || ktiles == 0u) { return; }
    const unsigned int blk = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned int col_tile = blk % tiles_n;
    const unsigned int rest = blk / tiles_n;
    const unsigned int sub = rest % subs;
    const unsigned int row_tile = rest / subs;
    const unsigned int e = brain_gq_expert(tile_start, E, row_tile);
    const unsigned int m_end = __ldg(row_start + e) + __ldg(row_count + e);
    const unsigned int row0 = __ldg(row_start + e) + (row_tile - __ldg(tile_start + e)) * BRAIN_GQ_TILE + sub * BRAIN_GQ_BX;
    if (row0 >= m_end) { return; }  // block-uniform: past the expert's rows
    const unsigned int n0 = col_tile * BRAIN_GQ_TILE;

    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    const unsigned int ww = warp % BRAIN_GQ_WW;  // weight rows 16 MT ww .. of the tile
    const unsigned int wx = warp / BRAIN_GQ_WW;  // rows of x 8 NT wx .. of the tile
    const unsigned int g = lane >> 2, t = lane & 3u;
    const unsigned int base = brain_gq_smem(brain_gq_raw);

    const unsigned long long krow_bytes = static_cast<unsigned long long>(K) * 2u;
#if BRAIN_GQ_FMT == 0
    const unsigned long long wrow_bytes = K / 2u;
    const unsigned int swords = K / 128u;
    const unsigned int* const s_e = sw + static_cast<unsigned long long>(e) * N * swords;
#else
    const unsigned long long wrow_bytes = K;
    const unsigned int sbk = K / 32u;
    const float* const s_e = reinterpret_cast<const float*>(sw) + static_cast<unsigned long long>(e) * (N / 32u) * sbk;
#endif
    const unsigned char* const x8 = reinterpret_cast<const unsigned char*>(xb);
    const unsigned char* const w_e = reinterpret_cast<const unsigned char*>(wq) + static_cast<unsigned long long>(e) * N * wrow_bytes;

    auto load = [&](unsigned int kt, unsigned int stage) {
        const unsigned int sbase = base + stage * BRAIN_GQ_STAGE_BYTES;
        constexpr unsigned int XCH = BRAIN_GQ_XROW / 16u;  // 16-byte chunks an x row
#pragma unroll
        for (unsigned int i = tid; i < BRAIN_GQ_BX * XCH; i += BRAIN_GQ_THREADS) {
            const unsigned int r = i / XCH, q = i % XCH;
            const unsigned int row = row0 + r;
            const bool in = row < m_end;
            const unsigned char* src = x8 + static_cast<unsigned long long>(in ? row : 0u) * krow_bytes + static_cast<unsigned long long>(kt) * BRAIN_GQ_XROW + q * 16u;
            brain_gq_cp16(sbase + r * BRAIN_GQ_XROW + (brain_gq_xchunk(r, q) << 4), src, in ? 16u : 0u);
        }
        constexpr unsigned int WCH = BRAIN_GQ_WROWB / 16u;  // 16-byte chunks a raw weight row
#pragma unroll
        for (unsigned int i = tid; i < BRAIN_GQ_TILE * WCH; i += BRAIN_GQ_THREADS) {
            const unsigned int r = i / WCH, q = i % WCH;
            const unsigned int row = n0 + r;
            const bool in = row < N;
            const unsigned char* src = w_e + static_cast<unsigned long long>(in ? row : 0u) * wrow_bytes + static_cast<unsigned long long>(kt) * BRAIN_GQ_WROWB + q * 16u;
            brain_gq_cp16(sbase + BRAIN_GQ_X_BYTES + r * BRAIN_GQ_WROWB + (brain_gq_wchunk(r, q) << 4), src, in ? 16u : 0u);
        }
#if BRAIN_GQ_FMT == 0
        // A row's scale word holds four blocks of 32 codes: this k-tile's two are its bytes 2 (kt % 2) and 2 (kt % 2) + 1.
#pragma unroll
        for (unsigned int r = tid; r < BRAIN_GQ_TILE; r += BRAIN_GQ_THREADS) {
            const unsigned int row = n0 + r;
            const bool in = row < N;
            brain_gq_cp4(sbase + BRAIN_GQ_X_BYTES + BRAIN_GQ_W_BYTES + r * 4u, s_e + static_cast<unsigned long long>(in ? row : 0u) * swords + kt / 2u, in ? 4u : 0u);
        }
#else
        // Four 32-row bands by two 32-deep blocks.
        if (tid < 8u) {
            const unsigned int band = n0 / 32u + (tid >> 1);
            const bool in = band * 32u < N;
            brain_gq_cp4(sbase + BRAIN_GQ_X_BYTES + BRAIN_GQ_W_BYTES + tid * 4u, s_e + static_cast<unsigned long long>(in ? band : 0u) * sbk + kt * 2u + (tid & 1u), in ? 4u : 0u);
        }
#endif
    };

#pragma unroll
    for (unsigned int s = 0; s + 1u < BRAIN_GQ_STAGES; ++s) {
        if (s < ktiles) { load(s, s); }
        brain_gq_commit();
    }

    // acc[i][j]: the m16n8 tile of weight rows 16 (MT ww + i) by rows of x 8 (NT wx + j).
    float acc[BRAIN_GQ_MT][BRAIN_GQ_NT][4];
#pragma unroll
    for (int a = 0; a < BRAIN_GQ_MT; ++a)
#pragma unroll
        for (int b = 0; b < BRAIN_GQ_NT; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.0f;

    // The `ldmatrix` rows of this lane: weight row 16 MT ww + 32 h + lane of the tile (h < MT / 2), so matrix q of a load is
    // rows 8q.. of a 32-row pair of m16 tiles; the rows' swizzle is the lane's (their base is a multiple of 32).
    const unsigned int w_lane = ww * BRAIN_GQ_MT * 16u + lane;
    const unsigned int w_row = BRAIN_GQ_X_BYTES + w_lane * BRAIN_GQ_WROWB;
    const unsigned int x_row0 = wx * BRAIN_GQ_NT * 8u + g;

    for (unsigned int kt = 0; kt < ktiles; ++kt) {
        const unsigned int stage = kt % BRAIN_GQ_STAGES;
        brain_gq_wait<BRAIN_GQ_STAGES - 2>();
        __syncthreads();  // stage kt has landed everywhere; every warp is done reading the slot refilled below
        {
            const unsigned int next = kt + BRAIN_GQ_STAGES - 1u;
            if (next < ktiles) { load(next, next % BRAIN_GQ_STAGES); }
            brain_gq_commit();
        }
        const unsigned int sbase = base + stage * BRAIN_GQ_STAGE_BYTES;
#if BRAIN_GQ_FMT == 0
        // Scale words of rows g and g + 8 of each m16 tile.
        unsigned int swd[BRAIN_GQ_MT][2];
#pragma unroll
        for (unsigned int i = 0; i < BRAIN_GQ_MT; ++i) {
            const unsigned int r = ww * BRAIN_GQ_MT * 16u + i * 16u + g;
            swd[i][0] = brain_gq_lds32(sbase + BRAIN_GQ_X_BYTES + BRAIN_GQ_W_BYTES + r * 4u);
            swd[i][1] = brain_gq_lds32(sbase + BRAIN_GQ_X_BYTES + BRAIN_GQ_W_BYTES + (r + 8u) * 4u);
        }
        // Two 32-code chunks, two k16 steps each.
#pragma unroll
        for (unsigned int c = 0; c < 2u; ++c) {
            unsigned int wr[BRAIN_GQ_MT / 2][4];
#pragma unroll
            for (unsigned int h = 0; h < BRAIN_GQ_MT / 2u; ++h) {
                brain_gq_ldsm4(sbase + w_row + h * 32u * BRAIN_GQ_WROWB + (brain_gq_wchunk(w_lane, c) << 4), wr[h][0], wr[h][1], wr[h][2], wr[h][3]);
            }
            // x[8t .. 8t + 7] of chunk c of each row of x, permuted into the code pairs (3, 7), (2, 6), (1, 5), (0, 4).
            unsigned int xp[BRAIN_GQ_NT][4];
#pragma unroll
            for (unsigned int j = 0; j < BRAIN_GQ_NT; ++j) {
                const unsigned int r = x_row0 + j * 8u;
                unsigned int x0, x1, x2, x3;
                brain_gq_lds128(sbase + r * BRAIN_GQ_XROW + (brain_gq_xchunk(r, 4u * c + t) << 4), x0, x1, x2, x3);
                xp[j][0] = brain_gq_prmt(x1, x3, 0x7632u);
                xp[j][1] = brain_gq_prmt(x1, x3, 0x5410u);
                xp[j][2] = brain_gq_prmt(x0, x2, 0x7632u);
                xp[j][3] = brain_gq_prmt(x0, x2, 0x5410u);
            }
#pragma unroll
            for (unsigned int i = 0; i < BRAIN_GQ_MT; ++i) {
                const unsigned int lo = wr[i >> 1][2u * (i & 1u)], hi = wr[i >> 1][2u * (i & 1u) + 1u];
                const unsigned int sh = 8u * (2u * (kt & 1u) + c);
                const BrainGqScale s0 = brain_gq_e8m0((swd[i][0] >> sh) & 0xFFu);
                const BrainGqScale s1 = brain_gq_e8m0((swd[i][1] >> sh) & 0xFFu);
                {
                    const unsigned int a0 = brain_gq_apply(brain_gq_fp4_pair<3>(lo), s0), a2 = brain_gq_apply(brain_gq_fp4_pair<2>(lo), s0);
                    const unsigned int a1 = brain_gq_apply(brain_gq_fp4_pair<3>(hi), s1), a3 = brain_gq_apply(brain_gq_fp4_pair<2>(hi), s1);
#pragma unroll
                    for (unsigned int j = 0; j < BRAIN_GQ_NT; ++j) brain_gq_mma(acc[i][j], a0, a1, a2, a3, xp[j][0], xp[j][1]);
                }
                {
                    const unsigned int a0 = brain_gq_apply(brain_gq_fp4_pair<1>(lo), s0), a2 = brain_gq_apply(brain_gq_fp4_pair<0>(lo), s0);
                    const unsigned int a1 = brain_gq_apply(brain_gq_fp4_pair<1>(hi), s1), a3 = brain_gq_apply(brain_gq_fp4_pair<0>(hi), s1);
#pragma unroll
                    for (unsigned int j = 0; j < BRAIN_GQ_NT; ++j) brain_gq_mma(acc[i][j], a0, a1, a2, a3, xp[j][2], xp[j][3]);
                }
            }
        }
#else
        const float* const sc = reinterpret_cast<const float*>(brain_gq_raw + stage * BRAIN_GQ_STAGE_BYTES + BRAIN_GQ_X_BYTES + BRAIN_GQ_W_BYTES);
        // Four 16-byte chunks, one k16 step each.
#pragma unroll
        for (unsigned int c = 0; c < 4u; ++c) {
            unsigned int wr[BRAIN_GQ_MT / 2][4];
#pragma unroll
            for (unsigned int h = 0; h < BRAIN_GQ_MT / 2u; ++h) {
                brain_gq_ldsm4(sbase + w_row + h * 32u * BRAIN_GQ_WROWB + (brain_gq_wchunk(w_lane, c) << 4), wr[h][0], wr[h][1], wr[h][2], wr[h][3]);
            }
            unsigned int xf[BRAIN_GQ_NT][2];
#pragma unroll
            for (unsigned int j = 0; j < BRAIN_GQ_NT; ++j) {
                const unsigned int r = x_row0 + j * 8u;
                const unsigned int q = 2u * c + (t >> 1);
                brain_gq_lds64(sbase + r * BRAIN_GQ_XROW + (brain_gq_xchunk(r, q) << 4) + (t & 1u) * 8u, xf[j][0], xf[j][1]);
            }
#pragma unroll
            for (unsigned int i = 0; i < BRAIN_GQ_MT; ++i) {
                // The tile's 16 weight rows lie in one 32-row band, and the step in one 32-deep block.
                const unsigned int band = (ww * BRAIN_GQ_MT * 16u + i * 16u) >> 5;
                const BrainGqScale s = brain_gq_f32scale(sc[band * 2u + (c >> 1)]);
                const unsigned int lo = wr[i >> 1][2u * (i & 1u)], hi = wr[i >> 1][2u * (i & 1u) + 1u];
                unsigned int p0, p1, q0, q1;
                brain_gq_fp8_pairs(lo, p0, p1);
                brain_gq_fp8_pairs(hi, q0, q1);
                const unsigned int a0 = brain_gq_apply(p0, s), a2 = brain_gq_apply(p1, s), a1 = brain_gq_apply(q0, s), a3 = brain_gq_apply(q1, s);
#pragma unroll
                for (unsigned int j = 0; j < BRAIN_GQ_NT; ++j) brain_gq_mma(acc[i][j], a0, a1, a2, a3, xf[j][0], xf[j][1]);
            }
        }
#endif
    }
    brain_gq_wait<0>();

    // Store: c0, c1 at (weight row g, rows of x 2t, 2t + 1) and c2, c3 at weight row g + 8 of each m16n8 tile.
#pragma unroll
    for (unsigned int i = 0; i < BRAIN_GQ_MT; ++i) {
#pragma unroll
        for (unsigned int half = 0; half < 2u; ++half) {
            const unsigned int col = n0 + ww * BRAIN_GQ_MT * 16u + i * 16u + g + 8u * half;
            if (col >= N) { continue; }
#pragma unroll
            for (unsigned int j = 0; j < BRAIN_GQ_NT; ++j) {
                const unsigned int row = row0 + wx * BRAIN_GQ_NT * 8u + j * 8u + 2u * t;
                if (row < m_end) { out[static_cast<unsigned long long>(row) * N + col] = acc[i][j][2 * half]; }
                if (row + 1u < m_end) { out[static_cast<unsigned long long>(row + 1u) * N + col] = acc[i][j][2 * half + 1]; }
            }
        }
    }
}

#else  // BRAIN_GQ_DIR == 1

#define BRAIN_GQ_THREADS 256
// The rows of dy a block covers (a sub-tile of the 128-row tables, as direction 0's BX) and the warp layout: BRAIN_GQ_WM
// warps along the rows (MT m16 tiles each), 8 / WM along the 128 weight columns (NT n8 tiles each, an even number).
#ifndef BRAIN_GQ_NBM
#define BRAIN_GQ_NBM 128
#endif
#ifndef BRAIN_GQ_WM
#define BRAIN_GQ_WM 2
#endif
#define BRAIN_GQ_WN (8 / BRAIN_GQ_WM)
#define BRAIN_GQ_MTN (BRAIN_GQ_NBM / (16 * BRAIN_GQ_WM))
#define BRAIN_GQ_NTN (BRAIN_GQ_TILE / (8 * BRAIN_GQ_WN))
// A k-tile is 32 weight rows (the contraction) by the block's 128 weight columns.
#define BRAIN_GQ_KN 32
#define BRAIN_GQ_DY_BYTES (BRAIN_GQ_NBM * BRAIN_GQ_KN * 2)
#if BRAIN_GQ_FMT == 0
#define BRAIN_GQ_RAWROW 64
#define BRAIN_GQ_S_BYTES (BRAIN_GQ_KN * 4)
#else
#define BRAIN_GQ_RAWROW 128
#define BRAIN_GQ_S_BYTES 16
#endif
#define BRAIN_GQ_RAW_BYTES (BRAIN_GQ_KN * BRAIN_GQ_RAWROW)
#define BRAIN_GQ_STAGE_BYTES (BRAIN_GQ_DY_BYTES + BRAIN_GQ_RAW_BYTES + BRAIN_GQ_S_BYTES)
// The decoded tile: 32 weight rows of 128 bf16 (256 bytes), two buffers after the ring.
#define BRAIN_GQ_DEC_BYTES (BRAIN_GQ_KN * 256)

// Byte offset of 16-byte chunk `c` of row `r` of the dy tile (128 rows of 64 bytes, `matmul_grouped_bf16_mma.cu`'s layout).
__device__ __forceinline__ unsigned int brain_gq_swz_k(unsigned int r, unsigned int c) {
    return r * 64u + ((c ^ ((r >> 1) & 3u)) << 4);
}

// Byte offset of 16-byte chunk `c` of weight row `r` of the decoded tile (32 rows of 256 bytes).
__device__ __forceinline__ unsigned int brain_gq_swz_mn(unsigned int r, unsigned int c) {
    return r * 256u + ((c ^ (r & 7u)) << 4);
}

// Eight consecutive E2M1 codes (one word) times their scale as four bf16x2 words in element order.
__device__ __forceinline__ void brain_gq_fp4_word8(unsigned int w, BrainGqScale s, unsigned int* o) {
    const unsigned int p0 = brain_gq_fp4_pair<0>(w), p1 = brain_gq_fp4_pair<1>(w), p2 = brain_gq_fp4_pair<2>(w), p3 = brain_gq_fp4_pair<3>(w);
    // p_i = (code i, code i + 4): regroup into (0, 1), (2, 3), (4, 5), (6, 7).
    o[0] = brain_gq_apply(brain_gq_prmt(p0, p1, 0x5410u), s);
    o[1] = brain_gq_apply(brain_gq_prmt(p2, p3, 0x5410u), s);
    o[2] = brain_gq_apply(brain_gq_prmt(p0, p1, 0x7632u), s);
    o[3] = brain_gq_apply(brain_gq_prmt(p2, p3, 0x7632u), s);
}

extern "C" __global__ void __launch_bounds__(BRAIN_GQ_THREADS, BRAIN_GQ_MIN_BLOCKS)
BRAIN_GQ_ENTRY(const unsigned int* params, const unsigned int* dyb, const unsigned int* wq, const unsigned int* sw, float* out, const unsigned int* row_start,
               const unsigned int* row_count, const unsigned int* tile_start) {
    extern __shared__ __align__(128) unsigned char brain_gq_raw[];
    const unsigned int K = params[0], N = params[1], E = params[2];
    const bool accumulate = params[5] != 0u;
    const unsigned int tiles_k = (K + BRAIN_GQ_TILE - 1u) / BRAIN_GQ_TILE;
    const unsigned int ktiles = N / BRAIN_GQ_KN;
    if (tiles_k == 0u || E == 0u || ktiles == 0u) { return; }
    const unsigned int blk = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned int subs = BRAIN_GQ_TILE / BRAIN_GQ_NBM;
    const unsigned int col0 = (blk % tiles_k) * BRAIN_GQ_TILE;
    const unsigned int rest = blk / tiles_k;
    const unsigned int sub = rest % subs;
    const unsigned int row_tile = rest / subs;
    const unsigned int e = brain_gq_expert(tile_start, E, row_tile);
    const unsigned int m_end = __ldg(row_start + e) + __ldg(row_count + e);
    const unsigned int row0 = __ldg(row_start + e) + (row_tile - __ldg(tile_start + e)) * BRAIN_GQ_TILE + sub * BRAIN_GQ_NBM;
    if (row0 >= m_end) { return; }

    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    const unsigned int wm = warp / BRAIN_GQ_WN;  // rows 16 MTN wm .. of the tile
    const unsigned int wn = warp % BRAIN_GQ_WN;  // weight columns 8 NTN wn .. of the tile
    const unsigned int base = brain_gq_smem(brain_gq_raw);
    const unsigned int dec = base + BRAIN_GQ_STAGES * BRAIN_GQ_STAGE_BYTES;

    const unsigned long long nrow_bytes = static_cast<unsigned long long>(N) * 2u;
#if BRAIN_GQ_FMT == 0
    const unsigned long long wrow_bytes = K / 2u;
    const unsigned int swords = K / 128u;
    const unsigned int* const s_e = sw + static_cast<unsigned long long>(e) * N * swords;
#else
    const unsigned long long wrow_bytes = K;
    const unsigned int sbk = K / 32u;
    const float* const s_e = reinterpret_cast<const float*>(sw) + static_cast<unsigned long long>(e) * (N / 32u) * sbk;
#endif
    const unsigned char* const dy8 = reinterpret_cast<const unsigned char*>(dyb);
    const unsigned char* const w_e = reinterpret_cast<const unsigned char*>(wq) + static_cast<unsigned long long>(e) * N * wrow_bytes;
    // The block's weight columns start this many bytes into a raw row.
    const unsigned long long col_bytes = static_cast<unsigned long long>(col0) * BRAIN_GQ_RAWROW / BRAIN_GQ_TILE;

    auto load = [&](unsigned int kt, unsigned int stage) {
        const unsigned int sbase = base + stage * BRAIN_GQ_STAGE_BYTES;
        const unsigned int c0 = kt * BRAIN_GQ_KN;
        // dy: NBM rows of 32 contraction values (4 chunks a row).
#pragma unroll
        for (unsigned int i = tid; i < BRAIN_GQ_NBM * 4u; i += BRAIN_GQ_THREADS) {
            const unsigned int r = i >> 2, q = i & 3u;
            const unsigned int row = row0 + r;
            const bool in = row < m_end;
            const unsigned char* src = dy8 + static_cast<unsigned long long>(in ? row : 0u) * nrow_bytes + static_cast<unsigned long long>(c0) * 2u + q * 16u;
            brain_gq_cp16(sbase + brain_gq_swz_k(r, q), src, in ? 16u : 0u);
        }
        // The raw weight rows c0 .. c0 + 31 at the block's columns.
        constexpr unsigned int RCH = BRAIN_GQ_RAWROW / 16u;
        for (unsigned int i = tid; i < BRAIN_GQ_KN * RCH; i += BRAIN_GQ_THREADS) {
            const unsigned int r = i / RCH, q = i % RCH;
            const bool in = col0 < K;
            const unsigned char* src = w_e + static_cast<unsigned long long>(c0 + r) * wrow_bytes + col_bytes + q * 16u;
            brain_gq_cp16(sbase + BRAIN_GQ_DY_BYTES + r * BRAIN_GQ_RAWROW + q * 16u, src, in ? 16u : 0u);
        }
#if BRAIN_GQ_FMT == 0
        if (tid < BRAIN_GQ_KN) {
            brain_gq_cp4(sbase + BRAIN_GQ_DY_BYTES + BRAIN_GQ_RAW_BYTES + tid * 4u, s_e + static_cast<unsigned long long>(c0 + tid) * swords + col0 / 128u, 4u);
        }
#else
        if (tid < 4u) {
            brain_gq_cp4(sbase + BRAIN_GQ_DY_BYTES + BRAIN_GQ_RAW_BYTES + tid * 4u, s_e + static_cast<unsigned long long>(c0 / 32u) * sbk + col0 / 32u + tid, 4u);
        }
#endif
    };

#pragma unroll
    for (unsigned int s = 0; s + 1u < BRAIN_GQ_STAGES; ++s) {
        if (s < ktiles) { load(s, s); }
        brain_gq_commit();
    }

    float acc[BRAIN_GQ_MTN][BRAIN_GQ_NTN][4];
#pragma unroll
    for (int x = 0; x < BRAIN_GQ_MTN; ++x)
#pragma unroll
        for (int y = 0; y < BRAIN_GQ_NTN; ++y)
#pragma unroll
            for (int z = 0; z < 4; ++z) acc[x][y][z] = 0.0f;

    // Decode plan: thread (row tid / 8, 16 columns 16 (tid % 8) ..) of the 32 x 128 tile.
    const unsigned int dr = tid >> 3, dq = tid & 7u;

    for (unsigned int kt = 0; kt < ktiles; ++kt) {
        const unsigned int stage = kt % BRAIN_GQ_STAGES;
        brain_gq_wait<BRAIN_GQ_STAGES - 2>();
        __syncthreads();  // stage kt landed; every warp is done with the ring slot refilled below and the decode buffer of kt
        {
            const unsigned int next = kt + BRAIN_GQ_STAGES - 1u;
            if (next < ktiles) { load(next, next % BRAIN_GQ_STAGES); }
            brain_gq_commit();
        }
        const unsigned int sbase = base + stage * BRAIN_GQ_STAGE_BYTES;
        const unsigned int dbuf = dec + (kt & 1u) * BRAIN_GQ_DEC_BYTES;
        {
            unsigned int o[8];
#if BRAIN_GQ_FMT == 0
            unsigned int w0, w1;
            brain_gq_lds64(sbase + BRAIN_GQ_DY_BYTES + dr * BRAIN_GQ_RAWROW + dq * 8u, w0, w1);
            const unsigned int sword = brain_gq_lds32(sbase + BRAIN_GQ_DY_BYTES + BRAIN_GQ_RAW_BYTES + dr * 4u);
            const BrainGqScale s = brain_gq_e8m0((sword >> (8u * (dq >> 1))) & 0xFFu);
            brain_gq_fp4_word8(w0, s, o);
            brain_gq_fp4_word8(w1, s, o + 4);
#else
            unsigned int w[4];
            brain_gq_lds128(sbase + BRAIN_GQ_DY_BYTES + dr * BRAIN_GQ_RAWROW + dq * 16u, w[0], w[1], w[2], w[3]);
            const float* const sc = reinterpret_cast<const float*>(brain_gq_raw + stage * BRAIN_GQ_STAGE_BYTES + BRAIN_GQ_DY_BYTES + BRAIN_GQ_RAW_BYTES);
            const BrainGqScale s = brain_gq_f32scale(sc[dq >> 1]);
#pragma unroll
            for (unsigned int q = 0; q < 4u; ++q) {
                unsigned int p0, p1;
                brain_gq_fp8_pairs(w[q], p0, p1);
                o[2 * q] = brain_gq_apply(p0, s);
                o[2 * q + 1] = brain_gq_apply(p1, s);
            }
#endif
            brain_gq_sts128(dbuf + brain_gq_swz_mn(dr, 2u * dq), o[0], o[1], o[2], o[3]);
            brain_gq_sts128(dbuf + brain_gq_swz_mn(dr, 2u * dq + 1u), o[4], o[5], o[6], o[7]);
        }
        __syncthreads();  // the decoded tile is complete
#pragma unroll
        for (unsigned int ks = 0; ks < BRAIN_GQ_KN / 16u; ++ks) {
            unsigned int af[BRAIN_GQ_MTN][4];
#pragma unroll
            for (unsigned int mt = 0; mt < BRAIN_GQ_MTN; ++mt) {
                const unsigned int r = wm * BRAIN_GQ_MTN * 16u + mt * 16u + (lane & 15u);
                const unsigned int c = ks * 2u + (lane >> 4);
                brain_gq_ldsm4(sbase + brain_gq_swz_k(r, c), af[mt][0], af[mt][1], af[mt][2], af[mt][3]);
            }
            unsigned int bf[BRAIN_GQ_NTN][2];
#pragma unroll
            for (unsigned int np = 0; np < BRAIN_GQ_NTN / 2u; ++np) {
                const unsigned int r = ks * 16u + (((lane >> 3) & 1u) << 3) + (lane & 7u);
                const unsigned int c = (wn * BRAIN_GQ_NTN * 8u + np * 16u) / 8u + (lane >> 4);
                brain_gq_ldsm4_t(dbuf + brain_gq_swz_mn(r, c), bf[2 * np][0], bf[2 * np][1], bf[2 * np + 1][0], bf[2 * np + 1][1]);
            }
#pragma unroll
            for (unsigned int mt = 0; mt < BRAIN_GQ_MTN; ++mt)
#pragma unroll
                for (unsigned int nt = 0; nt < BRAIN_GQ_NTN; ++nt) brain_gq_mma(acc[mt][nt], af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[nt][0], bf[nt][1]);
        }
    }
    brain_gq_wait<0>();

    const unsigned int g = lane >> 2, t4 = lane & 3u;
#pragma unroll
    for (unsigned int mt = 0; mt < BRAIN_GQ_MTN; ++mt) {
#pragma unroll
        for (unsigned int nt = 0; nt < BRAIN_GQ_NTN; ++nt) {
            const unsigned int col = col0 + wn * BRAIN_GQ_NTN * 8u + nt * 8u + 2u * t4;
            if (col >= K) { continue; }
#pragma unroll
            for (unsigned int half = 0; half < 2u; ++half) {
                const unsigned int row = row0 + wm * BRAIN_GQ_MTN * 16u + mt * 16u + g + 8u * half;
                if (row >= m_end) { continue; }
                // K is a multiple of 128, so the pair is in range whole and 8-byte aligned.
                float2* o2 = reinterpret_cast<float2*>(out + static_cast<unsigned long long>(row) * K + col);
                float v0 = acc[mt][nt][2 * half], v1 = acc[mt][nt][2 * half + 1];
                if (accumulate) {
                    const float2 old = *o2;
                    v0 += old.x;
                    v1 += old.y;
                }
                *o2 = make_float2(v0, v1);
            }
        }
    }
}

#endif
