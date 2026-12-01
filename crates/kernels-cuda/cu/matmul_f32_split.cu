// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements fine-tuning stacks that keep a whole GPU busy
// on the small products of adapter training. If your team needs expertise in
// native CUDA GEMMs for skinny LoRA shapes then you can procure our services
// by sending an email to info@swedishembedded.com.
//
// The fp32 training GEMMs of a product whose output is too small for the
// 128 x 128 tile of `matmul_f32_reg.cu` to occupy the card, in fused
// multiply-adds:
//
//   brain_matmul_f32_split / _split_s        out = x @ W^T
//     params : u32 [m, k, n]     x : [M, K]  w : [N, K]  out : [M, N]
//   brain_matmul_f32_dx_split / _split_s     out (+)= dy @ W
//     params : u32 [m, k, n, accumulate]     dy : [M, N]  w : [N, K]  out : [M, K]
//   brain_matmul_f32_dw_split / _split_s     out += dy^T @ x
//     params : u32 [m, k, n]     dy : [M, N]  x : [M, K]  out : [N, K]
//
// the same contracts as the `_reg` and `_fma` kernels of `matmul_f32_reg.cu`,
// one binding list. A LoRA step is made of such products: the adapter's
// 235 x 1024 by 16 projection and its gradients have two to sixteen 128 x 128
// tiles, each walking the whole contraction alone on a card of thirty
// multiprocessors.
//
// All three are one GEMM, out[i, j] (+)= sum_c a(i, c) * b(c, j), over a
// contraction axis of length C; they differ in which axis each operand is
// contiguous along (so in how a tile is staged) and in the epilogue.
//
// Tiling: a block owns a TI x TJ output tile (two instantiations: 32 x 16,
// each lane a 4 x 4 register block, and 8 x 4, each lane one output) and all
// eight warps of the block cut the CONTRACTION axis between them: warp g sums
// the chunks of 16 contraction steps g, g + 8, g + 16, ... for the whole tile,
// staging its own chunk of both operands in private shared memory (no
// block-wide barrier, only `__syncwarp`), and the eight partial tiles are
// folded in ascending warp order at the end. A product with few output tiles
// then has the contraction of every tile spread over eight warps instead of
// walked by one thread's accumulators.
//
// Summation order: ascending contraction index inside a warp's chunks, then
// the eight warps in ascending order; each term one fused multiply-add. A
// function of the shape alone, so a result does not depend on the launch,
// the card or which blocks run first; it is not the single ascending order of
// the reference kernels and, with one rounding per term, within the fp32
// summation bound of the exact sum.
//
// No `__restrict__`: device buffers alias by design (sliced bindings).

#define BRAIN_FS_THREADS 256
// Warps per block and contraction steps a warp stages at a time: `SPLIT_WARPS` and `SPLIT_CHUNK` in
// `gpu_core::native_upgrade`, which decides from them how short a contraction is not worth splitting.
#define BRAIN_FS_WARPS 8
#define BRAIN_FS_KC 16
#define BRAIN_FS_LI 8    // lanes along the output rows
#define BRAIN_FS_LJ 4    // lanes along the output columns

// 0: forward out = x @ W^T, 1: input gradient out (+)= dy @ W, 2: weight gradient out += dy^T @ x.
#define BRAIN_FS_FWD 0
#define BRAIN_FS_DX 1
#define BRAIN_FS_DW 2

template <int MODE, int RI, int RJ>
__device__ __forceinline__ void brain_fs_block(const unsigned int* params, const float* a, const float* b, float* out) {
    constexpr int TI = BRAIN_FS_LI * RI;
    constexpr int TJ = BRAIN_FS_LJ * RJ;
    constexpr int KC = BRAIN_FS_KC;
    // Rows padded so the transposing stores spread over banks and, where a lane reads four values, 16-byte aligned.
    constexpr int APITCH = TI + (RI > 1 ? 4 : 1);
    constexpr int BPITCH = TJ + (RJ > 1 ? 4 : 1);
    constexpr int WARP_FLOATS = KC * (APITCH + BPITCH);
    constexpr int POOL = BRAIN_FS_WARPS * WARP_FLOATS > BRAIN_FS_WARPS * TI * TJ ? BRAIN_FS_WARPS * WARP_FLOATS : BRAIN_FS_WARPS * TI * TJ;
    __shared__ __align__(16) float pool[POOL];

    // I x J outputs, contraction C; a(i, c) = a[i * sai + c * sac], b(c, j) = b[c * sbc + j * sbj], out[i * so + j].
    const unsigned int p0 = params[0], p1 = params[1], p2 = params[2];
    unsigned int I, J, C;
    size_t sai, sac, sbc, sbj, so;
    bool accumulate;
    if (MODE == BRAIN_FS_FWD) {
        I = p0; J = p2; C = p1; sai = p1; sac = 1; sbc = 1; sbj = p1; so = p2; accumulate = false;
    } else if (MODE == BRAIN_FS_DX) {
        I = p0; J = p1; C = p2; sai = p2; sac = 1; sbc = p1; sbj = 1; so = p1; accumulate = params[3] != 0u;
    } else {
        I = p2; J = p1; C = p0; sai = 1; sac = p2; sbc = p1; sbj = 1; so = p1; accumulate = true;
    }

    // Flat block index (a second grid dimension past the per-dimension limit), row-tile-major.
    const unsigned int blk = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned int tiles_j = (J + TJ - 1u) / TJ;
    if (tiles_j == 0u) { return; }
    const unsigned int tile_i = blk / tiles_j;
    const unsigned int i0 = tile_i * TI;
    const unsigned int j0 = (blk - tile_i * tiles_j) * TJ;
    if (i0 >= I) { return; }  // block-uniform

    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int warp = threadIdx.x >> 5;
    const unsigned int li = lane % BRAIN_FS_LI;
    const unsigned int lj = lane / BRAIN_FS_LI;
    float* as = pool + warp * WARP_FLOATS;
    float* bs = as + KC * APITCH;

    float acc[RI][RJ];
#pragma unroll
    for (int r = 0; r < RI; ++r) {
#pragma unroll
        for (int s = 0; s < RJ; ++s) { acc[r][s] = 0.0f; }
    }

    for (unsigned int c0 = warp * KC; c0 < C; c0 += BRAIN_FS_WARPS * KC) {
        // Stage a(i0.., c0..) as as[c][i] and b(c0.., j0..) as bs[c][j], consecutive lanes along the axis that is
        // contiguous in memory.
#pragma unroll
        for (int t = 0; t < TI * KC / 32; ++t) {
            const unsigned int idx = lane + 32u * t;
            const unsigned int c = MODE == BRAIN_FS_DW ? idx / TI : idx % KC;
            const unsigned int i = MODE == BRAIN_FS_DW ? idx % TI : idx / KC;
            const unsigned int gi = i0 + i, gc = c0 + c;
            as[c * APITCH + i] = (gi < I && gc < C) ? a[gi * sai + gc * sac] : 0.0f;
        }
#pragma unroll
        for (int t = 0; t < (TJ * KC + 31) / 32; ++t) {
            const unsigned int idx = lane + 32u * t;
            if (idx < TJ * KC) {
                const unsigned int c = MODE == BRAIN_FS_FWD ? idx % KC : idx / TJ;
                const unsigned int j = MODE == BRAIN_FS_FWD ? idx / KC : idx % TJ;
                const unsigned int gj = j0 + j, gc = c0 + c;
                bs[c * BPITCH + j] = (gj < J && gc < C) ? b[gc * sbc + gj * sbj] : 0.0f;
            }
        }
        __syncwarp();
#pragma unroll
        for (int c = 0; c < KC; ++c) {
            float av[RI], bv[RJ];
            if (RI == 4) {
                const float4 v = *reinterpret_cast<const float4*>(&as[c * APITCH + li * RI]);
                av[0] = v.x; av[RI > 1 ? 1 : 0] = v.y; av[RI > 2 ? 2 : 0] = v.z; av[RI > 3 ? 3 : 0] = v.w;
            } else {
#pragma unroll
                for (int r = 0; r < RI; ++r) { av[r] = as[c * APITCH + li * RI + r]; }
            }
            if (RJ == 4) {
                const float4 v = *reinterpret_cast<const float4*>(&bs[c * BPITCH + lj * RJ]);
                bv[0] = v.x; bv[RJ > 1 ? 1 : 0] = v.y; bv[RJ > 2 ? 2 : 0] = v.z; bv[RJ > 3 ? 3 : 0] = v.w;
            } else {
#pragma unroll
                for (int s = 0; s < RJ; ++s) { bv[s] = bs[c * BPITCH + lj * RJ + s]; }
            }
#pragma unroll
            for (int r = 0; r < RI; ++r) {
#pragma unroll
                for (int s = 0; s < RJ; ++s) { acc[r][s] = __fmaf_rn(av[r], bv[s], acc[r][s]); }
            }
        }
        __syncwarp();
    }

    // Fold the eight warps' partial tiles in ascending warp order.
    __syncthreads();
#pragma unroll
    for (int r = 0; r < RI; ++r) {
#pragma unroll
        for (int s = 0; s < RJ; ++s) { pool[warp * (TI * TJ) + (li * RI + r) * TJ + lj * RJ + s] = acc[r][s]; }
    }
    __syncthreads();
    for (unsigned int o = threadIdx.x; o < TI * TJ; o += BRAIN_FS_THREADS) {
        const unsigned int gi = i0 + o / TJ, gj = j0 + o % TJ;
        if (gi < I && gj < J) {
            float sum = pool[o];
#pragma unroll
            for (int w = 1; w < BRAIN_FS_WARPS; ++w) { sum += pool[w * (TI * TJ) + o]; }
            float* dst = &out[gi * so + gj];
            *dst = accumulate ? *dst + sum : sum;
        }
    }
}

#define BRAIN_FS_ENTRY(NAME, MODE, RI, RJ)                                                                   \
    extern "C" __global__ void __launch_bounds__(BRAIN_FS_THREADS)                                          \
        NAME(const unsigned int* params, const float* a, const float* b, float* out) {                       \
        brain_fs_block<MODE, RI, RJ>(params, a, b, out);                                                     \
    }

BRAIN_FS_ENTRY(brain_matmul_f32_split, BRAIN_FS_FWD, 4, 4)
BRAIN_FS_ENTRY(brain_matmul_f32_split_s, BRAIN_FS_FWD, 1, 1)
BRAIN_FS_ENTRY(brain_matmul_f32_dx_split, BRAIN_FS_DX, 4, 4)
BRAIN_FS_ENTRY(brain_matmul_f32_dx_split_s, BRAIN_FS_DX, 1, 1)
BRAIN_FS_ENTRY(brain_matmul_f32_dw_split, BRAIN_FS_DW, 4, 4)
BRAIN_FS_ENTRY(brain_matmul_f32_dw_split_s, BRAIN_FS_DW, 1, 1)
