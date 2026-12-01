// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for quantised LLM prefill on GPUs
// without warpgroup tensor cores for its clients. If your team needs expertise
// in feeding packed weights to Ampere-class tensor cores at their bf16 rate,
// then you can procure our services by sending an email to
// info@swedishembedded.com.
//
// Prefill-sized matmul of INT8 weights (one f32 scale per 32 codes) against BF16 activations on warp-level tensor cores
// (`mma.sync.m16n8k16` bf16 x bf16 -> f32, compute capability 8.0 and later), the weight codes dequantised as they pass
// through shared memory:
//
//   params : u32 [m, kg, n]   kg = K/4 packed words per weight row, K a multiple of 64
//   x_bf   : [M, K] bf16      activations rounded to bf16 (two per u32; 16-byte aligned)
//   w_q    : [N, kg] u32      weights, 4 signed int8 codes per word (16-byte aligned)
//   sw     : [N, K/32] f32    per-32-element-group weight scale
//   out    : [M, N]  f32      out[m, n] = sum_k x[m,k] * bf16(w_q[n,k] * sw[n, k/32]), accumulated in f32 over ALL of K
//
// Why (knowledge 372, 373): the integer-MMA prefill GEMM (`matmul_i8_mma`) starts every k32 group from a fresh integer
// accumulator and folds it into an f32 total with two FFMA per output: 256 FFMA per m16n8k32 MMA against an SM's 64 a
// clock, so the FMA pipe, not the tensor cores, bounds it at half the int8 rate and in practice at about 16 % of it on an
// A100. Here the scale is applied to the weight code once, as the tile is prepared, and the f32 accumulators run straight
// across K: there is no fold and the tensor cores run at their bf16 rate. It is the warp-level counterpart of
// `matmul_i8_dq_wgmma`, for devices without warpgroup MMA; where both exist the autotuner measures both.
//
// Data movement
// -------------
// A ring of BRAIN_DQM_STAGES `cp.async` stages holds, per 64-deep k-tile, the bf16 activation tile (128 rows of 128
// bytes), the raw int8 weight tile (128 rows of 64 bytes) and the tile's two scales per weight row. 16-byte chunks of the
// 128-byte rows are XOR-swizzled by row mod 8, so the `ldmatrix` reads of eight rows hit eight different bank groups.
// After a stage lands, all 256 threads dequantise its weights into one of two bf16 tiles in the same swizzled layout (a
// thread takes 32 consecutive codes of one row, one scale group), and the eight warps (2 along M x 4 along N, a 64x32
// warp tile) run four k16 steps of `mma.sync` with the activations as A and the dequantised weights as B. Two barriers per
// k-tile: one before the dequantisation (the stage has landed and the previous tile's MMAs have read their bf16 tile),
// one after it.
//
// Dequantisation of a byte pair as bf16, exactly: (u & 0x7F) | 0x4300 is the bf16 128 + (b & 0x7F), (u & 0x80) | 0x4300 is
// 128 or 256 (bit 7 is the exponent's low bit), their difference is the signed code, and one bf16 multiply by the group
// scale rounded to bf16 gives the weight (the arithmetic of `matmul_i8_dq_stream.cu` and `matmul_i8_dq_wgmma.cu`, so the
// three candidates produce the same weights).
//
// Variants (compile-time): BRAIN_DQM_STAGES ring stages, BRAIN_DQM_DTILES bf16 tiles (one suffices: every reader of a
// tile has passed the first barrier of the next k-tile before it is rewritten), BRAIN_DQM_MIN_BLOCKS blocks an SM the
// register allocation must allow. The registry builds the default (3 stages, 2 tiles, 1 block) and a two-blocks-an-SM
// build (2 stages, 1 tile, 67,584 bytes) so the tuner measures whether a second independent block hides the
// shared-memory / tensor-core alternation on the device at hand.
//
// Row tails: weight rows past n and rows of x past m are zero-filled (`cp.async` with a source size of zero) and dropped
// at the store. K must be a whole number of 64-deep k-tiles (the registry serves only those shapes).

#ifndef BRAIN_DQM_STAGES
#define BRAIN_DQM_STAGES 3
#endif
#ifndef BRAIN_DQM_DTILES
#define BRAIN_DQM_DTILES 2
#endif
#ifndef BRAIN_DQM_MIN_BLOCKS
#define BRAIN_DQM_MIN_BLOCKS 1
#endif
#define BRAIN_DQM_THREADS 256
#define BRAIN_DQM_BM 128
#define BRAIN_DQM_BN 128
#define BRAIN_DQM_BK 64
#define BRAIN_DQM_X_BYTES (BRAIN_DQM_BM * BRAIN_DQM_BK * 2)
#define BRAIN_DQM_R_BYTES (BRAIN_DQM_BN * BRAIN_DQM_BK)
#define BRAIN_DQM_S_BYTES (BRAIN_DQM_BN * 2 * 4)
#define BRAIN_DQM_STAGE_BYTES (BRAIN_DQM_X_BYTES + BRAIN_DQM_R_BYTES + BRAIN_DQM_S_BYTES)
#define BRAIN_DQM_D_BYTES (BRAIN_DQM_BN * BRAIN_DQM_BK * 2)
#ifndef BRAIN_DQM_ENTRY
#define BRAIN_DQM_ENTRY brain_matmul_i8_dq_mma
#endif

__device__ __forceinline__ unsigned int brain_dqm_smem(const void* p) {
    return static_cast<unsigned int>(__cvta_generic_to_shared(p));
}

// 16 bytes global -> shared, asynchronously; `bytes` of them read (0 or 16), the rest zero-filled.
__device__ __forceinline__ void brain_dqm_cp16(unsigned int dst, const void* src, unsigned int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}

// 8 bytes global -> shared, asynchronously; `bytes` of them read (0 or 8).
__device__ __forceinline__ void brain_dqm_cp8(unsigned int dst, const void* src, unsigned int bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}

__device__ __forceinline__ void brain_dqm_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void brain_dqm_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

struct BrainDqmConsts {
    unsigned int low7, sign, magic;
};

__device__ __forceinline__ BrainDqmConsts brain_dqm_consts() {
    BrainDqmConsts c;
    asm volatile("mov.b32 %0, 0x007F007F;\n" : "=r"(c.low7));
    asm volatile("mov.b32 %0, 0x00800080;\n" : "=r"(c.sign));
    asm volatile("mov.b32 %0, 0x43004300;\n" : "=r"(c.magic));
    return c;
}

__device__ __forceinline__ unsigned int brain_dqm_and_or(unsigned int a, unsigned int mask, unsigned int magic) {
    unsigned int d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(d) : "r"(a), "r"(mask), "r"(magic));
    return d;
}

__device__ __forceinline__ unsigned int brain_dqm_fma2(unsigned int a, unsigned int b, unsigned int c) {
    unsigned int d;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// Two int8 codes in the low bytes of the 16-bit lanes of `u` -> bf16x2 of code * scale (scale2: the scale in both lanes).
__device__ __forceinline__ unsigned int brain_dqm_dequant2(unsigned int u, unsigned int scale2, const BrainDqmConsts& k) {
    const unsigned int h1 = brain_dqm_and_or(u, k.low7, k.magic);
    const unsigned int h2 = brain_dqm_and_or(u, k.sign, k.magic);
    const unsigned int q = brain_dqm_fma2(h2, 0xBF80BF80u, h1);  // h1 - h2
    return brain_dqm_fma2(q, scale2, 0u);
}

// Four consecutive int8 codes (one word) -> two bf16x2 registers, codes (0,1) and (2,3), in k order.
__device__ __forceinline__ void brain_dqm_dequant4(unsigned int word, unsigned int scale2, const BrainDqmConsts& k, unsigned int& lo, unsigned int& hi) {
    unsigned int u01, u23;
    asm("prmt.b32 %0, %1, 0, 0x4140;\n" : "=r"(u01) : "r"(word));
    asm("prmt.b32 %0, %1, 0, 0x4342;\n" : "=r"(u23) : "r"(word));
    lo = brain_dqm_dequant2(u01, scale2, k);
    hi = brain_dqm_dequant2(u23, scale2, k);
}

__device__ __forceinline__ unsigned int brain_dqm_splat_bf16(float s) {
    unsigned int d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %1;\n" : "=r"(d) : "f"(s));
    return d;
}

// Byte offset of 16-byte chunk `c` of 128-byte row `r` in a swizzled tile.
__device__ __forceinline__ unsigned int brain_dqm_swz(unsigned int r, unsigned int c) {
    return r * 128u + ((c ^ (r & 7u)) << 4);
}

__device__ __forceinline__ void brain_dqm_ldsm4(unsigned int addr, unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void brain_dqm_mma(float* c, const unsigned int* a, unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

extern "C" __global__ void __launch_bounds__(BRAIN_DQM_THREADS, BRAIN_DQM_MIN_BLOCKS)
BRAIN_DQM_ENTRY(const unsigned int* params, const unsigned int* xb, const unsigned int* wq, const float* sw, float* out) {
    extern __shared__ __align__(128) unsigned char brain_dqm_smem_raw[];
    const unsigned int M = params[0];
    const unsigned int K = params[1] * 4u;
    const unsigned int N = params[2];
    const unsigned int ng = K / 32u;
    const unsigned int ktiles = K / BRAIN_DQM_BK;

    // Flat grid, row tile fastest: the blocks that run together share a weight tile.
    const unsigned int blk = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned int tiles_m = (M + BRAIN_DQM_BM - 1u) / BRAIN_DQM_BM;
    if (tiles_m == 0u || ktiles == 0u) { return; }
    const unsigned int tile_n = blk / tiles_m;
    const unsigned int tile_m = blk - tile_n * tiles_m;
    const unsigned int m0 = tile_m * BRAIN_DQM_BM;
    const unsigned int n0 = tile_n * BRAIN_DQM_BN;
    if (m0 >= M || n0 >= N) { return; }  // block-uniform

    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    const unsigned int wm = warp >> 2;  // rows of x 64 * wm .. 64 * wm + 63
    const unsigned int wn = warp & 3u;  // weight rows 32 * wn .. 32 * wn + 31

    const unsigned int base = brain_dqm_smem(brain_dqm_smem_raw);
    const unsigned int deq_base = base + BRAIN_DQM_STAGES * BRAIN_DQM_STAGE_BYTES;
    const unsigned char* const x8 = reinterpret_cast<const unsigned char*>(xb);
    const unsigned char* const w8 = reinterpret_cast<const unsigned char*>(wq);
    const size_t x_row = static_cast<size_t>(K) * 2u;  // bytes per activation row
    const size_t w_row = static_cast<size_t>(K);       // bytes per weight row

    // Copy plan of one thread. Activations: 1024 chunks, chunk i = tid + 256 j (row i / 8, chunk i % 8). Raw weights:
    // 512 chunks, chunk i = tid + 256 j (row i / 4, chunk i % 4), unswizzled 64-byte rows. Scales: the 128 threads below
    // 128 copy the two scales of weight row tid.
    auto load = [&](unsigned int kt, unsigned int stage) {
        const unsigned int sbase = base + stage * BRAIN_DQM_STAGE_BYTES;
        const unsigned int k0 = kt * BRAIN_DQM_BK;
#pragma unroll
        for (unsigned int j = 0; j < 4u; ++j) {
            const unsigned int i = tid + 256u * j;
            const unsigned int r = i >> 3, c = i & 7u;
            const unsigned int row = m0 + r;
            const bool in = row < M;
            const unsigned char* src = x8 + static_cast<size_t>(in ? row : 0u) * x_row + static_cast<size_t>(k0) * 2u + c * 16u;
            brain_dqm_cp16(sbase + brain_dqm_swz(r, c), src, in ? 16u : 0u);
        }
#pragma unroll
        for (unsigned int j = 0; j < 2u; ++j) {
            const unsigned int i = tid + 256u * j;
            const unsigned int r = i >> 2, c = i & 3u;
            const unsigned int row = n0 + r;
            const bool in = row < N;
            const unsigned char* src = w8 + static_cast<size_t>(in ? row : 0u) * w_row + k0 + c * 16u;
            brain_dqm_cp16(sbase + BRAIN_DQM_X_BYTES + r * 64u + c * 16u, src, in ? 16u : 0u);
        }
        if (tid < BRAIN_DQM_BN) {
            const unsigned int row = n0 + tid;
            const bool in = row < N;
            const float* src = sw + static_cast<size_t>(in ? row : 0u) * ng + kt * 2u;
            brain_dqm_cp8(sbase + BRAIN_DQM_X_BYTES + BRAIN_DQM_R_BYTES + tid * 8u, src, in ? 8u : 0u);
        }
    };

    // Prologue: the first STAGES - 1 k-tiles in flight (an empty group where there are fewer, so the counts stay fixed).
#pragma unroll
    for (unsigned int s = 0; s + 1u < BRAIN_DQM_STAGES; ++s) {
        if (s < ktiles) { load(s, s); }
        brain_dqm_commit();
    }

    const BrainDqmConsts kc = brain_dqm_consts();
    float acc[4][4][4];
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.0f;

    // The dequantising thread's row and scale group.
    const unsigned int drow = tid >> 1, dgrp = tid & 1u;

    for (unsigned int kt = 0; kt < ktiles; ++kt) {
        const unsigned int stage = kt % BRAIN_DQM_STAGES;
        brain_dqm_wait<BRAIN_DQM_STAGES - 2>();
        __syncthreads();  // stage kt has landed everywhere; every warp is done with tile kt - 1's MMAs
        {
            // Refill the slot tile kt - 1 used (all its readers passed the barrier above).
            const unsigned int next = kt + BRAIN_DQM_STAGES - 1u;
            if (next < ktiles) { load(next, next % BRAIN_DQM_STAGES); }
            brain_dqm_commit();
        }
        // Dequantise this thread's 32 codes of row drow, scale group dgrp, into the bf16 tile kt & 1.
        const unsigned int sbase = base + stage * BRAIN_DQM_STAGE_BYTES;
        const unsigned char* const gstage = brain_dqm_smem_raw + stage * BRAIN_DQM_STAGE_BYTES;
        const unsigned int dtile = deq_base + (kt % BRAIN_DQM_DTILES) * BRAIN_DQM_D_BYTES;
        {
            const float s = *reinterpret_cast<const float*>(gstage + BRAIN_DQM_X_BYTES + BRAIN_DQM_R_BYTES + drow * 8u + dgrp * 4u);
            const unsigned int s2 = brain_dqm_splat_bf16(s);
            const uint4* raw = reinterpret_cast<const uint4*>(gstage + BRAIN_DQM_X_BYTES + drow * 64u + dgrp * 32u);
#pragma unroll
            for (unsigned int h = 0; h < 2u; ++h) {
                const uint4 w = raw[h];
                unsigned int o[8];
                brain_dqm_dequant4(w.x, s2, kc, o[0], o[1]);
                brain_dqm_dequant4(w.y, s2, kc, o[2], o[3]);
                brain_dqm_dequant4(w.z, s2, kc, o[4], o[5]);
                brain_dqm_dequant4(w.w, s2, kc, o[6], o[7]);
                // 16 codes -> 32 bytes of bf16: chunks 4 dgrp + 2 h and + 1 of row drow.
                const unsigned int c0 = dgrp * 4u + h * 2u;
                asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(dtile + brain_dqm_swz(drow, c0)), "r"(o[0]), "r"(o[1]), "r"(o[2]), "r"(o[3]) : "memory");
                asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(dtile + brain_dqm_swz(drow, c0 + 1u)), "r"(o[4]), "r"(o[5]), "r"(o[6]), "r"(o[7]) : "memory");
            }
        }
        __syncthreads();  // the bf16 tile is complete
        // Four k16 steps: A from the activation tile, B from the dequantised weights.
#pragma unroll
        for (unsigned int ks = 0; ks < 4u; ++ks) {
            unsigned int a[4][4];
#pragma unroll
            for (unsigned int mt = 0; mt < 4u; ++mt) {
                const unsigned int r = wm * 64u + mt * 16u + (lane & 15u);
                const unsigned int c = ks * 2u + (lane >> 4);
                brain_dqm_ldsm4(sbase + brain_dqm_swz(r, c), a[mt][0], a[mt][1], a[mt][2], a[mt][3]);
            }
            unsigned int b[4][2];
#pragma unroll
            for (unsigned int np = 0; np < 2u; ++np) {
                const unsigned int r = wn * 32u + np * 16u + (lane & 7u) + ((lane >> 4) << 3);
                const unsigned int c = ks * 2u + ((lane >> 3) & 1u);
                brain_dqm_ldsm4(dtile + brain_dqm_swz(r, c), b[2 * np][0], b[2 * np][1], b[2 * np + 1][0], b[2 * np + 1][1]);
            }
#pragma unroll
            for (unsigned int mt = 0; mt < 4u; ++mt)
#pragma unroll
                for (unsigned int nt = 0; nt < 4u; ++nt) brain_dqm_mma(acc[mt][nt], a[mt], b[nt][0], b[nt][1]);
        }
    }
    brain_dqm_wait<0>();

    // Store: c0, c1 at (row g, cols 2t, 2t+1) and c2, c3 at row g + 8 of each m16n8 tile.
    const unsigned int g = lane >> 2, t = lane & 3u;
#pragma unroll
    for (unsigned int mt = 0; mt < 4u; ++mt) {
#pragma unroll
        for (unsigned int nt = 0; nt < 4u; ++nt) {
            const unsigned int col = n0 + wn * 32u + nt * 8u + 2u * t;
#pragma unroll
            for (unsigned int half = 0; half < 2u; ++half) {
                const unsigned int row = m0 + wm * 64u + mt * 16u + g + 8u * half;
                if (row >= M) { continue; }
                float* o = out + static_cast<size_t>(row) * N + col;
                if (col < N) { o[0] = acc[mt][nt][2 * half]; }
                if (col + 1u < N) { o[1] = acc[mt][nt][2 * half + 1]; }
            }
        }
    }
}
