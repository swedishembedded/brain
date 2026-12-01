// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for serving FP8 checkpoints on GPUs
// without FP8 tensor cores for its clients. If your team needs expertise in
// feeding block-scaled FP8 weights to Ampere-class tensor cores at their bf16
// rate, then you can procure our services by sending an email to
// info@swedishembedded.com.
//
// Prefill-sized matmul of FP8 E4M3 weights with block scales against BF16 activations on warp-level tensor cores
// (`mma.sync.m16n8k16` bf16 x bf16 -> f32, compute capability 8.0 and later), the weight bytes decoded IN REGISTERS after
// `ldmatrix`, with no FP8 instruction (an A100 has none):
//
//   params : u32 [m, kg, n, out, bn, bk]   kg = K/4 packed words per weight row, K a multiple of 64; `out` is read by the
//                                          dispatch only; (bn, bk) the scale block: bn a multiple of 32, bk of 16
//   x_bf   : [M, K] bf16      activations rounded to bf16 (two per u32; 16-byte aligned)
//   w_q    : [N, kg] u32      weights, 4 E4M3 bytes per word (16-byte aligned)
//   sw     : [ceil(N/bn), ceil(K/bk)] f32   one scale per bn x bk block (`weight_scale_inv`): value = decode(byte) * scale
//   out    : [M, N]  f32      out[m, n] = sum_k x[m,k] * bf16(decode(w[n,k]) * sw[n/bn, k/bk]), accumulated in f32 over ALL of K
//            (BRAIN_FQM_BF16_OUT: [M, N] bf16, two to a word, N even: the same sum rounded once, to nearest even)
//
// The scale block is the operand's, read at run time: the checkpoint convention's 128 x 128 and DeepSeek V4.1's 32 x 32
// (UE8M0 scales, exact in f32) run the same code. 32 weight rows starting on a multiple of 32 lie in ONE band of bn rows, and
// a 16-deep MMA step lies in ONE block of bk columns: the block copies one scale per 32-row band and k16 step into the stage
// with the tile (16 floats: 4 bands x 4 steps), and an MMA tile of 16 weight rows reads one of them.
//
// Why register dequantisation (the profile of `matmul_i8_dq_mma`, `kernel-performance.md`): that kernel dequantises a
// k-tile into a shared bf16 tile between two barriers. On an A100 it was latency-bound (tensor pipe 46-54 % active, under
// half an eligible warp a scheduler), and the bf16 tile's stores were 5.6-6-way bank-conflicted. Here there is no bf16 tile
// and one barrier a k-tile: each warp `ldmatrix`es its raw weight bytes and decodes them straight into the MMA's A
// fragment, as `matmul_i8_dq_stream.cu` does.
//
// The k permutation that makes the decode a register operation
// ------------------------------------------------------------
// The weights are the MMA's A operand (16 weight rows a tile) and the rows of x its B operand (8 a tile), so the output
// fragment is transposed at the store. `ldmatrix` on a tile of 64-byte weight rows hands thread (g = lane / 4, t = lane % 4)
// bytes 4t..4t+3 of a 16-byte row chunk: four consecutive k of weight row g. The MMA's reduction does not care which true k
// a position of its 16 stands for as long as A and B agree, so position (2t, 2t+1) takes true k (4t, 4t+1) and (2t+8, 2t+9)
// takes (4t+2, 4t+3): row g's word decodes to a0 (bytes 0, 1) and a2 (bytes 2, 3), row g + 8's to a1 and a3. B then needs,
// per thread and row of x, the four consecutive bf16 x[row, 4t..4t+3]: one 8-byte shared load whose two words are b0 and b1
// in the register pair the MMA reads. (With the roles swapped, the 8-byte loads land as (a0, a2) where the MMA reads four
// consecutive registers (a0, a1, a2, a3): the compiler copied every activation fragment once per MMA, 51 M register moves
// against 52 M MMAs at 4096 x 5120 x 5120, and that form ran 15 % slower.)
//
// E4M3 to bf16 without `cvt` (the value arithmetic of `matmul_i8_dq_stream.cu` and `matmul_i8_dq_wgmma.cu`, so the candidates
// produce the same weights): a byte b = s eeee mmm is the bf16 bit pattern s << 15 | (b & 0x7F) << 4, which as a bf16 is
// decode(b) * 2^-120 exactly (normal and subnormal codes alike); one bf16x2 multiply by bf16(scale * 2^120) gives
// decode(b) * scale rounded once to bf16. The pattern of two bytes takes three integer instructions: a `prmt` that places
// each byte in a 16-bit lane with its sign replicated through the lane's high byte, a shift left by 4 and one mask.
//
// Shared memory (per ring stage): the activation tile (128 rows of 128 bytes), the raw weight tile (128 rows of 64 bytes),
// the 16 scales. 16-byte chunks are XOR-swizzled so that every read is conflict-free: activation row r stores chunk c at
// c ^ f(r & 7), f(r) = (r & 3) << 1 | (r >> 2) & 1, which puts the eight chunks a half-warp's 8-byte loads touch (two
// chunks for each of four rows) on eight different bank groups; weight row r stores chunk c at c ^ ((r >> 1) & 3), so the
// eight 64-byte rows of one `ldmatrix` matrix cover all 32 banks.
//
// Pipeline: a ring of BRAIN_FQM_STAGES `cp.async` stages, one barrier per 64-deep k-tile (the slot refilled after the barrier
// was last read before it). 4 warps, 2 along the weight rows x 2 along the rows of x, a 64 x 64 warp tile: per k16 step a
// warp issues two `ldmatrix.x4` (its 64 weight rows), eight 8-byte activation loads, the decode of eight words and 32 MMAs;
// the loads of step ks + 1 are issued before the MMAs of step ks (2-10 % faster than loading each step's fragments in turn).
// (A 32-row warp tile with 8 warps a block reads the activation tile twice as often per MMA and measured 10-15 % slower.)
//
// Variants (compile-time): BRAIN_FQM_STAGES ring stages, BRAIN_FQM_MIN_BLOCKS blocks an SM the register allocation must
// allow, BRAIN_FQM_BF16_OUT the bf16-output epilogue. The registry builds the two-blocks-an-SM form (3 stages, 74,112 bytes,
// 221 registers); three blocks an SM (2 stages) spill and measured 10-20 % slower.
//
// Row tails: weight rows past n and rows of x past m are zero-filled (`cp.async` with a source size of zero) and dropped
// at the store. K must be a whole number of 64-deep k-tiles (the registry serves only those shapes).
//
// No `__restrict__`: brain's device buffers alias by design.

#ifndef BRAIN_FQM_STAGES
#define BRAIN_FQM_STAGES 3
#endif
#ifndef BRAIN_FQM_MIN_BLOCKS
#define BRAIN_FQM_MIN_BLOCKS 2
#endif
#ifndef BRAIN_FQM_ENTRY
#define BRAIN_FQM_ENTRY brain_matmul_fp8_dq_mma_o2
#endif
#define BRAIN_FQM_THREADS 128
#define BRAIN_FQM_BM 128
#define BRAIN_FQM_BN 128
#define BRAIN_FQM_BK 64
#define BRAIN_FQM_X_BYTES (BRAIN_FQM_BM * BRAIN_FQM_BK * 2)
#define BRAIN_FQM_W_BYTES (BRAIN_FQM_BN * BRAIN_FQM_BK)
// 16 scales (64 bytes), padded so that every stage starts on 128 bytes.
#define BRAIN_FQM_S_BYTES 128
#define BRAIN_FQM_STAGE_BYTES (BRAIN_FQM_X_BYTES + BRAIN_FQM_W_BYTES + BRAIN_FQM_S_BYTES)

__device__ __forceinline__ unsigned int brain_fqm_smem(const void* p) {
    return static_cast<unsigned int>(__cvta_generic_to_shared(p));
}

// 16 bytes global -> shared, asynchronously; `bytes` of them read (0 or 16), the rest zero-filled.
__device__ __forceinline__ void brain_fqm_cp16(unsigned int dst, const void* src, unsigned int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}

// 4 bytes global -> shared, asynchronously; `bytes` of them read (0 or 4).
__device__ __forceinline__ void brain_fqm_cp4(unsigned int dst, const void* src, unsigned int bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}

__device__ __forceinline__ void brain_fqm_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void brain_fqm_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ unsigned int brain_fqm_fma2(unsigned int a, unsigned int b, unsigned int c) {
    unsigned int d;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// Four consecutive E4M3 bytes (one word) -> two bf16x2 registers, bytes (0,1) and (2,3), in k order (scale2: scale * 2^120 in
// both lanes). `prmt` puts byte i in the low byte of a 16-bit lane with its sign replicated through the high byte; shifted
// left by 4, the lane holds the exponent and mantissa at bits 4..10 and the sign at bit 15 (and at 11..14 and in the next
// lane's low bits, which the mask clears): the bf16 pattern decode(byte) * 2^-120.
__device__ __forceinline__ void brain_fqm_fp8_dequant4(unsigned int word, unsigned int scale2, unsigned int& lo, unsigned int& hi) {
    unsigned int s01, s23;
    asm("prmt.b32 %0, %1, 0, 0x9180;\n" : "=r"(s01) : "r"(word));
    asm("prmt.b32 %0, %1, 0, 0xB3A2;\n" : "=r"(s23) : "r"(word));
    lo = brain_fqm_fma2((s01 << 4) & 0x87F087F0u, scale2, 0u);
    hi = brain_fqm_fma2((s23 << 4) & 0x87F087F0u, scale2, 0u);
}

__device__ __forceinline__ unsigned int brain_fqm_splat_bf16(float s) {
    unsigned int d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %1;\n" : "=r"(d) : "f"(s));
    return d;
}

__device__ __forceinline__ void brain_fqm_ldsm4(unsigned int addr, unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void brain_fqm_lds64(unsigned int addr, unsigned int& lo, unsigned int& hi) {
    asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(lo), "=r"(hi) : "r"(addr));
}

__device__ __forceinline__ void brain_fqm_mma(float* c, unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3, unsigned int b0, unsigned int b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// The activation tile's chunk permutation of row r (see the header).
__device__ __forceinline__ unsigned int brain_fqm_xswz(unsigned int r) {
    return ((r & 3u) << 1) | ((r >> 2) & 1u);
}

extern "C" __global__ void __launch_bounds__(BRAIN_FQM_THREADS, BRAIN_FQM_MIN_BLOCKS)
BRAIN_FQM_ENTRY(const unsigned int* params, const unsigned int* xb, const unsigned int* wq, const float* sw,
#ifdef BRAIN_FQM_BF16_OUT
                unsigned int* out
#else
                float* out
#endif
) {
    extern __shared__ __align__(128) unsigned char brain_fqm_smem_raw[];
    const unsigned int M = params[0];
    const unsigned int K = params[1] * 4u;
    const unsigned int N = params[2];
    const unsigned int bn = params[4];
    const unsigned int bk = params[5];
    const unsigned int cb = (K + bk - 1u) / bk;  // scale blocks a band
    const unsigned int ktiles = K / BRAIN_FQM_BK;

    // Flat grid, row tile fastest: the blocks that run together share a weight tile.
    const unsigned int blk = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned int tiles_m = (M + BRAIN_FQM_BM - 1u) / BRAIN_FQM_BM;
    if (tiles_m == 0u || ktiles == 0u) { return; }
    const unsigned int tile_n = blk / tiles_m;
    const unsigned int tile_m = blk - tile_n * tiles_m;
    const unsigned int m0 = tile_m * BRAIN_FQM_BM;
    const unsigned int n0 = tile_n * BRAIN_FQM_BN;
    if (m0 >= M || n0 >= N) { return; }  // block-uniform

    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    const unsigned int wm = warp >> 1;  // rows of x 64 * wm .. 64 * wm + 63
    const unsigned int wn = warp & 1u;  // weight rows 64 * wn .. 64 * wn + 63
    const unsigned int g = lane >> 2, t = lane & 3u;

    const unsigned int base = brain_fqm_smem(brain_fqm_smem_raw);
    const unsigned char* const x8 = reinterpret_cast<const unsigned char*>(xb);
    const unsigned char* const w8 = reinterpret_cast<const unsigned char*>(wq);

    // Copy plan of one thread (T threads). Activations: 1024 chunks, chunk i = tid + T j (row i / 8, chunk i % 8; rows T / 8
    // apart keep r & 7). Raw weights: 512 chunks, chunk i = tid + T j (row i / 4, chunk i % 4; rows T / 4 apart keep
    // (r >> 1) & 3). Scales: the 16 threads below 16 copy the scale of 32-row band tid / 4 at k16 step tid % 4.
    const unsigned int xr = tid >> 3, xc = tid & 7u;
    const unsigned int x_dst = xr * 128u + ((xc ^ brain_fqm_xswz(xr)) << 4);
    const unsigned int wr = tid >> 2, wc = tid & 3u;
    const unsigned int w_dst = BRAIN_FQM_X_BYTES + wr * 64u + ((wc ^ ((wr >> 1) & 3u)) << 4);
    const unsigned int s_band_row = n0 + 32u * (tid >> 2);
    const bool s_in = tid < 16u && s_band_row < N;
    const float* const s_src = sw + static_cast<size_t>(s_in ? s_band_row / bn : 0u) * cb;
    auto load = [&](unsigned int kt, unsigned int stage) {
        const unsigned int sbase = base + stage * BRAIN_FQM_STAGE_BYTES;
        const unsigned int k0 = kt * BRAIN_FQM_BK;
#pragma unroll
        for (unsigned int j = 0; j < 1024u / BRAIN_FQM_THREADS; ++j) {
            const unsigned int row = m0 + xr + (BRAIN_FQM_THREADS / 8u) * j;
            const bool in = row < M;
            const unsigned char* src = x8 + static_cast<size_t>(in ? row : 0u) * K * 2u + static_cast<size_t>(k0) * 2u + xc * 16u;
            brain_fqm_cp16(sbase + x_dst + 16u * BRAIN_FQM_THREADS * j, src, in ? 16u : 0u);
        }
#pragma unroll
        for (unsigned int j = 0; j < 512u / BRAIN_FQM_THREADS; ++j) {
            const unsigned int row = n0 + wr + (BRAIN_FQM_THREADS / 4u) * j;
            const bool in = row < N;
            const unsigned char* src = w8 + static_cast<size_t>(in ? row : 0u) * K + k0 + wc * 16u;
            brain_fqm_cp16(sbase + w_dst + 16u * BRAIN_FQM_THREADS * j, src, in ? 16u : 0u);
        }
        if (tid < 16u) {
            brain_fqm_cp4(sbase + BRAIN_FQM_X_BYTES + BRAIN_FQM_W_BYTES + tid * 4u, s_src + (k0 + 16u * (tid & 3u)) / bk, s_in ? 4u : 0u);
        }
    };

    // Prologue: the first STAGES - 1 k-tiles in flight (an empty group where there are fewer, so the counts stay fixed).
#pragma unroll
    for (unsigned int s = 0; s + 1u < BRAIN_FQM_STAGES; ++s) {
        if (s < ktiles) { load(s, s); }
        brain_fqm_commit();
    }

    // acc[i][j]: the m16n8 tile of weight rows 64 wn + 16 i (the MMA's M) by rows of x 64 wm + 8 j (its N).
    float acc[4][8][4];
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int b = 0; b < 8; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.0f;

    // This thread's read addresses, relative to a stage: the `ldmatrix` rows 64 wn + 32 h + lane of the weight tile (h < 2),
    // the activation rows 64 wm + 8 j + g at the 8 bytes of k 16 ks + 4t, and the scales of the warp's two 32-row bands.
    const unsigned int w_row = BRAIN_FQM_X_BYTES + (wn * 64u + lane) * 64u;
    const unsigned int w_swz = (lane >> 1) & 3u;
    const unsigned int x_row = (wm * 64u + g) * 128u;
    const unsigned int x_swz = brain_fqm_xswz(g);
    const unsigned int s_off = BRAIN_FQM_X_BYTES + BRAIN_FQM_W_BYTES + wn * 32u;

    for (unsigned int kt = 0; kt < ktiles; ++kt) {
        const unsigned int stage = kt % BRAIN_FQM_STAGES;
        brain_fqm_wait<BRAIN_FQM_STAGES - 2>();
        __syncthreads();  // stage kt has landed everywhere; every warp is done reading the slot refilled below
        {
            const unsigned int next = kt + BRAIN_FQM_STAGES - 1u;
            if (next < ktiles) { load(next, next % BRAIN_FQM_STAGES); }
            brain_fqm_commit();
        }
        const unsigned int sbase = base + stage * BRAIN_FQM_STAGE_BYTES;
        const float* const sc = reinterpret_cast<const float*>(brain_fqm_smem_raw + stage * BRAIN_FQM_STAGE_BYTES + s_off);
        // Fragments of k16 step ks + 1 are loaded while the MMAs of step ks run.
        unsigned int w[2][2][4];
        unsigned int xf[2][8][2];
        auto frags = [&](unsigned int ks, unsigned int buf) {
#pragma unroll
            for (unsigned int h = 0; h < 2u; ++h) {
                brain_fqm_ldsm4(sbase + w_row + h * 2048u + ((ks ^ w_swz) << 4), w[buf][h][0], w[buf][h][1], w[buf][h][2], w[buf][h][3]);
            }
            const unsigned int x_col = (((2u * ks + (t >> 1)) ^ x_swz) << 4) + (t & 1u) * 8u;
#pragma unroll
            for (unsigned int j = 0; j < 8u; ++j) { brain_fqm_lds64(sbase + x_row + j * 1024u + x_col, xf[buf][j][0], xf[buf][j][1]); }
        };
        frags(0u, 0u);
#pragma unroll
        for (unsigned int ks = 0; ks < 4u; ++ks) {
            const unsigned int cur = ks & 1u;
            if (ks + 1u < 4u) { frags(ks + 1u, cur ^ 1u); }
#pragma unroll
            for (unsigned int h = 0; h < 2u; ++h) {
                const unsigned int s2 = brain_fqm_splat_bf16(sc[4u * h + ks] * 1.329227995784916e36f);
#pragma unroll
                for (unsigned int q = 0; q < 2u; ++q) {
                    unsigned int a[4];
                    brain_fqm_fp8_dequant4(w[cur][h][2 * q], s2, a[0], a[2]);
                    brain_fqm_fp8_dequant4(w[cur][h][2 * q + 1], s2, a[1], a[3]);
#pragma unroll
                    for (unsigned int j = 0; j < 8u; ++j) brain_fqm_mma(acc[2 * h + q][j], a[0], a[1], a[2], a[3], xf[cur][j][0], xf[cur][j][1]);
                }
            }
        }
    }
    brain_fqm_wait<0>();

    // Store: c0, c1 at (weight row g, rows of x 2t, 2t + 1) and c2, c3 at weight row g + 8 of each m16n8 tile; a store
    // instruction writes eight consecutive outputs of four rows of x.
#pragma unroll
    for (unsigned int i = 0; i < 4u; ++i) {
#pragma unroll
        for (unsigned int half = 0; half < 2u; ++half) {
            const unsigned int col = n0 + wn * 64u + i * 16u + g + 8u * half;
#pragma unroll
            for (unsigned int j = 0; j < 8u; ++j) {
                const unsigned int row = m0 + wm * 64u + j * 8u + 2u * t;
                const float v0 = acc[i][j][2 * half], v1 = acc[i][j][2 * half + 1];
#ifdef BRAIN_FQM_BF16_OUT
                // Neighbouring weight rows (g, g + 1) are lanes 4 apart: the even lane stores the pair of row 2t, the odd
                // lane that of row 2t + 1. N is even (the registry serves only those shapes), so a pair is in range whole.
                const bool even = (g & 1u) == 0u;
                const float other = __shfl_xor_sync(0xFFFFFFFFu, even ? v1 : v0, 4);
                const unsigned int r = even ? row : row + 1u;
                const unsigned int c = even ? col : col - 1u;
                if (r < M && c < N) {
                    unsigned int pair;
                    if (even) {
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(pair) : "f"(other), "f"(v0));
                    } else {
                        asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(pair) : "f"(v1), "f"(other));
                    }
                    out[(static_cast<size_t>(r) * N + c) >> 1] = pair;
                }
#else
                if (col < N) {
                    if (row < M) { out[static_cast<size_t>(row) * N + col] = v0; }
                    if (row + 1u < M) { out[static_cast<size_t>(row + 1u) * N + col] = v1; }
                }
#endif
            }
        }
    }
}
