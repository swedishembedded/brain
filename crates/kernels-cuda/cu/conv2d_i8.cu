// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements low-latency int8 convolution inference on
// GPUs without tensor cores for its clients. If your team needs expertise in
// bringing a detector's batch-1 forward onto the packed-dot-product roof of
// the card it already runs on then you can procure our services by sending an
// email to info@swedishembedded.com.
//
// Dense int8 2D convolution, NCHW fp32 in and out, for the eval-mode conv ->
// BatchNorm -> activation units of a detector: the int8 twin of
// `conv2d_act_fwd_f32` (`conv2d_f32.cu`). Three kernels make one convolution:
//
//   brain_conv_i8_quant   x f32 [N, Cin, H, W]  ->  xq words [N*H*W, Cin/4]
//   brain_conv_i8_fwd     xq, wq, esb            ->  y f32 [N, Cout, Ho, Wo]
//   brain_conv_i8_fwd_splitk + brain_conv_i8_reduce: the same product with
//                         the reduction cut over blocks (a small map)
//
// Quantisation scheme
// -------------------
// Activations: one symmetric scale per tensor, zero point 0, from a
// calibration run: q = clamp(rint(x * inv_scale), -127, 127), where
// `inv_scale` is the f32 bits in the last word of the quantiser's uniform.
// Weights: one symmetric scale per output channel over the BatchNorm-folded
// weight, packed `[Cout][tap][Cin/4]` words (tap = kh * K + kw), four input
// channels of one tap to a word. The BatchNorm-eval scale is folded into the
// weight and the activation and weight scales into `esb`, the per-channel
// pair the epilogue reads:
//
//   esb[2 co]     = s_x * s_w[co]                 (the dequantisation)
//   esb[2 co + 1] = BatchNorm-eval shift          (beta - mean * scale)
//   y = act(f32(sum_k xq[k] * wq[co, k]) * esb[2 co] + esb[2 co + 1])
//
// The sum is an exact int32 (|sum| <= Cin * K * K * 127 * 127, far inside
// 2^31 for every conv this serves), so it does not depend on the order the
// reduction is cut or visited in: the split form is bit-identical to the
// whole one, and no atomics are involved.
//
// Layout and tiling
// -----------------
// The quantiser transposes to channels-last, packing four channels a word, so
// a patch row of one tap is a contiguous run of words and one 16-byte load
// reads sixteen channels of one position. The convolution therefore serves
// only Cin a multiple of 16 (every layer of a YOLOv8 trunk but the stem). A
// block computes BM output channels x BN positions with 256 threads, each a
// 4 x 4 register block of `__dp4a` accumulators: per k word a thread reads
// four weight words and four activation words as two 16-byte shared loads and
// issues sixteen `__dp4a` - an 8:1 math-to-load ratio of packed dots (the fp32
// forward's tile has 2:1 of plain FMAs). Cout <= 32 takes BM = 32, BN = 128, wider
// layers BM = 64, BN = 64; the host derives the block count with the SAME
// rule (`gpu_core::native_upgrade::conv_i8_tiles`).
//
// A k-chunk is 16 words (64 input channels of one tap, or less where a tap is
// narrower), staged k-major in shared memory and double-buffered: the next
// chunk's global loads are in flight while the current one is multiplied, one
// barrier per chunk. A chunk's groups of four words never straddle a tap
// (Cin/4 is a multiple of 4), so a staged group is one aligned 16-byte load
// or, where the tap falls outside the map, zeros.
//
// No `__restrict__` anywhere: brain's device buffers alias by design.

#define BRAIN_CI_THREADS 256
#define BRAIN_CI_KW 16        // k words staged per chunk
#define BRAIN_CI_BN_WIDE 128  // positions per block of the 32-row tile
#define BRAIN_CI_BN_NARROW 64 // positions per block of the 64-row tile
// Shared row stride (words): the tile width plus four, which keeps each
// 16-byte read aligned and spreads the transposing stores over the banks.
#define BRAIN_CI_SA(bm) ((bm) + 4)
#define BRAIN_CI_SB(bn) ((bn) + 4)
#define BRAIN_CI_SMEM_WORDS (2 * BRAIN_CI_KW * (BRAIN_CI_SA(32) + BRAIN_CI_SB(BRAIN_CI_BN_WIDE)))

struct BrainCiP {
    unsigned N, Cin, H, W, Cout, K, stride, pad, Ho, Wo;
};

__device__ __forceinline__ BrainCiP brain_ci_params(const unsigned int* p) {
    BrainCiP c;
    c.N = p[0]; c.Cin = p[1]; c.H = p[2]; c.W = p[3]; c.Cout = p[4];
    c.K = p[5]; c.stride = p[6]; c.pad = p[7]; c.Ho = p[8]; c.Wo = p[9];
    return c;
}

// Output channels a block covers: the SAME rule as `conv_i8_rows_tile` in
// `gpu_core::native_upgrade`.
__device__ __forceinline__ unsigned brain_ci_bm(unsigned cout) { return cout <= 32u ? 32u : 64u; }

__device__ __forceinline__ int brain_ci_dp4a(unsigned int a, unsigned int b, int c) {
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

// `conv_act`'s epilogue on a finished integer sum: the dequantising affine and
// the activation selector (0 identity, 1 ReLU, 2 SiLU, 3 sigmoid).
__device__ __forceinline__ float brain_ci_finish(int sum, const float* esb, unsigned act, unsigned co) {
    float z = fmaf(static_cast<float>(sum), esb[2u * co], esb[2u * co + 1u]);
    if (act == 1u) { z = fmaxf(z, 0.0f); }
    else if (act == 2u) { z = z / (1.0f + expf(-z)); }
    else if (act == 3u) { z = 1.0f / (1.0f + expf(-z)); }
    return z;
}

// ---------------------------------------------------------------------------
// Quantiser: params [N, C, H*W, inv_scale bits]; one thread a packed word.
// Threads of a warp run along the position axis, so the four channel planes
// are read coalesced.
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(BRAIN_CI_THREADS) brain_conv_i8_quant(const unsigned int* params, const float* x,
                                                                                 unsigned int* xq) {
    const unsigned N = params[0], C = params[1], HW = params[2];
    const float inv = __uint_as_float(params[3]);
    const unsigned cw_n = (C + 3u) / 4u;
    const unsigned long long total = (unsigned long long)N * cw_n * HW;
    const unsigned long long i = ((unsigned long long)blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) { return; }
    const unsigned p = (unsigned)(i % HW);
    const unsigned long long t = i / HW;
    const unsigned n = (unsigned)(t / cw_n);
    const unsigned cw = (unsigned)(t - (unsigned long long)n * cw_n);
    const float* xp = x + ((unsigned long long)n * C + 4ull * cw) * HW + p;
    unsigned int word = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float v = (4u * cw + j < C) ? xp[(unsigned long long)j * HW] : 0.0f;
        const float q = fminf(fmaxf(rintf(v * inv), -127.0f), 127.0f);
        word |= (static_cast<unsigned int>(static_cast<int>(q)) & 0xFFu) << (8 * j);
    }
    xq[((unsigned long long)n * HW + p) * cw_n + cw] = word;
}

// ---------------------------------------------------------------------------
// Forward tile.
// ---------------------------------------------------------------------------
// One BM x BN tile of the product over the k words [kbeg, kend). With
// PARTIAL the raw int32 sums are stored to `y` (a run's plane of the split
// scratch) instead of the finished activation.
template <int BM, bool PARTIAL>
__device__ __forceinline__ void brain_conv_i8_tile(const BrainCiP& c, const unsigned int* xq, const unsigned int* wq, const float* esb,
                                                   unsigned act, float* y, unsigned tile_m, unsigned tile_n, unsigned kbeg, unsigned kend,
                                                   unsigned int* smem) {
    constexpr int BN = BM == 32 ? BRAIN_CI_BN_WIDE : BRAIN_CI_BN_NARROW;
    constexpr int SA = BRAIN_CI_SA(BM);
    constexpr int SB = BRAIN_CI_SB(BN);
    constexpr int NB = BN / 64;  // activation groups a thread stages: BN * 4 groups over 256 threads
    auto as_buf = [smem](int b) { return smem + b * BRAIN_CI_KW * SA; };
    auto bs_buf = [smem](int b) { return smem + 2 * BRAIN_CI_KW * SA + b * BRAIN_CI_KW * SB; };

    const int tid = threadIdx.x;
    const int ty = tid / (BN / 4), tx = tid % (BN / 4);
    const unsigned cw_n = c.Cin / 4u;
    const unsigned K = c.K;
    const unsigned kw_total = K * K * cw_n;
    const unsigned HoWo = c.Ho * c.Wo;
    const unsigned P = c.N * HoWo;
    const unsigned co0 = tile_m * BM;
    const unsigned p0 = tile_n * BN;

    // Staging roles: thread t loads weight row t / 4 of the tile and the four
    // groups g = t % 4 of the chunk, and NB activation positions t / 4 + 64 j.
    const int g = tid & 3;
    const int row = tid >> 2;
    const bool a_thread = row < BM;
    const unsigned co = co0 + (unsigned)row;
    const bool a_ok = a_thread && co < c.Cout;
    const unsigned int* wrow = wq + (unsigned long long)co * kw_total;

    int hi0[NB], wi0[NB];
    unsigned long long xpos[NB];  // image base, in words
    bool p_ok[NB];
#pragma unroll
    for (int j = 0; j < NB; ++j) {
        const unsigned p = p0 + (unsigned)row + 64u * j;
        p_ok[j] = p < P;
        hi0[j] = 0; wi0[j] = 0; xpos[j] = 0;
        if (p_ok[j]) {
            const unsigned n = p / HoWo;
            const unsigned q = p - n * HoWo;
            const unsigned ho = q / c.Wo;
            const unsigned wo = q - ho * c.Wo;
            hi0[j] = static_cast<int>(ho * c.stride) - static_cast<int>(c.pad);
            wi0[j] = static_cast<int>(wo * c.stride) - static_cast<int>(c.pad);
            xpos[j] = (unsigned long long)n * c.H * c.W;
        }
    }

    uint4 ra;
    uint4 rb[NB];
    auto load = [&](unsigned k0) {
        const unsigned kw = k0 + 4u * g;
        const bool k_ok = kw < kend;
        ra = (a_ok && k_ok) ? __ldg(reinterpret_cast<const uint4*>(wrow + kw)) : make_uint4(0u, 0u, 0u, 0u);
        const unsigned tap = kw / cw_n;
        const unsigned cw = kw - tap * cw_n;
        const unsigned kh = tap / K;
        const unsigned kx = tap - kh * K;
#pragma unroll
        for (int j = 0; j < NB; ++j) {
            const int hi = hi0[j] + static_cast<int>(kh);
            const int wi = wi0[j] + static_cast<int>(kx);
            const bool ok = p_ok[j] && k_ok && static_cast<unsigned>(hi) < c.H && static_cast<unsigned>(wi) < c.W;
            rb[j] = ok ? __ldg(reinterpret_cast<const uint4*>(xq + (xpos[j] + (unsigned long long)hi * c.W + wi) * cw_n + cw))
                       : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto store = [&](int buf) {
        unsigned int* as = as_buf(buf);
        unsigned int* bs = bs_buf(buf);
        if (a_thread) {
            as[(4 * g + 0) * SA + row] = ra.x;
            as[(4 * g + 1) * SA + row] = ra.y;
            as[(4 * g + 2) * SA + row] = ra.z;
            as[(4 * g + 3) * SA + row] = ra.w;
        }
#pragma unroll
        for (int j = 0; j < NB; ++j) {
            const int pos = row + 64 * j;
            bs[(4 * g + 0) * SB + pos] = rb[j].x;
            bs[(4 * g + 1) * SB + pos] = rb[j].y;
            bs[(4 * g + 2) * SB + pos] = rb[j].z;
            bs[(4 * g + 3) * SB + pos] = rb[j].w;
        }
    };

    int acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { acc[i][j] = 0; }
    }

    load(kbeg);
    store(0);
    __syncthreads();
    int cur = 0;
    for (unsigned k0 = kbeg; k0 < kend; k0 += BRAIN_CI_KW) {
        const bool more = k0 + BRAIN_CI_KW < kend;
        if (more) { load(k0 + BRAIN_CI_KW); }
        const unsigned int* as = as_buf(cur);
        const unsigned int* bs = bs_buf(cur);
#pragma unroll
        for (int kk = 0; kk < BRAIN_CI_KW; ++kk) {
            const uint4 a = *reinterpret_cast<const uint4*>(as + kk * SA + ty * 4);
            const uint4 b = *reinterpret_cast<const uint4*>(bs + kk * SB + tx * 4);
            const unsigned int av[4] = {a.x, a.y, a.z, a.w};
            const unsigned int bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) { acc[i][j] = brain_ci_dp4a(av[i], bv[j], acc[i][j]); }
            }
        }
        if (more) { store(cur ^ 1); }
        __syncthreads();
        cur ^= 1;
    }

    // Write: rows co0 + ty * 4 + i, four consecutive positions from p0 + tx * 4.
    const bool vec = (HoWo % 4u == 0u) && ((reinterpret_cast<unsigned long long>(y) & 15ull) == 0ull);
    const unsigned pr = p0 + (unsigned)tx * 4u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned oc = co0 + (unsigned)ty * 4u + i;
        if (oc >= c.Cout) { continue; }
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = PARTIAL ? __int_as_float(acc[i][j]) : brain_ci_finish(acc[i][j], esb, act, oc);
        }
        if (pr >= P) { continue; }
        if (vec) {
            const unsigned n = pr / HoWo, q = pr - n * HoWo;
            *reinterpret_cast<float4*>(y + ((unsigned long long)n * c.Cout + oc) * HoWo + q) = make_float4(v[0], v[1], v[2], v[3]);
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned p = pr + j;
                if (p < P) {
                    const unsigned n = p / HoWo;
                    y[((unsigned long long)n * c.Cout + oc) * HoWo + (p - n * HoWo)] = v[j];
                }
            }
        }
    }
}

// The block's tile: decode the block index into (run, channel tile, position
// tile), or exit if the grid has more blocks than the shape (block-uniform).
// `splits` = 1 is the whole reduction with the finishing epilogue.
template <bool PARTIAL>
__device__ __forceinline__ void brain_conv_i8_block(const unsigned int* params, const unsigned int* xq, const unsigned int* wq,
                                                    const float* esb, unsigned act, unsigned splits, float* y) {
    __shared__ __align__(16) unsigned int smem[BRAIN_CI_SMEM_WORDS];
    const BrainCiP c = brain_ci_params(params);
    const unsigned bm = brain_ci_bm(c.Cout);
    const unsigned bn = bm == 32u ? BRAIN_CI_BN_WIDE : BRAIN_CI_BN_NARROW;
    const unsigned P = c.N * c.Ho * c.Wo;
    const unsigned tiles_m = (c.Cout + bm - 1u) / bm;
    const unsigned tiles_n = (P + bn - 1u) / bn;
    const unsigned per_run = tiles_m * tiles_n;
    const unsigned blk = blockIdx.y * gridDim.x + blockIdx.x;
    if (per_run == 0u || splits == 0u || blk >= per_run * splits) { return; }  // block-uniform
    const unsigned run = blk / per_run;
    const unsigned tile = blk - run * per_run;
    const unsigned tile_m = tile % tiles_m;
    const unsigned tile_n = tile / tiles_m;
    // Whole 16-word chunks per run; the last run takes what is left.
    const unsigned kw_total = c.K * c.K * (c.Cin / 4u);
    const unsigned chunks = (kw_total + BRAIN_CI_KW - 1u) / BRAIN_CI_KW;
    const unsigned per_chunks = (chunks + splits - 1u) / splits;
    const unsigned kbeg = run * per_chunks * BRAIN_CI_KW;
    const unsigned kend = min(kw_total, kbeg + per_chunks * BRAIN_CI_KW);
    if (kbeg >= kend) { return; }  // the host's split leaves no run empty
    float* out = PARTIAL ? y + (unsigned long long)run * c.N * c.Cout * c.Ho * c.Wo : y;
    if (bm == 32u) {
        brain_conv_i8_tile<32, PARTIAL>(c, xq, wq, esb, act, out, tile_m, tile_n, kbeg, kend, smem);
    } else {
        brain_conv_i8_tile<64, PARTIAL>(c, xq, wq, esb, act, out, tile_m, tile_n, kbeg, kend, smem);
    }
}

// `conv_act`'s uniform: the ten conv words and the activation selector.
extern "C" __global__ void __launch_bounds__(BRAIN_CI_THREADS) brain_conv_i8_fwd(const unsigned int* params, const unsigned int* xq,
                                                                              const unsigned int* wq, const float* esb, float* y) {
    brain_conv_i8_block<false>(params, xq, wq, esb, params[10], 1u, y);
}

// The ten conv words and the run count: each run's raw int32 sums go to its
// own plane of `part`, `[S][N][Cout][Ho][Wo]`.
extern "C" __global__ void __launch_bounds__(BRAIN_CI_THREADS) brain_conv_i8_fwd_splitk(const unsigned int* params, const unsigned int* xq,
                                                                                     const unsigned int* wq, float* part) {
    brain_conv_i8_block<true>(params, xq, wq, nullptr, 0u, params[10], part);
}

// Params `[total, Cout, Ho*Wo, S, act]`: one thread an output element, the S
// planes of int32 partial sums added (exact, so in any order) and finished
// like `brain_conv_i8_fwd`'s.
extern "C" __global__ void __launch_bounds__(BRAIN_CI_THREADS) brain_conv_i8_reduce(const unsigned int* params, const int* part,
                                                                                 const float* esb, float* y) {
    const unsigned total = params[0], cout = params[1], howo = params[2], splits = params[3], act = params[4];
    const unsigned i = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) { return; }
    int sum = 0;
    for (unsigned r = 0; r < splits; ++r) { sum += part[(unsigned long long)r * total + i]; }
    y[i] = brain_ci_finish(sum, esb, act, (i / howo) % cout);
}
