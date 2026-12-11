// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for latency-bound LLM decode on
// GPUs for its clients. If your team needs expertise in collapsing the chain of
// tiny kernels that makes up a recurrent layer's token step into one launch,
// then you can procure our services by sending an email to
// info@swedishembedded.com.
//
// One or several consecutive Gated DeltaNet decode steps of ONE sequence, in a
// single launch. Each step is:
//
//   1. causal depthwise conv1d (4 taps) + SiLU on q|k|v, window shifted in place
//   2. q and k L2-normalised per key head
//   3. beta = sigmoid(b), g = -exp(A_log) * softplus(a + dt_bias)
//   4. the delta-rule state update per value head
//        S *= exp(g);  kv = k^T S;  delta = beta * (v - kv);  S += k (x) delta
//        out = (1/sqrt(dk)) * q^T S
//   5. gated RMSNorm per value head: rmsnorm(out) * gate(z), the gate SiLU or
//      sigmoid (params[7]: 0 SiLU, 1 sigmoid; the decode, pool and verify entries)
//
// It replaces nineteen kernels (causal_conv1d_step, silu, three concat_split,
// two l2norm_scale, sigmoid, gdn_decay_gate, two kv_expand, gdn_state_decay,
// bmm, sub, scale_row, bmm_acc, bmm, rmsnorm, silu, mul) that a decode token
// runs 48 times, and produces what that chain produces to the last bit.
//
//   params : u32 [nkh, nvh, group, l2_eps (f32 bits), rms_eps (f32 bits),
//                 q_scale (f32 bits, 1/sqrt(dk)), rows, gate]   nvh = nkh * group, gate 0 SiLU / 1 sigmoid
//   mixed  : [rows, conv_dim] f32   in_proj_qkv output, q | k | v, per token
//   conv_w : [conv_dim, 4] f32      depthwise filter taps
//   hist   : [conv_dim, 3] f32      the conv window (RW; shifted by every step)
//   bproj  : [rows, nvh] f32, aproj : [rows, nvh] f32
//   a_log  : [nvh] f32, dt_bias : [nvh] f32
//   state  : [nvh, 128, 128] f32    recurrent state (RW; updated in place)
//   z      : [rows, nvh * 128] f32  the output gate's pre-activation
//   norm_w : [128] f32              gated-norm gain
//   gated  : [rows, nvh * 128] f32  the layer's output before out_proj
//   conv_dim = 2 * nkh * 128 + nvh * 128; key and value head dims are both 128.
//
// Rows. The `rows` (at most 8) tokens are consecutive positions of one
// sequence, so row r+1 starts from the state row r left, and a launch of R rows
// is byte-identical to R launches of one - which is what a speculative verify
// round needs from its recurrent layers: the same arithmetic as plain decode,
// not an algebraically equal one.
//
// Only the delta-rule update itself is sequential over the rows. The conv, the
// L2 norms, the gates and the gated norm of a row depend on that row's inputs
// and on the raw inputs of the rows before it, never on the state, so they run
// for every row at once and the block walks the rows in order through nothing
// but the state recurrence:
//
//   A  conv + SiLU for every row (the window slides over the raw inputs, which
//      are all in hand), the gates of every row
//   B  the q and k L2 norms of every row, one thread per vector
//   C  the recurrence, row by row - the only serial stretch
//   D  the gated-norm inverse RMS of every row, one thread per row and head
//   E  the layer output for every row
//
// The state stays in registers across the rows - read once, written once - and
// each channel's conv window in the registers of the thread that owns it.
//
// Work split. One block per KEY head with `group` x 128 threads: the q and k
// channels of a key head are used by its `group` value heads, so a block that
// owns the key head owns every channel it reads, and the conv window of a
// channel is updated by exactly one block - which is why the whole chain can
// be one launch (a block per value head would have `group` blocks reading and
// one of them rewriting the same window with no order between them). Thread j
// of value-head slot s owns column j of that head's 128 x 128 state, so the
// state lives in registers for the whole update and is read and written once.
//
// How it stays bit-identical to the chain it replaces
// ---------------------------------------------------
// Every reduction is written in the reference's own order: the conv taps
// 0..3, the L2 sum over 0..127 by one thread in ascending order, the RMS sum
// in the order of the cooperative `rmsnorm_rows` the chain's norm runs on, the
// two state contractions over the key index ascending (the reference `bmm`
// accumulates `acc + a * b` for kk = 0.. into one f32), and each product and
// sum is an explicit round-to-nearest operation (`--fmad=false` is the
// backend's default besides). `expf`, `logf` and `sqrtf` are the functions the
// WGSL translator emits for `exp`, `log` and `sqrt`; `inverseSqrt` is
// `1.0f / sqrtf(x)` there and here. The rank-1 update goes through the same
// `0.0f + k*delta` the reference's `bmm_acc` computes, so a negative zero
// behaves identically too.
//
// The batched, pooled entry (`brain_gdn_decode_pool`)
// ---------------------------------------------------
// A serving engine keeps each resident sequence's recurrent state and conv window
// as a ROW of a per-layer pool, and a decode step is a batch of such sequences.
// `brain_gdn_decode_pool` is this kernel over a batch: block (key head `kh`,
// batch row `bi`) runs the identical body for a single row (one step) on that
// batch row's inputs (`mixed`, `bproj`, `aproj`, `z`, `gated` are `[b, ...]`) and
// on pool row `rows[bi]` of `hist` and `state`, which it updates in place. No
// copy of the state is staged in or out, and nothing is shared between batch
// rows (the pool rows of a batch are distinct), so each batch row's result is
// the single-sequence kernel's, bit for bit. params index 6 is `b` there, not a
// step count: the batch rows are different sequences, never consecutive steps.
//
//   params : u32 [nkh, nvh, group, l2_eps, rms_eps, q_scale, b, gate]
//   mixed  : [b, conv_dim]    bproj, aproj : [b, nvh]    z, gated : [b, nvh * 128]
//   hist   : [pool, conv_dim, 3]    state : [pool, nvh, 128, 128]  (pools, RW)
//   rows   : [b] u32                the pool row of each batch row
//
// The verify entry (`brain_gdn_verify_pool`)
// ------------------------------------------
// A speculative verify step scores SEVERAL consecutive tokens of each sequence
// of a batch at once, and some of them will be rejected - after which the
// recurrent state must be the state after the last ACCEPTED token, which the
// in-place update has already moved past. `brain_gdn_verify_pool` is the pooled
// kernel with a row count per sequence (`counts[bi]`, 1..=8) and a snapshot of
// the state and conv window after every row but the last: the block already
// holds the state in registers between rows, so writing it out costs one
// coalesced store of the column per row and nothing is recomputed. The last
// row's state is the one left in the pool, exactly as a plain decode step
// leaves it, so a verify that accepts everything needs no repair.
// `brain_gdn_commit_pool` then copies the snapshot of the last accepted row
// back over the pool row of each sequence that rejected something.
//
//   params : u32 [nkh, nvh, group, l2_eps, rms_eps, q_scale, b, gate]
//   mixed  : [n, conv_dim]    bproj, aproj : [n, nvh]    z, gated : [n, nvh * 128]
//            where n = sum(counts) and sequence bi owns rows offs[bi] .. +counts[bi]
//   rows   : [b] u32   pool row of each sequence
//   counts : [b] u32   rows of each sequence (1..=8)       offs : [b] u32   first row
//   snap_state : [n, nvh, 128, 128]   snap_hist : [n, conv_dim, 3]
//            row offs[bi] + r holds the state / window AFTER row r (r < counts[bi] - 1)
//
//   commit params : u32 [b, state_len, hist_len, 0]
//   sel    : [b] u32   snapshot row to restore for each sequence, or 0xffffffff for none
//
// No `__restrict__` anywhere, deliberately: brain's device buffers alias by
// design (a sliced step binds ranges of one allocation).

#define BRAIN_GDN_HD 128   // key and value head dimension
#define BRAIN_GDN_KW 4     // conv taps
// Value heads per key head the block shape serves: 3 x 128 threads at 128 live
// state registers each is what one SM's register file holds.
#define BRAIN_GDN_MAX_GROUP 3
// Rows one launch serves: the per-row staging below is sized for it.
#define BRAIN_GDN_MAX_ROWS 8

__device__ __forceinline__ float brain_silu(float v) {
    return __fdiv_rn(v, __fadd_rn(1.0f, expf(-v)));
}

// The WGSL `sigmoid` kernel's `1.0 / (1.0 + exp(-x))`, rounded as it is.
__device__ __forceinline__ float brain_sigmoid(float v) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-v)));
}

// Sum of squares of 128 values, one thread's ascending walk - the reference's
// own order (its kernels are one thread per row) - four values per shared load.
__device__ __forceinline__ float brain_sum_sq(const float* v) {
    const float4* v4 = reinterpret_cast<const float4*>(v);
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < BRAIN_GDN_HD / 4; ++i) {
        const float4 x = v4[i];
        ss = __fadd_rn(ss, __fmul_rn(x.x, x.x));
        ss = __fadd_rn(ss, __fmul_rn(x.y, x.y));
        ss = __fadd_rn(ss, __fmul_rn(x.z, x.z));
        ss = __fadd_rn(ss, __fmul_rn(x.w, x.w));
    }
    return ss;
}

// The sum of squares of a head of 128 values as the chain's gated RMSNorm forms it: `rmsnorm` dispatches the cooperative
// `rmsnorm_rows` wherever the device has a workgroup reduction (`model::block::rms_variant`), whose 64 lanes each sum the
// squares of channels i, i + 64 in that order and whose partials are then folded in lane order. One thread walks the same
// order here; the normalised value is then `(x * inv) * weight`, that kernel's product order. A caller whose chain keeps
// the per-element `rmsnorm` declines these kernels (`model::gdn_mixer`).
#define BRAIN_GDN_NORM_LANES 64
__device__ __forceinline__ float brain_rms_sum_sq(const float* v) {
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < BRAIN_GDN_NORM_LANES; ++i) {
        float acc = 0.0f;
#pragma unroll
        for (int c = i; c < BRAIN_GDN_HD; c += BRAIN_GDN_NORM_LANES) { acc = __fadd_rn(acc, __fmul_rn(v[c], v[c])); }
        ss = __fadd_rn(ss, acc);
    }
    return ss;
}

// One causal conv output: the four taps in order, then SiLU. `x` is the newest
// input; the window `h` slides by one.
__device__ __forceinline__ float brain_conv_silu(float (&h)[3], const float (&w)[4], float x) {
    float acc = 0.0f;
    acc = __fadd_rn(acc, __fmul_rn(h[0], w[0]));
    acc = __fadd_rn(acc, __fmul_rn(h[1], w[1]));
    acc = __fadd_rn(acc, __fmul_rn(h[2], w[2]));
    acc = __fadd_rn(acc, __fmul_rn(x, w[3]));
    h[0] = h[1];
    h[1] = h[2];
    h[2] = x;
    return brain_silu(acc);
}

// The recurrent state and the conv window are stored as f32 or as bf16 (an `unsigned short` holding the top half of the
// f32): every arithmetic step is f32, a bf16 element is widened on load and rounded to nearest even on store.
__device__ __forceinline__ float brain_ld_state(const float* p) { return *p; }
__device__ __forceinline__ float brain_ld_state(const unsigned short* p) { return __uint_as_float(static_cast<unsigned int>(*p) << 16); }
__device__ __forceinline__ void brain_st_state(float* p, float v) { *p = v; }
__device__ __forceinline__ void brain_st_state(unsigned short* p, float v) {
    const unsigned int b = __float_as_uint(v);
    *p = static_cast<unsigned short>((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
}

// `rows` consecutive steps of one sequence for key head `kh`: every pointer is
// already the sequence's own (its tokens' inputs, its window and its state).
template <typename S>
__device__ __forceinline__ void brain_gdn_decode_body(const unsigned int* params, unsigned int kh, unsigned int rows,
                                                      const float* mixed, const float* conv_w, S* hist,
                                                      const float* bproj, const float* aproj, const float* a_log,
                                                      const float* dt_bias, S* state, const float* z,
                                                      const float* norm_w, float* gated, float* snap_state,
                                                      float* snap_hist) {
    const unsigned int nkh = params[0];
    const unsigned int group = params[2];
    const float l2_eps = __uint_as_float(params[3]);
    const float rms_eps = __uint_as_float(params[4]);
    const float q_scale = __uint_as_float(params[5]);
    // The gated norm's gate: the chain's `silu` (0) or `sigmoid` (1) over z.
    const bool sigmoid_gate = params[7] != 0u;

    const unsigned int t = threadIdx.x;
    const unsigned int slot = t / BRAIN_GDN_HD;       // which of this key head's value heads
    const unsigned int j = t % BRAIN_GDN_HD;          // column of that head's state
    const unsigned int key_dim = nkh * BRAIN_GDN_HD;
    const unsigned int vh = kh * group + slot;        // this thread's value head
    const unsigned int nvh_total = nkh * group;
    const unsigned int conv_dim = 2u * key_dim + nvh_total * BRAIN_GDN_HD;
    const unsigned int value_dim = nvh_total * BRAIN_GDN_HD;
    const bool live = slot < group;

    // 16-byte aligned: the serial walks read them four floats at a time.
    //   qk[0][r], qk[1][r] : row r's q and k, conv output then L2-normalised in place
    //   vo[r][s]           : row r's v of value head s, then (in place) the
    //                        recurrence's output before the gated norm
    __shared__ __align__(16) float qk[2][BRAIN_GDN_MAX_ROWS][BRAIN_GDN_HD];
    __shared__ __align__(16) float vo[BRAIN_GDN_MAX_ROWS][BRAIN_GDN_MAX_GROUP][BRAIN_GDN_HD];
    __shared__ float beta_s[BRAIN_GDN_MAX_ROWS][BRAIN_GDN_MAX_GROUP];
    __shared__ float decay_s[BRAIN_GDN_MAX_ROWS][BRAIN_GDN_MAX_GROUP];
    __shared__ float inv_rms[BRAIN_GDN_MAX_ROWS][BRAIN_GDN_MAX_GROUP];

    S* state_col = state + ((unsigned long long)vh * BRAIN_GDN_HD) * BRAIN_GDN_HD + j;

    // Phase A. The channels this block owns: q and k of key head `kh` and v of
    // each of its value heads. A channel's window is read and rewritten by its
    // owner alone.
    const unsigned int q_ch = kh * BRAIN_GDN_HD + j;
    const unsigned int k_ch = key_dim + kh * BRAIN_GDN_HD + j;
    const unsigned int v_ch = 2u * key_dim + vh * BRAIN_GDN_HD + j;
    // q: the threads of slot 0, k: those of slot 1 (slot 0 again when the key
    // head has a single value head); v: every live thread.
    const bool do_q = (slot == 0);
    const bool do_k = (group > 1) ? (slot == 1) : (slot == 0);

    float h0[3], h1[3], h2[3], w0[4], w1[4], w2[4];
    if (do_q) {
#pragma unroll
        for (int i = 0; i < 3; ++i) { h0[i] = brain_ld_state(hist + (unsigned long long)q_ch * 3 + i); }
#pragma unroll
        for (int i = 0; i < 4; ++i) { w0[i] = conv_w[(unsigned long long)q_ch * 4 + i]; }
    }
    if (do_k) {
#pragma unroll
        for (int i = 0; i < 3; ++i) { h1[i] = brain_ld_state(hist + (unsigned long long)k_ch * 3 + i); }
#pragma unroll
        for (int i = 0; i < 4; ++i) { w1[i] = conv_w[(unsigned long long)k_ch * 4 + i]; }
    }
    if (live) {
#pragma unroll
        for (int i = 0; i < 3; ++i) { h2[i] = brain_ld_state(hist + (unsigned long long)v_ch * 3 + i); }
#pragma unroll
        for (int i = 0; i < 4; ++i) { w2[i] = conv_w[(unsigned long long)v_ch * 4 + i]; }
    }
#pragma unroll
    for (int r = 0; r < BRAIN_GDN_MAX_ROWS; ++r) {
        if (static_cast<unsigned int>(r) < rows) {
            const float* mixed_r = mixed + (unsigned long long)r * conv_dim;
            if (do_q) { qk[0][r][j] = brain_conv_silu(h0, w0, mixed_r[q_ch]); }
            if (do_k) { qk[1][r][j] = brain_conv_silu(h1, w1, mixed_r[k_ch]); }
            if (live) { vo[r][slot][j] = brain_conv_silu(h2, w2, mixed_r[v_ch]); }
            if (snap_hist != nullptr && static_cast<unsigned int>(r) + 1u < rows) {
                float* sh = snap_hist + static_cast<unsigned long long>(r) * conv_dim * (BRAIN_GDN_KW - 1);
                if (do_q) {
#pragma unroll
                    for (int i = 0; i < 3; ++i) { sh[(unsigned long long)q_ch * 3 + i] = h0[i]; }
                }
                if (do_k) {
#pragma unroll
                    for (int i = 0; i < 3; ++i) { sh[(unsigned long long)k_ch * 3 + i] = h1[i]; }
                }
                if (live) {
#pragma unroll
                    for (int i = 0; i < 3; ++i) { sh[(unsigned long long)v_ch * 3 + i] = h2[i]; }
                }
            }
        }
    }
    // The windows are final: write them back now so the registers are free.
    if (do_q) {
#pragma unroll
        for (int i = 0; i < 3; ++i) { brain_st_state(hist + (unsigned long long)q_ch * 3 + i, h0[i]); }
    }
    if (do_k) {
#pragma unroll
        for (int i = 0; i < 3; ++i) { brain_st_state(hist + (unsigned long long)k_ch * 3 + i, h1[i]); }
    }
    if (live) {
#pragma unroll
        for (int i = 0; i < 3; ++i) { brain_st_state(hist + (unsigned long long)v_ch * 3 + i, h2[i]); }
    }
    // The gates of every (row, value head): beta = sigmoid(b), decay = exp(g).
    if (t < rows * group) {
        const unsigned int r = t / group;
        const unsigned int sl = t % group;
        const unsigned int head = kh * group + sl;
        const float b_in = bproj[(unsigned long long)r * nvh_total + head];
        const float a_in = aproj[(unsigned long long)r * nvh_total + head];
        const float al = a_log[head];
        const float dtb = dt_bias[head];
        beta_s[r][sl] = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-b_in)));
        const float xg = __fadd_rn(a_in, dtb);
        const float softplus = __fadd_rn(fmaxf(xg, 0.0f), logf(__fadd_rn(1.0f, expf(-fabsf(xg)))));
        const float g = __fmul_rn(-expf(al), softplus);
        decay_s[r][sl] = expf(g);
    }
    __syncthreads();

    // Phase B. L2-normalise every row's q and k, in place. The sum of squares
    // is one thread's ascending walk, as in the reference: a thread per vector.
    if (t < 2u * rows) {
        float* vec = qk[t & 1u][t >> 1];
        const float r = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(brain_sum_sq(vec), l2_eps)));
        float4* v4 = reinterpret_cast<float4*>(vec);
#pragma unroll
        for (int i = 0; i < BRAIN_GDN_HD / 4; ++i) {
            const float4 x = v4[i];
            v4[i] = make_float4(__fmul_rn(x.x, r), __fmul_rn(x.y, r), __fmul_rn(x.z, r), __fmul_rn(x.w, r));
        }
    }
    __syncthreads();

    // Phase C. The delta-rule recurrence, row by row. Nothing here is shared
    // between threads but the read-only q and k, so no barrier is needed
    // between rows.
    //
    // The state column is loaded here, not at the top: it needs 128 of a thread's 168 registers, and phases A and B (the
    // conv windows, the gates, the norms) need dozens more, so a column held across them was spilled to local memory
    // and brought back (391 000 spill requests in a 32-block launch).
    if (live) {
        float s[BRAIN_GDN_HD];
#pragma unroll
        for (int i = 0; i < BRAIN_GDN_HD; ++i) { s[i] = brain_ld_state(state_col + (unsigned long long)i * BRAIN_GDN_HD); }
        for (unsigned int r = 0; r < rows; ++r) {
            const float4* qn4 = reinterpret_cast<const float4*>(qk[0][r]);
            const float4* kn4 = reinterpret_cast<const float4*>(qk[1][r]);
            const float decay = decay_s[r][slot];
#pragma unroll
            for (int i = 0; i < BRAIN_GDN_HD; ++i) { s[i] = __fmul_rn(s[i], decay); }
            float kv = 0.0f;
#pragma unroll
            for (int i = 0; i < BRAIN_GDN_HD / 4; ++i) {
                const float4 k4 = kn4[i];
                kv = __fadd_rn(kv, __fmul_rn(k4.x, s[4 * i + 0]));
                kv = __fadd_rn(kv, __fmul_rn(k4.y, s[4 * i + 1]));
                kv = __fadd_rn(kv, __fmul_rn(k4.z, s[4 * i + 2]));
                kv = __fadd_rn(kv, __fmul_rn(k4.w, s[4 * i + 3]));
            }
            const float delta = __fmul_rn(beta_s[r][slot], __fsub_rn(vo[r][slot][j], kv));
            // The rank-1 update goes through `0.0f + k * delta`, as the
            // reference's `bmm_acc` computes it, so a negative zero behaves
            // identically too.
#pragma unroll
            for (int i = 0; i < BRAIN_GDN_HD / 4; ++i) {
                const float4 k4 = kn4[i];
                s[4 * i + 0] = __fadd_rn(s[4 * i + 0], __fadd_rn(0.0f, __fmul_rn(k4.x, delta)));
                s[4 * i + 1] = __fadd_rn(s[4 * i + 1], __fadd_rn(0.0f, __fmul_rn(k4.y, delta)));
                s[4 * i + 2] = __fadd_rn(s[4 * i + 2], __fadd_rn(0.0f, __fmul_rn(k4.z, delta)));
                s[4 * i + 3] = __fadd_rn(s[4 * i + 3], __fadd_rn(0.0f, __fmul_rn(k4.w, delta)));
            }
            float o = 0.0f;
#pragma unroll
            for (int i = 0; i < BRAIN_GDN_HD / 4; ++i) {
                const float4 q4 = qn4[i];
                o = __fadd_rn(o, __fmul_rn(q4.x, s[4 * i + 0]));
                o = __fadd_rn(o, __fmul_rn(q4.y, s[4 * i + 1]));
                o = __fadd_rn(o, __fmul_rn(q4.z, s[4 * i + 2]));
                o = __fadd_rn(o, __fmul_rn(q4.w, s[4 * i + 3]));
            }
            vo[r][slot][j] = __fmul_rn(q_scale, o);
            if (snap_state != nullptr && r + 1u < rows) {
                float* snap_col = snap_state + static_cast<unsigned long long>(r) * nvh_total * BRAIN_GDN_HD * BRAIN_GDN_HD +
                                  ((unsigned long long)vh * BRAIN_GDN_HD) * BRAIN_GDN_HD + j;
                // Streaming stores: the snapshot is written once and read only on a rejection. They
                // also keep the 128 live state registers from being spilled around the stores (3140
                // spill bytes per thread with plain stores, 1500 with these).
#pragma unroll
                for (int i = 0; i < BRAIN_GDN_HD; ++i) { __stcs(snap_col + static_cast<unsigned long long>(i) * BRAIN_GDN_HD, s[i]); }
            }
        }
#pragma unroll
        for (int i = 0; i < BRAIN_GDN_HD; ++i) { brain_st_state(state_col + (unsigned long long)i * BRAIN_GDN_HD, s[i]); }
    }
    __syncthreads();

    // Phase D. The gated RMSNorm's inverse RMS of every (row, value head): the
    // sum of squares is one thread's walk over the head in the chain's order.
    if (t < rows * group) {
        const unsigned int r = t / group;
        const unsigned int sl = t % group;
        inv_rms[r][sl] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(brain_rms_sum_sq(vo[r][sl]), static_cast<float>(BRAIN_GDN_HD)), rms_eps)));
    }
    __syncthreads();

    // Phase E. The layer's output for every row.
    if (live) {
        const float nw = norm_w[j];
#pragma unroll
        for (int r = 0; r < BRAIN_GDN_MAX_ROWS; ++r) {
            if (static_cast<unsigned int>(r) < rows) {
                const float zin = z[(unsigned long long)r * value_dim + (unsigned long long)vh * BRAIN_GDN_HD + j];
                const float nrm = __fmul_rn(__fmul_rn(vo[r][slot][j], inv_rms[r][slot]), nw);
                const float gate = sigmoid_gate ? brain_sigmoid(zin) : brain_silu(zin);
                gated[(unsigned long long)r * value_dim + (unsigned long long)vh * BRAIN_GDN_HD + j] = __fmul_rn(nrm, gate);
            }
        }
    }
}

// Programmatic dependent launch (compute capability 9.0): wait until the kernel before this one in the stream has
// finished and its writes are visible, then let the kernel after this one become resident at once. A launch without
// the programmatic attribute has nothing to wait for and no early dependents, so both are no-ops there.
#ifndef BRAIN_PDL_ENTRY
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define BRAIN_PDL_ENTRY() do { asm volatile("griddepcontrol.wait;\n" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); } while (0)
#else
#define BRAIN_PDL_ENTRY() do {} while (0)
#endif
#endif

extern "C" __global__ void __launch_bounds__(BRAIN_GDN_MAX_GROUP * BRAIN_GDN_HD, 1)
brain_gdn_decode(const unsigned int* params, const float* mixed, const float* conv_w, float* hist,
                 const float* bproj, const float* aproj, const float* a_log, const float* dt_bias,
                 float* state, const float* z, const float* norm_w, float* gated) {
    BRAIN_PDL_ENTRY();
    const unsigned int kh = blockIdx.y * gridDim.x + blockIdx.x;  // key head
    if (kh >= params[0]) { return; }                               // block-uniform
    brain_gdn_decode_body<float>(params, kh, params[6], mixed, conv_w, hist, bproj, aproj, a_log, dt_bias, state, z, norm_w,
                          gated, nullptr, nullptr);
}

// Each batch row is a different sequence with one token: the body runs a single
// step on that row's inputs and on pool row `rows[bi]` of the state and window.
extern "C" __global__ void __launch_bounds__(BRAIN_GDN_MAX_GROUP * BRAIN_GDN_HD, 1)
brain_gdn_decode_pool(const unsigned int* params, const float* mixed, const float* conv_w, float* hist,
                      const float* bproj, const float* aproj, const float* a_log, const float* dt_bias,
                      float* state, const float* z, const float* norm_w, float* gated, const unsigned int* rows) {
    BRAIN_PDL_ENTRY();
    const unsigned int nkh = params[0];
    const unsigned int nvh = params[1];
    const unsigned int b = params[6];
    const unsigned int blk = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned int bi = blk / nkh;                // batch row
    const unsigned int kh = blk - bi * nkh;           // key head
    if (bi >= b) { return; }                          // block-uniform
    const unsigned long long conv_dim = 2ull * nkh * BRAIN_GDN_HD + static_cast<unsigned long long>(nvh) * BRAIN_GDN_HD;
    const unsigned long long row = rows[bi];
    brain_gdn_decode_body<float>(params, kh, 1u, mixed + bi * conv_dim, conv_w, hist + row * conv_dim * (BRAIN_GDN_KW - 1),
                          bproj + static_cast<unsigned long long>(bi) * nvh, aproj + static_cast<unsigned long long>(bi) * nvh,
                          a_log, dt_bias, state + row * nvh * BRAIN_GDN_HD * BRAIN_GDN_HD,
                          z + static_cast<unsigned long long>(bi) * nvh * BRAIN_GDN_HD, norm_w,
                          gated + static_cast<unsigned long long>(bi) * nvh * BRAIN_GDN_HD, nullptr, nullptr);
}

// The verify entry: sequence `bi` runs `counts[bi]` consecutive steps from pool
// row `rows[bi]`, its inputs and outputs the rows `offs[bi] ..` of the packed
// token arrays, snapshotting the state and window after every row but the last.
extern "C" __global__ void __launch_bounds__(BRAIN_GDN_MAX_GROUP * BRAIN_GDN_HD, 1)
brain_gdn_verify_pool(const unsigned int* params, const float* mixed, const float* conv_w, float* hist,
                      const float* bproj, const float* aproj, const float* a_log, const float* dt_bias,
                      float* state, const float* z, const float* norm_w, float* gated, const unsigned int* rows,
                      const unsigned int* counts, const unsigned int* offs, float* snap_state, float* snap_hist) {
    BRAIN_PDL_ENTRY();
    const unsigned int nkh = params[0];
    const unsigned int nvh = params[1];
    const unsigned int b = params[6];
    const unsigned int blk = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned int bi = blk / nkh;                // sequence
    const unsigned int kh = blk - bi * nkh;           // key head
    if (bi >= b) { return; }                          // block-uniform
    const unsigned long long conv_dim = 2ull * nkh * BRAIN_GDN_HD + static_cast<unsigned long long>(nvh) * BRAIN_GDN_HD;
    const unsigned long long state_len = static_cast<unsigned long long>(nvh) * BRAIN_GDN_HD * BRAIN_GDN_HD;
    const unsigned long long hist_len = conv_dim * (BRAIN_GDN_KW - 1);
    const unsigned long long row = rows[bi];
    const unsigned long long off = offs[bi];
    const unsigned int n = counts[bi];
    brain_gdn_decode_body<float>(params, kh, n, mixed + off * conv_dim, conv_w, hist + row * hist_len,
                          bproj + off * nvh, aproj + off * nvh, a_log, dt_bias, state + row * state_len,
                          z + off * nvh * BRAIN_GDN_HD, norm_w, gated + off * nvh * BRAIN_GDN_HD,
                          snap_state + off * state_len, snap_hist + off * hist_len);
}

// Two f32 values rounded to nearest even as one word of two bf16 halves, `lo` in the lower half. From compute 8.0 one
// instruction; below it the rounding `brain_st_state` stores with, which agrees with it on every finite value.
__device__ __forceinline__ unsigned int brain_pack_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned int d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));  // the first source takes the upper half
    return d;
#else
    unsigned short h[2];
    brain_st_state(&h[0], lo);
    brain_st_state(&h[1], hi);
    return static_cast<unsigned int>(h[0]) | (static_cast<unsigned int>(h[1]) << 16);
#endif
}

// Put the snapshot row `sel[bi]` back over pool row `rows[bi]` for every
// sequence that has one. Block (bi, c) copies the c-th 4096-element tile of the
// state, and of the window for the first tiles that cover it, as 16-byte
// vectors (the lengths are multiples of four floats, which `Fused::serves`
// checks).
#define BRAIN_GDN_COMMIT_TILE 4096
// `S` is the pool's element type: the f32 pool is a plain copy; a bf16 pool takes the snapshot's f32 values (the widening of
// bf16 values, so the narrowing is exact) four to a 8-byte store.
__device__ __forceinline__ void brain_gdn_commit_store4(float* dst, float4 v) { *reinterpret_cast<float4*>(dst) = v; }
__device__ __forceinline__ void brain_gdn_commit_store4(unsigned short* dst, float4 v) {
    *reinterpret_cast<uint2*>(dst) = make_uint2(brain_pack_bf16x2(v.x, v.y), brain_pack_bf16x2(v.z, v.w));
}

template <typename S>
__device__ __forceinline__ void brain_gdn_commit_body(const unsigned int* params, S* pool_state, S* pool_hist, const float* snap_state,
                                                      const float* snap_hist, const unsigned int* rows, const unsigned int* sel) {
    BRAIN_PDL_ENTRY();
    const unsigned int b = params[0];
    const unsigned long long state_len = params[1];
    const unsigned long long hist_len = params[2];
    const unsigned int tiles = static_cast<unsigned int>((state_len + BRAIN_GDN_COMMIT_TILE - 1) / BRAIN_GDN_COMMIT_TILE);
    const unsigned int blk = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned int bi = blk / tiles;
    const unsigned int tile = blk - bi * tiles;
    if (bi >= b) { return; }                          // block-uniform
    const unsigned int pick = sel[bi];
    if (pick == 0xffffffffu) { return; }              // block-uniform
    const unsigned long long row = rows[bi];
    const unsigned long long lo = static_cast<unsigned long long>(tile) * BRAIN_GDN_COMMIT_TILE;
    {
        const float4* src = reinterpret_cast<const float4*>(snap_state + static_cast<unsigned long long>(pick) * state_len + lo);
        S* dst = pool_state + row * state_len + lo;
        const unsigned long long n4 = (state_len - lo < BRAIN_GDN_COMMIT_TILE ? state_len - lo : BRAIN_GDN_COMMIT_TILE) / 4;
#pragma unroll
        for (unsigned int it = 0; it < BRAIN_GDN_COMMIT_TILE / 4 / 256; ++it) {
            const unsigned int i = threadIdx.x + it * 256u;
            if (i < n4) { brain_gdn_commit_store4(dst + 4ull * i, src[i]); }
        }
    }
    if (lo < hist_len) {
        const float4* src = reinterpret_cast<const float4*>(snap_hist + static_cast<unsigned long long>(pick) * hist_len + lo);
        S* dst = pool_hist + row * hist_len + lo;
        const unsigned long long n4 = (hist_len - lo < BRAIN_GDN_COMMIT_TILE ? hist_len - lo : BRAIN_GDN_COMMIT_TILE) / 4;
#pragma unroll
        for (unsigned int it = 0; it < BRAIN_GDN_COMMIT_TILE / 4 / 256; ++it) {
            const unsigned int i = threadIdx.x + it * 256u;
            if (i < n4) { brain_gdn_commit_store4(dst + 4ull * i, src[i]); }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
brain_gdn_commit_pool(const unsigned int* params, float* pool_state, float* pool_hist, const float* snap_state,
                      const float* snap_hist, const unsigned int* rows, const unsigned int* sel) {
    brain_gdn_commit_body<float>(params, pool_state, pool_hist, snap_state, snap_hist, rows, sel);
}

// The same over a pool that stores the state and the conv window as bf16: the f32 snapshot rows are narrowed on the way in.
extern "C" __global__ void __launch_bounds__(256)
brain_gdn_commit_pool_bf16(const unsigned int* params, unsigned short* pool_state, unsigned short* pool_hist, const float* snap_state,
                           const float* snap_hist, const unsigned int* rows, const unsigned int* sel) {
    brain_gdn_commit_body<unsigned short>(params, pool_state, pool_hist, snap_state, snap_hist, rows, sel);
}

// The pooled decode over a pool that stores the state and the conv window as bf16 (two bytes an element): the same body
// with the state widened on load and rounded to nearest even on store. `hist` and `state` are `[pool, ...]` arrays of
// bf16 elements, indexed exactly as the f32 pool is.
extern "C" __global__ void __launch_bounds__(BRAIN_GDN_MAX_GROUP * BRAIN_GDN_HD, 1)
brain_gdn_decode_pool_bf16(const unsigned int* params, const float* mixed, const float* conv_w, unsigned short* hist,
                           const float* bproj, const float* aproj, const float* a_log, const float* dt_bias,
                           unsigned short* state, const float* z, const float* norm_w, float* gated, const unsigned int* rows) {
    BRAIN_PDL_ENTRY();
    const unsigned int nkh = params[0];
    const unsigned int nvh = params[1];
    const unsigned int b = params[6];
    const unsigned int blk = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned int bi = blk / nkh;                // batch row
    const unsigned int kh = blk - bi * nkh;           // key head
    if (bi >= b) { return; }                          // block-uniform
    const unsigned long long conv_dim = 2ull * nkh * BRAIN_GDN_HD + static_cast<unsigned long long>(nvh) * BRAIN_GDN_HD;
    const unsigned long long row = rows[bi];
    brain_gdn_decode_body<unsigned short>(params, kh, 1u, mixed + bi * conv_dim, conv_w, hist + row * conv_dim * (BRAIN_GDN_KW - 1),
                                          bproj + static_cast<unsigned long long>(bi) * nvh, aproj + static_cast<unsigned long long>(bi) * nvh,
                                          a_log, dt_bias, state + row * nvh * BRAIN_GDN_HD * BRAIN_GDN_HD,
                                          z + static_cast<unsigned long long>(bi) * nvh * BRAIN_GDN_HD, norm_w,
                                          gated + static_cast<unsigned long long>(bi) * nvh * BRAIN_GDN_HD, nullptr, nullptr);
}

// ---- the wide pooled decode ------------------------------------------------------------------------------------------
//
// `brain_gdn_decode_pool_wide` (and `_wide_bf16`) is the pooled decode step for one token per sequence built for
// occupancy rather than for bit identity with the reference chain. The state column a thread holds is half as long: a
// pair of adjacent lanes owns one column of the 128 x 128 state, thread (j, half) the 64 rows `half * 64 ..`, so each
// thread keeps 64 state registers instead of 128, walks two 64-term dependent chains instead of two 128-term ones, and a
// block of `group` x 256 threads is twice as many warps as the 128-thread-per-column layout. The two contractions
// (`k . s` and `q . s` over the key index) are folded across the pair with one shuffle; the sums of squares of the gated
// norm are a warp-shuffle tree instead of one thread's 128-term walk. Products and sums use fused multiply-adds.
//
// Numerics: against the exact body above the results differ by f32 rounding of reassociated sums (the summation order
// is: each half ascending over its 64 rows, then half 0 + half 1), which the gate bounds (`tests/gdn_decode_wide.rs`).
// Everything outside those sums is the same code: the conv taps and SiLU, the gates, the L2 normalisation of q and k.
//
// Same params, bindings and block-per-(key head, batch row) mapping as `brain_gdn_decode_pool`; `group` is at most 2
// here (a block is `group * 256` threads, 512 at most), which is the model's own 32 value heads over 16 key heads.

#define BRAIN_GDN_WIDE_MAX_GROUP 2
#define BRAIN_GDN_WIDE_THREADS (BRAIN_GDN_WIDE_MAX_GROUP * 256)

// One channel's causal conv step: its window and taps loaded, the SiLU of the four-tap sum returned, the window slid.
template <typename S>
__device__ __forceinline__ float brain_conv_channel(S* hist, const float* conv_w, const float* mixed, unsigned int ch) {
    float h[3], w[4];
#pragma unroll
    for (int i = 0; i < 3; ++i) { h[i] = brain_ld_state(hist + static_cast<unsigned long long>(ch) * 3 + i); }
#pragma unroll
    for (int i = 0; i < 4; ++i) { w[i] = conv_w[static_cast<unsigned long long>(ch) * 4 + i]; }
    const float out = brain_conv_silu(h, w, mixed[ch]);
#pragma unroll
    for (int i = 0; i < 3; ++i) { brain_st_state(hist + static_cast<unsigned long long>(ch) * 3 + i, h[i]); }
    return out;
}

template <typename S>
__device__ __forceinline__ void brain_gdn_decode_wide_body(const unsigned int* params, unsigned int kh, const float* mixed,
                                                           const float* conv_w, S* hist, const float* bproj, const float* aproj,
                                                           const float* a_log, const float* dt_bias, S* state, const float* z,
                                                           const float* norm_w, float* gated) {
    const unsigned int nkh = params[0];
    const unsigned int group = params[2];
    const float l2_eps = __uint_as_float(params[3]);
    const float rms_eps = __uint_as_float(params[4]);
    const float q_scale = __uint_as_float(params[5]);

    const unsigned int t = threadIdx.x;
    const unsigned int slot = t >> 8;                 // which of this key head's value heads
    const unsigned int tt = t & 255u;
    const unsigned int j = tt >> 1;                   // the state column this thread's pair owns
    const unsigned int half = tt & 1u;                // which 64 rows of it
    const unsigned int key_dim = nkh * BRAIN_GDN_HD;
    const unsigned int vh = kh * group + slot;
    const unsigned int nvh_total = nkh * group;
    const unsigned int value_dim = nvh_total * BRAIN_GDN_HD;
    const bool live = slot < group;

    __shared__ __align__(16) float qk[2][BRAIN_GDN_HD];
    __shared__ __align__(16) float vo[BRAIN_GDN_WIDE_MAX_GROUP][BRAIN_GDN_HD];
    __shared__ float beta_s[BRAIN_GDN_WIDE_MAX_GROUP];
    __shared__ float decay_s[BRAIN_GDN_WIDE_MAX_GROUP];
    __shared__ float sq_part[BRAIN_GDN_WIDE_MAX_GROUP][8];

    // The state half-column: loaded once, kept in registers.
    float s[64];
    S* state_col = state + (static_cast<unsigned long long>(vh) * BRAIN_GDN_HD + half * 64u) * BRAIN_GDN_HD + j;
    if (live) {
#pragma unroll
        for (int i = 0; i < 64; ++i) { s[i] = brain_ld_state(state_col + static_cast<unsigned long long>(i) * BRAIN_GDN_HD); }
    }

    // Phase A. The conv windows of the channels this block owns, each rewritten by one thread: q and k of the key head
    // (threads 0..255 of slot 0 and, with two value heads, the first 128 of slot 1 for k), v of each value head.
    const bool do_q = (slot == 0) && (tt < BRAIN_GDN_HD);
    const bool do_k = (group > 1) ? (slot == 1 && tt < BRAIN_GDN_HD) : (slot == 0 && tt >= BRAIN_GDN_HD);
    const unsigned int qk_ch = do_q ? tt : (tt & (BRAIN_GDN_HD - 1u));
    const unsigned int q_ch = kh * BRAIN_GDN_HD + qk_ch;
    const unsigned int k_ch = key_dim + kh * BRAIN_GDN_HD + qk_ch;
    const unsigned int v_ch = 2u * key_dim + vh * BRAIN_GDN_HD + j;
    const bool do_v = live && half == 0u;
    if (do_q || do_k) {
        const float out = brain_conv_channel(hist, conv_w, mixed, do_q ? q_ch : k_ch);
        if (do_q) { qk[0][qk_ch] = out; } else { qk[1][qk_ch] = out; }
    }
    if (do_v) { vo[slot][j] = brain_conv_channel(hist, conv_w, mixed, v_ch); }
    if (t < group) {
        const unsigned int head = kh * group + t;
        const float b_in = bproj[head];
        const float a_in = aproj[head];
        beta_s[t] = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-b_in)));
        const float xg = __fadd_rn(a_in, dt_bias[head]);
        const float softplus = __fadd_rn(fmaxf(xg, 0.0f), logf(__fadd_rn(1.0f, expf(-fabsf(xg)))));
        decay_s[t] = expf(__fmul_rn(-expf(a_log[head]), softplus));
    }
    __syncthreads();

    // Phase B. L2-normalise q and k (one thread each, the reference's own walk).
    if (t < 2u) {
        float* vec = qk[t];
        const float r = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(brain_sum_sq(vec), l2_eps)));
        float4* v4 = reinterpret_cast<float4*>(vec);
#pragma unroll
        for (int i = 0; i < BRAIN_GDN_HD / 4; ++i) {
            const float4 x = v4[i];
            v4[i] = make_float4(__fmul_rn(x.x, r), __fmul_rn(x.y, r), __fmul_rn(x.z, r), __fmul_rn(x.w, r));
        }
    }
    __syncthreads();

    // Phase C. The delta rule on this thread's 64 rows of column j, the two contractions folded across the pair.
    float o = 0.0f;
    if (live) {
        const float4* qn4 = reinterpret_cast<const float4*>(qk[0] + half * 64u);
        const float4* kn4 = reinterpret_cast<const float4*>(qk[1] + half * 64u);
        const float decay = decay_s[slot];
#pragma unroll
        for (int i = 0; i < 64; ++i) { s[i] = __fmul_rn(s[i], decay); }
        float kv = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float4 k4 = kn4[i];
            kv = fmaf(k4.x, s[4 * i + 0], kv);
            kv = fmaf(k4.y, s[4 * i + 1], kv);
            kv = fmaf(k4.z, s[4 * i + 2], kv);
            kv = fmaf(k4.w, s[4 * i + 3], kv);
        }
        kv += __shfl_xor_sync(0xffffffffu, kv, 1);
        const float delta = __fmul_rn(beta_s[slot], __fsub_rn(vo[slot][j], kv));
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float4 k4 = kn4[i];
            s[4 * i + 0] = fmaf(k4.x, delta, s[4 * i + 0]);
            s[4 * i + 1] = fmaf(k4.y, delta, s[4 * i + 1]);
            s[4 * i + 2] = fmaf(k4.z, delta, s[4 * i + 2]);
            s[4 * i + 3] = fmaf(k4.w, delta, s[4 * i + 3]);
        }
        float op = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float4 q4 = qn4[i];
            op = fmaf(q4.x, s[4 * i + 0], op);
            op = fmaf(q4.y, s[4 * i + 1], op);
            op = fmaf(q4.z, s[4 * i + 2], op);
            op = fmaf(q4.w, s[4 * i + 3], op);
        }
        op += __shfl_xor_sync(0xffffffffu, op, 1);
        o = __fmul_rn(q_scale, op);
#pragma unroll
        for (int i = 0; i < 64; ++i) { brain_st_state(state_col + static_cast<unsigned long long>(i) * BRAIN_GDN_HD, s[i]); }
    }
    // Phase D. The gated RMSNorm's inverse RMS of each value head: the sum of squares of its 128 outputs, a warp tree.
    // The half-0 thread of each pair holds its column's output; the other lane of the pair holds the same value.
    float sq = (live && half == 0u) ? __fmul_rn(o, o) : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) { sq += __shfl_xor_sync(0xffffffffu, sq, off); }
    if (live && (t & 31u) == 0u) { sq_part[slot][tt >> 5] = sq; }
    if (live && half == 0u) { vo[slot][j] = o; }
    __syncthreads();
    if (live && half == 0u) {
        float total = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { total += sq_part[slot][i]; }
        const float inv_rms = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(total, static_cast<float>(BRAIN_GDN_HD)), rms_eps)));
        const float zin = z[static_cast<unsigned long long>(vh) * BRAIN_GDN_HD + j];
        const float nrm = __fmul_rn(__fmul_rn(norm_w[j], o), inv_rms);
        gated[static_cast<unsigned long long>(vh) * BRAIN_GDN_HD + j] = __fmul_rn(nrm, brain_silu(zin));
    }
}

template <typename S>
__device__ __forceinline__ void brain_gdn_decode_pool_wide_entry(const unsigned int* params, const float* mixed, const float* conv_w, S* hist,
                                                                 const float* bproj, const float* aproj, const float* a_log,
                                                                 const float* dt_bias, S* state, const float* z, const float* norm_w,
                                                                 float* gated, const unsigned int* rows) {
    const unsigned int nkh = params[0];
    const unsigned int nvh = params[1];
    const unsigned int b = params[6];
    const unsigned int blk = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned int bi = blk / nkh;
    const unsigned int kh = blk - bi * nkh;
    if (bi >= b) { return; }                          // block-uniform
    const unsigned long long conv_dim = 2ull * nkh * BRAIN_GDN_HD + static_cast<unsigned long long>(nvh) * BRAIN_GDN_HD;
    const unsigned long long row = rows[bi];
    brain_gdn_decode_wide_body<S>(params, kh, mixed + bi * conv_dim, conv_w, hist + row * conv_dim * (BRAIN_GDN_KW - 1),
                                  bproj + static_cast<unsigned long long>(bi) * nvh, aproj + static_cast<unsigned long long>(bi) * nvh,
                                  a_log, dt_bias, state + row * nvh * BRAIN_GDN_HD * BRAIN_GDN_HD,
                                  z + static_cast<unsigned long long>(bi) * nvh * BRAIN_GDN_HD, norm_w,
                                  gated + static_cast<unsigned long long>(bi) * nvh * BRAIN_GDN_HD);
}

extern "C" __global__ void __launch_bounds__(BRAIN_GDN_WIDE_THREADS, 1)
brain_gdn_decode_pool_wide(const unsigned int* params, const float* mixed, const float* conv_w, float* hist,
                           const float* bproj, const float* aproj, const float* a_log, const float* dt_bias,
                           float* state, const float* z, const float* norm_w, float* gated, const unsigned int* rows) {
    BRAIN_PDL_ENTRY();
    brain_gdn_decode_pool_wide_entry<float>(params, mixed, conv_w, hist, bproj, aproj, a_log, dt_bias, state, z, norm_w, gated, rows);
}

extern "C" __global__ void __launch_bounds__(BRAIN_GDN_WIDE_THREADS, 1)
brain_gdn_decode_pool_wide_bf16(const unsigned int* params, const float* mixed, const float* conv_w, unsigned short* hist,
                                const float* bproj, const float* aproj, const float* a_log, const float* dt_bias,
                                unsigned short* state, const float* z, const float* norm_w, float* gated, const unsigned int* rows) {
    BRAIN_PDL_ENTRY();
    brain_gdn_decode_pool_wide_entry<unsigned short>(params, mixed, conv_w, hist, bproj, aproj, a_log, dt_bias, state, z, norm_w, gated, rows);
}

// The split pooled decode (knowledge 386)
// ----------------------------------------
// `brain_gdn_decode_pool` is one block of 384 threads per (key head, batch row): 16 blocks at one sequence, so 16 of 132 SMs
// stream the 3 MB of recurrent state, and 3 value heads in lockstep (load all, compute all, store all) leave the memory idle
// while the one resident block computes: 17 us at one sequence, 72 us at 16, 270 us at 64 (the state traffic is 2 us, 28 us and
// 110 us at the memory roof). The reason one block owns a whole key head is the conv window of its q and k channels, shared by
// its value heads and rewritten in place. Take the conv out and the rest has no sharing at all:
//
//   brain_gdn_conv_pool   one thread per (batch row, channel): the causal conv + SiLU of q, k and v, the window slid in place by
//                         the channel's only owner, the activated channels written to `conv_out` [b, conv_dim]
//   brain_gdn_recur_pool  one block of 128 threads per (batch row, value head): the L2 norms of its key head's q and k (each
//                         block recomputes them: one thread's ascending walk of 128 values, the reference's own order), the gates,
//                         the delta-rule recurrence of its 128 state columns, the gated norm
//
// Every expression is the fused body's, in its order, so the output and the state and window pools are bit-identical to it
// (and to the chain it replaces); the blocks are independent, three or more resident an SM, so one block's state load overlaps
// another's recurrence. The state loads do not depend on the kernel before, so they are issued before `griddepcontrol.wait`.

template <typename S>
__device__ __forceinline__ void brain_gdn_conv_pool_entry(const unsigned int* params, const float* mixed, const float* conv_w, S* hist,
                                                          float* conv_out, const unsigned int* rows) {
    const unsigned int nkh = params[0];
    const unsigned int nvh = params[1];
    const unsigned int b = params[2];
    const unsigned long long conv_dim = 2ull * nkh * BRAIN_GDN_HD + static_cast<unsigned long long>(nvh) * BRAIN_GDN_HD;
    // `params[3]`: the row stride of a fused qkv|z projection whose rows start with the channels read here (0: `mixed` is [b, conv_dim]).
    const unsigned long long mixed_stride = params[3] != 0u ? params[3] : conv_dim;
    const unsigned long long idx = static_cast<unsigned long long>(blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= conv_dim * b) { return; }
    const unsigned long long bi = idx / conv_dim;
    const unsigned int ch = static_cast<unsigned int>(idx - bi * conv_dim);
    const unsigned long long row = rows[bi];
    conv_out[idx] = brain_conv_channel(hist + row * conv_dim * (BRAIN_GDN_KW - 1), conv_w, mixed + bi * mixed_stride, ch);
}

extern "C" __global__ void __launch_bounds__(256)
brain_gdn_conv_pool(const unsigned int* params, const float* mixed, const float* conv_w, float* hist, float* conv_out, const unsigned int* rows) {
    BRAIN_PDL_ENTRY();
    brain_gdn_conv_pool_entry<float>(params, mixed, conv_w, hist, conv_out, rows);
}

extern "C" __global__ void __launch_bounds__(256)
brain_gdn_conv_pool_bf16(const unsigned int* params, const float* mixed, const float* conv_w, unsigned short* hist, float* conv_out, const unsigned int* rows) {
    BRAIN_PDL_ENTRY();
    brain_gdn_conv_pool_entry<unsigned short>(params, mixed, conv_w, hist, conv_out, rows);
}

// brain_gdn_recur_pool_reg: `brain_gdn_recur_pool` for a part without `cp.async` or 64 KB of shared memory a block (compute
// below 8.0: a Pascal block holds at most 48 KB). The block is the same, 128 threads per (batch row, value head), and thread j
// holds column j of the head's state in 128 registers, as the fused body's Phase C does (here nothing else is live beside it,
// so nothing spills); the loads of the column are independent, all in flight at once. The gated norm's gate is params[7]
// (0 SiLU, 1 sigmoid), as in `brain_gdn_decode`. Every expression is the fused body's for one row in its order, so the output
// and the state are bit-identical to it.
extern "C" __global__ void __launch_bounds__(BRAIN_GDN_HD)
brain_gdn_recur_pool_reg(const unsigned int* params, const float* conv_out, const float* bproj, const float* aproj, const float* a_log,
                         const float* dt_bias, float* state, const float* z, const float* norm_w, float* gated, const unsigned int* rows) {
    const unsigned int nkh = params[0];
    const unsigned int nvh = params[1];
    const unsigned int group = params[2];
    const float l2_eps = __uint_as_float(params[3]);
    const float rms_eps = __uint_as_float(params[4]);
    const float q_scale = __uint_as_float(params[5]);
    const unsigned int b = params[6];
    const bool sigmoid_gate = params[7] != 0u;
    const unsigned int blk = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned int bi = blk / nvh;                // batch row
    const unsigned int vh = blk - bi * nvh;           // value head
    if (bi >= b) { return; }                          // block-uniform
    const unsigned int kh = vh / group;
    const unsigned int j = threadIdx.x;               // column of the head's state
    const unsigned long long key_dim = static_cast<unsigned long long>(nkh) * BRAIN_GDN_HD;
    const unsigned long long conv_dim = 2ull * key_dim + static_cast<unsigned long long>(nvh) * BRAIN_GDN_HD;
    const unsigned long long value_dim = static_cast<unsigned long long>(nvh) * BRAIN_GDN_HD;

    __shared__ __align__(16) float qk[2][BRAIN_GDN_HD];
    __shared__ __align__(16) float vo[BRAIN_GDN_HD];
    __shared__ float gate_s[2];   // beta, decay
    __shared__ float inv_rms;

    // The column does not depend on the kernel before, so its loads are issued first.
    float* col = state + (static_cast<unsigned long long>(rows[bi]) * nvh + vh) * BRAIN_GDN_HD * BRAIN_GDN_HD + j;
    float s[BRAIN_GDN_HD];
#pragma unroll
    for (int i = 0; i < BRAIN_GDN_HD; ++i) { s[i] = col[static_cast<unsigned long long>(i) * BRAIN_GDN_HD]; }

    BRAIN_PDL_ENTRY();
    const float* co = conv_out + bi * conv_dim;
    qk[0][j] = co[kh * BRAIN_GDN_HD + j];
    qk[1][j] = co[key_dim + kh * BRAIN_GDN_HD + j];
    const float v_in = co[2ull * key_dim + vh * BRAIN_GDN_HD + j];
    if (j == 0) {
        const float b_in = bproj[bi * nvh + vh];
        const float a_in = aproj[bi * nvh + vh];
        gate_s[0] = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-b_in)));
        const float xg = __fadd_rn(a_in, dt_bias[vh]);
        const float softplus = __fadd_rn(fmaxf(xg, 0.0f), logf(__fadd_rn(1.0f, expf(-fabsf(xg)))));
        gate_s[1] = expf(__fmul_rn(-expf(a_log[vh]), softplus));
    }
    __syncthreads();

    // L2-normalise q and k: one thread each, the reference's own ascending walk.
    if (j < 2u) {
        const float r = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(brain_sum_sq(qk[j]), l2_eps)));
        float4* v4 = reinterpret_cast<float4*>(qk[j]);
#pragma unroll
        for (int i = 0; i < BRAIN_GDN_HD / 4; ++i) {
            const float4 x = v4[i];
            v4[i] = make_float4(__fmul_rn(x.x, r), __fmul_rn(x.y, r), __fmul_rn(x.z, r), __fmul_rn(x.w, r));
        }
    }
    __syncthreads();

    // The delta rule on column j, the fused body's Phase C for one row.
    const float4* qn4 = reinterpret_cast<const float4*>(qk[0]);
    const float4* kn4 = reinterpret_cast<const float4*>(qk[1]);
    const float decay = gate_s[1];
#pragma unroll
    for (int i = 0; i < BRAIN_GDN_HD; ++i) { s[i] = __fmul_rn(s[i], decay); }
    float kv = 0.0f;
#pragma unroll
    for (int i = 0; i < BRAIN_GDN_HD / 4; ++i) {
        const float4 k4 = kn4[i];
        kv = __fadd_rn(kv, __fmul_rn(k4.x, s[4 * i + 0]));
        kv = __fadd_rn(kv, __fmul_rn(k4.y, s[4 * i + 1]));
        kv = __fadd_rn(kv, __fmul_rn(k4.z, s[4 * i + 2]));
        kv = __fadd_rn(kv, __fmul_rn(k4.w, s[4 * i + 3]));
    }
    const float delta = __fmul_rn(gate_s[0], __fsub_rn(v_in, kv));
    // The rank-1 update goes through `0.0f + k * delta`, as the reference's `bmm_acc` computes it.
#pragma unroll
    for (int i = 0; i < BRAIN_GDN_HD / 4; ++i) {
        const float4 k4 = kn4[i];
        s[4 * i + 0] = __fadd_rn(s[4 * i + 0], __fadd_rn(0.0f, __fmul_rn(k4.x, delta)));
        s[4 * i + 1] = __fadd_rn(s[4 * i + 1], __fadd_rn(0.0f, __fmul_rn(k4.y, delta)));
        s[4 * i + 2] = __fadd_rn(s[4 * i + 2], __fadd_rn(0.0f, __fmul_rn(k4.z, delta)));
        s[4 * i + 3] = __fadd_rn(s[4 * i + 3], __fadd_rn(0.0f, __fmul_rn(k4.w, delta)));
    }
    float o = 0.0f;
#pragma unroll
    for (int i = 0; i < BRAIN_GDN_HD / 4; ++i) {
        const float4 q4 = qn4[i];
        o = __fadd_rn(o, __fmul_rn(q4.x, s[4 * i + 0]));
        o = __fadd_rn(o, __fmul_rn(q4.y, s[4 * i + 1]));
        o = __fadd_rn(o, __fmul_rn(q4.z, s[4 * i + 2]));
        o = __fadd_rn(o, __fmul_rn(q4.w, s[4 * i + 3]));
    }
    vo[j] = __fmul_rn(q_scale, o);
#pragma unroll
    for (int i = 0; i < BRAIN_GDN_HD; ++i) { col[static_cast<unsigned long long>(i) * BRAIN_GDN_HD] = s[i]; }
    __syncthreads();

    // The gated RMSNorm: the inverse RMS of the head is one thread's walk in the chain's order.
    if (j == 0) { inv_rms = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(brain_rms_sum_sq(vo), static_cast<float>(BRAIN_GDN_HD)), rms_eps))); }
    const float nw = norm_w[j];
    const float zin = z[bi * value_dim + static_cast<unsigned long long>(vh) * BRAIN_GDN_HD + j];
    __syncthreads();
    const float nrm = __fmul_rn(__fmul_rn(vo[j], inv_rms), nw);
    const float gate = sigmoid_gate ? brain_sigmoid(zin) : brain_silu(zin);
    gated[bi * value_dim + static_cast<unsigned long long>(vh) * BRAIN_GDN_HD + j] = __fmul_rn(nrm, gate);
}

// ---- kernels that need compute 8.0 or 9.0 ---------------------------------------------------------------------------
//
// Everything above runs on any part the backend supports. The split recurrences below stage their state tile with
// `cp.async` (compute 8.0), and the streaming kernels at the end move it with bulk copies and transaction-counted barriers
// (`cp.async.bulk`, `mbarrier` `complete_tx`: compute 9.0). They are compiled only for a device that has those
// instructions, so this module still builds, and the kernels above still load, on an older part; each registry entry
// declares the floor of its own body.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// 16-byte global -> shared copies (`cp.async`) of the state tile, and the shared -> global store of the result.
__device__ __forceinline__ void brain_gdn_cp16(unsigned int dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}

template <typename S>
__device__ __forceinline__ void brain_gdn_recur_pool_entry(const unsigned int* params, const float* conv_out, const float* bproj, const float* aproj,
                                                           const float* a_log, const float* dt_bias, S* state, const float* z, const float* norm_w,
                                                           float* gated, const unsigned int* rows) {
    const unsigned int nkh = params[0];
    const unsigned int nvh = params[1];
    const unsigned int group = params[2];
    const float l2_eps = __uint_as_float(params[3]);
    const float rms_eps = __uint_as_float(params[4]);
    const float q_scale = __uint_as_float(params[5]);
    const unsigned int b = params[6];
    const unsigned int blk = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned int bi = blk / nvh;                // batch row
    const unsigned int vh = blk - bi * nvh;           // value head
    if (bi >= b) { return; }                          // block-uniform
    const unsigned int kh = vh / group;
    const unsigned int j = threadIdx.x;               // column of the head's state
    const unsigned long long key_dim = static_cast<unsigned long long>(nkh) * BRAIN_GDN_HD;
    const unsigned long long conv_dim = 2ull * key_dim + static_cast<unsigned long long>(nvh) * BRAIN_GDN_HD;
    const unsigned long long value_dim = static_cast<unsigned long long>(nvh) * BRAIN_GDN_HD;

    extern __shared__ __align__(16) unsigned char brain_gdn_tile_base[];   // the head's [128][128] state, as stored (f32 or bf16)
    S* tile = reinterpret_cast<S*>(brain_gdn_tile_base);
    __shared__ __align__(16) float qk[2][BRAIN_GDN_HD];
    __shared__ __align__(16) float vo[BRAIN_GDN_HD];
    __shared__ float gate_s[2];   // beta, decay
    __shared__ float inv_rms;

    // The whole state tile is requested at once, as 16-byte copies that cost no registers: it is nothing the previous kernel
    // wrote, so the copies are in flight while that kernel finishes.
    constexpr unsigned int TILE_BYTES = BRAIN_GDN_HD * BRAIN_GDN_HD * sizeof(S);
    const unsigned long long row = rows[bi];
    S* gtile = state + (row * nvh + vh) * BRAIN_GDN_HD * BRAIN_GDN_HD;
    const unsigned int tile_smem = static_cast<unsigned int>(__cvta_generic_to_shared(tile));
    for (unsigned int c = j; c < TILE_BYTES / 16u; c += BRAIN_GDN_HD) { brain_gdn_cp16(tile_smem + 16u * c, reinterpret_cast<const unsigned char*>(gtile) + 16ull * c); }
    asm volatile("cp.async.commit_group;\n" ::: "memory");

    // The conv outputs come from the kernel before.
    BRAIN_PDL_ENTRY();
    const float* co = conv_out + bi * conv_dim;
    qk[0][j] = co[kh * BRAIN_GDN_HD + j];
    qk[1][j] = co[key_dim + kh * BRAIN_GDN_HD + j];
    const float v_in = co[2ull * key_dim + vh * BRAIN_GDN_HD + j];
    if (j == 0) {
        const float b_in = bproj[bi * nvh + vh];
        const float a_in = aproj[bi * nvh + vh];
        gate_s[0] = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-b_in)));
        const float xg = __fadd_rn(a_in, dt_bias[vh]);
        const float softplus = __fadd_rn(fmaxf(xg, 0.0f), logf(__fadd_rn(1.0f, expf(-fabsf(xg)))));
        gate_s[1] = expf(__fmul_rn(-expf(a_log[vh]), softplus));
    }
    __syncthreads();

    // L2-normalise q and k: one thread each, the reference's own ascending walk.
    if (j < 2u) {
        const float r = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(brain_sum_sq(qk[j]), l2_eps)));
        float4* v4 = reinterpret_cast<float4*>(qk[j]);
#pragma unroll
        for (int i = 0; i < BRAIN_GDN_HD / 4; ++i) {
            const float4 x = v4[i];
            v4[i] = make_float4(__fmul_rn(x.x, r), __fmul_rn(x.y, r), __fmul_rn(x.z, r), __fmul_rn(x.w, r));
        }
    }
    asm volatile("cp.async.wait_all;\n" ::: "memory");
    __syncthreads();   // q and k are normalised and every thread's copies have landed

    // The delta rule on column j (the fused body's Phase C for one row), two passes over the column in shared memory: the
    // decayed value is recomputed in the second pass (the same product), so no 128-register copy of the column is live.
    const float4* qn4 = reinterpret_cast<const float4*>(qk[0]);
    const float4* kn4 = reinterpret_cast<const float4*>(qk[1]);
    const float decay = gate_s[1];
    S* col = tile + j;
    float kv = 0.0f;
#pragma unroll 2
    for (int i4 = 0; i4 < BRAIN_GDN_HD / 4; ++i4) {
        const float4 k4 = kn4[i4];
        kv = __fadd_rn(kv, __fmul_rn(k4.x, __fmul_rn(brain_ld_state(col + (4 * i4 + 0) * BRAIN_GDN_HD), decay)));
        kv = __fadd_rn(kv, __fmul_rn(k4.y, __fmul_rn(brain_ld_state(col + (4 * i4 + 1) * BRAIN_GDN_HD), decay)));
        kv = __fadd_rn(kv, __fmul_rn(k4.z, __fmul_rn(brain_ld_state(col + (4 * i4 + 2) * BRAIN_GDN_HD), decay)));
        kv = __fadd_rn(kv, __fmul_rn(k4.w, __fmul_rn(brain_ld_state(col + (4 * i4 + 3) * BRAIN_GDN_HD), decay)));
    }
    const float delta = __fmul_rn(gate_s[0], __fsub_rn(v_in, kv));
    // The rank-1 update goes through `0.0f + k * delta`, as the reference's `bmm_acc` computes it (a negative zero behaves identically).
    float o = 0.0f;
#pragma unroll 2
    for (int i4 = 0; i4 < BRAIN_GDN_HD / 4; ++i4) {
        const float4 k4 = kn4[i4];
        const float4 q4 = qn4[i4];
        float sn[4];
        const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
        const float qq[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            S* p = col + (4 * i4 + u) * BRAIN_GDN_HD;
            const float sd = __fmul_rn(brain_ld_state(p), decay);
            sn[u] = __fadd_rn(sd, __fadd_rn(0.0f, __fmul_rn(kk[u], delta)));
            o = __fadd_rn(o, __fmul_rn(qq[u], sn[u]));
            brain_st_state(p, sn[u]);
        }
    }
    vo[j] = __fmul_rn(q_scale, o);
    __syncthreads();   // every column is final: the tile goes back as 16-byte vectors, and the norm reads the head

    const uint4* src = reinterpret_cast<const uint4*>(tile);
    uint4* dst = reinterpret_cast<uint4*>(gtile);
    for (unsigned int c = j; c < TILE_BYTES / 16u; c += BRAIN_GDN_HD) { dst[c] = src[c]; }

    // The gated RMSNorm: the inverse RMS of the head is one thread's walk in the chain's order.
    if (j == 0) { inv_rms = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(brain_rms_sum_sq(vo), static_cast<float>(BRAIN_GDN_HD)), rms_eps))); }
    const float nw = norm_w[j];
    const float zin = z[bi * value_dim + static_cast<unsigned long long>(vh) * BRAIN_GDN_HD + j];
    __syncthreads();
    const float nrm = __fmul_rn(__fmul_rn(vo[j], inv_rms), nw);
    gated[bi * value_dim + static_cast<unsigned long long>(vh) * BRAIN_GDN_HD + j] = __fmul_rn(nrm, brain_silu(zin));
}

extern "C" __global__ void __launch_bounds__(BRAIN_GDN_HD, 3)
brain_gdn_recur_pool(const unsigned int* params, const float* conv_out, const float* bproj, const float* aproj, const float* a_log,
                     const float* dt_bias, float* state, const float* z, const float* norm_w, float* gated, const unsigned int* rows) {
    brain_gdn_recur_pool_entry<float>(params, conv_out, bproj, aproj, a_log, dt_bias, state, z, norm_w, gated, rows);
}

extern "C" __global__ void __launch_bounds__(BRAIN_GDN_HD, 3)
brain_gdn_recur_pool_bf16(const unsigned int* params, const float* conv_out, const float* bproj, const float* aproj, const float* a_log,
                          const float* dt_bias, unsigned short* state, const float* z, const float* norm_w, float* gated, const unsigned int* rows) {
    brain_gdn_recur_pool_entry<unsigned short>(params, conv_out, bproj, aproj, a_log, dt_bias, state, z, norm_w, gated, rows);
}

#endif  // __CUDA_ARCH__ >= 800

// The split verify (speculative decoding)
// ----------------------------------------
// `brain_gdn_verify_pool` is the fused body over a sequence's rows: one block of 384 threads per (key head, sequence), 128 state
// registers a thread beside the dozens its conv windows and gates need, which a 384-thread block (168 registers) cannot hold:
// 391 000 spill requests in a 32-block launch, 47 us a layer at two rows against the 12 us of the split decode at one. The split
// form of the plain decode has no such sharing to protect, so the verify takes it too:
//
//   brain_gdn_conv_verify_pool   one thread per (sequence, channel): the causal conv + SiLU of the sequence's rows in order, the
//                                window in registers, the window after every row but the last snapshotted, the last written back
//   brain_gdn_recur_verify_pool  one block of 128 threads per (sequence, value head): `brain_gdn_recur_pool`'s body for each row
//                                in turn on the state tile in shared memory, the tile after every row but the last copied to the
//                                snapshots, the last written back to the pool row
//
// Every expression is the fused body's, in its order: the output, the pool and the snapshots are bit-identical to it.

extern "C" __global__ void __launch_bounds__(256)
brain_gdn_conv_verify_pool(const unsigned int* params, const float* mixed, const float* conv_w, float* hist, float* conv_out, const unsigned int* rows,
                           const unsigned int* counts, const unsigned int* offs, float* snap_hist) {
    BRAIN_PDL_ENTRY();
    const unsigned int nkh = params[0];
    const unsigned int nvh = params[1];
    const unsigned int b = params[2];
    const unsigned long long conv_dim = 2ull * nkh * BRAIN_GDN_HD + static_cast<unsigned long long>(nvh) * BRAIN_GDN_HD;
    const unsigned long long mixed_stride = params[3] != 0u ? params[3] : conv_dim;   // as `brain_gdn_conv_pool`
    const unsigned long long hist_len = conv_dim * (BRAIN_GDN_KW - 1);
    const unsigned long long idx = static_cast<unsigned long long>(blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= conv_dim * b) { return; }
    const unsigned long long bi = idx / conv_dim;
    const unsigned long long ch = idx - bi * conv_dim;
    float* h_ptr = hist + static_cast<unsigned long long>(rows[bi]) * hist_len + ch * 3;
    const unsigned long long off = offs[bi];
    const unsigned int n = counts[bi];
    float h[3], w[4];
#pragma unroll
    for (int i = 0; i < 3; ++i) { h[i] = h_ptr[i]; }
#pragma unroll
    for (int i = 0; i < 4; ++i) { w[i] = conv_w[ch * 4 + i]; }
    for (unsigned int r = 0; r < n; ++r) {
        conv_out[(off + r) * conv_dim + ch] = brain_conv_silu(h, w, mixed[(off + r) * mixed_stride + ch]);
        if (r + 1u < n) {
            float* sh = snap_hist + (off + r) * hist_len + ch * 3;
#pragma unroll
            for (int i = 0; i < 3; ++i) { sh[i] = h[i]; }
        }
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) { h_ptr[i] = h[i]; }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
extern "C" __global__ void __launch_bounds__(BRAIN_GDN_HD, 3)
brain_gdn_recur_verify_pool(const unsigned int* params, const float* conv_out, const float* bproj, const float* aproj, const float* a_log,
                            const float* dt_bias, float* state, const float* z, const float* norm_w, float* gated, const unsigned int* rows,
                            const unsigned int* counts, const unsigned int* offs, float* snap_state) {
    const unsigned int nkh = params[0];
    const unsigned int nvh = params[1];
    const unsigned int group = params[2];
    const float l2_eps = __uint_as_float(params[3]);
    const float rms_eps = __uint_as_float(params[4]);
    const float q_scale = __uint_as_float(params[5]);
    const unsigned int b = params[6];
    const unsigned int blk = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned int bi = blk / nvh;                // sequence
    const unsigned int vh = blk - bi * nvh;           // value head
    if (bi >= b) { return; }                          // block-uniform
    const unsigned int kh = vh / group;
    const unsigned int j = threadIdx.x;               // column of the head's state
    const unsigned long long key_dim = static_cast<unsigned long long>(nkh) * BRAIN_GDN_HD;
    const unsigned long long conv_dim = 2ull * key_dim + static_cast<unsigned long long>(nvh) * BRAIN_GDN_HD;
    const unsigned long long value_dim = static_cast<unsigned long long>(nvh) * BRAIN_GDN_HD;
    const unsigned long long state_len = value_dim * BRAIN_GDN_HD;

    extern __shared__ __align__(16) unsigned char brain_gdn_tile_base[];   // the head's [128][128] f32 state
    float* tile = reinterpret_cast<float*>(brain_gdn_tile_base);
    __shared__ __align__(16) float qk[2][BRAIN_GDN_HD];
    __shared__ __align__(16) float vo[BRAIN_GDN_HD];
    __shared__ float gate_s[2];   // beta, decay
    __shared__ float inv_rms;

    constexpr unsigned int TILE_BYTES = BRAIN_GDN_HD * BRAIN_GDN_HD * sizeof(float);
    const unsigned long long off = offs[bi];
    const unsigned int n = counts[bi];
    float* gtile = state + (static_cast<unsigned long long>(rows[bi]) * nvh + vh) * BRAIN_GDN_HD * BRAIN_GDN_HD;
    const unsigned int tile_smem = static_cast<unsigned int>(__cvta_generic_to_shared(tile));
    for (unsigned int c = j; c < TILE_BYTES / 16u; c += BRAIN_GDN_HD) { brain_gdn_cp16(tile_smem + 16u * c, reinterpret_cast<const unsigned char*>(gtile) + 16ull * c); }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    BRAIN_PDL_ENTRY();

    const float4* qn4 = reinterpret_cast<const float4*>(qk[0]);
    const float4* kn4 = reinterpret_cast<const float4*>(qk[1]);
    float* col = tile + j;
    for (unsigned int r = 0; r < n; ++r) {
        const float* co = conv_out + (off + r) * conv_dim;
        qk[0][j] = co[kh * BRAIN_GDN_HD + j];
        qk[1][j] = co[key_dim + kh * BRAIN_GDN_HD + j];
        const float v_in = co[2ull * key_dim + vh * BRAIN_GDN_HD + j];
        if (j == 0) {
            const float b_in = bproj[(off + r) * nvh + vh];
            const float a_in = aproj[(off + r) * nvh + vh];
            gate_s[0] = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-b_in)));
            const float xg = __fadd_rn(a_in, dt_bias[vh]);
            const float softplus = __fadd_rn(fmaxf(xg, 0.0f), logf(__fadd_rn(1.0f, expf(-fabsf(xg)))));
            gate_s[1] = expf(__fmul_rn(-expf(a_log[vh]), softplus));
        }
        __syncthreads();
        if (j < 2u) {
            const float rn = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(brain_sum_sq(qk[j]), l2_eps)));
            float4* v4 = reinterpret_cast<float4*>(qk[j]);
#pragma unroll
            for (int i = 0; i < BRAIN_GDN_HD / 4; ++i) {
                const float4 x = v4[i];
                v4[i] = make_float4(__fmul_rn(x.x, rn), __fmul_rn(x.y, rn), __fmul_rn(x.z, rn), __fmul_rn(x.w, rn));
            }
        }
        if (r == 0) { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
        __syncthreads();   // q and k are normalised (and, on the first row, every thread's copies have landed)

        const float decay = gate_s[1];
        float kv = 0.0f;
#pragma unroll 2
        for (int i4 = 0; i4 < BRAIN_GDN_HD / 4; ++i4) {
            const float4 k4 = kn4[i4];
            kv = __fadd_rn(kv, __fmul_rn(k4.x, __fmul_rn(col[(4 * i4 + 0) * BRAIN_GDN_HD], decay)));
            kv = __fadd_rn(kv, __fmul_rn(k4.y, __fmul_rn(col[(4 * i4 + 1) * BRAIN_GDN_HD], decay)));
            kv = __fadd_rn(kv, __fmul_rn(k4.z, __fmul_rn(col[(4 * i4 + 2) * BRAIN_GDN_HD], decay)));
            kv = __fadd_rn(kv, __fmul_rn(k4.w, __fmul_rn(col[(4 * i4 + 3) * BRAIN_GDN_HD], decay)));
        }
        const float delta = __fmul_rn(gate_s[0], __fsub_rn(v_in, kv));
        float o = 0.0f;
#pragma unroll 2
        for (int i4 = 0; i4 < BRAIN_GDN_HD / 4; ++i4) {
            const float4 k4 = kn4[i4];
            const float4 q4 = qn4[i4];
            float sn[4];
            const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
            const float qq[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                float* p = col + (4 * i4 + u) * BRAIN_GDN_HD;
                const float sd = __fmul_rn(*p, decay);
                sn[u] = __fadd_rn(sd, __fadd_rn(0.0f, __fmul_rn(kk[u], delta)));
                o = __fadd_rn(o, __fmul_rn(qq[u], sn[u]));
                *p = sn[u];
            }
        }
        vo[j] = __fmul_rn(q_scale, o);
        __syncthreads();   // every column is final
        if (r + 1u < n) {
            // The state after this row, for a rejection to restore: the tile as 16-byte vectors (streaming stores, read only on a rejection).
            const uint4* src = reinterpret_cast<const uint4*>(tile);
            uint4* snap = reinterpret_cast<uint4*>(snap_state + (off + r) * state_len + static_cast<unsigned long long>(vh) * BRAIN_GDN_HD * BRAIN_GDN_HD);
            for (unsigned int c = j; c < TILE_BYTES / 16u; c += BRAIN_GDN_HD) { __stcs(snap + c, src[c]); }
        }
        if (j == 0) { inv_rms = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(brain_rms_sum_sq(vo), static_cast<float>(BRAIN_GDN_HD)), rms_eps))); }
        const float nw = norm_w[j];
        const float zin = z[(off + r) * value_dim + static_cast<unsigned long long>(vh) * BRAIN_GDN_HD + j];
        __syncthreads();
        const float nrm = __fmul_rn(__fmul_rn(vo[j], inv_rms), nw);
        gated[(off + r) * value_dim + static_cast<unsigned long long>(vh) * BRAIN_GDN_HD + j] = __fmul_rn(nrm, brain_silu(zin));
        __syncthreads();   // vo, inv_rms and q/k are free for the next row
    }
    const uint4* src = reinterpret_cast<const uint4*>(tile);
    uint4* dst = reinterpret_cast<uint4*>(gtile);
    for (unsigned int c = j; c < TILE_BYTES / 16u; c += BRAIN_GDN_HD) { dst[c] = src[c]; }
}

#endif  // __CUDA_ARCH__ >= 800

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900

// ---- the streaming pooled decode over a bf16 pool ---------------------------------------------------------------------
//
// `brain_gdn_decode_pool_stream_bf16` is the pooled decode step for one token per sequence over pools that store the state
// and the conv window as bf16, built for the memory roof rather than for bit identity with the reference chain (agreement
// is bounded by `tests/gdn_decode_native.rs`: f32 reassociation plus bf16 storage rounding). At 64 sequences a layer moves
// 64 x 48 heads x 32 KiB of bf16 state each way: 200 MB, 61 us at the card's 3.3 TB/s. The exact bodies spend 100 us on it
// (every thread walks its column one 2-byte element at a time), and a version that held a thread's 128 rows in registers
// loaded them as 128 dependent-looking 4-byte requests a thread and ran at a tenth of the roof: the bytes a streaming
// multiprocessor has in flight are bounded by its load queues, not by the registers it spends on them.
//
// One block per (key head, sequence) of `group` x 128 threads. The block's value heads' states (32 KiB each) are requested
// by ONE bulk copy engine request each into shared memory before anything else (they are nothing the kernels before this
// one wrote), so 96 KiB a block are in flight at once for the price of three instructions. A thread owns TWO adjacent
// columns of one head over HALF the rows (a 4-byte word a row: a warp reads one 128-byte line of a row, conflict-free) and
// does the delta rule in shared memory in two passes (kv = k . S, then the rank-1 update fused with q . S' written back in
// place), the two row halves meeting in shared memory after each pass; one bulk store returns the tiles. The conv of the q, k and v channels the block owns (each window rewritten by exactly one
// thread, as in the fused body) and the gates run while the state is in flight. The gated RMSNorm is a warp tree.
//
// The same body runs a speculative verify (`brain_gdn_verify_pool_stream_bf16`): a block takes a sequence's `counts[bi]` rows
// in order with the state tiles resident in shared memory throughout, so each row sees the tile rounded to bf16 by the row
// before, exactly as consecutive plain steps do through the pool; one-row decode is the same code with the row loop folded away.
//
// `params[7]` is the row stride of a fused projection: the layer's `in_proj_qkv` and `in_proj_z` computed as ONE product of
// `stride = conv_dim + value_dim` columns, a row's qkv in its first `conv_dim` columns and its z in the rest. `mixed` and `z` are then
// the same array, read in place at that stride (no split copy between the product and this launch); 0 keeps the two separate
// arrays at their own widths.

#define BRAIN_GDN_STREAM_THREADS (BRAIN_GDN_MAX_GROUP * 128)
#define BRAIN_GDN_STREAM_TILE_BYTES (BRAIN_GDN_HD * BRAIN_GDN_HD * 2)
// Dynamic shared memory of the streaming kernel: `group` bf16 state tiles of a head (the host passes the maximum).
#define BRAIN_GDN_STREAM_SMEM_BYTES (BRAIN_GDN_MAX_GROUP * BRAIN_GDN_STREAM_TILE_BYTES)

__device__ __forceinline__ void brain_gdn_bulk_load(unsigned int dst, const void* src, unsigned int bytes, unsigned int bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}

__device__ __forceinline__ float brain_round_bf16(float v) {
    const unsigned int b = __float_as_uint(v);
    return __uint_as_float(((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16) << 16);
}

// The streaming body over `n` consecutive rows of one sequence (key head `kh`, pool row `row`, token rows `off ..` of
// the packed input and output arrays). Plain decode is `n == 1` (`VERIFY == false`: no snapshots, the loop folds away); a
// speculative verify is `n` rows in order, each computed exactly as the one-row case computes it - the conv window
// rewritten in bf16 and the state tile rounded to bf16 in place after every row, so a verified row is bit for bit the
// plain decode step it stands for. After every row but the last the window and the state tile are also written to
// `snap_hist` / `snap_state` row `off + r` as the f32 widening of those bf16 values (a restore after a rejection is then
// exact); the last row's are the pool's.
template <bool VERIFY>
__device__ __forceinline__ void brain_gdn_stream_body(const unsigned int* params, const float* mixed, const float* conv_w, unsigned short* hist,
                                                      const float* bproj, const float* aproj, const float* a_log, const float* dt_bias,
                                                      unsigned short* state, const float* z, const float* norm_w, float* gated,
                                                      unsigned int kh, unsigned long long row, unsigned int n, unsigned long long off,
                                                      float* snap_state, float* snap_hist) {
    const unsigned int nkh = params[0];
    const unsigned int nvh = params[1];
    const unsigned int group = params[2];
    const float l2_eps = __uint_as_float(params[3]);
    const float rms_eps = __uint_as_float(params[4]);
    const float q_scale = __uint_as_float(params[5]);

    const unsigned int t = threadIdx.x;
    const unsigned int slot = t >> 7;                 // which of this key head's value heads
    const unsigned int warp_in_slot = (t >> 5) & 3u;
    const unsigned int cg = warp_in_slot & 1u;        // columns 64 cg ..
    const unsigned int half = warp_in_slot >> 1;      // rows 64 half ..
    const unsigned int p = cg * 32u + (t & 31u);      // column pair: columns 2p and 2p + 1
    const bool live = slot < group;
    const unsigned int vh = kh * group + slot;
    const unsigned long long key_dim = static_cast<unsigned long long>(nkh) * BRAIN_GDN_HD;
    const unsigned long long value_dim = static_cast<unsigned long long>(nvh) * BRAIN_GDN_HD;
    const unsigned long long conv_dim = 2ull * key_dim + value_dim;
    const unsigned long long state_len = value_dim * BRAIN_GDN_HD;
    const unsigned long long hist_len = conv_dim * (BRAIN_GDN_KW - 1);
    // Where a token's qkv row and z row start: the fused projection's row (z after the qkv columns) or two separate arrays.
    const unsigned long long fused_stride = params[7];
    const unsigned long long mixed_stride = fused_stride != 0ull ? fused_stride : conv_dim;
    const unsigned long long z_stride = fused_stride != 0ull ? fused_stride : value_dim;
    const float* const z_rows = fused_stride != 0ull ? z + conv_dim : z;

    extern __shared__ __align__(128) unsigned char brain_gdn_stream_tiles[];
    __shared__ __align__(16) float qk[2][BRAIN_GDN_HD];
    __shared__ __align__(16) float vv[BRAIN_GDN_MAX_GROUP][BRAIN_GDN_HD];
    __shared__ float gate_s[BRAIN_GDN_MAX_GROUP][2];   // beta, decay
    __shared__ float sq_s[BRAIN_GDN_MAX_GROUP][2];
    __shared__ __align__(8) float2 kvx[BRAIN_GDN_MAX_GROUP][2][64];   // kv and output partials of the two row halves, by column pair
    __shared__ __align__(8) float2 ox[BRAIN_GDN_MAX_GROUP][2][64];
    __shared__ __align__(8) unsigned long long full_bar;

    // The block's state tiles, requested first: one bulk copy a value head, one barrier for all of them.
    unsigned char* const head_state = reinterpret_cast<unsigned char*>(state + (row * nvh + static_cast<unsigned long long>(kh) * group) * BRAIN_GDN_HD * BRAIN_GDN_HD);
    const unsigned int bar = static_cast<unsigned int>(__cvta_generic_to_shared(&full_bar));
    const unsigned int tiles0 = static_cast<unsigned int>(__cvta_generic_to_shared(brain_gdn_stream_tiles));
    if (t == 0u) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    if (t == 0u) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(group * BRAIN_GDN_STREAM_TILE_BYTES) : "memory");
        for (unsigned int s = 0; s < group; ++s) { brain_gdn_bulk_load(tiles0 + s * BRAIN_GDN_STREAM_TILE_BYTES, head_state + static_cast<unsigned long long>(s) * BRAIN_GDN_STREAM_TILE_BYTES, BRAIN_GDN_STREAM_TILE_BYTES, bar); }
    }
    BRAIN_PDL_ENTRY();

    unsigned short* hist_row = hist + row * hist_len;
    const unsigned int channels = 2u * BRAIN_GDN_HD + group * BRAIN_GDN_HD;
    for (unsigned int r = 0; r < n; ++r) {
        const unsigned long long tok = off + r;
        const bool snapshot = VERIFY && r + 1u < n;   // the state after this row is one a rejection may restore

        // Phase A. The convolution of the block's channels, each window slid by exactly one thread: q and k of the key head, v of
        // each of its value heads. A thread owns the same channels on every row, so its window is read back from the row it wrote.
        const float* mixed_row = mixed + tok * mixed_stride;
        for (unsigned int c = t; c < channels; c += BRAIN_GDN_STREAM_THREADS) {
            const unsigned int part = c / BRAIN_GDN_HD, i = c % BRAIN_GDN_HD;   // 0: q, 1: k, 2 + s: v of slot s
            const unsigned long long ch = part == 0 ? kh * BRAIN_GDN_HD + i : part == 1 ? key_dim + kh * BRAIN_GDN_HD + i : 2ull * key_dim + (kh * group + (part - 2)) * BRAIN_GDN_HD + i;
            float h[3], w[4];
#pragma unroll
            for (int e = 0; e < 3; ++e) { h[e] = __uint_as_float(static_cast<unsigned int>(hist_row[ch * 3 + e]) << 16); }
            const float4 w4 = *reinterpret_cast<const float4*>(conv_w + ch * 4);
            w[0] = w4.x; w[1] = w4.y; w[2] = w4.z; w[3] = w4.w;
            const float x = mixed_row[ch];
            const float acc = fmaf(x, w[3], fmaf(h[2], w[2], fmaf(h[1], w[1], h[0] * w[0])));
            const float act = acc / (1.0f + expf(-acc));
            brain_st_state(hist_row + ch * 3 + 0, h[1]);
            brain_st_state(hist_row + ch * 3 + 1, h[2]);
            brain_st_state(hist_row + ch * 3 + 2, x);
            if (snapshot) {
                float* sh = snap_hist + tok * hist_len + ch * 3;
                sh[0] = h[1];
                sh[1] = h[2];
                sh[2] = brain_round_bf16(x);
            }
            if (part < 2) { qk[part][i] = act; } else { vv[part - 2][i] = act; }
        }
        if (t < group) {
            const unsigned int head = kh * group + t;
            const float b_in = bproj[tok * nvh + head];
            const float a_in = aproj[tok * nvh + head];
            gate_s[t][0] = 1.0f / (1.0f + expf(-b_in));
            const float xg = a_in + dt_bias[head];
            const float softplus = fmaxf(xg, 0.0f) + logf(1.0f + expf(-fabsf(xg)));
            gate_s[t][1] = expf(-expf(a_log[head]) * softplus);
        }
        __syncthreads();

        // Phase B. The L2 norms of q (warp 0) and k (warp 1); the 1/sqrt(dk) of the output is folded into q.
        if (t < 64u) {
            const unsigned int which = t >> 5, lane = t & 31u;
            const float4 x = *reinterpret_cast<const float4*>(&qk[which][lane * 4]);
            float ss = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) { ss += __shfl_xor_sync(0xffffffffu, ss, d); }
            const float rn = 1.0f / sqrtf(ss + l2_eps) * (which == 0u ? q_scale : 1.0f);
            *reinterpret_cast<float4*>(&qk[which][lane * 4]) = make_float4(x.x * rn, x.y * rn, x.z * rn, x.w * rn);
        }
        __syncthreads();

        // Wait for the state tiles (the first row only: they stay resident in shared memory from then on).
        if (r == 0u) {
            asm volatile(
                "{\n"
                ".reg .pred p;\n"
                "STREAM_WAIT:\n"
                "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n"
                "@!p bra STREAM_WAIT;\n"
                "}\n" ::"r"(bar) : "memory");
        }

        // Phase C. The delta rule on columns 2p, 2p + 1 over this thread's 64 rows: kv = k . S (four partial sums a column
        // against the dependent chain), the other row half's share through shared memory, the decayed value, then the rank-1
        // update fused with the output contraction, written back in place (rounded to bf16, which is what the next row reads).
        float o0 = 0.0f, o1 = 0.0f;
        if (live) {
            unsigned int* const col = reinterpret_cast<unsigned int*>(brain_gdn_stream_tiles + slot * BRAIN_GDN_STREAM_TILE_BYTES) + p + half * 64 * (BRAIN_GDN_HD / 2);
            const float4* kn4 = reinterpret_cast<const float4*>(qk[1] + half * 64);
            const float4* qn4 = reinterpret_cast<const float4*>(qk[0] + half * 64);
            // This thread's snapshot elements: the row `half * 64 + k` of head `vh`, columns 2p and 2p + 1.
            float* const snap = VERIFY ? snap_state + tok * state_len + static_cast<unsigned long long>(vh) * BRAIN_GDN_HD * BRAIN_GDN_HD + static_cast<unsigned long long>(half * 64) * BRAIN_GDN_HD + 2u * p : nullptr;
            float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
            for (int i = 0; i < 16; ++i) {
                const float4 k4 = kn4[i];
                const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const unsigned int w = col[(4 * i + u) * (BRAIN_GDN_HD / 2)];
                    a0[u] = fmaf(kk[u], __uint_as_float(w << 16), a0[u]);
                    a1[u] = fmaf(kk[u], __uint_as_float(w & 0xffff0000u), a1[u]);
                }
            }
            kvx[slot][half][p] = make_float2((a0[0] + a0[1]) + (a0[2] + a0[3]), (a1[0] + a1[1]) + (a1[2] + a1[3]));
            asm volatile("bar.sync %0, 128;\n" ::"r"(1u + slot) : "memory");
            const float2 kva = kvx[slot][0][p], kvb = kvx[slot][1][p];
            const float beta = gate_s[slot][0], decay = gate_s[slot][1];
            const float d0 = beta * (vv[slot][2 * p] - decay * (kva.x + kvb.x));
            const float d1 = beta * (vv[slot][2 * p + 1] - decay * (kva.y + kvb.y));
            float q0[2] = {0.f, 0.f}, q1[2] = {0.f, 0.f};
#pragma unroll 2
            for (int i = 0; i < 16; ++i) {
                const float4 k4 = kn4[i];
                const float4 qv = qn4[i];
                const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
                const float qq[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const unsigned int w = col[(4 * i + u) * (BRAIN_GDN_HD / 2)];
                    const float n0 = fmaf(decay, __uint_as_float(w << 16), kk[u] * d0);
                    const float n1 = fmaf(decay, __uint_as_float(w & 0xffff0000u), kk[u] * d1);
                    q0[u & 1] = fmaf(qq[u], n0, q0[u & 1]);
                    q1[u & 1] = fmaf(qq[u], n1, q1[u & 1]);
                    const unsigned int packed = brain_pack_bf16x2(n0, n1);
                    col[(4 * i + u) * (BRAIN_GDN_HD / 2)] = packed;
                    // Streaming stores: the snapshot is written once and read only on a rejection.
                    if (snapshot) { __stcs(reinterpret_cast<float2*>(snap + static_cast<unsigned long long>(4 * i + u) * BRAIN_GDN_HD), make_float2(__uint_as_float(packed << 16), __uint_as_float(packed & 0xffff0000u))); }
                }
            }
            ox[slot][half][p] = make_float2(q0[0] + q0[1], q1[0] + q1[1]);
            asm volatile("bar.sync %0, 128;\n" ::"r"(1u + slot) : "memory");
            const float2 oa = ox[slot][0][p], ob = ox[slot][1][p];
            o0 = oa.x + ob.x;
            o1 = oa.y + ob.y;
        }
        // After the last row the tiles go back with one bulk store a head, once every thread's writes are visible to the copy
        // engine; the norm below overlaps it.
        if (r + 1u == n) { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
        __syncthreads();   // every thread is done with q, k, the gates and the tile partials of this row
        if (r + 1u == n && t == 0u) {
            for (unsigned int s = 0; s < group; ++s) {
                asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n" ::"l"(head_state + static_cast<unsigned long long>(s) * BRAIN_GDN_STREAM_TILE_BYTES),
                             "r"(tiles0 + s * BRAIN_GDN_STREAM_TILE_BYTES), "r"(BRAIN_GDN_STREAM_TILE_BYTES) : "memory");
            }
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }

        // Phase D. The gated RMSNorm of the head: the sum of squares of its 128 outputs by warp tree (the first row half's warps
        // hold them), then norm gain times SiLU(z).
        float sq = (half == 0u) ? o0 * o0 + o1 * o1 : 0.0f;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) { sq += __shfl_xor_sync(0xffffffffu, sq, d); }
        if (live && (t & 31u) == 0u && half == 0u) { sq_s[slot][cg] = sq; }
        __syncthreads();
        if (live && half == 0u) {
            const float inv_rms = 1.0f / sqrtf((sq_s[slot][0] + sq_s[slot][1]) / static_cast<float>(BRAIN_GDN_HD) + rms_eps);
            const unsigned long long at = tok * value_dim + static_cast<unsigned long long>(vh) * BRAIN_GDN_HD + 2 * p;
            const float2 zz = *reinterpret_cast<const float2*>(z_rows + tok * z_stride + static_cast<unsigned long long>(vh) * BRAIN_GDN_HD + 2 * p);
            const float2 nw = *reinterpret_cast<const float2*>(norm_w + 2 * p);
            *reinterpret_cast<float2*>(gated + at) = make_float2(nw.x * o0 * inv_rms * (zz.x / (1.0f + expf(-zz.x))), nw.y * o1 * inv_rms * (zz.y / (1.0f + expf(-zz.y))));
        }
    }

    // The shared tiles must stay valid until the copy engine has read them.
    if (t == 0u) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
}

// Plain decode: one token for each sequence of the batch, from pool row `rows[bi]`.
extern "C" __global__ void __launch_bounds__(BRAIN_GDN_STREAM_THREADS, 2)
brain_gdn_decode_pool_stream_bf16(const unsigned int* params, const float* mixed, const float* conv_w, unsigned short* hist,
                                  const float* bproj, const float* aproj, const float* a_log, const float* dt_bias,
                                  unsigned short* state, const float* z, const float* norm_w, float* gated, const unsigned int* rows) {
    const unsigned int blk = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned int bi = blk / params[0];          // batch row
    const unsigned int kh = blk - bi * params[0];     // key head
    if (bi >= params[6]) { return; }                  // block-uniform
    brain_gdn_stream_body<false>(params, mixed, conv_w, hist, bproj, aproj, a_log, dt_bias, state, z, norm_w, gated, kh, rows[bi], 1u, bi, nullptr, nullptr);
}

// Speculative verify: sequence `bi` takes `counts[bi]` consecutive rows (1..=8) from pool row `rows[bi]`, its inputs and
// outputs the rows `offs[bi] ..` of the packed token arrays.
extern "C" __global__ void __launch_bounds__(BRAIN_GDN_STREAM_THREADS, 2)
brain_gdn_verify_pool_stream_bf16(const unsigned int* params, const float* mixed, const float* conv_w, unsigned short* hist,
                                  const float* bproj, const float* aproj, const float* a_log, const float* dt_bias,
                                  unsigned short* state, const float* z, const float* norm_w, float* gated, const unsigned int* rows,
                                  const unsigned int* counts, const unsigned int* offs, float* snap_state, float* snap_hist) {
    const unsigned int blk = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned int bi = blk / params[0];          // sequence
    const unsigned int kh = blk - bi * params[0];     // key head
    if (bi >= params[6]) { return; }                  // block-uniform
    brain_gdn_stream_body<true>(params, mixed, conv_w, hist, bproj, aproj, a_log, dt_bias, state, z, norm_w, gated, kh, rows[bi], counts[bi], offs[bi], snap_state, snap_hist);
}

// ---- the streaming recurrence over an f32 pool -----------------------------------------------------------------------
//
// An f32 state is 3.1 MB a sequence a layer, each way: 100 MB at 16 sequences, 29.6 us at the card's 3.4 TB/s. The exact recurrence
// (`brain_gdn_recur_pool`) spends 38-49 us on it: its state tile arrives as 16-byte `cp.async` copies from every thread, and a
// thread walks one column through two dependent chains of 128 rows. `brain_gdn_recur_pool_stream` is its streaming build, the
// f32 counterpart of `brain_gdn_stream_body`: the same block shape (128 threads a (sequence, value head)), the state tile
// requested by bulk copies (8 chunks of 16 rows, each with a barrier) before anything the conv kernel wrote is read, a thread owning
// two adjacent columns over half the rows (a float2 a row: a warp reads 256 contiguous bytes of a row), the delta rule in shared
// memory in two passes with the two row halves meeting in shared memory (the first pass starts on a chunk as it lands), each chunk
// returned by a bulk store as soon as its rows are final while the later rows and the gated norm run. The conv stays its own
// kernel (`brain_gdn_conv_pool`): it rewrites the q and k windows the head blocks of a key head share, so no head block may do it.
// Agreement with the exact body is f32 reassociation (the L2 and RMS sums fold by warp tree, the key contraction in four partial
// sums, the output contraction in two halves), bounded by `tests/gdn_decode_native.rs`. A block of four row splits (256 threads)
// ran the same time at 16 and 64 sequences: the kernel is bound by the bulk copies, not by the arithmetic.
//
// The same body is the speculative verify (`brain_gdn_recur_verify_pool_stream`): a block takes a sequence's `counts[bi]` rows in
// order with the f32 tile resident in shared memory throughout, so each row sees exactly the tile the row before left and is
// bit for bit the plain step it stands for; after every row but the last the tile is copied to `snap_state` row `off + r`.
//
// `params[7]` is the row stride of a fused `in_proj_qkv | in_proj_z` product, as in `brain_gdn_stream_body`: `z` is then the
// same array as the conv kernel's `mixed`, read in place after the `conv_dim` qkv columns of each row; 0 keeps a separate array.

// A block is 64 threads a row split: a thread owns two adjacent columns over 128 / SPLIT rows, and the tile moves in 8 chunks of 16
// rows (8 KiB), each with a barrier of its own, the chunks of a split consecutive.
#define BRAIN_GDN_RECUR_STREAM_SPLIT 2
#define BRAIN_GDN_RECUR_STREAM_THREADS (64 * BRAIN_GDN_RECUR_STREAM_SPLIT)
#define BRAIN_GDN_RECUR_STREAM_TILE_BYTES (BRAIN_GDN_HD * BRAIN_GDN_HD * 4)
#define BRAIN_GDN_RECUR_STREAM_CHUNKS 8
#define BRAIN_GDN_RECUR_STREAM_CHUNK_ROWS (BRAIN_GDN_HD / BRAIN_GDN_RECUR_STREAM_CHUNKS)
#define BRAIN_GDN_RECUR_STREAM_CHUNK_BYTES (BRAIN_GDN_RECUR_STREAM_CHUNK_ROWS * BRAIN_GDN_HD * 4)
#define BRAIN_GDN_RECUR_STREAM_SPLIT_CHUNKS (BRAIN_GDN_RECUR_STREAM_CHUNKS / BRAIN_GDN_RECUR_STREAM_SPLIT)
// Four-row steps a thread takes over its rows.
#define BRAIN_GDN_RECUR_STREAM_STEPS (BRAIN_GDN_HD / BRAIN_GDN_RECUR_STREAM_SPLIT / 4)

// Block until the barrier at shared address `bar` has completed its first phase.
__device__ __forceinline__ void brain_gdn_wait_bar(unsigned int bar) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "BRAIN_WAIT_BAR:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n"
        "@!p bra BRAIN_WAIT_BAR;\n"
        "}\n" ::"r"(bar) : "memory");
}

template <bool VERIFY>
__device__ __forceinline__ void brain_gdn_recur_stream_body(const unsigned int* params, const float* conv_out, const float* bproj, const float* aproj,
                                                            const float* a_log, const float* dt_bias, float* state, const float* z, const float* norm_w,
                                                            float* gated, unsigned int vh, unsigned long long row, unsigned int n, unsigned long long off,
                                                            float* snap_state) {
    constexpr unsigned int SPLIT = BRAIN_GDN_RECUR_STREAM_SPLIT;
    constexpr unsigned int ROWS = BRAIN_GDN_HD / SPLIT;   // rows a thread owns
    const unsigned int nkh = params[0];
    const unsigned int nvh = params[1];
    const unsigned int group = params[2];
    const float l2_eps = __uint_as_float(params[3]);
    const float rms_eps = __uint_as_float(params[4]);
    const float q_scale = __uint_as_float(params[5]);

    const unsigned int t = threadIdx.x;
    const unsigned int warp = t >> 5;
    const unsigned int cg = warp & 1u;                // columns 64 cg ..
    const unsigned int sp = warp >> 1;                // rows ROWS sp ..
    const unsigned int p = cg * 32u + (t & 31u);      // column pair: columns 2p and 2p + 1
    const unsigned int kh = vh / group;
    const unsigned long long key_dim = static_cast<unsigned long long>(nkh) * BRAIN_GDN_HD;
    const unsigned long long value_dim = static_cast<unsigned long long>(nvh) * BRAIN_GDN_HD;
    const unsigned long long conv_dim = 2ull * key_dim + value_dim;
    const unsigned long long state_len = value_dim * BRAIN_GDN_HD;
    const unsigned long long fused_stride = params[7];
    const unsigned long long z_stride = fused_stride != 0ull ? fused_stride : value_dim;
    const float* const z_rows = fused_stride != 0ull ? z + conv_dim : z;

    extern __shared__ __align__(128) unsigned char brain_gdn_recur_stream_tile[];
    __shared__ __align__(16) float qk[2][BRAIN_GDN_HD];
    __shared__ __align__(16) float vv[BRAIN_GDN_HD];
    __shared__ float gate_s[2];   // beta, decay
    __shared__ float sq_s[2];
    __shared__ __align__(8) float2 kvx[SPLIT][64];   // kv and output partials of the row splits, by column pair
    __shared__ __align__(8) float2 ox[SPLIT][64];
    __shared__ __align__(8) unsigned long long full_bar[BRAIN_GDN_RECUR_STREAM_CHUNKS];

    // The tile, requested first: one bulk copy a chunk, one barrier a chunk, every split's first chunk first.
    unsigned char* const head_state = reinterpret_cast<unsigned char*>(state + (row * nvh + vh) * BRAIN_GDN_HD * BRAIN_GDN_HD);
    const unsigned int bar0 = static_cast<unsigned int>(__cvta_generic_to_shared(full_bar));
    const unsigned int tile_smem = static_cast<unsigned int>(__cvta_generic_to_shared(brain_gdn_recur_stream_tile));
    if (t < BRAIN_GDN_RECUR_STREAM_CHUNKS) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(bar0 + 8u * t) : "memory");
    }
    if (t == 0u) { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
    __syncthreads();
    if (t == 0u) {
#pragma unroll
        for (unsigned int i = 0; i < BRAIN_GDN_RECUR_STREAM_CHUNKS; ++i) {
            const unsigned int c = (i % SPLIT) * BRAIN_GDN_RECUR_STREAM_SPLIT_CHUNKS + i / SPLIT;   // 0, 4, 1, 5, 2, 6, 3, 7 at two splits
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar0 + 8u * c), "r"(BRAIN_GDN_RECUR_STREAM_CHUNK_BYTES) : "memory");
            brain_gdn_bulk_load(tile_smem + c * BRAIN_GDN_RECUR_STREAM_CHUNK_BYTES, head_state + static_cast<unsigned long long>(c) * BRAIN_GDN_RECUR_STREAM_CHUNK_BYTES, BRAIN_GDN_RECUR_STREAM_CHUNK_BYTES, bar0 + 8u * c);
        }
    }
    BRAIN_PDL_ENTRY();

    float2* const col = reinterpret_cast<float2*>(brain_gdn_recur_stream_tile) + p + sp * ROWS * (BRAIN_GDN_HD / 2);
    for (unsigned int r = 0; r < n; ++r) {
        const unsigned long long tok = off + r;
        const bool snapshot = VERIFY && r + 1u < n;   // the state after this row is one a rejection may restore

        // The row's conv outputs (from the kernel before) and gates.
        const float* const co = conv_out + tok * conv_dim;
        if (t < BRAIN_GDN_HD) {
            qk[0][t] = co[kh * BRAIN_GDN_HD + t];
            qk[1][t] = co[key_dim + kh * BRAIN_GDN_HD + t];
            vv[t] = co[2ull * key_dim + static_cast<unsigned long long>(vh) * BRAIN_GDN_HD + t];
        }
        if (t == 0u) {
            const float b_in = bproj[tok * nvh + vh];
            const float a_in = aproj[tok * nvh + vh];
            gate_s[0] = 1.0f / (1.0f + expf(-b_in));
            const float xg = a_in + dt_bias[vh];
            const float softplus = fmaxf(xg, 0.0f) + logf(1.0f + expf(-fabsf(xg)));
            gate_s[1] = expf(-expf(a_log[vh]) * softplus);
        }
        __syncthreads();

        // The L2 norms of q (warp 0) and k (warp 1); the 1/sqrt(dk) of the output is folded into q.
        if (t < 64u) {
            const unsigned int which = t >> 5, lane = t & 31u;
            const float4 x = *reinterpret_cast<const float4*>(&qk[which][lane * 4]);
            float ss = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) { ss += __shfl_xor_sync(0xffffffffu, ss, d); }
            const float rn = 1.0f / sqrtf(ss + l2_eps) * (which == 0u ? q_scale : 1.0f);
            *reinterpret_cast<float4*>(&qk[which][lane * 4]) = make_float4(x.x * rn, x.y * rn, x.z * rn, x.w * rn);
        }
        __syncthreads();

        // The delta rule on columns 2p, 2p + 1 over this thread's rows: kv = k . S in four partial sums a column, the other splits'
        // shares through shared memory, the decayed value, then the rank-1 update fused with the output contraction, written back in
        // place (which is what the next row reads). A chunk is waited for as the first pass reaches it (the first row only: the tile
        // stays resident in shared memory from then on).
        const float4* const kn4 = reinterpret_cast<const float4*>(qk[1] + sp * ROWS);
        const float4* const qn4 = reinterpret_cast<const float4*>(qk[0] + sp * ROWS);
        float* const snap = VERIFY ? snap_state + tok * state_len + static_cast<unsigned long long>(vh) * BRAIN_GDN_HD * BRAIN_GDN_HD + static_cast<unsigned long long>(sp * ROWS) * BRAIN_GDN_HD + 2u * p : nullptr;
        float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
        for (int i = 0; i < BRAIN_GDN_RECUR_STREAM_STEPS; ++i) {
            if (r == 0u && (i & 3) == 0) { brain_gdn_wait_bar(bar0 + 8u * (sp * BRAIN_GDN_RECUR_STREAM_SPLIT_CHUNKS + (i >> 2))); }
            const float4 k4 = kn4[i];
            const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 w = col[(4 * i + u) * (BRAIN_GDN_HD / 2)];
                a0[u] = fmaf(kk[u], w.x, a0[u]);
                a1[u] = fmaf(kk[u], w.y, a1[u]);
            }
        }
        kvx[sp][p] = make_float2((a0[0] + a0[1]) + (a0[2] + a0[3]), (a1[0] + a1[1]) + (a1[2] + a1[3]));
        __syncthreads();
        float2 kv = kvx[0][p];
#pragma unroll
        for (unsigned int s = 1; s < SPLIT; ++s) { kv.x += kvx[s][p].x; kv.y += kvx[s][p].y; }
        const float beta = gate_s[0], decay = gate_s[1];
        const float d0 = beta * (vv[2 * p] - decay * kv.x);
        const float d1 = beta * (vv[2 * p + 1] - decay * kv.y);
        float q0[2] = {0.f, 0.f}, q1[2] = {0.f, 0.f};
#pragma unroll 2
        for (int i = 0; i < BRAIN_GDN_RECUR_STREAM_STEPS; ++i) {
            const float4 k4 = kn4[i];
            const float4 qv = qn4[i];
            const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
            const float qq[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 w = col[(4 * i + u) * (BRAIN_GDN_HD / 2)];
                const float2 nw = make_float2(fmaf(decay, w.x, kk[u] * d0), fmaf(decay, w.y, kk[u] * d1));
                q0[u & 1] = fmaf(qq[u], nw.x, q0[u & 1]);
                q1[u & 1] = fmaf(qq[u], nw.y, q1[u & 1]);
                col[(4 * i + u) * (BRAIN_GDN_HD / 2)] = nw;
                // Streaming stores: the snapshot is written once and read only on a rejection.
                if (snapshot) { __stcs(reinterpret_cast<float2*>(snap + static_cast<unsigned long long>(4 * i + u) * BRAIN_GDN_HD), nw); }
            }
            // After the last row each chunk goes back with one bulk store as soon as the split's 64 threads have written it (visible to
            // the copy engine through the proxy fence); the later chunks' arithmetic and the norm overlap the stores.
            if (r + 1u == n && (i & 3) == 3) {
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                asm volatile("bar.sync %0, 64;\n" ::"r"(1u + sp) : "memory");
                if ((t & 63u) == 0u) {
                    const unsigned int c = sp * BRAIN_GDN_RECUR_STREAM_SPLIT_CHUNKS + (i >> 2);
                    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n" ::"l"(head_state + static_cast<unsigned long long>(c) * BRAIN_GDN_RECUR_STREAM_CHUNK_BYTES),
                                 "r"(tile_smem + c * BRAIN_GDN_RECUR_STREAM_CHUNK_BYTES), "r"(BRAIN_GDN_RECUR_STREAM_CHUNK_BYTES) : "memory");
                    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
                }
            }
        }
        ox[sp][p] = make_float2(q0[0] + q0[1], q1[0] + q1[1]);
        __syncthreads();
        float2 o = ox[0][p];
#pragma unroll
        for (unsigned int s = 1; s < SPLIT; ++s) { o.x += ox[s][p].x; o.y += ox[s][p].y; }

        // The gated RMSNorm of the head: the sum of squares of its 128 outputs by warp tree (the first split's warps compute it),
        // then norm gain times SiLU(z).
        float sq = (sp == 0u) ? o.x * o.x + o.y * o.y : 0.0f;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) { sq += __shfl_xor_sync(0xffffffffu, sq, d); }
        if ((t & 31u) == 0u && sp == 0u) { sq_s[cg] = sq; }
        __syncthreads();
        if (sp == 0u) {
            const float inv_rms = 1.0f / sqrtf((sq_s[0] + sq_s[1]) / static_cast<float>(BRAIN_GDN_HD) + rms_eps);
            const float2 zz = *reinterpret_cast<const float2*>(z_rows + tok * z_stride + static_cast<unsigned long long>(vh) * BRAIN_GDN_HD + 2 * p);
            const float2 nw = *reinterpret_cast<const float2*>(norm_w + 2 * p);
            *reinterpret_cast<float2*>(gated + tok * value_dim + static_cast<unsigned long long>(vh) * BRAIN_GDN_HD + 2 * p) =
                make_float2(nw.x * o.x * inv_rms * (zz.x / (1.0f + expf(-zz.x))), nw.y * o.y * inv_rms * (zz.y / (1.0f + expf(-zz.y))));
        }
        __syncthreads();   // q, k, v, the gates and the partials are free for the next row
    }

    // The shared tile must stay valid until the copy engine has read it: each split's issuing thread waits for its own stores.
    if ((t & 63u) == 0u) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
}

extern "C" __global__ void __launch_bounds__(BRAIN_GDN_RECUR_STREAM_THREADS, 3)
brain_gdn_recur_pool_stream(const unsigned int* params, const float* conv_out, const float* bproj, const float* aproj, const float* a_log,
                            const float* dt_bias, float* state, const float* z, const float* norm_w, float* gated, const unsigned int* rows) {
    const unsigned int nvh = params[1];
    const unsigned int blk = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned int bi = blk / nvh;                // batch row
    const unsigned int vh = blk - bi * nvh;           // value head
    if (bi >= params[6]) { return; }                  // block-uniform
    brain_gdn_recur_stream_body<false>(params, conv_out, bproj, aproj, a_log, dt_bias, state, z, norm_w, gated, vh, rows[bi], 1u, bi, nullptr);
}

extern "C" __global__ void __launch_bounds__(BRAIN_GDN_RECUR_STREAM_THREADS, 3)
brain_gdn_recur_verify_pool_stream(const unsigned int* params, const float* conv_out, const float* bproj, const float* aproj, const float* a_log,
                                   const float* dt_bias, float* state, const float* z, const float* norm_w, float* gated, const unsigned int* rows,
                                   const unsigned int* counts, const unsigned int* offs, float* snap_state) {
    const unsigned int nvh = params[1];
    const unsigned int blk = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned int bi = blk / nvh;                // sequence
    const unsigned int vh = blk - bi * nvh;           // value head
    if (bi >= params[6]) { return; }                  // block-uniform
    brain_gdn_recur_stream_body<true>(params, conv_out, bproj, aproj, a_log, dt_bias, state, z, norm_w, gated, vh, rows[bi], counts[bi], offs[bi], snap_state);
}

#endif  // __CUDA_ARCH__ >= 900
