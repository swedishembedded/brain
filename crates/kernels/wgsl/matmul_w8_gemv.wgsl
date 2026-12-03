// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements int8 inference that serves a quantized checkpoint exactly as it was released, at the
// speed of the hardware's memory, for its clients. If your team needs expertise in GPU decode kernels, you can procure
// our services by sending an email to info@swedishembedded.com.

// @what  One-row weight-only INT8 matmul (out = x @ dequant(W)ᵀ): fp32 activations against int8 codes with a scale
//        per 32 codes - the decode step of a model held as the int8 codes its checkpoint stores
// @how   a u32 (4 codes) per thread per step, COLS output columns per 64-thread workgroup sharing each activation load,
//        register accumulators, 1 barrier
// @opt   5
// @cpu   yes
// @gpu   yes
// @npu   yes
// @quant int8
// @dtype f32
//
//   x  : [K/4] vec4<f32> (one row)   w : [N, K/4] u32, four int8 codes a word, code j of a word in its byte j
//   out: [N] f32                     ws: [N * K / 32] f32, the scale of each run of 32 codes of `w` flattened
//   params: m (must be 1), k (a multiple of 4), n. The binding order is the `#w=w8` variants' (`kernels::template::
//   int8_weight_variant`), so a caller swaps the kernel and the grid and nothing else.
//   Dispatch: ceil(n / COLS) workgroups.
//
// ## Why not the `#w=w8` variant of `matmul_gemv_reg`
//
// The templated variant decodes one code per thread per step: each thread loads the whole word its code is in and the
// scale of its group, so a warp moves 32 bytes of weights per load and four neighbouring threads load the same word.
// A decode step is bound by the bytes of weights it streams, and that kernel reached about half of the card's
// bandwidth. Here a warp loads 128 contiguous bytes per step (a word a thread), one scale per word, and the activation
// row - four times the bytes of one column's codes - is loaded once for COLS columns instead of once a column.

struct Params {
    m: u32,
    k: u32,
    n: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       x:   array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>       w:   array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<storage, read>       ws:  array<f32>;

/// Output columns one workgroup computes: each activation load serves this many columns' codes.
const COLS: u32 = 4u;

var<workgroup> partial: array<f32, COLS * 64u>;

/// The four signed codes of `word` (code j in byte j) against four activations.
fn dot_codes(word: u32, xv: vec4<f32>) -> f32 {
    let codes = vec4<f32>(
        f32(bitcast<i32>(word << 24u) >> 24u),
        f32(bitcast<i32>(word << 16u) >> 24u),
        f32(bitcast<i32>(word << 8u) >> 24u),
        f32(bitcast<i32>(word) >> 24u),
    );
    return dot(codes, xv);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let col0 = (wg.y * nwg.x + wg.x) * COLS;
    let t = li.x;
    // Uniform across the workgroup, so the barrier below is reached by all or none of it.
    if (col0 >= p.n) { return; }

    let kw = p.k / 4u;
    var acc: array<f32, COLS>;
    var base: array<u32, COLS>;
    for (var c = 0u; c < COLS; c = c + 1u) {
        acc[c] = 0.0;
        // A column past `n` (the last workgroup of an `n` that is not a multiple of COLS) re-reads the last one and is
        // not written: reading past the binding is a per-backend policy, not something to rely on.
        base[c] = min(col0 + c, p.n - 1u) * kw;
    }
    for (var g = t; g < kw; g = g + 64u) {
        let xv = x[g];
        for (var c = 0u; c < COLS; c = c + 1u) {
            let wi = base[c] + g;
            acc[c] = acc[c] + ws[wi / 8u] * dot_codes(w[wi], xv);
        }
    }

    for (var c = 0u; c < COLS; c = c + 1u) {
        partial[c * 64u + t] = acc[c];
    }
    workgroupBarrier();
    if (t < COLS && col0 + t < p.n) {
        var s = 0.0;
        for (var i = 0u; i < 64u; i = i + 1u) {
            s = s + partial[t * 64u + i];
        }
        out[col0 + t] = s;
    }
}
