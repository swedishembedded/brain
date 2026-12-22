// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training neural networks in FP8 and FP4 without losing track of what
// the reduced precision does to the result for its clients. If your team needs expertise in low-precision training
// numerics, stochastic rounding and block-scaled formats then you can procure our services by sending an email to
// info@swedishembedded.com.

// @what  Emulated low-precision training operand: block-scaled quantize-dequantize of strided rows in FP8 E4M3/E5M2, MXFP4 or NVFP4, nearest or stochastic rounding
// @how   64-thread workgroup per row, a lane per scale block, 1 barrier
// @opt   4
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant nvfp4
// @dtype f32
//
// The values a native FP8/FP4 training GEMM would multiply, decoded back to f32 (the product is then an f32 GEMM: this
// is emulation, never a native low-precision instruction). Bit-identical to `model::hostmath::lowp::train_qdq`, whose
// module doc derives every rule below.
//
// Row r, column c of the operand is x[r * row_stride + c * col_stride] (a row-major matrix, or the columns of one: the
// contraction axis of a GEMM operand either way); out is written at the same positions and nowhere else.
//
// format 0 E4M3 (max 448), 1 E5M2 (max 57344), 2 MXFP4 = E2M1 (max 6): per 32-block a power-of-two scale, the smallest
//   2^e with bmax <= fmax * 2^e (exact, from the exponent and mantissa bits); a block whose e < -126 is all zero.
// format 3 NVFP4: per row t = 2^e the smallest power of two with rowmax <= 2688 * t; per 16-block an E4M3 scale
//   s = e4m3_ceil((bmax / t) / 6) (rounded UP so the block maximum does not clip); each element e2m1((|x| / t) / s)
//   with correctly rounded divisions (div_rn) and a clamp at 6; a zero s or a row with e < -126 decodes to zero.
// Elements round onto the grid nearest (ties to even) or, with `stochastic`, up with probability frac = (a - lo) / ulp
// against the draw u = (hash(seed, r * k + c) >> 8) * 2^-24, up when u < frac.
//
//   x : f32   out : f32   (k a multiple of the format's block)
//   params : u32 [rows, k, row_stride, col_stride, format, stochastic, seed_lo, seed_hi]

struct Params {
    rows: u32,
    k: u32,
    row_stride: u32,
    col_stride: u32,
    format: u32,
    stochastic: u32,
    seed_lo: u32,
    seed_hi: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       x:   array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

var<workgroup> partial: array<f32, 64>;

const MIN_NORMAL: f32 = 1.1754944e-38; // 2^-126
const MANTISSA: u32 = 0x7FFFFFu;

// floor(log2 a) of a non-negative f32 from its bits; -127 for zero and subnormals.
fn exponent(a: f32) -> i32 {
    return i32((bitcast<u32>(a) >> 23u) & 0xFFu) - 127;
}

// 2^e for -126 <= e <= 127, exactly.
fn pow2(e: i32) -> f32 {
    return bitcast<f32>(u32(e + 127) << 23u);
}

// The smallest e with amax <= fmax * 2^e; -1000 when amax is zero, subnormal, or e < -126 (an all-zero block).
fn scale_exponent(amax: f32, fmax: f32) -> i32 {
    if (amax < MIN_NORMAL) { return -1000; }
    var e = exponent(amax) - exponent(fmax);
    if ((bitcast<u32>(amax) & MANTISSA) > (bitcast<u32>(fmax) & MANTISSA)) { e = e + 1; }
    if (e < -126) { return -1000; }
    return e;
}

fn mix32(v: u32) -> u32 {
    var h = v;
    h = h ^ (h >> 16u);
    h = h * 0x7feb352du;
    h = h ^ (h >> 15u);
    h = h * 0x846ca68bu;
    return h ^ (h >> 16u);
}

fn sr_uniform(index: u32) -> f32 {
    let h = mix32(mix32((index * 0x9e3779b9u) ^ p.seed_lo) ^ p.seed_hi);
    return f32(h >> 8u) * (1.0 / 16777216.0);
}

// `a` (>= 0) clamped to fmax and rounded onto the grid (mbits, emin): mode 0 nearest even, 1 up, 2 stochastic by u.
fn grid_round(a_in: f32, mbits: i32, emin: i32, fmax: f32, mode: u32, u: f32) -> f32 {
    let a = min(a_in, fmax);
    let e = max(exponent(a), emin);
    let scaled = a * pow2(mbits - e);
    let fl = floor(scaled);
    let frac = scaled - fl;
    var up = false;
    if (mode == 0u) {
        up = frac > 0.5 || (frac == 0.5 && (u32(fl) & 1u) == 1u);
    } else if (mode == 1u) {
        up = frac > 0.0;
    } else {
        up = u < frac;
    }
    return min((fl + select(0.0, 1.0, up)) * pow2(e - mbits), fmax);
}

// `a / b` rounded to nearest: the reciprocal product corrected by one fma residual step.
fn div_rn(a: f32, b: f32) -> f32 {
    let r = 1.0 / b;
    let q = a * r;
    return fma(fma(-q, b, a), r, q);
}

fn at(r: u32, c: u32) -> u32 {
    return r * p.row_stride + c * p.col_stride;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let row = wg.y * nwg.x + wg.x;
    let t = li.x;
    if (row >= p.rows) { return; }

    // The row amax (NVFP4's second-level scale only; every lane takes part so the barrier is uniform).
    var acc = 0.0;
    for (var c = t; c < p.k; c = c + 64u) {
        acc = max(acc, abs(x[at(row, c)]));
    }
    partial[t] = acc;
    workgroupBarrier();
    var rowmax = 0.0;
    for (var i = 0u; i < 64u; i = i + 1u) {
        rowmax = max(rowmax, partial[i]);
    }
    let te = scale_exponent(rowmax, 2688.0);

    // The format's grid (set after the barrier: the CPU JIT re-initialises locals per barrier segment).
    var mbits = 3;
    var emin = -6;
    var fmax = 448.0;
    var block = 32u;
    if (p.format == 1u) { mbits = 2; emin = -14; fmax = 57344.0; }
    if (p.format >= 2u) { mbits = 1; emin = 0; fmax = 6.0; }
    if (p.format == 3u) { block = 16u; }
    let mode = select(0u, 2u, p.stochastic != 0u);

    for (var b = t; b < p.k / block; b = b + 64u) {
        let c0 = b * block;
        var bmax = 0.0;
        for (var i = 0u; i < block; i = i + 1u) { bmax = max(bmax, abs(x[at(row, c0 + i)])); }
        if (p.format == 3u) {
            var s = 0.0;
            if (te != -1000) { s = grid_round(div_rn(bmax * pow2(-te), 6.0), 3, -6, 448.0, 1u, 0.0); }
            for (var i = 0u; i < block; i = i + 1u) {
                let c = c0 + i;
                let xv = x[at(row, c)];
                var q = 0.0;
                if (s > 0.0) {
                    let u = sr_uniform(row * p.k + c);
                    q = grid_round(min(div_rn(abs(xv) * pow2(-te), s), 6.0), 1, 0, 6.0, mode, u) * s * pow2(te);
                }
                out[at(row, c)] = select(q, -q, xv < 0.0);
            }
        } else {
            let e = scale_exponent(bmax, fmax);
            for (var i = 0u; i < block; i = i + 1u) {
                let c = c0 + i;
                let xv = x[at(row, c)];
                var q = 0.0;
                if (e != -1000) {
                    let u = sr_uniform(row * p.k + c);
                    q = grid_round(abs(xv) * pow2(-e), mbits, emin, fmax, mode, u) * pow2(e);
                }
                out[at(row, c)] = select(q, -q, xv < 0.0);
            }
        }
    }
}
