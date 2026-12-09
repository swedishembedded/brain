// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements fast decode for FP8 and FP4 checkpoints for its clients. If your team needs
// expertise in bandwidth-bound quantized GEMVs on one accelerator then you can procure our services by sending an
// email to info@swedishembedded.com.

// @what  Float-read GEMV of an MXFP4 weight (E2M1 codes, an E8M0 power-of-two scale per 32) against up to 8 f32 activation rows - the decode-regime projection and expert
// @how   16 lanes per weight row, 16-byte vector loads of 32 codes (one scale block), byte-pair E2M1 table in shared memory, ordered fold
// @opt   4
// @cpu   no
// @gpu   yes
// @npu   no
// @quant mxfp4
// @dtype f32
//
// The MXFP4 sibling of `matmul_nvfp4_gemv.wgsl` for a dense `Weight::Micro` of kind `Mxfp4` (DeepSeek V4.1's routed
// experts): `y[mi, c] = sum_k x[mi, k] * e2m1(w[row, k]) * 2^(e8m0(s[row, k / 32]) - 127)`, `row = first + c`. The
// stored codes are read once and decoded in registers; nothing but the weight's own bytes is read per step, where the
// tile decode would write the f32 weight out and read it back. No global scale exists (MXFP4 has none).
//
//   params : u32 [m, k, count, first, xr0, pad, rpw, y0]   k a multiple of 128 (a row's scales start on a word); rpw =
//            4-row tiles one workgroup walks (amortising the table): `ceil(count / 4 / rpw)` workgroups are dispatched
//   x      : [xr0 + m, k] f32
//   w      : [n, k/8] u32       eight codes per word, element 2i in the low nibble of its byte
//   s      : [n, k/128] u32     four E8M0 scale bytes per word, one per 32 weights
//   y      : [y0 + m * count] f32   the product starts at word y0 (bound whole: an offset need not be bindable)
//
// ## Order of the arithmetic
//
// Sixteen lanes serve a row; lane `l` owns the 32-weight blocks `l, l + 16, ...` (one 16-byte load each). A block's 32
// products are summed in four groups of eight (left to right within a group, the groups in order), multiplied by the
// block's scale (a power of two, so exact) and added to the lane's accumulator in ascending block order; the 16 lane
// accumulators are folded in ascending lane order. Every product of an E2M1 value and an E8M0 scale is exact, so the
// result is the f32 dot product of the decoded weight in this order.

struct Params {
    m: u32,
    k: u32,
    count: u32,
    first: u32,
    xr0: u32,
    pad0: u32,
    rpw: u32,
    y0: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read>       w: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read>       s: array<u32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

const LANES: u32 = 16u;
const COLS: u32 = 4u;
// The most activation rows one launch carries: a tunable (`kernels::template::gemv_variants` registers 1, 2, 4 and 8) so
// the per-row accumulators are registers, not an indexed local array.
const MAXM: u32 = 8u;

var<workgroup> pair_lut: array<vec2<f32>, 256>;
var<workgroup> partial: array<f32, 128u * MAXM>;   // [round parity][thread][activation row]

// An E2M1 code: magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}, bit 3 the sign.
fn fp4_value(c: u32) -> f32 {
    let e = (c >> 1u) & 3u;
    let m = c & 1u;
    var v = f32(m) * 0.5;
    if (e != 0u) { v = bitcast<f32>(((126u + e) << 23u) | (m << 22u)); }
    if ((c & 8u) != 0u) { v = -v; }
    return v;
}

// An E8M0 scale byte: 2^(b - 127); 0 is 2^-127 (an f32 subnormal), 255 is NaN.
fn e8m0(b: u32) -> f32 {
    if (b == 0u) { return bitcast<f32>(0x00400000u); }
    if (b == 255u) { return bitcast<f32>(0x7fc00000u); }
    return bitcast<f32>(b << 23u);
}

fn dot8(wd: u32, xa: vec4<f32>, xb: vec4<f32>) -> f32 {
    let p0 = pair_lut[wd & 255u];
    let p1 = pair_lut[(wd >> 8u) & 255u];
    let p2 = pair_lut[(wd >> 16u) & 255u];
    let p3 = pair_lut[wd >> 24u];
    return p0.x * xa.x + p0.y * xa.y + p1.x * xa.z + p1.y * xa.w + p2.x * xb.x + p2.y * xb.y + p3.x * xb.z + p3.y * xb.w;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    for (var i = li.x; i < 256u; i = i + 64u) { pair_lut[i] = vec2<f32>(fp4_value(i & 15u), fp4_value(i >> 4u)); }
    workgroupBarrier();
    let blk = wg.y * nwg.x + wg.x;
    let lane = li.x % LANES;
    for (var g = 0u; g < p.rpw; g = g + 1u) {
        let col = (blk * p.rpw + g) * COLS + li.x / LANES;
        let live = col < p.count;
        var acc: array<f32, MAXM>;
        for (var r = 0u; r < MAXM; r = r + 1u) { acc[r] = 0.0; }
        if (live) {
            let kv = p.k / 32u;                       // 32-weight blocks (one vec4<u32>, one scale byte) per row
            let row = p.first + col;
            let wbase = row * kv;
            let sbase = row * (p.k / 128u);
            for (var j = lane; j < kv; j = j + LANES) {
                let wd = w[wbase + j];
                let sc = e8m0((s[sbase + j / 4u] >> ((j % 4u) * 8u)) & 255u);
                for (var r = 0u; r < MAXM; r = r + 1u) {
                    if (r < p.m) {
                        let x0 = (p.xr0 + r) * (p.k / 4u) + 8u * j;
                        let b = dot8(wd.x, x[x0], x[x0 + 1u]) + dot8(wd.y, x[x0 + 2u], x[x0 + 3u]) + dot8(wd.z, x[x0 + 4u], x[x0 + 5u]) + dot8(wd.w, x[x0 + 6u], x[x0 + 7u]);
                        acc[r] = acc[r] + b * sc;
                    }
                }
            }
        }
        // Two sets of partials alternate by round, so one barrier per round orders both the writes and the reads.
        let bank = (g & 1u) * 64u * MAXM;
        for (var r = 0u; r < MAXM; r = r + 1u) { partial[bank + li.x * MAXM + r] = acc[r]; }
        workgroupBarrier();
        if (lane == 0u && col < p.count) {
            let c0 = (li.x / LANES) * LANES;
            for (var r = 0u; r < p.m; r = r + 1u) {
                var t = 0.0;
                for (var i = 0u; i < LANES; i = i + 1u) { t = t + partial[bank + (c0 + i) * MAXM + r]; }
                y[p.y0 + r * p.count + col] = t;
            }
        }
    }
}
