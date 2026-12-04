// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Sparse-MoE affine K-quant (Q4_K/Q5_K) GEMV over a fused expert bank: each slot reads ITS expert's rows out of one buffer - the decode-regime expert GEMM of a K-quant release
// @how   DP4A packed int8 against unsigned affine codes, 16 lanes per weight row, integer sum per 32-group, min correction from the activation group sums, ordered fold
// @opt   4
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant int8
// @dtype f32
//
// Swedish Embedded AB implements quantized inference kernels for edge and
// embedded GPUs for its clients. If your team needs expertise in serving
// sparse mixture-of-experts GGUF releases in the K-quant precision they were
// published in, without re-encoding the experts to a wider format, then you
// can procure our services by sending an email to info@swedishembedded.com.
//
// The affine K-quant counterpart of `moe_i8_gemv_gather.wgsl`. A MoE layer's
// `n_experts` matrices of one projection live back to back in ONE bank
// (llama.cpp's stacked layout, relaid out row by row like any K-quant weight:
// `matmul_kq_dyn.wgsl`'s header has the plane layouts), and a routed row
// ("slot") names the expert it wants by id, so one launch computes every
// selected expert's projection for every row and the layer streams exactly the
// bytes the selected experts hold. No gate weight is applied: the combine step
// scales and sums the slots (`moe_slot_combine.wgsl`).
//
// The weight is an UNSIGNED `CODE_BITS`-wide code (4 for Q4_K, 8 for Q5_K) that
// reconstructs as `ds*code - dm` per 32-element group, so the product needs the
// activation-only group sums `S[m,g]` (`quant_group_sum.wgsl`) next to the int8
// dot product:
//
//   out[s, col] = sum_g sx[r, g] * ( ds[w, g] * A[s, w, g] - dm[w, g] * S[r, g] )
//   w = ids[s] * n + col,   r = s / xdiv
//
// `xdiv` picks the activation row a slot reads: `top_k + shared` for gate/up
// (every slot of a token reads that token's one quantised `xn2`), `1` for down
// (each slot reads its own quantised `h`).
//
//   params : u32 [slots, k, n, xdiv]    k = the RAW LOGICAL reduction length, a multiple of 32
//   xq     : [rows, k/4] u32            4 int8 activations per word
//   sx     : [rows, k/32] f32           one activation scale per 32 elements
//   ids    : [slots] u32                expert (bank block) of each slot
//   wq     : [n_blocks * n, k*CODE_BITS/32] u32   K-contiguous unsigned codes, low bits first
//   wsm    : [n_blocks * n, ceil(k/32/2)] u32     packed per-group (sc, m) byte pairs
//   wd     : [n_blocks * n, ceil(k/32/8)] u32     packed per-super-block (d, dmin) f16 pairs
//   xgs    : [rows, k/32] f32           activation group sums
//   out    : [slots, n] f32
//
// ## The order of the arithmetic
//
// Sixteen lanes serve a weight row: lane `l` owns groups `l, l+16, l+32, ...`.
// A group's 8 `dot4` products sum in i32 (exact, so their order is free), the
// group's term is `(f32(isum) * ds - dm * S) * sx`, and a lane adds its terms in
// ascending group order into one f32 accumulator. The 16 lane accumulators are
// folded in ascending lane order. One workgroup (64 invocations) covers 4 weight
// rows of one slot; the dispatch is `slots * ceil(n / 4)` workgroups, slot-major.
// A column past `n` computes nothing and writes nothing.

struct Params {
    slots: u32,
    k: u32,
    n: u32,
    xdiv: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       xq:  array<u32>;
@group(0) @binding(2) var<storage, read>       sx:  array<f32>;
@group(0) @binding(3) var<storage, read>       ids: array<u32>;
@group(0) @binding(4) var<storage, read>       wq:  array<u32>;
@group(0) @binding(5) var<storage, read>       wsm: array<u32>;
@group(0) @binding(6) var<storage, read>       wd:  array<u32>;
@group(0) @binding(7) var<storage, read>       xgs: array<f32>;
@group(0) @binding(8) var<storage, read_write> out: array<f32>;

const CODE_BITS: u32 = 8u;  // template knob: 4 (Q4_K) or 8 (Q5_K)

const LANES: u32 = 16u;
const COLS: u32 = 4u;
// Quads (4-element units, xq's own word density) per 32-element group.
const WPGK: u32 = 8u;
// Groups per `wd` super-block entry.
const GPS: u32 = 8u;

var<workgroup> partial: array<f32, 64>;

// IEEE half to f32 by integer arithmetic only (no f16 feature, no denormal-flush
// dependence): the same decode `matmul_kq_dyn.wgsl` carries.
fn f16_to_f32(h: u32) -> f32 {
    let e = (h >> 10u) & 0x1Fu;
    let sub = bitcast<f32>(0x38800000u | ((h & 0x3FFu) << 13u)) - bitcast<f32>(0x38800000u);
    let norm = bitcast<f32>((h & 0x7FFFu) << 13u) * bitcast<f32>(0x77800000u);
    let infnan = bitcast<f32>(0x7F800000u | ((h & 0x3FFu) << 13u));
    let mag = select(select(sub, norm, e != 0u), infnan, e == 31u);
    return bitcast<f32>(bitcast<u32>(mag) | ((h & 0x8000u) << 16u));
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let blk = wg.y * nwg.x + wg.x;
    let tiles = (p.n + COLS - 1u) / COLS;
    let slot = blk / tiles;
    let col = (blk % tiles) * COLS + li.x / LANES;
    let lane = li.x % LANES;
    let live = slot < p.slots && col < p.n;

    var acc = 0.0;
    if (live) {
        let ng = p.k / 32u;                        // 32-groups per row
        let qpw = (32u / CODE_BITS) / 4u;          // quads per raw wq word
        let cmask = (1u << CODE_BITS) - 1u;
        let row_w = ids[slot] * p.n + col;
        let wq_base = row_w * (p.k * CODE_BITS / 32u);
        let wsm_base = row_w * ((ng + 1u) / 2u);
        let wd_base = row_w * ((ng + GPS - 1u) / GPS);
        let xr = slot / p.xdiv;
        let x_base = xr * (p.k / 4u);
        let g_base = xr * ng;
        for (var g = lane; g < ng; g = g + LANES) {
            var isum = 0i;
            for (var j: u32 = 0u; j < WPGK; j = j + 1u) {
                let quad = g * WPGK + j;
                let src = wq[wq_base + quad / qpw];
                let base_bit = (quad % qpw) * 4u * CODE_BITS;
                let u0 = (src >> (base_bit + 0u * CODE_BITS)) & cmask;
                let u1 = (src >> (base_bit + 1u * CODE_BITS)) & cmask;
                let u2 = (src >> (base_bit + 2u * CODE_BITS)) & cmask;
                let u3 = (src >> (base_bit + 3u * CODE_BITS)) & cmask;
                let wv = u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
                isum = isum + dot4I8Packed(xq[x_base + quad], wv);
            }
            let wword = wd[wd_base + g / GPS];
            let sword = wsm[wsm_base + g / 2u];
            let shift = select(0u, 16u, (g % 2u) == 1u);
            let ds = f16_to_f32(wword & 0xFFFFu) * f32((sword >> shift) & 0xFFu);
            let dm = f16_to_f32(wword >> 16u) * f32((sword >> (shift + 8u)) & 0xFFu);
            acc = acc + (f32(isum) * ds - dm * xgs[g_base + g]) * sx[g_base + g];
        }
    }
    partial[li.x] = acc;
    workgroupBarrier();
    if (lane == 0u && live) {
        var s = 0.0;
        let c = (li.x / LANES) * LANES;
        for (var i = 0u; i < LANES; i = i + 1u) { s = s + partial[c + i]; }
        out[slot * p.n + col] = s;
    }
}
