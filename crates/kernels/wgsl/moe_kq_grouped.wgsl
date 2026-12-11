// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Sparse-MoE affine K-quant (Q4_K/Q5_K) GEMM over a fused expert bank with each expert's slots grouped: a weight row is decoded once for up to 8 slots - the prefill-regime expert GEMM of a K-quant release
// @how   DP4A packed int8 against unsigned affine codes, 16 lanes per weight row, 8 slots per weight pass, integer sums per 32-group (the activation sum as a dot against ones), ordered fold
// @opt   4
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant int8
// @dtype f32
//
// Swedish Embedded AB implements solutions for prefilling sparse mixture-of-experts
// GGUF releases at the speed of their quantized weights for its clients. If your
// team needs expertise in serving K-quant expert banks without re-encoding them,
// then you can procure our services by sending an email to info@swedishembedded.com.
//
// `moe_kq_gemv_gather.wgsl` computes one slot per weight pass: right at decode,
// where a token's eight experts are eight different matrices, and ruinous at
// prefill, where a chunk of a few hundred tokens gives every expert tens of
// slots and the same codes are streamed and decoded once per slot. This kernel
// takes the slots of an expert together (`moe_route_*.wgsl` order them, the
// table and permutation `moe_i8_grouped.wgsl` reads) and applies each decoded
// weight group to up to `MR` of them per pass.
//
//   out[s, col] = sum_g sx[r, g] * ( ds[w, g] * A[s, w, g] - dm[w, g] * S[r, g] )
//   w = expert(s) * n + col,   r = s / xdiv
//
// The ARITHMETIC IS THE GATHER KERNEL'S, to the bit: per slot the same 16-lane
// accumulation over 32-groups in ascending group order, the same group term and
// the same ascending lane fold, so a slot's output does not depend on which
// kernel computed it. The one difference is where `S` (the activation's group
// sum) comes from: the gather reads `quant_group_sum.wgsl`'s exact integer sum,
// this kernel forms the same integer sum itself (a dot against a word of ones),
// which keeps it inside eight storage bindings; both are the same f32.
//
//   params : u32 [tiles, k, n, xdiv, ne]
//            k = the RAW LOGICAL reduction length, a multiple of 32;
//            tiles = the tile count the dispatch is sized for (an upper bound of
//            the router's real count, `ne + ceil(slots / 8)`); ne = experts
//   xq     : [rows, k/4] u32          4 int8 activations per word
//   sx     : [rows, k/32] f32         one activation scale per 32 elements
//   tab    : [2 * (ne + 1)] u32       `moe_route_scan.wgsl`
//   perm   : [slots] u32              `moe_route_emit.wgsl`
//   wq     : [ne * n, k*CODE_BITS/32] u32  K-contiguous unsigned codes, low bits first
//   wsm    : [ne * n, ceil(k/32/2)] u32    packed per-group (sc, m) byte pairs
//   wd     : [ne * n, ceil(k/32/8)] u32    packed per-super-block (d, dmin) f16 pairs
//   out    : [slots, n] f32           slot-major, like the gather kernel's
//
// Dispatch: `ceil(n / 4)` column tiles x `tiles` MR-slot tiles; a block past the
// table's real tile count does nothing. Tiles are numbered expert-major, column
// tile fastest, so consecutive blocks read the same activation rows and an
// expert's consecutive tiles find its codes in L2.

struct Params {
    tiles: u32,
    k: u32,
    n: u32,
    xdiv: u32,
    ne: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       xq:   array<u32>;
@group(0) @binding(2) var<storage, read>       sx:   array<f32>;
@group(0) @binding(3) var<storage, read>       tab:  array<u32>;
@group(0) @binding(4) var<storage, read>       perm: array<u32>;
@group(0) @binding(5) var<storage, read>       wq:   array<u32>;
@group(0) @binding(6) var<storage, read>       wsm:  array<u32>;
@group(0) @binding(7) var<storage, read>       wd:   array<u32>;
@group(0) @binding(8) var<storage, read_write> out:  array<f32>;

const CODE_BITS: u32 = 8u;  // template knob: 4 (Q4_K) or 8 (Q5_K)

const LANES: u32 = 16u;
const COLS: u32 = 4u;
const MR: u32 = 8u;
// Quads (4-element units, xq's own word density) per 32-element group.
const WPGK: u32 = 8u;
// Groups per `wd` super-block entry.
const GPS: u32 = 8u;

var<workgroup> partial: array<f32, 512>;   // [thread][slot of the tile]

// IEEE half to f32 by integer arithmetic only: `moe_kq_gemv_gather.wgsl`'s decode.
fn f16_to_f32(h: u32) -> f32 {
    let e = (h >> 10u) & 0x1Fu;
    let sub = bitcast<f32>(0x38800000u | ((h & 0x3FFu) << 13u)) - bitcast<f32>(0x38800000u);
    let norm = bitcast<f32>((h & 0x7FFFu) << 13u) * bitcast<f32>(0x77800000u);
    let infnan = bitcast<f32>(0x7F800000u | ((h & 0x3FFu) << 13u));
    let mag = select(select(sub, norm, e != 0u), infnan, e == 31u);
    return bitcast<f32>(bitcast<u32>(mag) | ((h & 0x8000u) << 16u));
}

// The expert whose tile range holds `tile` (the last e with tile_start[e] <= tile), or `ne` past the last tile.
fn expert_of(tile: u32) -> u32 {
    if (tile >= tab[2u * p.ne + 1u]) { return p.ne; }
    var lo = 0u;
    var hi = p.ne;
    while (hi - lo > 1u) {
        let mid = (lo + hi) / 2u;
        if (tab[p.ne + 1u + mid] <= tile) { lo = mid; } else { hi = mid; }
    }
    return lo;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let blk = wg.y * nwg.x + wg.x;
    let col_tiles = (p.n + COLS - 1u) / COLS;
    let tile = blk / col_tiles;
    let col = (blk % col_tiles) * COLS + li.x / LANES;
    let lane = li.x % LANES;

    let e = expert_of(tile);
    let live = e < p.ne && col < p.n;
    var first = 0u;
    var cnt = 0u;
    if (e < p.ne) {
        first = tab[e] + (tile - tab[p.ne + 1u + e]) * MR;
        cnt = min(MR, tab[e + 1u] - first);
    }

    let ng = p.k / 32u;
    var acc: array<f32, 8>;
    var xrow: array<u32, 8>;
    for (var r = 0u; r < MR; r = r + 1u) {
        acc[r] = 0.0;
        xrow[r] = 0u;
        if (r < cnt) { xrow[r] = perm[first + r] / p.xdiv; }
    }
    if (live) {
        let qpw = (32u / CODE_BITS) / 4u;          // quads per raw wq word
        let cmask = (1u << CODE_BITS) - 1u;
        let row_w = e * p.n + col;
        let wq_base = row_w * (p.k * CODE_BITS / 32u);
        let wsm_base = row_w * ((ng + 1u) / 2u);
        let wd_base = row_w * ((ng + GPS - 1u) / GPS);
        for (var g = lane; g < ng; g = g + LANES) {
            var wv: array<u32, 8>;
            for (var j: u32 = 0u; j < WPGK; j = j + 1u) {
                let quad = g * WPGK + j;
                let src = wq[wq_base + quad / qpw];
                let base_bit = (quad % qpw) * 4u * CODE_BITS;
                let u0 = (src >> (base_bit + 0u * CODE_BITS)) & cmask;
                let u1 = (src >> (base_bit + 1u * CODE_BITS)) & cmask;
                let u2 = (src >> (base_bit + 2u * CODE_BITS)) & cmask;
                let u3 = (src >> (base_bit + 3u * CODE_BITS)) & cmask;
                wv[j] = u0 | (u1 << 8u) | (u2 << 16u) | (u3 << 24u);
            }
            let wword = wd[wd_base + g / GPS];
            let sword = wsm[wsm_base + g / 2u];
            let shift = select(0u, 16u, (g % 2u) == 1u);
            let ds = f16_to_f32(wword & 0xFFFFu) * f32((sword >> shift) & 0xFFu);
            let dm = f16_to_f32(wword >> 16u) * f32((sword >> (shift + 8u)) & 0xFFu);
            for (var r = 0u; r < MR; r = r + 1u) {
                if (r < cnt) {
                    let x_base = xrow[r] * (p.k / 4u) + g * WPGK;
                    var isum = 0i;
                    var xsum = 0i;
                    for (var j: u32 = 0u; j < WPGK; j = j + 1u) {
                        let xw = xq[x_base + j];
                        isum = isum + dot4I8Packed(xw, wv[j]);
                        xsum = xsum + dot4I8Packed(xw, 0x01010101u);
                    }
                    let gi = xrow[r] * ng + g;
                    acc[r] = acc[r] + (f32(isum) * ds - dm * f32(xsum)) * sx[gi];
                }
            }
        }
    }
    for (var r = 0u; r < MR; r = r + 1u) { partial[li.x * MR + r] = acc[r]; }
    workgroupBarrier();
    // After the barrier the tile is located again, not carried across it (the CPU JIT re-initialises locals at a
    // barrier).
    let e2 = expert_of(tile);
    let col2 = (blk % col_tiles) * COLS + li.x / LANES;
    if (lane == 0u && e2 < p.ne && col2 < p.n) {
        let first2 = tab[e2] + (tile - tab[p.ne + 1u + e2]) * MR;
        let cnt2 = min(MR, tab[e2 + 1u] - first2);
        let c = (li.x / LANES) * LANES;
        for (var r = 0u; r < cnt2; r = r + 1u) {
            var s = 0.0;
            for (var i = 0u; i < LANES; i = i + 1u) { s = s + partial[(c + i) * MR + r]; }
            out[perm[first2 + r] * p.n + col2] = s;
        }
    }
}
