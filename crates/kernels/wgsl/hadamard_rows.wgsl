// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training neural networks in FP8 and FP4 without losing track of what
// the reduced precision does to the result for its clients. If your team needs expertise in outlier-spreading
// rotations for low-precision training then you can procure our services by sending an email to
// info@swedishembedded.com.

// @what  Blockwise orthonormal Walsh-Hadamard rotation of strided rows, deterministic or with random signs (randomized Hadamard transform)
// @how   one thread per (row, block), an in-place butterfly over the block in `out`
// @opt   1
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// out_block = (H_n / sqrt(n)) * (d .* x_block) for every consecutive block of n values (n a power of two dividing k)
// of every row, H_n the Sylvester-ordered Walsh-Hadamard matrix and d the signs: all +1, or with `randomized` the sign
// of position c along the row from a hash of (seed, c). Signs depend on the position along the row only, so two GEMM
// operands rotated with one seed along their shared contraction axis keep their product. The butterflies run at
// strides 1, 2, 4, ... and the result is scaled by `norm` (1 / sqrt(n), passed correctly rounded by the host), so the
// output is bit-identical to `model::hostmath::lowp::hadamard`.
//
// Row r, column c is x[r * row_stride + c * col_stride]; out (distinct from x) is written at the same positions.
//
//   params : u32 [rows, k, row_stride, col_stride, block, randomized, seed_lo, seed_hi, norm (f32 bits)]

struct Params {
    rows: u32,
    k: u32,
    row_stride: u32,
    col_stride: u32,
    block: u32,
    randomized: u32,
    seed_lo: u32,
    seed_hi: u32,
    norm: f32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       x:   array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

fn mix32(v: u32) -> u32 {
    var h = v;
    h = h ^ (h >> 16u);
    h = h * 0x7feb352du;
    h = h ^ (h >> 15u);
    h = h * 0x846ca68bu;
    return h ^ (h >> 16u);
}

fn sign_at(c: u32) -> f32 {
    if (p.randomized == 0u) { return 1.0; }
    let h = mix32(mix32(c ^ 0x68ada3d1u ^ p.seed_lo) ^ p.seed_hi);
    return select(-1.0, 1.0, (h & 1u) == 0u);
}

fn at(r: u32, c: u32) -> u32 {
    return r * p.row_stride + c * p.col_stride;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * (nwg.x * 64u) + gid.x;
    let blocks = p.k / p.block;
    if (i >= p.rows * blocks) { return; }
    let r = i / blocks;
    let c0 = (i % blocks) * p.block;
    for (var j = 0u; j < p.block; j = j + 1u) {
        out[at(r, c0 + j)] = x[at(r, c0 + j)] * sign_at(c0 + j);
    }
    for (var h = 1u; h < p.block; h = h * 2u) {
        for (var s = 0u; s < p.block; s = s + 2u * h) {
            for (var j = s; j < s + h; j = j + 1u) {
                let a = out[at(r, c0 + j)];
                let b = out[at(r, c0 + j + h)];
                out[at(r, c0 + j)] = a + b;
                out[at(r, c0 + j + h)] = a - b;
            }
        }
    }
    for (var j = 0u; j < p.block; j = j + 1u) {
        out[at(r, c0 + j)] = out[at(r, c0 + j)] * p.norm;
    }
}
