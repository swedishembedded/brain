// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Table-driven interleaved RoPE on a channel window of every head, each row at its own table position, forward or inverse, in place
// @how   one thread per channel pair
// @opt   3
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// Rotates the adjacent channel pairs (2d, 2d + 1), d < half, of the window [off, off + 2*half) of each of `heads` heads
// (`head_stride` apart) of every row of a [rows, row_stride] buffer, by the angle of table row `pos[row]`:
//   y1 = x1*cos - sign*x2*sin ;  y2 = x2*cos + sign*x1*sin     with x1 = x[2d], x2 = x[2d+1]
// `sign` is 1 forward and -1 the exact inverse (the conjugate rotation e^{-i t f}).
// What a partial interleaved RoPE on the LAST rope_dim channels of a head needs (DeepSeek V4: off = head_dim -
// rope_dim, the query, the window KV, the compressed KV at position j*ratio, and the inverse on the attention output),
// and what neither sibling gives: `rope2d_pairs` reads table row `row % tmod` and packs heads 2*half apart (no
// per-head window); `rope_sub`/`rope_partial` compute the angle analytically from a base theta on the FIRST channels.
// The host builds the cos/sin table from any per-pair frequency schedule (YaRN included) in f32, as the reference
// precomputes `freqs_cis`, so the device evaluates no transcendental. Host reference:
// `model::hostmath::rope_pairs_at_rows`, bit for bit.
//
//   buf : [rows, row_stride] f32 (in place)   pos : [rows] u32   cos_t, sin_t : [positions, half] f32
//   params : [rows, heads, head_stride, row_stride, off, half, sign (f32 bits)]

struct Params {
    rows: u32,
    heads: u32,
    head_stride: u32,
    row_stride: u32,
    off: u32,
    half: u32,
    sign: f32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> buf: array<f32>;
@group(0) @binding(2) var<storage, read>       pos: array<u32>;
@group(0) @binding(3) var<storage, read>       cos_t: array<f32>;
@group(0) @binding(4) var<storage, read>       sin_t: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.y * (nwg.x * 64u) + gid.x;
    if (idx >= p.rows * p.heads * p.half) { return; }
    let d = idx % p.half;
    let r1 = idx / p.half;
    let h = r1 % p.heads;
    let row = r1 / p.heads;

    let t = pos[row] * p.half + d;
    let c = cos_t[t];
    let s = sin_t[t] * p.sign;
    let base = row * p.row_stride + h * p.head_stride + p.off + 2u * d;
    let x1 = buf[base];
    let x2 = buf[base + 1u];
    buf[base] = x1 * c - x2 * s;
    buf[base + 1u] = x2 * c + x1 * s;
}
