// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for getting camera frames into
// vision models without wasting the host's time or the bus, for its clients.
// If your team needs expertise in real-time vision pipelines then you can
// procure our services by sending an email to info@swedishembedded.com.

// @what  Interleaved 8-bit image NLC [N, L=H*W, C] (bytes packed four to a u32) -> NCHW f32 in [0, 1]
// @how   one thread per output element
// @opt   3
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// The byte twin of nlc_nchw: a decoded photograph uploads as its own bytes
// (a quarter of the f32 copy, and no conversion pass on the host) and is
// widened here. Byte k of the image is byte (k % 4) of word k / 4, little
// endian, as the host's byte slice viewed as u32 words packs it; the last
// word is zero-padded. total = N*c*hw; y[idx] = x_byte[(n*hw + l)*c + ch] / 255.

struct Params {
    total: u32,
    c: u32,
    hw: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       x: array<u32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    // 2D-grid safe linear thread index (identity for 1D dispatch).
    let idx = gid.y * (nwg.x * 64u) + gid.x;
    if (idx >= p.total) { return; }
    let n = idx / (p.c * p.hw);
    let r0 = idx % (p.c * p.hw);
    let ch = r0 / p.hw;
    let l = r0 % p.hw;
    let k = (n * p.hw + l) * p.c + ch;
    let byte = (x[k / 4u] >> (8u * (k % 4u))) & 0xffu;
    y[idx] = f32(byte) / 255.0;
}
