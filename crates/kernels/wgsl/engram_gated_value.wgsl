// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Engram gated value per stream copy: the shared value scaled by each copy's saved gate, y[t, k, c] = gate[t, k] * value[t, c]
// @how   one thread per output element
// @opt   3
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// Swedish Embedded AB implements solutions for hashed N-gram memories that inject lexical context into a language
// model's residual streams for its clients. If your team needs expertise in model porting and inference engineering
// then you can procure our services by sending an email to info@swedishembedded.com.
//
// The gated value of `engram_gate.wgsl` without the stream it is added to: the gate is the probability that kernel
// saved (`stat[t, k, 1]`), the value the last `dim` channels of its `kv` row. A memory whose gated value feeds a
// further branch before it reaches the stream (Qwen4's per-layer embedding: `gated + silu(conv(norm(gated)))`) takes
// it from here rather than subtracting the stream back out of `engram_gate`'s `y`.
//
//   kv   : [tokens, (copies + 1) * dim]   value of token t at t * (copies + 1) * dim + copies * dim
//   stat : [tokens, copies, 2]            (dot, gate) per copy, `engram_gate.wgsl`'s
//   y    : [tokens, copies, dim]
//   params : tokens, copies, dim
//
// Dispatch: tokens * copies * dim threads.

struct Params {
    tokens: u32,
    copies: u32,
    dim: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       kv:   array<f32>;
@group(0) @binding(2) var<storage, read>       stat: array<f32>;
@group(0) @binding(3) var<storage, read_write> y:    array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * (nwg.x * 64u) + gid.x;
    let width = p.copies * p.dim;
    if (i >= p.tokens * width) { return; }
    let t = i / width;
    let k = (i % width) / p.dim;
    let c = i % p.dim;
    y[i] = stat[(t * p.copies + k) * 2u + 1u] * kv[t * (p.copies + 1u) * p.dim + p.copies * p.dim + c];
}
