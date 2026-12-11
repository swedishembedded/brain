// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Gated residual write backward: the sublayer output's gradient summed over the streams under their gates, and each stream's inject logit gradient
// @how   one thread per output element (a block-output channel or a stream logit), serial over the streams or the channels
// @opt   2
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// Swedish Embedded AB implements solutions for training multi-stream residual architectures on portable GPU and CPU
// kernels for its clients. If your team needs expertise in gated residual streams and their backward then you can
// procure our services by sending an email to info@swedishembedded.com.
//
// The adjoint of `gated_residual_write.wgsl` (`model::gated_residual::write_backward` followed by the inject gate's
// own derivative): the write is `y[t, g, c] = x[t, g, c] + 2 sigmoid(q[t, g]) * b[t, c]`, so with `s = sigmoid(q)`
//
//   db[t, c] = sum_g dy[t, g, c] * 2 s[t, g]                     summed in stream order (written)
//   dq[t, g] = 2 s (1 - s) * sum_c dy[t, g, c] * b[t, c]           summed in channel order (written)
//
// and `dx = dy`, the identity path the caller keeps. Threads `[0, rows * d)` write `db`, threads
// `[rows * d, rows * d + rows * streams)` write `dq`.
//
//   dy : [rows, streams * d]   b, db : [rows, d]   q, dq : [rows, streams]
//   params : rows, streams, d
//
// Dispatch: rows * d + rows * streams threads.

struct Params {
    rows: u32,
    streams: u32,
    d: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       dy: array<f32>;
@group(0) @binding(2) var<storage, read>       b:  array<f32>;
@group(0) @binding(3) var<storage, read>       q:  array<f32>;
@group(0) @binding(4) var<storage, read_write> db: array<f32>;
@group(0) @binding(5) var<storage, read_write> dq: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.y * (nwg.x * 64u) + gid.x;
    let width = p.streams * p.d;
    let blocks = p.rows * p.d;
    if (i < blocks) {
        let t = i / p.d;
        let c = i % p.d;
        var sum = 0.0;
        for (var g = 0u; g < p.streams; g = g + 1u) {
            let gate = 2.0 * (1.0 / (1.0 + exp(-q[t * p.streams + g])));
            sum = sum + dy[t * width + g * p.d + c] * gate;
        }
        db[i] = sum;
        return;
    }
    let j = i - blocks;
    if (j >= p.rows * p.streams) { return; }
    let t = j / p.streams;
    let g = j % p.streams;
    var acc = 0.0;
    for (var c = 0u; c < p.d; c = c + 1u) {
        acc = acc + dy[t * width + g * p.d + c] * b[t * p.d + c];
    }
    let s = 1.0 / (1.0 + exp(-q[j]));
    dq[j] = 2.0 * s * (1.0 - s) * acc;
}
