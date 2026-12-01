// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  "noaux_tc" MoE router (backward): through sigmoid or sqrt-softplus scores
// @how   one thread per output element, serial inner reduction
// @opt   2
// @cpu   yes
// @gpu   yes
// @npu   yes
// @quant none
// @dtype f32
//
// GLM/DeepSeek-V3 "noaux_tc" MoE router (backward). Grad w.r.t. the router
// logits through the sigmoid combine weights (NO aux/z-loss; the selection bias
// is not trained by backprop). One invocation per token row. No cap on E: every
// binding here is `array<f32>` (dynamic storage) and `s` is recomputed per `e`
// rather than cached in a fixed-size local array -- this file was never capped,
// unlike `router_bwd.wgsl`'s former `array<f32,64>` scratch (see that file's
// header for the #35-recurrence this comment used to misreport as a limit).
//
//   s_e = score(logit_e) ; selected set S = { e : gate_e > 0 }
//         score 0: sigmoid,            ds/dlogit = s (1 - s)
//         score 1: sqrt(softplus(l)),  ds/dlogit = softplus'(l) / (2 s), softplus'(l) = sigmoid(l) (1 for l > 20, as
//                  torch's threshold); 0 where s == 0 (softplus underflowed: the forward is flat there in fp32)
//         (the selection bias, shared or per row, only picks S and carries no gradient)
//   no-norm:  w_e = scale * s_e
//   norm:     w_e = scale * s_e / Z ,   Z = sum_{e in S} s_e + 1e-20  (the forward's denominator)
// Given d_gate_e = dL/dw_e (e in S):
//   no-norm:  dL/ds_k = scale * d_gate_k                              (k in S)
//   norm:     dL/ds_k = scale * ( d_gate_k/Z - sdp/Z^2 ),  sdp = sum_{S} d_gate_e s_e
//   dL/dlogit_k = (dL/ds_k) * ds_k/dlogit_k     (k in S, else 0)

struct Params {
    n_rows: u32,
    n_experts: u32,
    top_k: u32,
    norm: u32,
    scale: f32,
    score: u32,     // 0 = sigmoid, 1 = sqrt(softplus); router_gate_sigmoid's `score`
};

// router_gate_sigmoid's score functions, the same expressions.
fn log1p_pos(y: f32) -> f32 {
    if (y > 1.0) { return log(1.0 + y); }
    let z = y / (2.0 + y);
    let z2 = z * z;
    var term = z;
    var sum = z;
    for (var n: u32 = 3u; n <= 21u; n = n + 2u) {
        term = term * z2;
        sum = sum + term / f32(n);
    }
    return 2.0 * sum;
}

fn score_of(l: f32, kind: u32) -> f32 {
    if (kind == 0u) { return 1.0 / (1.0 + exp(-l)); }
    var sp = l;
    if (l <= 20.0) { sp = log1p_pos(exp(l)); }
    return sqrt(sp);
}

// ds/dlogit of the sqrt-softplus score s = score_of(l, 1u).
fn dsqrtsoftplus(l: f32, s: f32) -> f32 {
    if (s == 0.0) { return 0.0; }
    var dsp = 1.0;
    if (l <= 20.0) { dsp = 1.0 / (1.0 + exp(-l)); }
    return dsp / (2.0 * s);
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       logits:  array<f32>;
@group(0) @binding(2) var<storage, read>       gate:    array<f32>;
@group(0) @binding(3) var<storage, read>       d_gate:  array<f32>;
@group(0) @binding(4) var<storage, read_write> dlogits: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let gidx = gid.y * (nwg.x * 64u) + gid.x;
    let t = gidx;
    if (t >= p.n_rows) { return; }
    let E = p.n_experts;
    let base = t * E;

    var z = 0.0;
    var sdp = 0.0;
    for (var e: u32 = 0u; e < E; e = e + 1u) {
        if (gate[base + e] > 0.0) {
            let s = score_of(logits[base + e], p.score);
            z = z + s;
            sdp = sdp + d_gate[base + e] * s;
        }
    }
    let zz = z + 1e-20;

    for (var e: u32 = 0u; e < E; e = e + 1u) {
        if (gate[base + e] > 0.0) {
            let s = score_of(logits[base + e], p.score);
            var ds = p.scale * d_gate[base + e];
            if (p.norm != 0u) {
                ds = p.scale * (d_gate[base + e] / zz - sdp / (zz * zz));
            }
            if (p.score == 0u) {
                dlogits[base + e] = ds * s * (1.0 - s);
            } else {
                dlogits[base + e] = ds * dsqrtsoftplus(logits[base + e], s);
            }
        } else {
            dlogits[base + e] = 0.0;
        }
    }
}
