// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Hyper-connection maps backward: gradient of the gain and Sinkhorn logits from the gradient of the maps
// @how   one thread per row, function-scope arrays of 64 (hc <= 8); each normalisation's input is recomputed from the logits
// @opt   1
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// The backward of `mhc_maps`. With a = m * scale[group] + base (the pre-activation of each of the mix slots):
//   pre:  da = dpre * s (1 - s),  post: da = dpost * 2 s (1 - s),  s = sigmoid(a)
//   comb: the 2 iters - 1 normalisations are undone last to first. Normalisation t divides by its axis sum plus eps
//         (t even: columns, t odd: rows); with X its input and q = sum + eps along the axis,
//           dX = dY / q - (sum_axis dY * X) / q^2
//         X is recomputed from the logits for every t (O(iters^2) small row operations, no trajectory buffer).
//         Then the softmax: da = S (g - sum_k g S) per row (the + eps has unit derivative).
// dz [rows, mix] receives da, the gradient of the pre-activation, from which `mhc_param_grad` forms d(scale),
// d(base) and `mhc_mixes_bwd_x` / `mhc_mixes_bwd_w` the input and weight gradients (dm = da * scale[group]).
// dmaps [rows, mix] holds d(pre) | d(post) | d(C) laid out as the forward's maps.
// Params: rows, hc, iters, eps. Dispatch: rows threads.

struct Params { rows: u32, hc: u32, iters: u32, eps: f32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       mixes: array<f32>;
@group(0) @binding(2) var<storage, read>       scale: array<f32>;
@group(0) @binding(3) var<storage, read>       base:  array<f32>;
@group(0) @binding(4) var<storage, read>       dmaps: array<f32>;
@group(0) @binding(5) var<storage, read_write> dz:    array<f32>;

fn sigmoid(v: f32) -> f32 { return 1.0 / (1.0 + exp(-v)); }

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let row = gid.y * (nwg.x * 64u) + gid.x;
    if (row >= p.rows) { return; }
    let hc = p.hc;
    let mix = (2u + hc) * hc;
    let b = row * mix;
    for (var j = 0u; j < hc; j = j + 1u) {
        let s0 = sigmoid(mixes[b + j] * scale[0] + base[j]);
        dz[b + j] = dmaps[b + j] * s0 * (1.0 - s0);
        let s1 = sigmoid(mixes[b + hc + j] * scale[1] + base[hc + j]);
        dz[b + hc + j] = dmaps[b + hc + j] * 2.0 * s1 * (1.0 - s1);
    }
    let cb = 2u * hc;
    let nn = hc * hc;
    var sm: array<f32, 64>; // softmax of the logits (no eps)
    var st: array<f32, 64>; // input of the normalisation being undone
    var g: array<f32, 64>;  // running gradient
    for (var i = 0u; i < nn; i = i + 1u) {
        sm[i] = mixes[b + cb + i] * scale[2] + base[cb + i];
        g[i] = dmaps[b + cb + i];
    }
    for (var j = 0u; j < hc; j = j + 1u) {
        var mx = sm[j * hc];
        for (var k = 1u; k < hc; k = k + 1u) { mx = max(mx, sm[j * hc + k]); }
        var s = 0.0;
        for (var k = 0u; k < hc; k = k + 1u) {
            let e = exp(sm[j * hc + k] - mx);
            sm[j * hc + k] = e;
            s = s + e;
        }
        for (var k = 0u; k < hc; k = k + 1u) { sm[j * hc + k] = sm[j * hc + k] / s; }
    }
    let n_norm = 2u * p.iters - 1u;
    for (var tt = 0u; tt < n_norm; tt = tt + 1u) {
        let t = n_norm - 1u - tt;
        // replay the forward up to the input of normalisation t
        for (var i = 0u; i < nn; i = i + 1u) { st[i] = sm[i] + p.eps; }
        for (var u = 0u; u < t; u = u + 1u) {
            if (u % 2u == 0u) {
                for (var k = 0u; k < hc; k = k + 1u) {
                    var s = 0.0;
                    for (var j = 0u; j < hc; j = j + 1u) { s = s + st[j * hc + k]; }
                    for (var j = 0u; j < hc; j = j + 1u) { st[j * hc + k] = st[j * hc + k] / (s + p.eps); }
                }
            } else {
                for (var j = 0u; j < hc; j = j + 1u) {
                    var s = 0.0;
                    for (var k = 0u; k < hc; k = k + 1u) { s = s + st[j * hc + k]; }
                    for (var k = 0u; k < hc; k = k + 1u) { st[j * hc + k] = st[j * hc + k] / (s + p.eps); }
                }
            }
        }
        if (t % 2u == 0u) {
            for (var k = 0u; k < hc; k = k + 1u) {
                var s = 0.0;
                var gx = 0.0;
                for (var j = 0u; j < hc; j = j + 1u) {
                    s = s + st[j * hc + k];
                    gx = gx + g[j * hc + k] * st[j * hc + k];
                }
                let q = s + p.eps;
                for (var j = 0u; j < hc; j = j + 1u) { g[j * hc + k] = g[j * hc + k] / q - gx / (q * q); }
            }
        } else {
            for (var j = 0u; j < hc; j = j + 1u) {
                var s = 0.0;
                var gx = 0.0;
                for (var k = 0u; k < hc; k = k + 1u) {
                    s = s + st[j * hc + k];
                    gx = gx + g[j * hc + k] * st[j * hc + k];
                }
                let q = s + p.eps;
                for (var k = 0u; k < hc; k = k + 1u) { g[j * hc + k] = g[j * hc + k] / q - gx / (q * q); }
            }
        }
    }
    for (var j = 0u; j < hc; j = j + 1u) {
        var gs = 0.0;
        for (var k = 0u; k < hc; k = k + 1u) { gs = gs + g[j * hc + k] * sm[j * hc + k]; }
        for (var k = 0u; k < hc; k = k + 1u) { dz[b + cb + j * hc + k] = sm[j * hc + k] * (g[j * hc + k] - gs); }
    }
}
