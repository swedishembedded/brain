// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

// @what  Connectionist temporal classification loss and its gradient wrt the logits, per sequence
// @how   one thread per sequence: log-space forward-backward over the blank-extended label
// @opt   2
// @cpu   yes
// @gpu   yes
// @npu   no
// @quant none
// @dtype f32
//
// logits[n, t, k] (k = 0 is the blank; [n, k, t] when p.chan_first is 1, the
// layout of a conv head's [N, K, 1, T] output) for t < input_len(n); labels[n, l] are
// class ids stored as f32, label_len(n) of them; lens[2n] = input_len,
// lens[2n+1] = label_len. alpha/beta are [n, t, 2*l_max+1] scratch.
//
//   alpha_t(s): log P(prefix up to t ends in extended position s), emission at t included
//   beta_t(s):  log P(the rest from t+1 | at s at time t), emission at t excluded
//   log p(y|x) = logsumexp(alpha_{T-1}(S-1), alpha_{T-1}(S-2))
//   dL/dz[t,k] = softmax(z_t)[k] - (1/p) * sum_{s : l'_s = k} exp(alpha_t(s) + beta_t(s))
//
// The gradient is written scaled by p.scale (the batch mean's 1/N). A label
// no alignment of input_len frames can produce has loss +inf in theory; here
// it gets loss 0, a zero gradient and loss_out = -1 as the marker, so one bad
// sample can never turn a batch's update into NaN.

struct Params {
    n: u32,
    t_max: u32,
    k: u32,
    l_max: u32,
    scale: f32,
    chan_first: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read>       logits: array<f32>;
@group(0) @binding(2) var<storage, read>       labels: array<f32>;
@group(0) @binding(3) var<storage, read>       lens:   array<f32>;
@group(0) @binding(4) var<storage, read_write> loss:   array<f32>;
@group(0) @binding(5) var<storage, read_write> grad:   array<f32>;
@group(0) @binding(6) var<storage, read_write> alpha:  array<f32>;
@group(0) @binding(7) var<storage, read_write> beta:   array<f32>;

const NEG: f32 = -1.0e30;

// Index of (t, c) in sequence n's slab of logits / grad.
fn at(n: u32, t: u32, c: u32) -> u32 {
    if (p.chan_first == 1u) { return n * p.t_max * p.k + c * p.t_max + t; }
    return n * p.t_max * p.k + t * p.k + c;
}

fn lse(a: f32, b: f32) -> f32 {
    let m = max(a, b);
    if (m <= NEG) { return NEG; }
    return m + log(exp(a - m) + exp(b - m));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let n = gid.y * (nwg.x * 64u) + gid.x;
    if (n >= p.n) { return; }
    let tn = min(u32(lens[2u * n]), p.t_max);
    let ln = min(u32(lens[2u * n + 1u]), p.l_max);
    let s_len = 2u * ln + 1u;
    let sw = 2u * p.l_max + 1u;
    let ab = n * p.t_max * sw;

    // Log-softmax of every used frame into grad (overwritten with the gradient below).
    for (var t = 0u; t < p.t_max; t = t + 1u) {
        if (t >= tn) {
            for (var c = 0u; c < p.k; c = c + 1u) { grad[at(n, t, c)] = 0.0; }
            continue;
        }
        var m = logits[at(n, t, 0u)];
        for (var c = 1u; c < p.k; c = c + 1u) { m = max(m, logits[at(n, t, c)]); }
        var acc = 0.0;
        for (var c = 0u; c < p.k; c = c + 1u) { acc = acc + exp(logits[at(n, t, c)] - m); }
        let lz = m + log(acc);
        for (var c = 0u; c < p.k; c = c + 1u) { grad[at(n, t, c)] = logits[at(n, t, c)] - lz; }
    }
    if (tn == 0u) {
        loss[n] = -1.0;
        return;
    }

    // Forward.
    for (var t = 0u; t < tn; t = t + 1u) {
        for (var s = 0u; s < s_len; s = s + 1u) {
            var cls = 0u;
            if ((s & 1u) == 1u) { cls = u32(labels[n * p.l_max + s / 2u]); }
            let e = grad[at(n, t, cls)];
            var a = NEG;
            if (t == 0u) {
                if (s < 2u) { a = e; }
            } else {
                let prev = ab + (t - 1u) * sw;
                var acc = alpha[prev + s];
                if (s >= 1u) { acc = lse(acc, alpha[prev + s - 1u]); }
                if (s >= 2u && (s & 1u) == 1u) {
                    let cls2 = u32(labels[n * p.l_max + s / 2u - 1u]);
                    if (cls2 != cls) { acc = lse(acc, alpha[prev + s - 2u]); }
                }
                if (acc > NEG) { a = acc + e; }
            }
            alpha[ab + t * sw + s] = a;
        }
    }
    let last = ab + (tn - 1u) * sw;
    var logp = alpha[last + s_len - 1u];
    if (s_len >= 2u) { logp = lse(logp, alpha[last + s_len - 2u]); }

    // Backward (emission at t excluded).
    for (var ti = 0u; ti < tn; ti = ti + 1u) {
        let t = tn - 1u - ti;
        for (var s = 0u; s < s_len; s = s + 1u) {
            var b = NEG;
            if (t == tn - 1u) {
                if (s + 2u >= s_len) { b = 0.0; }
            } else {
                let nxt = ab + (t + 1u) * sw;
                var cls = 0u;
                if ((s & 1u) == 1u) { cls = u32(labels[n * p.l_max + s / 2u]); }
                var acc = beta[nxt + s] + grad[at(n, t + 1u, cls)];
                if (s + 1u < s_len) {
                    var c1 = 0u;
                    if (((s + 1u) & 1u) == 1u) { c1 = u32(labels[n * p.l_max + (s + 1u) / 2u]); }
                    acc = lse(acc, beta[nxt + s + 1u] + grad[at(n, t + 1u, c1)]);
                }
                if (s + 2u < s_len && ((s + 2u) & 1u) == 1u) {
                    let c2 = u32(labels[n * p.l_max + (s + 2u) / 2u]);
                    if (c2 != cls) { acc = lse(acc, beta[nxt + s + 2u] + grad[at(n, t + 1u, c2)]); }
                }
                b = acc;
            }
            beta[ab + t * sw + s] = b;
        }
    }

    if (logp <= NEG * 0.5) {
        loss[n] = -1.0;
        for (var t = 0u; t < tn; t = t + 1u) {
            for (var c = 0u; c < p.k; c = c + 1u) { grad[at(n, t, c)] = 0.0; }
        }
        return;
    }
    loss[n] = -logp;

    // Gradient: softmax minus the posterior occupancy of each class.
    for (var t = 0u; t < tn; t = t + 1u) {
        for (var c = 0u; c < p.k; c = c + 1u) { grad[at(n, t, c)] = exp(grad[at(n, t, c)]); }
        for (var s = 0u; s < s_len; s = s + 1u) {
            var cls = 0u;
            if ((s & 1u) == 1u) { cls = u32(labels[n * p.l_max + s / 2u]); }
            let g = alpha[ab + t * sw + s] + beta[ab + t * sw + s] - logp;
            if (g > NEG * 0.5) { grad[at(n, t, cls)] = grad[at(n, t, cls)] - exp(g); }
        }
        for (var c = 0u; c < p.k; c = c + 1u) { grad[at(n, t, c)] = grad[at(n, t, c)] * p.scale; }
    }
}
