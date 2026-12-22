// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! **The** host implementations of the elementwise/normalisation math.
//!
//! Some paths legitimately compute on the host: an `m=1` decode matvec, a
//! reference used to check a device result, a backward pass written before its
//! kernel exists. What is *not* legitimate is each crate writing its own — and
//! that is what had happened. Before this module, `rmsnorm` existed **seven**
//! times (one WGSL kernel plus six host copies in `kronos`, `tts`, `chronos2`,
//! `fincast`, `zimage` and `codec`), `rope` three times and `silu` three times.
//!
//! Duplicated math is worse than duplicated plumbing. Every copy is a place the
//! epsilon, the RoPE layout or the reduction order can silently drift from the
//! WGSL kernel that is supposed to be the source of truth, and no test compares
//! copies against each other. So: one implementation, here, and
//! [`tests`](self#tests) checks it against the WGSL kernels themselves through
//! the CPU backend.
//!
//! # This is not a licence to compute on the host
//!
//! Host math does not run on the selected `--device`. A model whose decode path
//! lives here is invisible to the GPU, the Vulkan backend and the NPU no matter
//! what the user asked for, and a benchmark of it reports host numbers under a
//! device label. Anything on a hot path belongs in a WGSL kernel dispatched
//! through `gpu_core`; this module exists so that the host code which *does*
//! remain is written once.

pub mod linalg;
pub mod lowp;
pub mod matrix;
pub mod objective;
pub mod scalar;

/// `y = x * rsqrt(mean(x²) + eps) * g`, row-wise over `rows × d`.
///
/// Matches `crates/kernels/wgsl/rmsnorm.wgsl` exactly (same reduction, same
/// epsilon placement inside the sqrt).
pub fn rmsnorm_rows(x: &[f32], g: &[f32], rows: usize, d: usize, eps: f32) -> Vec<f32> {
    let (y, _) = rmsnorm_rows_with_inv(x, g, rows, d, eps);
    y
}

/// [`rmsnorm_rows`] plus the per-row `rsqrt` factor, which the backward pass
/// needs and would otherwise recompute.
pub fn rmsnorm_rows_with_inv(
    x: &[f32],
    g: &[f32],
    rows: usize,
    d: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    assert!(x.len() >= rows * d, "rmsnorm: x is {}, need {}", x.len(), rows * d);
    assert!(g.len() >= d, "rmsnorm: gain is {}, need {d}", g.len());
    let mut y = vec![0.0f32; rows * d];
    let mut inv = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &x[r * d..r * d + d];
        let ms = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let iv = 1.0 / (ms + eps).sqrt();
        inv[r] = iv;
        for i in 0..d {
            y[r * d + i] = row[i] * iv * g[i];
        }
    }
    (y, inv)
}

/// Depth attention (`crate::depth_attn`): per row, a softmax over the RMS-normed (no gain) `states` (each
/// `[rows, d]`, in stack order, the partial last) scored against each of the `nq` `queries` (`[nq, d]`) at scale
/// `d^-0.5`, returning the mixes of the normed states, `[nq, rows, d]`. The reference of `kernels::DEPTH_ATTN_FWD`.
pub fn depth_attention(states: &[&[f32]], rows: usize, d: usize, queries: &[f32], nq: usize, eps: f32) -> Vec<f32> {
    assert!(!states.is_empty(), "depth attention: an empty stack");
    assert!(queries.len() >= nq * d, "depth attention: queries are {}, need {}", queries.len(), nq * d);
    let normed: Vec<Vec<f32>> = states.iter().map(|s| rmsnorm_rows(s, &vec![1.0; d], rows, d, eps)).collect();
    let scale = (d as f32).powf(-0.5);
    let mut out = vec![0.0f32; nq * rows * d];
    for q in 0..nq {
        let query = &queries[q * d..(q + 1) * d];
        for r in 0..rows {
            let mut w: Vec<f32> = normed.iter().map(|n| scale * n[r * d..(r + 1) * d].iter().zip(query).map(|(a, b)| a * b).sum::<f32>()).collect();
            softmax(&mut w);
            let o = &mut out[(q * rows + r) * d..(q * rows + r + 1) * d];
            for (n, wi) in normed.iter().zip(&w) {
                for (oj, nj) in o.iter_mut().zip(&n[r * d..(r + 1) * d]) {
                    *oj += wi * nj;
                }
            }
        }
    }
    out
}

/// Single-row convenience: `rmsnorm_rows(x, g, 1, x.len(), eps)`.
pub fn rmsnorm(x: &[f32], g: &[f32], eps: f32) -> Vec<f32> {
    rmsnorm_rows(x, g, 1, x.len(), eps)
}

/// RMSNorm backward w.r.t. `x`, row-wise over `rows x d`:
/// `dX_i = r*w_i*dY_i - (r^3*x_i/d) * sum_c(dY_c*w_c*x_c)`,
/// `r = rsqrt(mean(x^2) + eps)`.
///
/// Matches `crates/kernels/wgsl/rmsnorm_dx.wgsl` exactly (same reduction
/// order within a row, same epsilon placement) - the host oracle for
/// checking both `rmsnorm_dx` and its coalesced twin `rmsnorm_dx_rows`
/// against, per this module's own rule: comparing device kernels to each
/// other proves nothing if both are wrong the same way.
pub fn rmsnorm_dx_rows(x: &[f32], w: &[f32], dy: &[f32], rows: usize, d: usize, eps: f32) -> Vec<f32> {
    assert!(x.len() >= rows * d, "rmsnorm_dx: x is {}, need {}", x.len(), rows * d);
    assert!(w.len() >= d, "rmsnorm_dx: weight is {}, need {d}", w.len());
    assert!(dy.len() >= rows * d, "rmsnorm_dx: dy is {}, need {}", dy.len(), rows * d);
    let mut dx = vec![0.0f32; rows * d];
    for r in 0..rows {
        let base = r * d;
        let row = &x[base..base + d];
        let dyr = &dy[base..base + d];
        let ss = row.iter().map(|v| v * v).sum::<f32>();
        let rr = 1.0 / (ss / d as f32 + eps).sqrt();
        let a: f32 = (0..d).map(|c| dyr[c] * w[c] * row[c]).sum();
        let coef = rr * rr * rr * a / d as f32;
        for c in 0..d {
            dx[base + c] = rr * w[c] * dyr[c] - coef * row[c];
        }
    }
    dx
}

/// `y = (x - mean) * rsqrt(var + eps) * g + b`, row-wise over `rows × c`.
pub fn layernorm_rows(
    x: &[f32],
    g: &[f32],
    b: &[f32],
    rows: usize,
    c: usize,
    eps: f32,
) -> Vec<f32> {
    let (y, _, _) = layernorm_rows_with_stats(x, g, b, rows, c, eps);
    y
}

/// [`layernorm_rows`] plus the per-row `(mean, rsqrt(var+eps))` the backward
/// pass needs.
pub fn layernorm_rows_with_stats(
    x: &[f32],
    g: &[f32],
    b: &[f32],
    rows: usize,
    c: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    assert!(x.len() >= rows * c, "layernorm: x is {}, need {}", x.len(), rows * c);
    let mut y = vec![0.0f32; rows * c];
    let mut mean = vec![0.0f32; rows];
    let mut inv = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &x[r * c..r * c + c];
        let m = row.iter().sum::<f32>() / c as f32;
        let var = row.iter().map(|v| (v - m) * (v - m)).sum::<f32>() / c as f32;
        let iv = 1.0 / (var + eps).sqrt();
        mean[r] = m;
        inv[r] = iv;
        for j in 0..c {
            y[r * c + j] = (row[j] - m) * iv * g[j] + b[j];
        }
    }
    (y, mean, inv)
}

/// `erf` via Abramowitz & Stegun 7.1.26 (`|err| < 1.5e-7`) - the same
/// approximation `crates/kernels/wgsl/gelu_erf.wgsl` uses, so host callers
/// that skip the device (a one-shot forward too small to justify a round
/// trip) stay numerically consistent with the kernel they would otherwise
/// dispatch. Before this, the identical formula existed independently in
/// `mimi`, `fastvlm` and `gelu_erf.wgsl` itself - one more copy any of those
/// could drift from unnoticed.
pub fn erf(x: f32) -> f32 {
    let s = x.signum();
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = ((((1.061_405_4 * t - 1.453_152) * t + 1.421_413_7) * t - 0.284_496_74) * t + 0.254_829_6) * t;
    s * (1.0 - poly * (-ax * ax).exp())
}

/// `GELU(approximate="tanh")`: `0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))`.
#[inline]
pub fn gelu_tanh(x: f32) -> f32 {
    // sqrt(2/pi), the shortest literal with this exact f32 value.
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)).tanh())
}

/// Exact (erf) GELU, matching `torch.nn.GELU()`'s default
/// (`approximate='none'`) / `F.gelu`'s default - as opposed to `model::block`'s
/// dispatched `gelu.wgsl`, which is the GPT-2 tanh approximation.
pub fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// `log erfc(z)` for `z >= 0`, in log space so the tail never underflows:
/// the Chebyshev-fitted `erfcc` form (fractional error below 1.2e-7). The host
/// twin of `wgsl/lib/normal.wgsl`'s `normal_log_erfc_pos`, same formula and
/// same evaluation order.
pub fn log_erfc_pos(z: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = -1.265_512_2
        + t * (1.000_023_7
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07 + t * (-1.135_204 + t * (1.488_515_9 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    t.ln() - z * z + poly
}

/// `log Phi(x)`, the log of the standard normal CDF, finite far into the
/// lower tail. Host twin of `normal_log_cdf` in `wgsl/lib/normal.wgsl`.
pub fn log_ndtr(x: f32) -> f32 {
    let z = -x * std::f32::consts::FRAC_1_SQRT_2;
    if z >= 0.0 {
        -std::f32::consts::LN_2 + log_erfc_pos(z)
    } else {
        -std::f32::consts::LN_2 + (2.0 - log_erfc_pos(-z).exp()).ln()
    }
}

/// The inverse Mills ratio `phi(x) / Phi(x)`: the derivative of
/// [`log_ndtr`]. Host twin of `normal_mills` in `wgsl/lib/normal.wgsl`.
pub fn normal_mills(x: f32) -> f32 {
    const HALF_LOG_2PI: f32 = 0.918_938_5;
    (-0.5 * x * x - HALF_LOG_2PI - log_ndtr(x)).exp()
}

/// The standard normal quantile function `Phi^-1(p)` for `p` in `(0, 1)`, in
/// f64 (Acklam's rational approximation, relative error below 1.2e-9). Host
/// preprocessing only - mapping an empirical CDF to normal scores - so there is
/// no kernel twin. Panics outside `(0, 1)`: a caller passing 0 or 1 has an
/// unclamped empirical CDF, which is its defect to fix, not one to hide here.
pub fn ndtri(p: f64) -> f64 {
    assert!(p > 0.0 && p < 1.0, "ndtri: p = {p} is outside (0, 1)");
    const A: [f64; 6] = [-3.969_683_028_665_376e1, 2.209_460_984_245_205e2, -2.759_285_104_469_687e2, 1.383_577_518_672_69e2, -3.066_479_806_614_716e1, 2.506_628_277_459_239];
    const B: [f64; 5] = [-5.447_609_879_822_406e1, 1.615_858_368_580_409e2, -1.556_989_798_598_866e2, 6.680_131_188_771_972e1, -1.328_068_155_288_572e1];
    const C: [f64; 6] = [-7.784_894_002_430_293e-3, -3.223_964_580_411_365e-1, -2.400_758_277_161_838, -2.549_732_539_343_734, 4.374_664_141_464_968, 2.938_163_982_698_783];
    const D: [f64; 4] = [7.784_695_709_041_462e-3, 3.224_671_290_700_398e-1, 2.445_134_137_142_996, 3.754_408_661_907_416];
    const P_LOW: f64 = 0.024_25;
    let tail = |q: f64| (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5]) / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0);
    if p < P_LOW {
        tail((-2.0 * p.ln()).sqrt())
    } else if p <= 1.0 - P_LOW {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        -tail((-2.0 * (1.0 - p).ln()).sqrt())
    }
}

/// SiLU / swish: `x * sigmoid(x)`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Soft cap `c * tanh(x / c)`: the reference of `kernels::SOFTCAP`. `cap` must be positive.
#[inline]
pub fn softcap(x: f32, cap: f32) -> f32 {
    cap * (x / cap).tanh()
}

/// `d/dx` of [`softcap`], `1 - tanh(x / c)^2`: the reference of `kernels::SOFTCAP_BWD`.
#[inline]
pub fn softcap_grad(x: f32, cap: f32) -> f32 {
    let t = (x / cap).tanh();
    1.0 - t * t
}

/// Gamma-free RMSNorm over `rows` rows of width `d`, `x * rsqrt(mean(x^2) + eps)`: the reference of
/// `kernels::RMSNORM_NOGAIN`.
pub fn rmsnorm_nogain_rows(x: &[f32], rows: usize, d: usize, eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), rows * d, "rmsnorm_nogain_rows: x is not rows x d");
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks_exact(d) {
        let ms = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let r = 1.0 / (ms + eps).sqrt();
        out.extend(row.iter().map(|v| v * r));
    }
    out
}

/// Per-vector L2 clip of `x * scale` (`scale: [heads, d]`, optional), `a * min(1, thr / (|a| + eps))`: the reference of
/// `kernels::L2CLIP_SCALE`. `x` is `[n_vec, d]` with vector `v` belonging to head `v % heads`. `branch` pins each
/// vector's branch (`true`: clipped, `a * thr / (|a| + eps)` even below the threshold; `false`: `a`), the kernel's
/// `pinned` mode; `None` takes the branch the comparison chooses.
pub fn l2clip_scale_rows(x: &[f32], scale: Option<&[f32]>, branch: Option<&[bool]>, heads: usize, d: usize, thr: f32, eps: f32) -> Vec<f32> {
    assert_eq!(x.len() % d, 0, "l2clip_scale_rows: x is not a whole number of vectors");
    if let Some(s) = scale {
        assert_eq!(s.len(), heads * d, "l2clip_scale_rows: scale is not heads x d");
    }
    if let Some(b) = branch {
        assert_eq!(b.len(), x.len() / d, "l2clip_scale_rows: one pinned branch per vector");
    }
    let mut out = Vec::with_capacity(x.len());
    for (v, row) in x.chunks_exact(d).enumerate() {
        let head = v % heads;
        let a: Vec<f32> = (0..d).map(|c| row[c] * scale.map_or(1.0, |s| s[head * d + c])).collect();
        let norm = a.iter().map(|t| t * t).sum::<f32>().sqrt();
        let r = thr / (norm + eps);
        let k = match branch {
            Some(b) => if b[v] { r } else { 1.0 },
            None => r.min(1.0),
        };
        out.extend(a.iter().map(|t| t * k));
    }
    out
}

/// Classifier-free guidance: `unconditional + (conditional - unconditional) *
/// scale`, element-wise. Scale 1 is the conditional branch alone, 0 the
/// unconditional one; the diffusion samplers apply it to the predicted
/// velocity or noise, the autoregressive ones to the logits.
pub fn cfg_blend(conditional: &[f32], unconditional: &[f32], scale: f32) -> Vec<f32> {
    assert_eq!(conditional.len(), unconditional.len(), "cfg_blend: the two branches differ in length");
    unconditional.iter().zip(conditional).map(|(&u, &c)| u + (c - u) * scale).collect()
}

/// Elementwise [`silu`].
pub fn silu_slice(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| silu(v)).collect()
}

/// `d/dx SiLU(x) = sigmoid(x) + x·sigmoid(x)·(1-sigmoid(x))` - matches
/// `crates/kernels/wgsl/silu_bwd_da.wgsl`'s formula exactly, for the rare
/// host-side SwiGLU backward too small to justify a device round trip.
#[inline]
pub fn dsilu(x: f32) -> f32 {
    let sig = 1.0 / (1.0 + (-x).exp());
    sig + x * sig * (1.0 - sig)
}

/// Sinusoidal timestep embedding — the one host sinusoid every diffusion model
/// in this repo uses (`zimage`, `flux1`, `flux2`, `unet`, and the phase-4c
/// ControlNet next).
///
/// ```text
/// half     = dim / 2
/// freq[k]  = max_period^(-k/(half - downscale_freq_shift))
/// out      = flip_sin_to_cos ? [cos(t·freq) ‖ sin(t·freq)]
///                            : [sin(t·freq) ‖ cos(t·freq)]
/// ```
///
/// The layout used by everything here today is `flip_sin_to_cos = true` with
/// `downscale_freq_shift = 0`, which is what
/// `flux.modules.layers.timestep_embedding` (BFL) and diffusers'
/// `Timesteps(dim, flip_sin_to_cos=True, downscale_freq_shift=0)` both do.
/// `t` is the ALREADY-SCALED time (both references pre-multiply by their
/// `time_factor`, 1000 for the FLUX family), so this function applies no
/// scaling of its own.
///
/// The two knobs are diffusers' `get_timestep_embedding` parameters and they
/// are here — rather than in a per-model copy — because they are the whole
/// reason a second copy was written:
///
/// * `flip_sin_to_cos` chooses the half order: `true` is `[cos ‖ sin]`,
///   `false` is `[sin ‖ cos]`. Not cosmetic: a UNet
///   whose `time_embedding` weights were trained against `[cos ‖ sin]` sees a
///   systematic error on **every** timestep and produces plausible-looking
///   noise rather than an obvious failure.
/// * `downscale_freq_shift` sits in the **denominator** (`half - shift`), so it
///   moves every frequency, not one. 0 for SDXL and the FLUX family, 1 for the
///   original DDPM.
///
/// The angle is accumulated in `f64` and rounded once, as the references do.
/// `dim` must be even (diffusers zero-pads an odd `dim`; this asserts rather
/// than silently dropping the pad).
///
/// A wrong value for either knob does not crash and does not even look wrong
/// at a glance: every downstream conditioning vector is still a smooth,
/// plausible-looking number, just built from the wrong half-order or the
/// wrong frequencies, so the model still runs and still produces AN image or
/// AN output - usually a visibly worse one, but at small test scales the
/// error can be too small to trip a `cosine >= 0.99`-style parity gate at
/// all. Every caller in this repo today passes `flip_sin_to_cos = true`, but
/// that is a fact about those models, not a default to inherit: when wiring
/// up a new one, read ITS OWN timestep-embedding reference implementation
/// and match its actual half-order and frequency-shift convention - do not
/// copy whatever value a sibling model happens to pass here.
pub fn timestep_embedding(
    t: f32,
    dim: usize,
    flip_sin_to_cos: bool,
    downscale_freq_shift: f64,
    max_period: f64,
) -> Vec<f32> {
    assert!(dim.is_multiple_of(2), "timestep_embedding: dim {dim} must be even");
    let half = dim / 2;
    let denom = half as f64 - downscale_freq_shift;
    let mut e = vec![0.0f32; dim];
    let (cos_at, sin_at) = if flip_sin_to_cos { (0, half) } else { (half, 0) };
    for k in 0..half {
        let freq = (-(max_period.ln()) * k as f64 / denom).exp();
        let arg = t as f64 * freq;
        e[cos_at + k] = arg.cos() as f32;
        e[sin_at + k] = arg.sin() as f32;
    }
    e
}

/// NeoX **half-split** rotary embedding, in place.
///
/// `buf` is `rows × heads × head_dim`; row `r` is rotated at absolute position
/// `pos0 + r`. The half-split pairs element `j` with `j + hd/2` (as opposed to
/// the interleaved layout that pairs `2j` with `2j+1`) — matching
/// `crates/kernels/wgsl/rope_neox.wgsl`.
pub fn rope_neox(buf: &mut [f32], rows: usize, heads: usize, hd: usize, pos0: usize, theta: f32) {
    assert!(hd.is_multiple_of(2), "rope: head_dim {hd} must be even");
    assert!(buf.len() >= rows * heads * hd, "rope: buffer too small");
    let half = hd / 2;
    for r in 0..rows {
        let pos = (pos0 + r) as f32;
        for h in 0..heads {
            let base = (r * heads + h) * hd;
            for j in 0..half {
                let angle = pos * theta.powf(-(2.0 * j as f32) / hd as f32);
                let (s, c) = angle.sin_cos();
                let a = buf[base + j];
                let b = buf[base + j + half];
                buf[base + j] = a * c - b * s;
                buf[base + j + half] = b * c + a * s;
            }
        }
    }
}

/// One row's worth of [`rope_neox`] at a single absolute position — the decode
/// step's `m=1` case.
pub fn rope_neox_row(buf: &mut [f32], heads: usize, hd: usize, pos: usize, theta: f32) {
    rope_neox(buf, 1, heads, hd, pos, theta);
}

/// The reference of `kernels::ROPE2D_PARTIAL` (`rope2d_partial.wgsl`) with one table row per buffer row: rotate the
/// first `2 * half` channels of each of the `heads` `head_dim`-wide heads of every row of `buf` (`[rows, heads,
/// head_dim]`), pairing channel `d` with `d + half` (`rotate_half`), row `r` by `cos`/`sin` row `r` (`[rows, half]`).
/// The channels past `2 * half` pass through.
pub fn rope2d_partial_rows(buf: &mut [f32], rows: usize, heads: usize, head_dim: usize, half: usize, cos: &[f32], sin: &[f32]) {
    assert!(2 * half <= head_dim, "rope2d_partial: rotary width {} exceeds head_dim {head_dim}", 2 * half);
    assert!(buf.len() >= rows * heads * head_dim, "rope2d_partial: buffer too small");
    assert!(cos.len() >= rows * half && sin.len() >= rows * half, "rope2d_partial: one table row per buffer row");
    for r in 0..rows {
        for h in 0..heads {
            let base = (r * heads + h) * head_dim;
            for d in 0..half {
                let (c, s) = (cos[r * half + d], sin[r * half + d]);
                let (x1, x2) = (buf[base + d], buf[base + d + half]);
                buf[base + d] = x1 * c - x2 * s;
                buf[base + d + half] = x2 * c + x1 * s;
            }
        }
    }
}

/// The reference of `kernels::ROPE2D_PAIRS`: rotate the adjacent channel pairs `(2d, 2d + 1)` of every head of the
/// `[rows, row_stride]` buffer's region starting at column `off`, with the per-pair angle `cos`/`sin` of table row
/// `row % tmod` (`[tmod, half]`). `sign` is `1.0` forward and `-1.0` for the exact inverse rotation.
#[allow(clippy::too_many_arguments)]
pub fn rope_pairs_rows(buf: &mut [f32], rows: usize, heads: usize, half: usize, row_stride: usize, off: usize, cos: &[f32], sin: &[f32], tmod: usize, sign: f32) {
    for row in 0..rows {
        for h in 0..heads {
            for d in 0..half {
                let t = (row % tmod) * half + d;
                let (c, s) = (cos[t], sin[t] * sign);
                let base = row * row_stride + off + h * 2 * half + 2 * d;
                let (x1, x2) = (buf[base], buf[base + 1]);
                buf[base] = x1 * c - x2 * s;
                buf[base + 1] = x2 * c + x1 * s;
            }
        }
    }
}

/// The reference of `kernels::ROWS_GATHER_WEIGHTED`: `out[r] = sum_t weight[r, t] * table[idx[r, t]]` over `taps` taps
/// per output row, rows of `width` floats, summed in tap order.
pub fn gather_weighted_rows(idx: &[u32], weight: &[f32], taps: usize, table: &[f32], width: usize) -> Vec<f32> {
    let rows = idx.len() / taps;
    let mut out = vec![0f32; rows * width];
    for r in 0..rows {
        for c in 0..width {
            let mut acc = 0f32;
            for t in 0..taps {
                acc += weight[r * taps + t] * table[idx[r * taps + t] as usize * width + c];
            }
            out[r * width + c] = acc;
        }
    }
    out
}

/// The lowest `m` functions of the real orthonormal Fourier basis of `R^d`,
/// as the `[d, m]` row-major synthesis matrix `S` (`S[j, i] = phi_i(j)`).
///
/// Frequency order: `phi_0 = 1/sqrt(d)`, then for `k = 1 .. d/2-1` the pair
/// `phi_{2k-1}(j) = sqrt(2/d) cos(2 pi k j/d)`, `phi_{2k}(j) = sqrt(2/d)
/// sin(2 pi k j/d)`, and last the Nyquist `phi_{d-1}(j) = (-1)^j/sqrt(d)`.
/// The columns are orthonormal (`SᵀS = I_m`), so `x = S z` and `z = Sᵀ x`
/// are each other's adjoints. Read as a `matmul.wgsl` weight (`[out, in]`),
/// `S` maps `m` coefficients to `d` samples and its transpose maps back;
/// `rdft_synth.wgsl`/`rdft_analysis.wgsl` compute the same products by FFT.
/// Evaluated in f64; `d` must be even and `m <= d`.
pub fn real_fourier_basis(d: usize, m: usize) -> Vec<f32> {
    assert!(d >= 2 && d.is_multiple_of(2), "real_fourier_basis: d = {d} must be even and at least 2");
    assert!(m >= 1 && m <= d, "real_fourier_basis: m = {m} must be in 1..=d ({d})");
    let df = d as f64;
    let (dc, pair) = (1.0 / df.sqrt(), (2.0 / df).sqrt());
    let mut s = vec![0.0f32; d * m];
    for j in 0..d {
        for i in 0..m {
            let v = if i == 0 {
                dc
            } else if i == d - 1 {
                if j % 2 == 0 { dc } else { -dc }
            } else {
                let k = i.div_ceil(2) as f64;
                let theta = 2.0 * std::f64::consts::PI * k * j as f64 / df;
                if i % 2 == 1 { pair * theta.cos() } else { pair * theta.sin() }
            };
            s[j * m + i] = v as f32;
        }
    }
    s
}

/// `out[o] = Σ_k w[o*inn + k] * x[k]` — `y = x·Wᵀ` with `W: [out, inn]`
/// row-major, matching `matmul.wgsl`'s weight layout at `m = 1`.
pub fn matvec(w: &[f32], x: &[f32], out: usize, inn: usize) -> Vec<f32> {
    assert!(w.len() >= out * inn, "matvec: w is {}, need {}", w.len(), out * inn);
    assert!(x.len() >= inn, "matvec: x is {}, need {inn}", x.len());
    // Native: the AVX2+FMA `matmul_abt` kernel — `y[o] = W[o]·x` mapped as
    // C[out,1] = A[out,inn]·B[1,inn]ᵀ, so it parallelises over `out` rows (rayon)
    // AND vectorises each dot (8-wide FMA). Strictly beats both the scalar loop
    // and the rayon-scalar `matvec_par`. fp reassociation vs the scalar order is
    // within the models' cosine gates.
    let mut y = vec![0f32; out];
    backend_cpu::fast_ops::matmul_abt(w, &x[..inn], &mut y, out, inn, 1);
    y
}

/// [`matvec`] — since [`matvec`] is now the AVX2+FMA `matmul_abt` (rayon over
/// output rows + vectorised dots), this is an alias kept for call-site clarity at
/// the big LM-head shape (one hidden row against a `[vocab, d]` table), which a
/// scalar single core turned into hundreds of ms per token (measured: 277
/// ms/token in the caption decode).
pub fn matvec_par(w: &[f32], x: &[f32], out: usize, inn: usize) -> Vec<f32> {
    matvec(w, x, out, inn)
}

/// Split a fused `[rows, a + b]` row-major weight into its two column blocks:
/// `[rows, a]` and `[rows, b]`.
///
/// The shape a checkpoint stores as one matrix but the graph consumes as two
/// independent linears - FLUX's `linear2`, whose output is
/// `wo_a @ attn ⧺ wo_b @ mlp`, is the motivating case, and both flux1 and
/// flux2 had their own serial copy of this loop.
///
/// Row-parallel through `backend_cpu::par`, the workspace's only rayon seam.
/// This is **pure data movement** - no arithmetic, so no reassociation - and
/// row `r` of each output reads only row `r` of the input and writes only its
/// own span, which makes the split a scheduling change and the result
/// bit-identical to the serial `extend_from_slice` loop it replaces. That is
/// worth stating because it is not a micro-optimisation: on a real 9B
/// checkpoint this moves several GB per model build, once per process start,
/// and the serial form was the single largest term in that build.
pub fn split_cols(w: &[f32], rows: usize, a: usize, b: usize) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(w.len(), rows * (a + b), "split_cols: len {} != rows*(a+b) {}", w.len(), rows * (a + b));
    let (mut left, mut right) = (vec![0f32; rows * a], vec![0f32; rows * b]);
    let stride = a + b;
    backend_cpu::par::rows_mut(&mut left, a.max(1), |r, dst| dst.copy_from_slice(&w[r * stride..r * stride + a]));
    backend_cpu::par::rows_mut(&mut right, b.max(1), |r, dst| dst.copy_from_slice(&w[r * stride + a..(r + 1) * stride]));
    (left, right)
}

/// A row-batched [`matvec`]: `out[r] = x[r]·Wᵀ` for every row of `x`
/// (`[rows, inn] -> [rows, out]`), `W: [out, inn]` row-major.
///
/// This is ONE `matmul_abt` call, not `rows` of them, and that is a bandwidth
/// decision rather than a stylistic one: at these shapes `W` is orders of
/// magnitude larger than either operand row, so a per-row loop re-streams the
/// whole matrix from DRAM `rows` times, while the batched call walks each `W`
/// row once and dots it against every input row while it is still in cache.
/// Memory-bound decode shapes (`out`/`inn` in the thousands, `rows` a small
/// batch) get most of a `rows`-fold reduction in DRAM traffic out of it.
///
/// It is also **bit-identical** to the per-row loop, which is what makes it a
/// safe drop-in under `assert_eq!`-grade gates: `matmul_abt` gives each output
/// its own accumulator and reduces `k` in the same order (8-wide FMA lanes,
/// `hsum`, then the scalar tail) no matter how many columns it blocks
/// together, so `c[o, r]` does not depend on `rows`.
pub fn linear_rows(x: &[f32], w: &[f32], rows: usize, inn: usize, out: usize) -> Vec<f32> {
    assert!(w.len() >= out * inn, "linear_rows: w is {}, need {}", w.len(), out * inn);
    assert!(x.len() >= rows * inn, "linear_rows: x is {}, need {}", x.len(), rows * inn);
    if rows == 0 || out == 0 {
        return Vec::new();
    }
    // `matmul_abt` emits `[out, rows]` (one column per input row); the
    // callers all want `[rows, out]`, so transpose the small result.
    let mut c = vec![0f32; out * rows];
    backend_cpu::fast_ops::matmul_abt(w, &x[..rows * inn], &mut c, out, inn, rows);
    let mut y = vec![0f32; rows * out];
    for o in 0..out {
        for r in 0..rows {
            y[r * out + o] = c[o * rows + r];
        }
    }
    y
}

/// [`linear_rows`] backward: `dx = dy @ w` (`[rows, inn]`), `dw += dyᵀ @ x`
/// (`[out, inn]`, accumulated into a fresh zero-initialised buffer - callers
/// summing several linears into one weight's gradient add the results).
pub fn linear_rows_bwd(x: &[f32], w: &[f32], dy: &[f32], rows: usize, inn: usize, out: usize) -> (Vec<f32>, Vec<f32>) {
    let mut dx = vec![0.0f32; rows * inn];
    let mut dw = vec![0.0f32; out * inn];
    for r in 0..rows {
        for o in 0..out {
            let dyv = dy[r * out + o];
            if dyv == 0.0 {
                continue;
            }
            for i in 0..inn {
                dx[r * inn + i] += dyv * w[o * inn + i];
                dw[o * inn + i] += dyv * x[r * inn + i];
            }
        }
    }
    (dx, dw)
}

/// L2-normalise a vector: `v / ‖v‖`.
///
/// The operation every embedding model's consumer performs before a cosine
/// comparison (ArcFace and ECAPA both emit un-normalised vectors). Host math by
/// the `AGENTS.md` rule — one vector of a few hundred values, once per item —
/// and therefore here rather than in a model crate.
///
/// A zero vector comes back unchanged rather than as NaN; the floor is applied
/// to the norm, not to the values.
pub fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let n = v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
    if n <= 0.0 {
        return v.to_vec();
    }
    v.iter().map(|x| (*x as f64 / n) as f32).collect()
}

/// Cosine similarity of two equal-length vectors, accumulated in f64.
///
/// f64 accumulation is not decoration: a 512-d ArcFace embedding is gated at
/// seven digits of cosine against a numpy reference, and an f32 dot product
/// loses the last two of them to summation order alone.
///
/// Panics on a length mismatch — a silent 0.0 there would read as "different
/// identity" rather than "you passed the wrong tensor".
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "cosine: length mismatch ({} vs {})", a.len(), b.len());
    let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        d += *x as f64 * *y as f64;
        na += *x as f64 * *x as f64;
        nb += *y as f64 * *y as f64;
    }
    let den = na.sqrt() * nb.sqrt();
    if den <= 0.0 {
        return 0.0;
    }
    (d / den) as f32
}

/// Numerically-stable softmax over a slice, in place.
pub fn softmax(x: &mut [f32]) {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !m.is_finite() {
        return;
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    if sum > 0.0 {
        for v in x.iter_mut() {
            *v /= sum;
        }
    }
}

/// Index of the largest value in `row`, ties broken toward the LOWEST index -
/// the convention every argmax reduction in this tree uses (the
/// `argmax_part`/`argmax_final` pair states it in its own header), so a host
/// readout of a model's pick and the device's agree on a near tie.
///
/// A NaN is the least likely value wherever it sits: it never beats a real one (`-inf` included), and an all-NaN
/// row answers index 0. Panics on an empty row: there is no index to return.
pub fn argmax_row(row: &[f32]) -> u32 {
    assert!(!row.is_empty(), "hostmath::argmax_row: empty row");
    let mut best: Option<usize> = None;
    for (i, &v) in row.iter().enumerate() {
        if !v.is_nan() && best.is_none_or(|b| v > row[b]) {
            best = Some(i);
        }
    }
    best.unwrap_or(0) as u32
}

/// The E4M3 value nearest `y` (`0 <= y <= 448`), ties to even: `act_qdq_nvfp4_mxfp8.wgsl`'s encoder and decoder.
fn e4m3_round(y: f32) -> f32 {
    let m = if y < 0.015625 {
        (y * 512.0).round_ties_even() as u32
    } else {
        let bits = y.to_bits();
        ((bits + 0x7FFFF + ((bits >> 20) & 1)) >> 20).wrapping_sub(960).min(126)
    };
    if m < 8 { m as f32 / 512.0 } else { f32::from_bits((((m >> 3) + 120) << 23) | ((m & 7) << 20)) }
}

/// `|v|` rounded to E2M1 (nearest, ties to even, saturating at 6).
fn e2m1_magnitude(a: f32) -> f32 {
    match a {
        a if a <= 0.25 => 0.0,
        a if a < 0.75 => 0.5,
        a if a <= 1.25 => 1.0,
        a if a < 1.75 => 1.5,
        a if a <= 2.5 => 2.0,
        a if a < 3.5 => 3.0,
        a if a <= 5.0 => 4.0,
        _ => 6.0,
    }
}

/// Activation rows (`[rows, k]`, `k` a multiple of 16) round-tripped through NVFP4 with a per-token amax and the
/// "four over six" block scale chosen by mean absolute error (`fouroversix_mae`), the declared activation numerics of
/// a W4A4 product. The reference of `act_qdq_nvfp4_mxfp8.wgsl` (scheme 0), bit for bit; the arithmetic is the vendor
/// runtime's quantizer:
/// - per row, `amax = max |x|`, `enc = 1536 / amax`, `dec = 1 / enc`, `outer = amax * (1/1536)` (1536 = 6 * 256: the
///   six-based block scale tops out at 256 so its four-based twin (6/4 of it) still fits E4M3's 448); a row whose amax is
///   below 2^-100 is all zero;
/// - per 16-block with `bmax = max |x|`: `s6 = e4m3(min(bmax * (enc * (1/6)), 448))`, `s4 = e4m3(min(bmax * (enc *
///   0.25), 448))`; each candidate reconstructs `(e2m1(x * (1 / (s * dec))) * s) * outer` (zero for a zero scale), its
///   error is the pairwise-tree sum of `|recon - x|`, and the four-based one is kept only when strictly better.
pub fn nvfp4_four_over_six_qdq(x: &[f32], k: usize) -> Vec<f32> {
    assert!(k.is_multiple_of(16) && x.len().is_multiple_of(k), "nvfp4_four_over_six_qdq: rows of a multiple of 16");
    let recon = |xv: f32, s: f32, inv: f32, outer: f32| {
        if s == 0.0 {
            return 0.0;
        }
        let v = xv * inv;
        let m = (e2m1_magnitude(v.abs()) * s) * outer;
        if v < 0.0 { -m } else { m }
    };
    let inverse = |s: f32, dec: f32| if s == 0.0 { 0.0 } else { 1.0 / (s * dec) };
    let error = |blk: &[f32], s: f32, inv: f32, outer: f32| {
        let mut e: Vec<f32> = blk.iter().map(|&xv| (recon(xv, s, inv, outer) - xv).abs()).collect();
        while e.len() > 1 {
            e = e.chunks(2).map(|p| p[0] + p[1]).collect();
        }
        e[0]
    };
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(k) {
        let amax = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        if amax < TINY_AMAX {
            out.extend(std::iter::repeat_n(0.0, k));
            continue;
        }
        let enc = 1536.0 / amax;
        let dec = 1.0 / enc;
        let outer = amax * (1.0 / 1536.0);
        let (enc6, enc4) = (enc * (1.0 / 6.0), enc * 0.25);
        for blk in row.chunks(16) {
            let bmax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let (s6, s4) = (e4m3_round((bmax * enc6).min(448.0)), e4m3_round((bmax * enc4).min(448.0)));
            let (inv6, inv4) = (inverse(s6, dec), inverse(s4, dec));
            let (s, inv) = if error(blk, s4, inv4, outer) < error(blk, s6, inv6, outer) { (s4, inv4) } else { (s6, inv6) };
            out.extend(blk.iter().map(|&xv| recon(xv, s, inv, outer)));
        }
    }
    out
}

/// Below this a row's amax quantizes it to zero (2^-100; an all-zero row in practice).
const TINY_AMAX: f32 = 7.888609e-31;

/// Activation rows (`[rows, k]`, `k` a multiple of 32) round-tripped through MXFP8: per 32-block, `raw = bmax *
/// (1/448)` rounded UP to a power of two is the scale (read off raw's bits, so the block maximum never saturates), and
/// each value is `e4m3(clamp(x / scale, ±448)) * scale` (nearest, ties to even). A block whose `raw` is not a normal
/// float is all zero. The reference of `act_qdq_nvfp4_mxfp8.wgsl` (scheme 1), bit for bit.
pub fn mxfp8_qdq(x: &[f32], k: usize) -> Vec<f32> {
    mxfp8_qdq_floored(x, k, 0.0)
}

/// [`mxfp8_qdq`] with the block amax raised to at least `amax_floor` before the scale is taken, so no block is ever
/// all zero when the floor is positive: `bmax = max(max |x|, amax_floor)`. DeepSeek V4's `act_quant` (`kernel.py`,
/// `amax.clamp_min(1e-4)`, UE8M0 scale) is this with a floor of `1e-4`; a floor of 0 is [`mxfp8_qdq`]. The reference
/// of `act_qdq_nvfp4_mxfp8.wgsl` scheme 1 with its floor parameter, bit for bit.
pub fn mxfp8_qdq_floored(x: &[f32], k: usize, amax_floor: f32) -> Vec<f32> {
    assert!(k.is_multiple_of(32) && x.len().is_multiple_of(k), "mxfp8_qdq: rows of a multiple of 32");
    let mut out = Vec::with_capacity(x.len());
    for blk in x.chunks(32) {
        let bmax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(amax_floor);
        let raw = bmax * (1.0 / 448.0);
        if raw < f32::MIN_POSITIVE {
            out.extend(std::iter::repeat_n(0.0, 32));
            continue;
        }
        let (scale, inverse) = pow2_ceil_scale(raw, 253);
        out.extend(blk.iter().map(|&xv| {
            let v = xv * inverse;
            let m = e4m3_round(v.abs().min(448.0)) * scale;
            if v < 0.0 { -m } else { m }
        }));
    }
    out
}

/// `(2^ceil(log2 raw), 2^-ceil(log2 raw))` for a normal positive `raw`, read off its bits (exponent, plus one when any
/// mantissa bit is set: `kernel.py`'s `fast_round_scale`), with the biased exponent capped at `max_e`.
fn pow2_ceil_scale(raw: f32, max_e: u32) -> (f32, f32) {
    let e = (((raw.to_bits() + 0x7FFFFF) & 0x7F800000) >> 23).min(max_e);
    (f32::from_bits(e << 23), f32::from_bits((254 - e) << 23))
}

/// Activation rows (`[rows, k]`, `k` a multiple of 32) fake-quantized to E2M1 with a UE8M0 (power-of-two) scale per
/// 32-block, DeepSeek V4's indexer q/k quantizer (`kernel.py` `fp4_quant_kernel`, E8M0 branch): `amax = max(max |x|,
/// 6 * 2^-126)`, `s = 2^ceil(log2(amax * f32(1/6)))`, `y = e2m1(clamp(x / s, ±6)) * s` (nearest, ties to even). The
/// reference of `act_qdq_nvfp4_mxfp8.wgsl` scheme 2, bit for bit.
pub fn fp4_ue8m0_qdq(x: &[f32], k: usize) -> Vec<f32> {
    assert!(k.is_multiple_of(32) && x.len().is_multiple_of(k), "fp4_ue8m0_qdq: rows of a multiple of 32");
    let mut out = Vec::with_capacity(x.len());
    for blk in x.chunks(32) {
        let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(FP4_UE8M0_AMAX_FLOOR);
        let (scale, inverse) = pow2_ceil_scale(amax * (1.0 / 6.0), 254);
        out.extend(blk.iter().map(|&xv| e2m1_signed((xv * inverse).clamp(-6.0, 6.0)) * scale));
    }
    out
}

/// Activation rows (`[rows, k]`, `k` a multiple of 16) fake-quantized to E2M1 with an E4M3 scale per 16-block,
/// DeepSeek V4's compressed-KV quantizer (`kernel.py` `fp4_quant_kernel`, FP8 branch): `amax = max(max |x|, 6 *
/// 2^-9)`, `s = e4m3(amax / 6)` rounded to NEAREST (so `s` can land below `amax / 6`, and the block maximum then
/// clips at `±6 * s`), `y = e2m1(clamp(x / s, ±6)) * s` with a true division. The reference of
/// `act_qdq_nvfp4_mxfp8.wgsl` scheme 3, bit for bit.
pub fn fp4_e4m3_qdq(x: &[f32], k: usize) -> Vec<f32> {
    assert!(k.is_multiple_of(16) && x.len().is_multiple_of(k), "fp4_e4m3_qdq: rows of a multiple of 16");
    let mut out = Vec::with_capacity(x.len());
    for blk in x.chunks(16) {
        let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(FP4_E4M3_AMAX_FLOOR);
        let s = e4m3_round((amax / 6.0).min(448.0));
        out.extend(blk.iter().map(|&xv| e2m1_signed((xv / s).clamp(-6.0, 6.0)) * s));
    }
    out
}

/// The amax floor of [`fp4_ue8m0_qdq`]: `6 * 2^-126`, so the scale stays a normal power of two.
const FP4_UE8M0_AMAX_FLOOR: f32 = 6.0 * f32::MIN_POSITIVE;
/// The amax floor of [`fp4_e4m3_qdq`]: `6 * 2^-9`, so an all-zero block keeps E4M3's smallest subnormal scale.
const FP4_E4M3_AMAX_FLOOR: f32 = 6.0 / 512.0;

/// `v` (already within `±6`) rounded to E2M1, sign kept (`-0` for a small negative, as `copysign` gives).
fn e2m1_signed(v: f32) -> f32 {
    let m = e2m1_magnitude(v.abs());
    if v.is_sign_negative() { -m } else { m }
}

/// The reference of `kernels::ROPE_PAIRS_AT`: rotate the adjacent channel pairs `(2d, 2d + 1)`, `d < half`, of the
/// channel window starting at column `off` of every head of every row of `buf` (`[rows, row_stride]`, heads
/// `head_stride` apart), by the angle of table row `pos[row]` (`cos`/`sin` are `[positions, half]`). `sign` is `1.0`
/// forward and `-1.0` for the exact inverse rotation (the conjugate, `e^{-i t f}`):
/// `y1 = x1 cos - sign x2 sin`, `y2 = x2 cos + sign x1 sin` with `x1 = x[2d]`, `x2 = x[2d + 1]`.
#[allow(clippy::too_many_arguments)]
pub fn rope_pairs_at_rows(buf: &mut [f32], pos: &[u32], heads: usize, head_stride: usize, row_stride: usize, off: usize, half: usize, cos: &[f32], sin: &[f32], sign: f32) {
    for (row, &p) in pos.iter().enumerate() {
        for h in 0..heads {
            for d in 0..half {
                let t = p as usize * half + d;
                let (c, s) = (cos[t], sin[t] * sign);
                let base = row * row_stride + h * head_stride + off + 2 * d;
                let (x1, x2) = (buf[base], buf[base + 1]);
                buf[base] = x1 * c - x2 * s;
                buf[base + 1] = x2 * c + x1 * s;
            }
        }
    }
}

#[cfg(test)]
mod act_qdq_tests {
    use super::*;

    /// Spec: a block whose values sit between E2M1's 4 and 6 is better served scaled to 4 (the four-based grid has
    /// 4.5 at this scale, the six-based one jumps from 4 to 6), and the rule takes it only when its absolute error is
    /// strictly smaller; the per-token amax makes the row maximum exact.
    #[test]
    fn four_over_six_takes_the_four_based_scale_only_where_it_is_more_accurate() {
        let mut row = vec![0.0f32; 32];
        row[0] = 6.0;
        row[1] = 5.0; // six-based: 4 (error 1); four-based: 4.5 (error 0.5)
        row[16] = 6.0;
        row[17] = -1.0; // six-based: exact; four-based: 0.75 (error 0.25)
        let got = nvfp4_four_over_six_qdq(&row, 32);
        assert_eq!(&got[..2], &[6.0, 4.5]);
        assert_eq!(&got[16..18], &[6.0, -1.0]);
        assert!(got[2..16].iter().chain(&got[18..]).all(|&v| v == 0.0));
        let scaled: Vec<f32> = row.iter().map(|v| v * 0.125).collect();
        assert_eq!(nvfp4_four_over_six_qdq(&scaled, 32), got.iter().map(|v| v * 0.125).collect::<Vec<_>>(), "a power-of-two rescale of a token commutes");
        assert!(nvfp4_four_over_six_qdq(&[0.0; 16], 16).iter().all(|&v| v == 0.0));
    }

    /// Spec: the MXFP8 scale is the block's `amax / 448` rounded up to a power of two, so the block maximum is
    /// represented without saturating, and the other values round to the nearest E4M3 step at that scale.
    #[test]
    fn mxfp8_rounds_the_scale_up_to_a_power_of_two_and_values_to_nearest_e4m3() {
        let mut blk = vec![0.0f32; 32];
        blk[0] = 1.0; // scale 2^-8: 256 exactly
        blk[1] = 0.29; // 74.24 -> 72 -> 0.28125
        blk[2] = -0.9; // 230.4 -> 224 -> -0.875
        let got = mxfp8_qdq(&blk, 32);
        assert_eq!(&got[..3], &[1.0, 0.28125, -0.875]);
        assert!(mxfp8_qdq(&[1e-40; 32], 32).iter().all(|&v| v == 0.0));
    }
}

#[cfg(test)]
mod embed_tests {
    use super::*;

    #[test]
    fn argmax_row_picks_the_largest_and_breaks_ties_to_the_lowest_index() {
        assert_eq!(argmax_row(&[0.5, 3.0, -1.0, 2.0]), 1);
        // A device reduction breaks a tie to the lowest index; so does this.
        assert_eq!(argmax_row(&[1.0, 4.0, 4.0, 0.0]), 1);
        assert_eq!(argmax_row(&[-3.0]), 0);
    }

    /// A NaN logit is the least likely token wherever it sits: it never wins over a real value, and a row of NaN
    /// answers an in-bounds index (the first) instead of panicking.
    #[test]
    fn argmax_row_treats_nan_as_least_likely() {
        assert_eq!(argmax_row(&[f32::NAN, 1.0, 5.0, 2.0]), 2, "a NaN first never sticks as the answer");
        assert_eq!(argmax_row(&[1.0, 5.0, f32::NAN, 2.0]), 1);
        assert_eq!(argmax_row(&[f32::NAN, f32::NEG_INFINITY, -1.0]), 2);
        assert_eq!(argmax_row(&[f32::NAN, f32::NEG_INFINITY]), 1, "-inf still beats NaN");
        assert_eq!(argmax_row(&[f32::NAN, f32::NAN]), 0);
    }


    #[test]
    fn l2_normalize_gives_a_unit_vector_and_leaves_zero_alone() {
        let v = l2_normalize(&[3.0, 4.0]);
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6, "{v:?}");
        assert_eq!(l2_normalize(&[0.0, 0.0]), vec![0.0, 0.0]);
    }

    #[test]
    fn cosine_is_direction_only_and_zero_safe() {
        let a = [1.0f32, 2.0, 3.0];
        let b: Vec<f32> = a.iter().map(|x| x * 7.5).collect();
        assert!((cosine(&a, &b) - 1.0).abs() < 1e-6);
        let neg: Vec<f32> = a.iter().map(|x| -x).collect();
        assert!((cosine(&a, &neg) + 1.0).abs() < 1e-6);
        assert!((cosine(&[1.0, 0.0], &[0.0, 1.0])).abs() < 1e-6);
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 2.0]), 0.0);
    }

    #[test]
    #[should_panic(expected = "length mismatch")]
    fn cosine_refuses_mismatched_lengths() {
        cosine(&[1.0, 2.0], &[1.0]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use data::rng::Lcg;

    #[test]
    fn cfg_blend_interpolates_from_the_unconditional_to_the_conditional_branch() {
        let (cond, uncond) = ([1.0f32, -2.0, 3.0], [0.5f32, 0.5, 0.5]);
        assert_eq!(cfg_blend(&cond, &uncond, 1.0), cond);
        assert_eq!(cfg_blend(&cond, &uncond, 0.0), uncond);
        assert_eq!(cfg_blend(&cond, &uncond, 3.0), [2.0, -7.0, 8.0], "guidance extrapolates past the conditional branch");
    }

    /// The basis is orthonormal for every retained width, including the full
    /// basis with its Nyquist column, and its columns are the documented
    /// frequencies in the documented order.
    #[test]
    fn real_fourier_basis_is_orthonormal_and_frequency_ordered() {
        for (d, m) in [(2usize, 2usize), (8, 8), (16, 5), (64, 64), (64, 17), (512, 256)] {
            let s = real_fourier_basis(d, m);
            for a in 0..m {
                for b in 0..m {
                    let dot: f64 = (0..d).map(|j| s[j * m + a] as f64 * s[j * m + b] as f64).sum();
                    let want = if a == b { 1.0 } else { 0.0 };
                    assert!((dot - want).abs() < 1e-5, "d={d} m={m}: <phi_{a}, phi_{b}> = {dot}");
                }
            }
        }
        let (d, m) = (16usize, 16usize);
        let s = real_fourier_basis(d, m);
        let (dc, pair) = (1.0 / (d as f64).sqrt(), (2.0 / d as f64).sqrt());
        for j in 0..d {
            let theta = 2.0 * std::f64::consts::PI * 3.0 * j as f64 / d as f64;
            assert!((s[j * m] as f64 - dc).abs() < 1e-6, "phi_0 is constant");
            assert!((s[j * m + 5] as f64 - pair * theta.cos()).abs() < 1e-6, "phi_5 is cos(3)");
            assert!((s[j * m + 6] as f64 - pair * theta.sin()).abs() < 1e-6, "phi_6 is sin(3)");
            let nyq = if j % 2 == 0 { dc } else { -dc };
            assert!((s[j * m + d - 1] as f64 - nyq).abs() < 1e-6, "phi_(d-1) is the Nyquist alternation");
        }
    }

    /// The point of this module: the host result must equal what the WGSL
    /// kernel computes. Run through the CPU backend so the check is
    /// deterministic and needs no GPU.
    #[test]
    fn rmsnorm_matches_the_wgsl_kernel() {
        let (rows, d, eps) = (5usize, 64usize, 1e-6f32);
        let mut r = Lcg::new(data::rng::random_seed());
        let x: Vec<f32> = (0..rows * d).map(|_| r.signed()).collect();
        let g: Vec<f32> = (0..d).map(|_| r.signed() * 0.5 + 1.0).collect();

        let gpu = gpu_core::Gpu::new_cpu(&[("rmsnorm", kernels::RMSNORM)]);
        let xb = gpu.storage_init("x", &x);
        let gb = gpu.storage_init("g", &g);
        let ob = gpu.storage(rows as u64 * d as u64);
        let step = gpu.step(0, &[&xb, &gb, &ob], &[d as u32, rows as u32, gpu_core::f(eps)], rows as u32);
        gpu.submit(&[], &[step]);
        let want = gpu.read(&ob, rows * d);

        let got = rmsnorm_rows(&x, &g, rows, d, eps);
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!((a - b).abs() < 1e-5, "element {i}: host {a} vs wgsl {b}");
        }
    }

    /// `log Phi` against values computed in arbitrary precision (mpmath,
    /// `log(ncdf(x))`), deep in the lower tail where `ln(Phi(x))` in plain f32
    /// would be `-inf`, at zero, and in the upper tail where `Phi -> 1`.
    #[test]
    fn log_ndtr_is_accurate_from_the_far_tail_to_the_upper_half() {
        let cases: [(f32, f64); 6] = [
            (-30.0, -454.321_243_956_343_2),
            (-10.0, -53.231_285_150_512_47),
            (-5.0, -15.064_998_393_988_725),
            (0.0, -std::f64::consts::LN_2),
            (2.0, -0.023_012_909_328_963_488),
            (6.0, -9.865_876_455_243_757e-10),
        ];
        for (x, want) in cases {
            let got = log_ndtr(x) as f64;
            // Relative in the tail; absolute near zero, where an f32 CDF close
            // to one cannot resolve its distance from one below ~1e-7.
            let tol = (1e-6 * want.abs()).max(1e-7);
            assert!((got - want).abs() <= tol, "log_ndtr({x}) = {got}, want {want}");
        }
        // The Mills ratio is the derivative of log Phi: a central difference agrees.
        for x in [-8.0f32, -2.0, 0.0, 1.5] {
            let h = 1e-2f32;
            let fd = (log_ndtr(x + h) - log_ndtr(x - h)) / (2.0 * h);
            assert!((normal_mills(x) - fd).abs() < 2e-3 * normal_mills(x).max(1.0), "mills({x})");
        }
    }

    /// The normal quantile against arbitrary-precision values (mpmath,
    /// `sqrt(2) * erfinv(2p - 1)`), in both tails and the centre.
    #[test]
    fn ndtri_matches_arbitrary_precision_quantiles() {
        let cases = [
            (1e-6, -4.753_424_308_822_899),
            (0.001, -3.090_232_306_167_813_5),
            (0.025, -1.959_963_984_540_054_2),
            (0.5, 0.0),
            (0.8, 0.841_621_233_572_914_4),
            (0.975, 1.959_963_984_540_053_9),
            (0.999_999, 4.753_424_308_817_088),
        ];
        for (p, want) in cases {
            let got = ndtri(p);
            assert!((got - want).abs() <= 2e-9 * (1.0 + want.abs()), "ndtri({p}) = {got}, want {want}");
        }
    }

    /// The censored-Gaussian loss kernels against the host formula they
    /// implement, every state, through the CPU backend.
    #[test]
    fn gauss_cens_nll_kernels_match_the_host_formula() {
        let mu = [0.3f32, -1.0, 2.0, 0.0, 0.5];
        let ls = [0.1f32, -0.4, 0.7, 0.0, -0.2];
        let y = [1.0f32, -9.0, 1.5, 3.0, 0.4];
        let state = [1u32, 2, 3, 0, 2];
        let w = [0.5f32, 1.0, 2.0, 1.0, 0.25];
        let pred: Vec<f32> = mu.iter().zip(&ls).flat_map(|(&m, &l)| [m, l]).collect();
        let n = mu.len();
        let gpu = gpu_core::Gpu::new_cpu(&[
            ("gauss_cens_nll_value", kernels::GAUSS_CENS_NLL_VALUE),
            ("gauss_cens_nll_grad", kernels::GAUSS_CENS_NLL_GRAD),
        ]);
        let pb = gpu.storage_init("pred", &pred);
        let yb = gpu.storage_init("y", &y);
        let sb = gpu.buffer("state", 4 * n as u64, gpu_core::BufUsage::STORAGE | gpu_core::BufUsage::COPY_DST);
        gpu.write(&sb, &state);
        let wb = gpu.storage_init("w", &w);
        let ob = gpu.storage(n as u64);
        let gb = gpu.storage(2 * n as u64);
        let steps = [
            gpu.step(0, &[&pb, &yb, &sb, &wb, &ob], &[n as u32], n as u32),
            gpu.step(1, &[&pb, &yb, &sb, &wb, &gb], &[n as u32], n as u32),
        ];
        gpu.submit(&[], &steps);
        let (val, grad) = (gpu.read(&ob, n), gpu.read(&gb, 2 * n));
        for i in 0..n {
            let (sig, z) = (ls[i].exp(), (y[i] - mu[i]) / ls[i].exp());
            let (want, dmu, dls) = match state[i] {
                0 => (0.0, 0.0, 0.0),
                1 => (0.5 * z * z + ls[i] + 0.918_938_5, -z / sig, 1.0 - z * z),
                2 => (-log_ndtr(z), normal_mills(z) / sig, normal_mills(z) * z),
                _ => (-log_ndtr(-z), -normal_mills(-z) / sig, -normal_mills(-z) * z),
            };
            let close = |a: f32, b: f32| (a - b).abs() <= 1e-5 * (1.0 + b.abs());
            assert!(close(val[i], w[i] * want), "value {i}: {} vs {}", val[i], w[i] * want);
            assert!(close(grad[2 * i], w[i] * dmu), "d mu {i}: {} vs {}", grad[2 * i], w[i] * dmu);
            assert!(close(grad[2 * i + 1], w[i] * dls), "d logsig {i}: {} vs {}", grad[2 * i + 1], w[i] * dls);
        }
    }

    /// The piecewise-exponential loss kernels against their formula: two
    /// subjects, three pieces, two codes, different weights.
    #[test]
    fn pexp_nll_kernels_match_the_host_formula() {
        let (subj, pieces, k) = (2usize, 3usize, 2usize);
        let n = subj * pieces * k;
        let loglam: Vec<f32> = (0..n).map(|e| -2.0 + 0.3 * e as f32 - 0.05 * (e * e) as f32).collect();
        let event: Vec<f32> = (0..n).map(|e| if e == 3 || e == 10 { 1.0 } else { 0.0 }).collect();
        let expo: Vec<f32> = (0..n).map(|e| [1.0f32, 0.5, 2.0, 0.0][e % 4]).collect();
        let w = [0.7f32, 1.6];
        let inv_wsum = 1.0 / (w[0] + w[1]);
        let gpu = gpu_core::Gpu::new_cpu(&[("pexp_nll_value", kernels::PEXP_NLL_VALUE), ("pexp_nll_grad", kernels::PEXP_NLL_GRAD)]);
        let (lb, eb, xb, wb) = (gpu.storage_init("l", &loglam), gpu.storage_init("e", &event), gpu.storage_init("x", &expo), gpu.storage_init("w", &w));
        let (ob, gb) = (gpu.storage(n as u64), gpu.storage(n as u64));
        let params = [(subj * pieces) as u32, k as u32, pieces as u32, gpu_core::f(inv_wsum)];
        let steps = [
            gpu.step(0, &[&lb, &eb, &xb, &wb, &ob], &params, n as u32),
            gpu.step(1, &[&lb, &eb, &xb, &wb, &gb], &params, n as u32),
        ];
        gpu.submit(&[], &steps);
        let (val, grad) = (gpu.read(&ob, n), gpu.read(&gb, n));
        for e in 0..n {
            let s = w[e / (k * pieces)] * inv_wsum;
            let want = s * (loglam[e].exp() * expo[e] - event[e] * loglam[e]);
            let dwant = s * (loglam[e].exp() * expo[e] - event[e]);
            assert!((val[e] - want).abs() <= 1e-6 * (1.0 + want.abs()), "value {e}");
            assert!((grad[e] - dwant).abs() <= 1e-6 * (1.0 + dwant.abs()), "grad {e}");
        }
    }

    /// [`linear_rows`] batches every input row into ONE `matmul_abt` call to
    /// stream `W` from DRAM once instead of `rows` times. That is only a legal
    /// swap if it is **bit-identical** to the per-row [`matvec`] loop it
    /// replaced - callers gate on `assert_eq!`, not on an epsilon - so this
    /// asserts exact equality, at row counts that straddle `row_abt_avx2`'s
    /// 4-column register block (1, 2, 3 take the unblocked tail; 4, 5, 8 enter
    /// the blocked path) and at an `inn` that is not a multiple of the 8-wide
    /// lane so the scalar `k` tail is exercised too.
    #[test]
    fn linear_rows_is_bit_identical_to_a_per_row_matvec_loop() {
        let mut r = Lcg::new(data::rng::random_seed());
        for (inn, out) in [(37usize, 11usize), (128, 96), (513, 64)] {
            let w: Vec<f32> = (0..out * inn).map(|_| r.signed()).collect();
            for rows in [1usize, 2, 3, 4, 5, 8] {
                let x: Vec<f32> = (0..rows * inn).map(|_| r.signed()).collect();
                let want: Vec<f32> = (0..rows).flat_map(|i| matvec(&w, &x[i * inn..(i + 1) * inn], out, inn)).collect();
                assert_eq!(linear_rows(&x, &w, rows, inn, out), want, "inn={inn} out={out} rows={rows}");
            }
        }
    }

    /// [`gelu_exact`] must match `gelu_erf.wgsl`, not just its own formula -
    /// the whole point of centralising this is that host callers stay
    /// consistent with the kernel they are standing in for.
    #[test]
    fn gelu_exact_matches_the_wgsl_kernel() {
        let mut r = Lcg::new(data::rng::random_seed());
        let x: Vec<f32> = (0..256).map(|_| r.scaled(6.0)).collect();

        let gpu = gpu_core::Gpu::new_cpu(&[("gelu_erf", kernels::GELU_ERF)]);
        let xb = gpu.storage_init("x", &x);
        let ob = gpu.storage(x.len() as u64);
        let step = gpu.step(0, &[&xb, &ob], &[x.len() as u32], x.len() as u32);
        gpu.submit(&[], &[step]);
        let want = gpu.read(&ob, x.len());

        for (i, (&v, &w)) in x.iter().zip(&want).enumerate() {
            let got = gelu_exact(v);
            assert!((got - w).abs() < 1e-6, "element {i} (x={v}): host {got} vs wgsl {w}");
        }
    }

    #[test]
    fn rmsnorm_inv_is_the_row_rsqrt() {
        let (rows, d, eps) = (3usize, 8usize, 1e-6f32);
        let x: Vec<f32> = (0..rows * d).map(|i| (i as f32) * 0.1 - 1.0).collect();
        let g = vec![1.0f32; d];
        let (_, inv) = rmsnorm_rows_with_inv(&x, &g, rows, d, eps);
        for r in 0..rows {
            let ms = x[r * d..r * d + d].iter().map(|v| v * v).sum::<f32>() / d as f32;
            assert!((inv[r] - 1.0 / (ms + eps).sqrt()).abs() < 1e-6);
        }
    }

    #[test]
    fn single_row_helper_matches_the_rows_form() {
        let d = 16;
        let mut r = Lcg::new(data::rng::random_seed());
        let x: Vec<f32> = (0..d).map(|_| r.signed()).collect();
        let g: Vec<f32> = (0..d).map(|_| r.signed()).collect();
        assert_eq!(rmsnorm(&x, &g, 1e-6), rmsnorm_rows(&x, &g, 1, d, 1e-6));
    }

    #[test]
    fn layernorm_centres_and_scales() {
        let (rows, c, eps) = (4usize, 32usize, 1e-5f32);
        let mut r = Lcg::new(data::rng::random_seed());
        let x: Vec<f32> = (0..rows * c).map(|_| r.signed() * 3.0 + 2.0).collect();
        let g = vec![1.0f32; c];
        let b = vec![0.0f32; c];
        let (y, mean, inv) = layernorm_rows_with_stats(&x, &g, &b, rows, c, eps);
        for r0 in 0..rows {
            let row = &y[r0 * c..r0 * c + c];
            let m = row.iter().sum::<f32>() / c as f32;
            assert!(m.abs() < 1e-4, "row {r0} mean {m} should be ~0");
            assert!(inv[r0] > 0.0);
            let src = &x[r0 * c..r0 * c + c];
            assert!((mean[r0] - src.iter().sum::<f32>() / c as f32).abs() < 1e-5);
        }
    }

    #[test]
    fn silu_is_x_times_sigmoid() {
        for &v in &[-4.0f32, -0.5, 0.0, 0.5, 4.0] {
            let want = v * (1.0 / (1.0 + (-v).exp()));
            assert!((silu(v) - want).abs() < 1e-6, "silu({v})");
        }
        assert_eq!(silu(0.0), 0.0);
        assert_eq!(silu_slice(&[0.0, 0.0]), vec![0.0, 0.0]);
    }

    /// RoPE is a rotation: it must preserve the norm of each (j, j+half) pair,
    /// and position 0 must be the identity.
    #[test]
    fn rope_is_a_norm_preserving_rotation() {
        let (heads, hd, theta) = (2usize, 8usize, 10000.0f32);
        let mut r = Lcg::new(data::rng::random_seed());
        let orig: Vec<f32> = (0..heads * hd).map(|_| r.signed()).collect();

        let mut at0 = orig.clone();
        rope_neox_row(&mut at0, heads, hd, 0, theta);
        for (a, b) in at0.iter().zip(&orig) {
            assert!((a - b).abs() < 1e-6, "position 0 must be the identity");
        }

        let mut at7 = orig.clone();
        rope_neox_row(&mut at7, heads, hd, 7, theta);
        let half = hd / 2;
        for h in 0..heads {
            for j in 0..half {
                let (i0, i1) = (h * hd + j, h * hd + j + half);
                let before = orig[i0] * orig[i0] + orig[i1] * orig[i1];
                let after = at7[i0] * at7[i0] + at7[i1] * at7[i1];
                assert!((before - after).abs() < 1e-4, "rotation must preserve the pair norm");
            }
        }
    }

    /// The property the KV-cache fast paths rely on: `q_i · k_j` depends only on
    /// `i − j`, so keys cached at absolute positions stay valid as the window
    /// slides.
    #[test]
    fn rope_dot_product_depends_only_on_relative_position() {
        let (heads, hd, theta) = (1usize, 16usize, 10000.0f32);
        let mut r = Lcg::new(data::rng::random_seed());
        let q0: Vec<f32> = (0..hd).map(|_| r.signed()).collect();
        let k0: Vec<f32> = (0..hd).map(|_| r.signed()).collect();
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();

        let mut q_a = q0.clone();
        let mut k_a = k0.clone();
        rope_neox_row(&mut q_a, heads, hd, 5, theta);
        rope_neox_row(&mut k_a, heads, hd, 2, theta);

        let mut q_b = q0.clone();
        let mut k_b = k0.clone();
        rope_neox_row(&mut q_b, heads, hd, 11, theta);
        rope_neox_row(&mut k_b, heads, hd, 8, theta);

        assert!(
            (dot(&q_a, &k_a) - dot(&q_b, &k_b)).abs() < 1e-4,
            "same offset (3) must give the same dot product"
        );
    }

    #[test]
    fn rope_rows_advance_the_position() {
        let (heads, hd, theta) = (1usize, 8usize, 10000.0f32);
        let base: Vec<f32> = (0..hd).map(|i| i as f32 * 0.1).collect();
        let mut rows2 = [base.clone(), base.clone()].concat();
        rope_neox(&mut rows2, 2, heads, hd, 3, theta);
        let mut r0 = base.clone();
        let mut r1 = base.clone();
        rope_neox_row(&mut r0, heads, hd, 3, theta);
        rope_neox_row(&mut r1, heads, hd, 4, theta);
        assert_eq!(&rows2[..hd], &r0[..]);
        assert_eq!(&rows2[hd..], &r1[..]);
    }

    #[test]
    fn matvec_is_x_times_w_transposed() {
        // W = [[1,2],[3,4],[5,6]] (out=3, inn=2), x = [1,1] => [3,7,11]
        let w = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let x = vec![1.0f32, 1.0];
        assert_eq!(matvec(&w, &x, 3, 2), vec![3.0, 7.0, 11.0]);
    }

    #[test]
    fn softmax_normalises_and_is_shift_invariant() {
        let mut a = vec![1.0f32, 2.0, 3.0];
        let mut b = vec![101.0f32, 102.0, 103.0];
        softmax(&mut a);
        softmax(&mut b);
        assert!((a.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-6, "softmax must be shift-invariant");
        }
    }

    /// `t = 0` makes every argument 0, so the flipped layout is `[1…1, 0…0]`
    /// and the unflipped one is its mirror — the cheapest possible check that
    /// the reordering is applied in the right direction. A wrong direction is
    /// silent: the shape is identical and the model still produces an image.
    #[test]
    fn flip_sin_to_cos_reorders_the_halves() {
        assert_eq!(
            timestep_embedding(0.0, 8, true, 0.0, 10_000.0),
            vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(
            timestep_embedding(0.0, 8, false, 0.0, 10_000.0),
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
        );
    }

    /// `downscale_freq_shift` divides the exponent, so it must move every
    /// frequency except `k = 0` (whose exponent is 0 either way).
    #[test]
    fn the_freq_shift_moves_every_frequency_but_the_first() {
        let a = timestep_embedding(1.0, 8, true, 0.0, 10_000.0);
        let b = timestep_embedding(1.0, 8, true, 1.0, 10_000.0);
        assert_eq!(a[0], b[0], "k=0 has exponent 0 regardless of the shift");
        for k in 1..4 {
            assert_ne!(a[k], b[k], "frequency {k} did not move with the shift");
        }
    }
}

/// Seeded standard-normal samples (xorshift64* + paired uniform-to-normal transform) - the shared
/// diffusion latent-noise source (Z-Image, FLUX.2). Deterministic per seed;
/// NOT the torch Philox stream, so cross-framework runs are statistically
/// equivalent rather than bit-identical.
pub fn randn(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        // to (0,1)
        ((s >> 11) as f64 / (1u64 << 53) as f64).clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON)
    };
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let (u1, u2) = (next(), next());
        let r = (-2.0 * u1.ln()).sqrt();
        out.push((r * (std::f64::consts::TAU * u2).cos()) as f32);
        if out.len() < n {
            out.push((r * (std::f64::consts::TAU * u2).sin()) as f32);
        }
    }
    out
}

/// Seeded standard-normal samples (SplitMix64 + paired uniform-to-normal transform) - the shared
/// diffusion latent-noise source for the SDXL family (`sdxlunet`, `controlnet`,
/// `flux1`), so a `--seed` reproduces a picture.
///
/// **Deliberately a THIRD PRNG construction next to [`randn`] and
/// `data::rng::Rng::next_gaussian`, not a fourth call site for either.**
/// [`randn`] is raw xorshift64* in f64 and drives Z-Image/FLUX.2's latent
/// noise; `next_gaussian` discards the sine term and uses a different
/// epsilon. None of the three are interchangeable without changing what an
/// existing `--seed` reproduces for the model family that already uses it -
/// unifying them is a real behaviour change for users relying on
/// reproducible generations, not a refactor, and needs its own decision.
pub fn gaussian(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = data::rng::Rng::new(seed);
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = (rng.next_f32().abs()).max(1e-7);
        let u2 = rng.next_f32().abs();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = std::f32::consts::TAU * u2;
        out.push(r * th.cos());
        if out.len() < n {
            out.push(r * th.sin());
        }
    }
    out
}

/// The orthonormal factor `Q` of the thin QR of `a` (`[rows, cols]`, row-major, `rows >= cols`): `[rows, cols]`
/// with orthonormal columns spanning `a`'s column space, column `j` spanning the first `j + 1` columns of `a`.
///
/// Modified Gram-Schmidt with one reorthogonalisation pass ("twice is enough"), in f64, so the columns are
/// orthonormal to f32 rounding for any full-rank input. A column that falls below `1e-10` of its original norm
/// after projection is linearly dependent on the earlier ones and is refused rather than normalised noise.
pub fn thin_qr_q<T: scalar::Fp>(a: &[T], rows: usize, cols: usize) -> Result<Vec<T>, String> {
    gram_schmidt(a, rows, cols, false)
}

/// An orthonormal basis of the column space of `a` (`[rows, cols]`, `rows >= cols`) as `[rows, cols]` columns: the
/// [`thin_qr_q`] of a full-rank `a`, with the column of every linearly dependent input column left zero instead of
/// refused, so the range of a rank-deficient matrix (a sketch of a low-rank one) is still spanned exactly.
pub fn range_basis<T: scalar::Fp>(a: &[T], rows: usize, cols: usize) -> Result<Vec<T>, String> {
    gram_schmidt(a, rows, cols, true)
}

/// Modified Gram-Schmidt with one reorthogonalisation pass, in f64; a dependent column is zeroed when
/// `zero_dependent`, refused otherwise.
fn gram_schmidt<T: scalar::Fp>(a: &[T], rows: usize, cols: usize, zero_dependent: bool) -> Result<Vec<T>, String> {
    if a.len() != rows * cols {
        return Err(format!("thin_qr_q: {} values for a {rows} x {cols} matrix", a.len()));
    }
    if rows < cols {
        return Err(format!("thin_qr_q: a thin QR needs rows >= cols (got {rows} x {cols})"));
    }
    // Column-major working copy: every Gram-Schmidt step walks whole columns.
    let mut q: Vec<Vec<f64>> = (0..cols).map(|j| (0..rows).map(|i| a[i * cols + j].to_f64()).collect()).collect();
    for j in 0..cols {
        let original = q[j].iter().map(|v| v * v).sum::<f64>().sqrt();
        for _ in 0..2 {
            for p in 0..j {
                let dot: f64 = q[p].iter().zip(&q[j]).map(|(x, y)| x * y).sum();
                let (head, tail) = q.split_at_mut(j);
                for (v, b) in tail[0].iter_mut().zip(&head[p]) {
                    *v -= dot * b;
                }
            }
        }
        let norm = q[j].iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm <= 1e-10 * original.max(f64::MIN_POSITIVE) || !norm.is_finite() {
            if zero_dependent && norm.is_finite() {
                q[j].iter_mut().for_each(|v| *v = 0.0);
                continue;
            }
            return Err(format!("thin_qr_q: column {j} is linearly dependent on the columns before it (norm {norm:e} of {original:e})"));
        }
        for v in &mut q[j] {
            *v /= norm;
        }
    }
    let mut out = vec![T::ZERO; rows * cols];
    for (j, col) in q.iter().enumerate() {
        for (i, v) in col.iter().enumerate() {
            out[i * cols + j] = T::from_f64(*v);
        }
    }
    Ok(out)
}

/// Least-squares 2-D **similarity** transform mapping `src` onto `dst`.
///
/// `src`/`dst` are `n` point pairs, flat row-major `[n, 2]` as `(x, y)`. Returns
/// the affine matrix `M` as `[a, b, tx, c, d, ty]` (row-major `[2, 3]`), i.e.
///
/// ```text
/// dst ≈ M · [x, y, 1]ᵀ,      M = [ s·cosθ  -s·sinθ  tx ]
///                                [ s·sinθ   s·cosθ  ty ]
/// ```
///
/// This is `skimage.transform.SimilarityTransform().estimate(src, dst)` — the
/// solver insightface's `face_align.estimate_norm` uses to fit 5 facial landmarks
/// to the 112×112 ArcFace template. Four degrees of freedom (uniform scale,
/// rotation, translation) over `n ≥ 2` points, so with 5 points there is an
/// irreducible residual; that is expected, not an error.
///
/// # Why it lives here and not in the face model
///
/// It is host math (a 4-parameter closed-form least squares over ≤ 8 numbers),
/// and AGENTS.md gives host math exactly one home. It is also not face-specific:
/// any point-set registration — ROI alignment, template matching, a fiducial fit
/// — wants the same solve.
///
/// # Reflections are rejected, not silently dropped
///
/// The general form of the least-squares similarity allows a reflection when the cross-covariance has a
/// negative determinant, and returns `R = U·diag(1, −1)·Vᵀ` there. A *proper*
/// similarity (`M[0][0] == M[1][1]`, `M[0][1] == −M[1][0]`) cannot express that,
/// so this returns `Err` rather than quietly fitting the nearest non-reflected
/// transform — which would be a plausible-looking, wrong warp. A landmark set
/// that needs a reflection is a mirrored/degenerate input, not a valid fit.
pub fn similarity_transform_2d(src: &[f32], dst: &[f32], n: usize) -> Result<[f32; 6], String> {
    if n < 2 {
        return Err(format!("similarity_transform_2d: need >= 2 points, got {n}"));
    }
    if src.len() != 2 * n || dst.len() != 2 * n {
        return Err(format!(
            "similarity_transform_2d: expected {} values per point set, got src {} dst {}",
            2 * n,
            src.len(),
            dst.len()
        ));
    }
    // f64 throughout: the solve is 8 numbers wide and the reference (numpy/
    // skimage) is f64, so matching it costs nothing and avoids a needless
    // divergence in the last digits of a matrix every later pixel depends on.
    let nf = n as f64;
    let (mut msx, mut msy, mut mdx, mut mdy) = (0.0f64, 0.0, 0.0, 0.0);
    for i in 0..n {
        msx += src[2 * i] as f64;
        msy += src[2 * i + 1] as f64;
        mdx += dst[2 * i] as f64;
        mdy += dst[2 * i + 1] as f64;
    }
    msx /= nf;
    msy /= nf;
    mdx /= nf;
    mdy /= nf;

    // var_src = mean ||s - mu_s||², and the 2x2 cross-covariance
    // cov = mean (d - mu_d)(s - mu_s)ᵀ.
    let (mut var_src, mut c00, mut c01, mut c10, mut c11) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        let sx = src[2 * i] as f64 - msx;
        let sy = src[2 * i + 1] as f64 - msy;
        let dx = dst[2 * i] as f64 - mdx;
        let dy = dst[2 * i + 1] as f64 - mdy;
        var_src += sx * sx + sy * sy;
        c00 += dx * sx;
        c01 += dx * sy;
        c10 += dy * sx;
        c11 += dy * sy;
    }
    var_src /= nf;
    c00 /= nf;
    c01 /= nf;
    c10 /= nf;
    c11 /= nf;
    if var_src <= 0.0 {
        return Err("similarity_transform_2d: degenerate source (all points coincide)".into());
    }
    if c00 * c11 - c01 * c10 < 0.0 {
        return Err("similarity_transform_2d: the best fit is a REFLECTION, which is not a proper similarity".into());
    }

    // For d = 2 with no reflection, the least-squares similarity `s·R` has the closed form of the
    // least-squares fit over the two free parameters of a scaled rotation
    // (`M = [[a, -b], [b, a]]`): differentiating `Σ‖M·s + t − d‖²` gives
    //   a = Σ(s·d)/Σ‖s‖²,  b = Σ(s_x·d_y − s_y·d_x)/Σ‖s‖².
    // In cross-covariance terms that is `a = (c00 + c11)/var_src` and
    // `b = (c10 − c01)/var_src`, and `√(a² + b²) = trace(D)/var_src` is exactly
    // the least-squares similarity scale - so this is the same transform, not an approximation.
    let a = (c00 + c11) / var_src;
    let b = (c10 - c01) / var_src;
    let tx = mdx - (a * msx - b * msy);
    let ty = mdy - (b * msx + a * msy);
    Ok([a as f32, -b as f32, tx as f32, b as f32, a as f32, ty as f32])
}

/// Invert an affine `[2, 3]` matrix `[a, b, tx, c, d, ty]`.
///
/// A warp *samples* the source at `M⁻¹ · [x_dst, y_dst, 1]`, so the inverse — not
/// the forward matrix — is what builds a resampling grid.
pub fn invert_affine_2x3(m: &[f32; 6]) -> Result<[f32; 6], String> {
    let (a, b, tx, c, d, ty) = (m[0] as f64, m[1] as f64, m[2] as f64, m[3] as f64, m[4] as f64, m[5] as f64);
    let det = a * d - b * c;
    if det == 0.0 {
        return Err("invert_affine_2x3: singular matrix".into());
    }
    let (ia, ib, ic, id) = (d / det, -b / det, -c / det, a / det);
    Ok([ia as f32, ib as f32, (-(ia * tx + ib * ty)) as f32, ic as f32, id as f32, (-(ic * tx + id * ty)) as f32])
}

#[cfg(test)]
mod geom_tests {
    use super::*;

    /// An exact scaled rotation + translation must be recovered exactly.
    #[test]
    fn recovers_an_exact_similarity() {
        let (s, th, tx, ty) = (1.7f64, 0.4f64, 3.0f64, -2.0f64);
        let src = [0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 2.0, 3.0, -1.0, 4.0];
        let mut dst = [0.0f32; 10];
        for i in 0..5 {
            let (x, y) = (src[2 * i] as f64, src[2 * i + 1] as f64);
            dst[2 * i] = (s * (th.cos() * x - th.sin() * y) + tx) as f32;
            dst[2 * i + 1] = (s * (th.sin() * x + th.cos() * y) + ty) as f32;
        }
        let m = similarity_transform_2d(&src, &dst, 5).unwrap();
        assert!((m[0] - (s * th.cos()) as f32).abs() < 1e-5, "{m:?}");
        assert!((m[1] + (s * th.sin()) as f32).abs() < 1e-5, "{m:?}");
        assert!((m[2] - tx as f32).abs() < 1e-4, "{m:?}");
        assert!((m[4] - m[0]).abs() < 1e-6, "must be a proper similarity");
        assert!((m[3] + m[1]).abs() < 1e-6, "must be a proper similarity");
    }

    #[test]
    fn inverse_composes_to_the_identity() {
        let m = [1.3f32, -0.7, 5.0, 0.7, 1.3, -4.0];
        let inv = invert_affine_2x3(&m).unwrap();
        // M ∘ M⁻¹ applied to a point is the point.
        for &(x, y) in &[(0.0f32, 0.0f32), (3.0, -2.0), (17.5, 9.25)] {
            let ux = inv[0] * x + inv[1] * y + inv[2];
            let uy = inv[3] * x + inv[4] * y + inv[5];
            let rx = m[0] * ux + m[1] * uy + m[2];
            let ry = m[3] * ux + m[4] * uy + m[5];
            assert!((rx - x).abs() < 1e-3 && (ry - y).abs() < 1e-3, "{rx} {ry} vs {x} {y}");
        }
    }

    #[test]
    fn a_reflected_fit_is_an_error_not_a_silent_wrong_warp() {
        let src = [0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0];
        let dst = [0.0f32, 0.0, 0.0, 1.0, 1.0, 0.0]; // x/y swapped = a reflection
        assert!(similarity_transform_2d(&src, &dst, 3).unwrap_err().contains("REFLECTION"));
    }
}
