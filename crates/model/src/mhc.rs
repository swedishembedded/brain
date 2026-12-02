// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for porting frontier model architectures onto one portable engine without
// silent numeric drift. If your team needs expertise in hyper-connected residual streams then you can procure our
// services by sending an email to info@swedishembedded.com.

//! Manifold-constrained hyper-connections as DeepSeek V4 computes them (`Block.hc_mixes` / `hc_pre` / `hc_post`,
//! `hc_split_sinkhorn`): the residual stream of a token is
//! `hc` copies `X [hc, d]`, and every sublayer (attention, FFN) owns a mixer `fn [mix, hc d]`, `base [mix]`,
//! `scale [3]` with `mix = (2 + hc) hc`.
//!
//! - **Mixer** ([`mixer_steps`], host [`host::mixes`] + [`host::maps`]): `m = (flatten(X) . fnᵀ) * rsqrt(mean(X²) +
//!   norm_eps)`, then `pre = sigmoid(m₀ * scale₀ + base) + hc_eps`, `post = 2 sigmoid(m₁ * scale₁ + base)` and the
//!   residual mixing matrix `C` (row = source copy, column = destination) as a row softmax plus `hc_eps`, then
//!   `2 iters - 1` normalisations dividing by the axis sum plus `hc_eps`, columns first. The three are packed as
//!   `maps [rows, mix] = pre | post | C`.
//! - **Collapse** ([`pre_step`], host [`host::pre`]): `u = Σⱼ preⱼ Xⱼ`, the sublayer input.
//! - **Expand** ([`post_step`], host [`host::post`]): `X'ₖ = postₖ f(u) + Σⱼ C[j,k] Xⱼ`.
//!
//! # The one-sublayer lag
//!
//! The `pre` gains a mixer produces collapse the input of the NEXT sublayer, not its own: a block is
//!
//! ```text
//! (aPre, aPost, aC) = mixer_attn(X)
//! Y     = expand(attn(norm(collapse(X, p_in))), X, aPost, aC)
//! (fPre, fPost, fC) = mixer_ffn(Y)
//! X_out = expand(ffn(norm(collapse(Y, aPre))), Y, fPost, fC);   p_out = fPre
//! ```
//!
//! with `p_in = e₀` ([`host::identity_pre`]) for the first block and the last block's `fPre` collapsing the stream
//! for the head. [`PreGains`] names where a collapse reads its gains (a mixer's maps, or a separate `[rows, hc]`
//! buffer), so the caller wires the lag by passing the previous sublayer's maps.
//!
//! # Backward
//!
//! Every forward kernel has its backward ([`post_bwd_steps`], [`pre_bwd_step`], [`mixer_bwd_steps`]), checked by
//! finite differences in `gradcheck::mhc`. The Sinkhorn backward undoes every normalisation (the forward is unrolled,
//! so the gradient differentiates through all `2 iters - 1` of them plus the softmax), recomputing each
//! normalisation's input from the logits instead of keeping a trajectory. Gradients flow into a mixer's packed map
//! gradient `dmaps [rows, mix]`: its `post`/`C` part from the expand of its own sublayer, its `pre` part from the
//! collapse of the next one (the lag again), so a caller runs [`mixer_bwd_steps`] only once both have run.
//!
//! The kernels are the WGSL reference tier (`mhc_*.wgsl`, `@opt 1-2`, correctness first): one thread per row or per
//! output element with serial inner reductions.

use gpu_core::{f, DeviceBuffer, Gpu, Step};

/// The pipelines of this module in the order [`MhcIds::consecutive`] expects them.
pub const KERNELS: [(&str, &str); 11] = [
    ("mhc_mixes", kernels::MHC_MIXES),
    ("mhc_maps", kernels::MHC_MAPS),
    ("mhc_pre", kernels::MHC_PRE),
    ("mhc_post", kernels::MHC_POST),
    ("mhc_maps_bwd", kernels::MHC_MAPS_BWD),
    ("mhc_param_grad", kernels::MHC_PARAM_GRAD),
    ("mhc_mixes_bwd_x", kernels::MHC_MIXES_BWD_X),
    ("mhc_mixes_bwd_w", kernels::MHC_MIXES_BWD_W),
    ("mhc_pre_bwd", kernels::MHC_PRE_BWD),
    ("mhc_post_bwd_x", kernels::MHC_POST_BWD_X),
    ("mhc_post_bwd_maps", kernels::MHC_POST_BWD_MAPS),
];

/// The largest copy count the kernels hold in their function-scope arrays (`hc² <= 64`).
pub const MAX_HC: u32 = 8;

/// The hyper-connection geometry and constants of a model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MhcShape {
    /// Residual copies (`hc_mult`).
    pub hc: u32,
    /// Model width of one copy.
    pub d: u32,
    /// `hc_sinkhorn_iters`: the softmax and `2 iters - 1` normalisations.
    pub sinkhorn_iters: u32,
    /// `hc_eps`: added to `pre`, after the softmax, and to every normalisation's denominator.
    pub hc_eps: f32,
    /// `norm_eps`: inside the mixer's `rsqrt(mean(x²) + eps)`.
    pub norm_eps: f32,
}

impl MhcShape {
    /// Mixer outputs per row: `(2 + hc) hc` (pre, post, and the `hc x hc` matrix).
    pub fn mix(&self) -> u32 {
        (2 + self.hc) * self.hc
    }

    /// The flattened width of one token's residual stream, `hc d`.
    pub fn width(&self) -> u32 {
        self.hc * self.d
    }

    fn check(&self) {
        assert!(self.hc >= 1 && self.hc <= MAX_HC, "mhc: hc = {} outside 1..={MAX_HC}", self.hc);
        assert!(self.sinkhorn_iters >= 1, "mhc: sinkhorn_iters must be at least 1");
        assert!(self.d >= 1, "mhc: d must be at least 1");
    }
}

/// Pipeline indices of [`KERNELS`] in the caller's registered list.
#[derive(Clone, Copy, Debug)]
pub struct MhcIds {
    pub mixes: usize,
    pub maps: usize,
    pub pre: usize,
    pub post: usize,
    pub maps_bwd: usize,
    pub param_grad: usize,
    pub mixes_bwd_x: usize,
    pub mixes_bwd_w: usize,
    pub pre_bwd: usize,
    pub post_bwd_x: usize,
    pub post_bwd_maps: usize,
}

impl MhcIds {
    /// The ids when [`KERNELS`] is registered contiguously from `base`.
    pub fn consecutive(base: usize) -> MhcIds {
        MhcIds {
            mixes: base,
            maps: base + 1,
            pre: base + 2,
            post: base + 3,
            maps_bwd: base + 4,
            param_grad: base + 5,
            mixes_bwd_x: base + 6,
            mixes_bwd_w: base + 7,
            pre_bwd: base + 8,
            post_bwd_x: base + 9,
            post_bwd_maps: base + 10,
        }
    }

    /// The ids resolved by name on `g` (`None` when one is not registered).
    pub fn resolve(g: &Gpu) -> Option<MhcIds> {
        let k = |n: &str| g.kernel_index(n);
        Some(MhcIds {
            mixes: k("mhc_mixes")?,
            maps: k("mhc_maps")?,
            pre: k("mhc_pre")?,
            post: k("mhc_post")?,
            maps_bwd: k("mhc_maps_bwd")?,
            param_grad: k("mhc_param_grad")?,
            mixes_bwd_x: k("mhc_mixes_bwd_x")?,
            mixes_bwd_w: k("mhc_mixes_bwd_w")?,
            pre_bwd: k("mhc_pre_bwd")?,
            post_bwd_x: k("mhc_post_bwd_x")?,
            post_bwd_maps: k("mhc_post_bwd_maps")?,
        })
    }
}

/// One sublayer's mixer parameters on the device: `fn [mix, hc d]`, `base [mix]`, `scale [3]`.
#[derive(Clone, Copy)]
pub struct MixerWeights<'a> {
    pub fn_: &'a DeviceBuffer,
    pub base: &'a DeviceBuffer,
    pub scale: &'a DeviceBuffer,
}

/// Where a collapse reads its gains: `pre[row, j] = buf[row * stride + off + j]`. A mixer's packed maps are
/// [`PreGains::maps`]; a separate `[rows, hc]` buffer (the first block's `e₀`) is [`PreGains::plain`].
#[derive(Clone, Copy)]
pub struct PreGains<'a> {
    pub buf: &'a DeviceBuffer,
    pub stride: u32,
    pub off: u32,
}

impl<'a> PreGains<'a> {
    /// The `pre` part of a mixer's packed maps `[rows, mix]`.
    pub fn maps(sh: &MhcShape, maps: &'a DeviceBuffer) -> PreGains<'a> {
        PreGains { buf: maps, stride: sh.mix(), off: 0 }
    }

    /// A plain `[rows, hc]` gain buffer.
    pub fn plain(sh: &MhcShape, buf: &'a DeviceBuffer) -> PreGains<'a> {
        PreGains { buf, stride: sh.hc, off: 0 }
    }
}

/// The mixer: `mixes [rows, mix]` and the per-row `rs [rows]` (kept for the backward) from `x [rows, hc d]`, then the
/// packed `maps [rows, mix]` (`mhc_mixes`, `mhc_maps`). The mixes run on `mhc_mixes`' cooperative twin
/// (`mhc_mixes_rows`, one workgroup per output, appended by `gpu_core` beside the canonical source) where the handle
/// carries it and `select::Op::HcMixes` picks it on this device; it reassociates the row sums, so the two agree to f32
/// rounding of those sums.
pub fn mixer_steps(g: &Gpu, ids: &MhcIds, sh: &MhcShape, rows: u32, x: &DeviceBuffer, w: &MixerWeights, mixes: &DeviceBuffer, rs: &DeviceBuffer, maps: &DeviceBuffer) -> [Step; 2] {
    use gpu_core::select::{Dtype, KernelSelector, KernelVariant, Op, OpShape};
    sh.check();
    let params = [rows, sh.width(), sh.mix(), f(sh.norm_eps)];
    let shape = OpShape { m: rows, n: sh.mix(), k: sh.width(), dtype: Dtype::F32 };
    let coop = gpu_core::select::DefaultSelector.select(Op::HcMixes, shape, &g.caps()) == KernelVariant::WorkgroupPerOutput;
    let mixes_step = match g.twin_of(ids.mixes).filter(|_| coop) {
        Some(twin) => g.dispatch(twin, &[x, w.fn_, mixes, rs], &params, gpu_core::Dispatch::Workgroups(rows * sh.mix())),
        None => g.step(ids.mixes, &[x, w.fn_, mixes, rs], &params, rows * sh.mix()),
    };
    [
        mixes_step,
        g.step(ids.maps, &[mixes, w.scale, w.base, maps], &[rows, sh.hc, sh.sinkhorn_iters, f(sh.hc_eps)], rows),
    ]
}

/// The collapse `u [rows, d] = Σⱼ preⱼ xⱼ` of `x [rows, hc, d]` (`mhc_pre`).
pub fn pre_step(g: &Gpu, ids: &MhcIds, sh: &MhcShape, rows: u32, x: &DeviceBuffer, pre: PreGains, u: &DeviceBuffer) -> Step {
    sh.check();
    g.step(ids.pre, &[x, pre.buf, u], &[rows, sh.hc, sh.d, pre.stride, pre.off], rows * sh.d)
}

/// The expand `y [rows, hc, d] = postₖ f + Σⱼ C[j,k] xⱼ` from the sublayer output `f [rows, d]`, the residual copies
/// `x` and the mixer's `maps` (`mhc_post`).
pub fn post_step(g: &Gpu, ids: &MhcIds, sh: &MhcShape, rows: u32, f_out: &DeviceBuffer, x: &DeviceBuffer, maps: &DeviceBuffer, y: &DeviceBuffer) -> Step {
    sh.check();
    g.step(ids.post, &[f_out, x, maps, y], &[rows, sh.hc, sh.d], rows * sh.width())
}

/// The backward of [`post_step`]: `df [rows, d]` and `dx [rows, hc, d]` (`acc_f` / `acc_x` add into them instead of
/// overwriting), and the `post`/`C` part of the mixer's map gradient `dmaps [rows, mix]` (overwritten).
#[allow(clippy::too_many_arguments)]
pub fn post_bwd_steps(
    g: &Gpu,
    ids: &MhcIds,
    sh: &MhcShape,
    rows: u32,
    dy: &DeviceBuffer,
    f_out: &DeviceBuffer,
    x: &DeviceBuffer,
    maps: &DeviceBuffer,
    df: &DeviceBuffer,
    dx: &DeviceBuffer,
    dmaps: &DeviceBuffer,
    acc_f: bool,
    acc_x: bool,
) -> [Step; 2] {
    sh.check();
    [
        g.step(ids.post_bwd_x, &[dy, maps, df, dx], &[rows, sh.hc, sh.d, acc_f as u32, acc_x as u32], rows * sh.d),
        g.step(ids.post_bwd_maps, &[dy, f_out, x, dmaps], &[rows, sh.hc, sh.d], rows * (sh.hc + sh.hc * sh.hc)),
    ]
}

/// The backward of [`pre_step`]: `dx [rows, hc, d]` (`acc_x` adds into it) and the gain gradient, written to `dpre`
/// at the place [`PreGains`] read the gains from (same stride and offset).
#[allow(clippy::too_many_arguments)]
pub fn pre_bwd_step(g: &Gpu, ids: &MhcIds, sh: &MhcShape, rows: u32, du: &DeviceBuffer, x: &DeviceBuffer, pre: PreGains, dx: &DeviceBuffer, dpre: &DeviceBuffer, acc_x: bool) -> Step {
    sh.check();
    g.step(ids.pre_bwd, &[du, x, pre.buf, dx, dpre], &[rows, sh.hc, sh.d, pre.stride, pre.off, acc_x as u32], rows * sh.hc)
}

/// The mixer's parameter and parameter-side gradients of a mixer's map gradient.
#[derive(Clone, Copy)]
pub struct MixerGrads<'a> {
    pub fn_: &'a DeviceBuffer,
    pub base: &'a DeviceBuffer,
    pub scale: &'a DeviceBuffer,
}

/// The backward of [`mixer_steps`] from the complete map gradient `dmaps [rows, mix]`: the pre-activation gradient
/// `dz [rows, mix]` (scratch), `d(base)`, `d(scale)` and `d(fn)` (`acc_params` adds into them), and `dx [rows, hc d]`
/// (`acc_x` adds into it). `x`, `mixes` and `rs` are the forward's.
#[allow(clippy::too_many_arguments)]
pub fn mixer_bwd_steps(
    g: &Gpu,
    ids: &MhcIds,
    sh: &MhcShape,
    rows: u32,
    x: &DeviceBuffer,
    w: &MixerWeights,
    mixes: &DeviceBuffer,
    rs: &DeviceBuffer,
    dmaps: &DeviceBuffer,
    dz: &DeviceBuffer,
    grads: &MixerGrads,
    dx: &DeviceBuffer,
    acc_x: bool,
    acc_params: bool,
) -> [Step; 4] {
    sh.check();
    let (hc, width, mix) = (sh.hc, sh.width(), sh.mix());
    [
        g.step(ids.maps_bwd, &[mixes, w.scale, w.base, dmaps, dz], &[rows, hc, sh.sinkhorn_iters, f(sh.hc_eps)], rows),
        g.step(ids.param_grad, &[dz, mixes, grads.base, grads.scale], &[rows, hc, acc_params as u32], mix + 3),
        g.step(ids.mixes_bwd_x, &[dz, w.scale, mixes, rs, x, w.fn_, dx], &[rows, width, hc, acc_x as u32], rows * width),
        g.step(ids.mixes_bwd_w, &[dz, w.scale, rs, x, grads.fn_], &[rows, width, hc, acc_params as u32], mix * width),
    ]
}

/// Host reference of every forward kernel, in the kernels' operation order (bit for bit on the CPU backend).
pub mod host {
    use super::MhcShape;

    /// `(mixes [rows, mix], rs [rows])` of `x [rows, hc d]` and the mixer weights `w [mix, hc d]` (`mhc_mixes`).
    pub fn mixes(sh: &MhcShape, x: &[f32], w: &[f32], rows: usize) -> (Vec<f32>, Vec<f32>) {
        let (width, mix) = (sh.width() as usize, sh.mix() as usize);
        assert!(x.len() >= rows * width && w.len() >= mix * width, "mhc::host::mixes: short input");
        let mut m = vec![0f32; rows * mix];
        let mut rs = vec![0f32; rows];
        for r in 0..rows {
            let xr = &x[r * width..(r + 1) * width];
            let mut ss = 0f32;
            for v in xr {
                ss += v * v;
            }
            let rr = 1.0 / (ss / width as f32 + sh.norm_eps).sqrt();
            rs[r] = rr;
            for j in 0..mix {
                let wr = &w[j * width..(j + 1) * width];
                let mut dot = 0f32;
                for (a, b) in xr.iter().zip(wr) {
                    dot += a * b;
                }
                m[r * mix + j] = dot * rr;
            }
        }
        (m, rs)
    }

    fn sigmoid(v: f32) -> f32 {
        1.0 / (1.0 + (-v).exp())
    }

    /// Divide every column (`cols = true`) or row of the `hc x hc` matrix by its sum plus `eps`.
    fn normalise(c: &mut [f32], hc: usize, cols: bool, eps: f32) {
        for a in 0..hc {
            let at = |b: usize| if cols { b * hc + a } else { a * hc + b };
            let mut s = 0f32;
            for b in 0..hc {
                s += c[at(b)];
            }
            for b in 0..hc {
                c[at(b)] /= s + eps;
            }
        }
    }

    /// The packed `maps [rows, mix] = pre | post | C` of the mixing logits (`mhc_maps`, reference `hc_split_sinkhorn`).
    pub fn maps(sh: &MhcShape, mixes: &[f32], scale: &[f32], base: &[f32], rows: usize) -> Vec<f32> {
        let (hc, mix, eps) = (sh.hc as usize, sh.mix() as usize, sh.hc_eps);
        let mut out = vec![0f32; rows * mix];
        for r in 0..rows {
            let m = &mixes[r * mix..(r + 1) * mix];
            let o = &mut out[r * mix..(r + 1) * mix];
            for j in 0..hc {
                o[j] = sigmoid(m[j] * scale[0] + base[j]) + eps;
                o[hc + j] = 2.0 * sigmoid(m[hc + j] * scale[1] + base[hc + j]);
            }
            let mut c: Vec<f32> = (0..hc * hc).map(|i| m[2 * hc + i] * scale[2] + base[2 * hc + i]).collect();
            for j in 0..hc {
                let row = &mut c[j * hc..(j + 1) * hc];
                let mx = row[1..].iter().fold(row[0], |a, &b| a.max(b));
                let mut s = 0f32;
                for v in row.iter_mut() {
                    *v = (*v - mx).exp();
                    s += *v;
                }
                for v in row.iter_mut() {
                    *v = *v / s + eps;
                }
            }
            for t in 0..2 * sh.sinkhorn_iters as usize - 1 {
                normalise(&mut c, hc, t % 2 == 0, eps);
            }
            o[2 * hc..].copy_from_slice(&c);
        }
        out
    }

    /// The collapse `u [rows, d]` of `x [rows, hc, d]` with `pre[row, j] = gains[row * stride + off + j]` (`mhc_pre`).
    pub fn pre(sh: &MhcShape, x: &[f32], gains: &[f32], stride: usize, off: usize, rows: usize) -> Vec<f32> {
        let (hc, d) = (sh.hc as usize, sh.d as usize);
        let mut u = vec![0f32; rows * d];
        for r in 0..rows {
            for e in 0..d {
                let mut acc = 0f32;
                for j in 0..hc {
                    acc += gains[r * stride + off + j] * x[(r * hc + j) * d + e];
                }
                u[r * d + e] = acc;
            }
        }
        u
    }

    /// The expand `y [rows, hc, d]` of the sublayer output `f [rows, d]`, the residual copies `x [rows, hc, d]` and the
    /// mixer's packed `maps` (`mhc_post`).
    pub fn post(sh: &MhcShape, f: &[f32], x: &[f32], maps: &[f32], rows: usize) -> Vec<f32> {
        let (hc, d, mix) = (sh.hc as usize, sh.d as usize, sh.mix() as usize);
        let mut y = vec![0f32; rows * hc * d];
        for r in 0..rows {
            let mp = &maps[r * mix..(r + 1) * mix];
            for k in 0..hc {
                for e in 0..d {
                    let mut acc = 0f32;
                    for j in 0..hc {
                        acc += mp[2 * hc + j * hc + k] * x[(r * hc + j) * d + e];
                    }
                    y[(r * hc + k) * d + e] = mp[hc + k] * f[r * d + e] + acc;
                }
            }
        }
        y
    }

    /// The first block's collapse gains `e₀`: copy 0 only (`make_identity_pre_mix`), `[rows, hc]`.
    pub fn identity_pre(sh: &MhcShape, rows: usize) -> Vec<f32> {
        let hc = sh.hc as usize;
        (0..rows * hc).map(|i| if i % hc == 0 { 1.0 } else { 0.0 }).collect()
    }
}
