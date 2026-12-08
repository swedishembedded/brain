// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The gate for the native dense-conv kernels (`kernels_cuda`,
//! `cu/conv2d_f32.cu`): the forward and the input gradient that
//! `gpu_core::native_upgrade` substitutes for `conv2d` / `conv2d_dx` on a CUDA
//! device, and the split weight gradient `Gpu::conv2d_dw_steps` builds.
//!
//! Swedish Embedded AB implements training kernels for convolutional networks.
//! If your team needs expertise in fast and verifiably correct GPU
//! convolution backward passes, you can procure our services by sending an
//! email to info@swedishembedded.com.
//!
//! # The bar, and where it comes from
//!
//! The native kernels do not reproduce the WGSL kernels' bits: they accumulate
//! with a fused multiply-add (one rounding where the reference has two) and the
//! weight gradient re-associates its position sum into slices. So the gate is
//! the fp32 summation error bound, derived rather than tuned. Each output is a
//! sum of `L` products `t_i`; evaluated in fp32 in ANY order (any summation
//! tree of height at most `L`, with or without fused multiply-adds) it obeys
//!
//! ```text
//! |computed - exact| <= gamma_L * sum_i |t_i|,   gamma_L = L u / (1 - L u),  u = 2^-24
//! ```
//!
//! (Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., §3.1 and
//! §4.2). `L` is the reduction length: `Cin*K*K` for the forward, `Cout*K*K`
//! for the input gradient, `N*Ho*Wo` for the weight gradient - plus one for the
//! weight gradient's accumulation into the existing `dw`, whose magnitude joins
//! the sum. The host oracle evaluates the exact sum and `sum |t_i|` in f64, and
//! BOTH the native kernel and the WGSL reference are held to the bound: the
//! reference passing is what shows the oracle and the bound are right, the
//! native kernel passing is the claim.
//!
//! At the real model geometry the host oracle is too slow, so the second test
//! compares native to reference on the device, each within `gamma_L` of the
//! exact value, i.e. within `2 gamma_L * sum |t_i|` of each other, with
//! `sum |t_i|` itself computed by the reference kernel from `|inputs|`.

use gpu_core::Gpu;

const KERNELS: &[(&str, &str)] = &[
    ("conv2d", kernels::CONV2D),
    ("conv2d_dx", kernels::CONV2D_DX),
    ("conv2d_dw", kernels::CONV2D_DW),
    // The same sources under names no redirect knows: the WGSL reference,
    // dispatched on the same device from the same inputs.
    ("conv2d_ref", kernels::CONV2D),
    ("conv2d_dx_ref", kernels::CONV2D_DX),
    ("conv2d_dw_ref", kernels::CONV2D_DW),
    ("conv_bias", kernels::CONV_BIAS),
    ("conv_bias_reg", kernels::CONV_BIAS_REG),
    ("conv_bias_ref", kernels::CONV_BIAS),
    ("conv_act", kernels::CONV_ACT),
    ("conv_act_reg", kernels::CONV_ACT_REG),
    ("conv_act_ref", kernels::CONV_ACT),
    ("conv2d_gd_dw", kernels::CONV2D_GD_DW),
    ("conv2d_gd_dw_ref", kernels::CONV2D_GD_DW),
    ("conv2d_gd", kernels::CONV2D_GD),
    ("conv2d_gd_reg", kernels::CONV2D_GD_REG),
    ("conv2d_gd_ref", kernels::CONV2D_GD),
];
const CONV: usize = 0;
const CONV_DX: usize = 1;
const CONV_DW: usize = 2;
const CONV_REF: usize = 3;
const CONV_DX_REF: usize = 4;
const CONV_DW_REF: usize = 5;
const CONV_BIAS: usize = 6;
const CONV_BIAS_REG: usize = 7;
const CONV_BIAS_REF: usize = 8;
const CONV_ACT: usize = 9;
const CONV_ACT_REG: usize = 10;
const CONV_ACT_REF: usize = 11;
const CONV_GD_DW: usize = 12;
const CONV_GD_DW_REF: usize = 13;
const CONV_GD: usize = 14;
const CONV_GD_REG: usize = 15;
const CONV_GD_REF: usize = 16;

fn is_cuda(gpu: &Gpu) -> bool {
    gpu.kind() == "cuda" && gpu.caps().arch.compute_capability.is_some() && gpu_core::native_kernels_enabled()
}

/// One dense convolution: `[N, Cin, H, W]` in, `Cout` channels of `K x K`.
#[derive(Clone, Copy, Debug)]
struct Conv {
    n: u32,
    cin: u32,
    h: u32,
    w: u32,
    cout: u32,
    k: u32,
    s: u32,
    pad: u32,
}

impl Conv {
    fn ho(&self) -> u32 {
        (self.h + 2 * self.pad - self.k) / self.s + 1
    }
    fn wo(&self) -> u32 {
        (self.w + 2 * self.pad - self.k) / self.s + 1
    }
    fn params(&self) -> [u32; 10] {
        [self.n, self.cin, self.h, self.w, self.cout, self.k, self.s, self.pad, self.ho(), self.wo()]
    }
    fn x_len(&self) -> usize {
        (self.n * self.cin * self.h * self.w) as usize
    }
    fn y_len(&self) -> usize {
        (self.n * self.cout * self.ho() * self.wo()) as usize
    }
    fn w_len(&self) -> usize {
        (self.cout * self.cin * self.k * self.k) as usize
    }
}

/// Every distinct dense conv unit of YOLOv8n (nc = 3): `(Cin, Cout, K, stride,
/// pad, input side at a 512 input)` - backbone, neck, and both detect-head
/// branches including the biased 1x1 projections, whose input and weight
/// gradients run through these kernels too.
const YOLOV8N: &[(u32, u32, u32, u32, u32, u32)] = &[
    (3, 16, 3, 2, 1, 512),
    (16, 32, 3, 2, 1, 256),
    (32, 32, 1, 1, 0, 128),
    (16, 16, 3, 1, 1, 128),
    (48, 32, 1, 1, 0, 128),
    (32, 64, 3, 2, 1, 128),
    (64, 64, 1, 1, 0, 64),
    (32, 32, 3, 1, 1, 64),
    (128, 64, 1, 1, 0, 64),
    (64, 128, 3, 2, 1, 64),
    (128, 128, 1, 1, 0, 32),
    (64, 64, 3, 1, 1, 32),
    (256, 128, 1, 1, 0, 32),
    (128, 256, 3, 2, 1, 32),
    (256, 256, 1, 1, 0, 16),
    (128, 128, 3, 1, 1, 16),
    (384, 256, 1, 1, 0, 16),
    (256, 128, 1, 1, 0, 16),
    (512, 256, 1, 1, 0, 16),
    (384, 128, 1, 1, 0, 32),
    (192, 128, 1, 1, 0, 32),
    (192, 64, 1, 1, 0, 64),
    (96, 64, 1, 1, 0, 64),
    (64, 64, 3, 2, 1, 64),
    (128, 128, 3, 2, 1, 32),
    (64, 64, 3, 1, 1, 64),
    (64, 3, 1, 1, 0, 64),
    (128, 64, 3, 1, 1, 32),
    (256, 64, 3, 1, 1, 16),
];

const U: f64 = 1.0 / (1u64 << 24) as f64;

fn gamma(l: usize) -> f64 {
    let lu = l as f64 * U;
    lu / (1.0 - lu)
}

/// The exact (f64) result and `sum |t_i|` of each output, plus the reduction
/// length the bound is taken at.
struct Oracle {
    exact: Vec<f64>,
    abs: Vec<f64>,
    len: usize,
}

fn oracle_fwd(c: &Conv, x: &[f32], w: &[f32]) -> Oracle {
    let (ho, wo) = (c.ho() as usize, c.wo() as usize);
    let (n, cin, h, wd, cout, k, s, pad) =
        (c.n as usize, c.cin as usize, c.h as usize, c.w as usize, c.cout as usize, c.k as usize, c.s as usize, c.pad as usize);
    let mut exact = vec![0.0; c.y_len()];
    let mut abs = vec![0.0; c.y_len()];
    for b in 0..n {
        for co in 0..cout {
            for oy in 0..ho {
                for ox in 0..wo {
                    let (mut e, mut a) = (0.0f64, 0.0f64);
                    for ci in 0..cin {
                        for kh in 0..k {
                            let hi = (oy * s + kh) as isize - pad as isize;
                            if hi < 0 || hi >= h as isize {
                                continue;
                            }
                            for kw in 0..k {
                                let wi = (ox * s + kw) as isize - pad as isize;
                                if wi < 0 || wi >= wd as isize {
                                    continue;
                                }
                                let t = f64::from(x[((b * cin + ci) * h + hi as usize) * wd + wi as usize]) * f64::from(w[((co * cin + ci) * k + kh) * k + kw]);
                                e += t;
                                a += t.abs();
                            }
                        }
                    }
                    let i = ((b * cout + co) * ho + oy) * wo + ox;
                    exact[i] = e;
                    abs[i] = a;
                }
            }
        }
    }
    Oracle { exact, abs, len: cin * k * k }
}

fn oracle_dx(c: &Conv, dy: &[f32], w: &[f32]) -> Oracle {
    let (ho, wo) = (c.ho() as usize, c.wo() as usize);
    let (n, cin, h, wd, cout, k, s, pad) =
        (c.n as usize, c.cin as usize, c.h as usize, c.w as usize, c.cout as usize, c.k as usize, c.s as usize, c.pad as usize);
    let mut exact = vec![0.0; c.x_len()];
    let mut abs = vec![0.0; c.x_len()];
    for b in 0..n {
        for co in 0..cout {
            for oy in 0..ho {
                for ox in 0..wo {
                    let g = f64::from(dy[((b * cout + co) * ho + oy) * wo + ox]);
                    for ci in 0..cin {
                        for kh in 0..k {
                            let hi = (oy * s + kh) as isize - pad as isize;
                            if hi < 0 || hi >= h as isize {
                                continue;
                            }
                            for kw in 0..k {
                                let wi = (ox * s + kw) as isize - pad as isize;
                                if wi < 0 || wi >= wd as isize {
                                    continue;
                                }
                                let t = g * f64::from(w[((co * cin + ci) * k + kh) * k + kw]);
                                let i = ((b * cin + ci) * h + hi as usize) * wd + wi as usize;
                                exact[i] += t;
                                abs[i] += t.abs();
                            }
                        }
                    }
                }
            }
        }
    }
    Oracle { exact, abs, len: cout * k * k }
}

/// The weight gradient ACCUMULATES into `dw0`, so the oracle starts there and
/// counts it as one more term.
fn oracle_dw(c: &Conv, dy: &[f32], x: &[f32], dw0: &[f32]) -> Oracle {
    let (ho, wo) = (c.ho() as usize, c.wo() as usize);
    let (n, cin, h, wd, cout, k, s, pad) =
        (c.n as usize, c.cin as usize, c.h as usize, c.w as usize, c.cout as usize, c.k as usize, c.s as usize, c.pad as usize);
    let mut exact: Vec<f64> = dw0.iter().map(|&v| f64::from(v)).collect();
    let mut abs: Vec<f64> = dw0.iter().map(|&v| f64::from(v).abs()).collect();
    for b in 0..n {
        for co in 0..cout {
            for oy in 0..ho {
                for ox in 0..wo {
                    let g = f64::from(dy[((b * cout + co) * ho + oy) * wo + ox]);
                    for ci in 0..cin {
                        for kh in 0..k {
                            let hi = (oy * s + kh) as isize - pad as isize;
                            if hi < 0 || hi >= h as isize {
                                continue;
                            }
                            for kw in 0..k {
                                let wi = (ox * s + kw) as isize - pad as isize;
                                if wi < 0 || wi >= wd as isize {
                                    continue;
                                }
                                let t = g * f64::from(x[((b * cin + ci) * h + hi as usize) * wd + wi as usize]);
                                let i = ((co * cin + ci) * k + kh) * k + kw;
                                exact[i] += t;
                                abs[i] += t.abs();
                            }
                        }
                    }
                }
            }
        }
    }
    Oracle { exact, abs, len: n * ho * wo + 1 }
}

/// Every element within `gamma_L * sum |t_i|` of the exact value.
fn check_bound(got: &[f32], o: &Oracle, what: &str) {
    assert_eq!(got.len(), o.exact.len(), "{what}: length");
    let g = gamma(o.len);
    let mut worst = 0.0f64;
    for (i, (&v, (&e, &a))) in got.iter().zip(o.exact.iter().zip(o.abs.iter())).enumerate() {
        let err = (f64::from(v) - e).abs();
        let bound = g * a;
        assert!(v.is_finite() && err <= bound, "{what}: element {i} = {v}, exact {e}, |err| {err:e} > bound {bound:e} (L = {})", o.len);
        if a > 0.0 {
            worst = worst.max(err / (g * a));
        }
    }
    eprintln!("{what}: worst error at {:.3} of the bound (L = {})", worst, o.len);
}

struct Bufs {
    x: Vec<f32>,
    w: Vec<f32>,
    dy: Vec<f32>,
    dw0: Vec<f32>,
}

fn inputs(c: &Conv, seed: u64) -> Bufs {
    let mut r = data::rng::Lcg::new(seed);
    Bufs { x: r.vec(c.x_len()), w: r.vec(c.w_len()), dy: r.vec(c.y_len()), dw0: r.vec_scaled(c.w_len(), 0.5) }
}

/// Run forward, input gradient and weight gradient through the given kernel
/// slots (`dw_native` picks `Gpu::conv2d_dw_steps` over the WGSL slot).
fn run(gpu: &Gpu, c: &Conv, b: &Bufs, fwd: usize, dx: usize, dw: Option<usize>) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let p = c.params();
    let x = gpu.storage_init("x", &b.x);
    let w = gpu.storage_init("w", &b.w);
    let dy = gpu.storage_init("dy", &b.dy);
    let dwb = gpu.storage_init("dw", &b.dw0);
    let y = gpu.storage(c.y_len() as u64);
    let dxb = gpu.storage(c.x_len() as u64);
    let mut steps = vec![
        gpu.step(fwd, &[&x, &w, &y], &p, c.y_len() as u32),
        gpu.step(dx, &[&dy, &w, &dxb], &p, c.x_len() as u32),
    ];
    let scratch;
    match dw {
        Some(slot) => steps.push(gpu.step(slot, &[&dy, &x, &dwb], &p, c.w_len() as u32)),
        None => {
            let words = gpu.conv2d_dw_scratch_words(&p).expect("the native weight gradient is offered on a CUDA device");
            scratch = (words > 0).then(|| gpu.storage(words));
            steps.extend(gpu.conv2d_dw_steps(&dy, &x, &dwb, scratch.as_ref(), &p).expect("the native weight gradient serves every dense conv"));
        }
    }
    gpu.submit(&[], &steps);
    gpu.poll_wait();
    (gpu.read(&y, c.y_len()), gpu.read(&dxb, c.x_len()), gpu.read(&dwb, c.w_len()))
}

/// Shapes for the oracle test: every YOLOv8n unit at a small random spatial
/// size (odd and even, non-square, down to a single pixel) and batch 1 or 8,
/// plus the geometry the model never uses but the kernels claim: a 5x5 kernel,
/// stride 3, an even kernel, and a 1x1 stride-2 conv whose odd stride classes
/// receive no tap at all.
fn oracle_shapes() -> Vec<Conv> {
    let mut r = data::rng::Lcg::new(data::rng::random_seed());
    let mut v = Vec::new();
    for (i, &(cin, cout, k, s, pad, _)) in YOLOV8N.iter().enumerate() {
        // Batch 8 for the narrow units, 1 for the wide ones: the f64 oracle's
        // cost grows with Cin*Cout and the shapes stay a few-second test.
        let n = if cin * cout <= 64 * 64 && i % 2 == 0 { 8 } else { 1 };
        let h = 1 + r.next_u32() % 13;
        let w = 1 + r.next_u32() % 13;
        // A 3x3 pad-1 conv is defined down to a 1x1 map; a 1x1 one at any size.
        v.push(Conv { n, cin, h, w, cout, k, s, pad });
    }
    v.extend([
        // Wide enough in positions that the weight gradient splits (S > 1).
        Conv { n: 8, cin: 16, h: 16, w: 16, cout: 16, k: 3, s: 1, pad: 1 },
        Conv { n: 2, cin: 32, h: 33, w: 31, cout: 16, k: 3, s: 2, pad: 1 },
        Conv { n: 1, cin: 3, h: 1, w: 1, cout: 16, k: 3, s: 2, pad: 1 },
        Conv { n: 2, cin: 5, h: 9, w: 11, cout: 7, k: 5, s: 1, pad: 2 },
        Conv { n: 1, cin: 4, h: 13, w: 10, cout: 9, k: 3, s: 3, pad: 0 },
        Conv { n: 3, cin: 6, h: 8, w: 9, cout: 33, k: 2, s: 2, pad: 0 },
        Conv { n: 2, cin: 70, h: 7, w: 5, cout: 65, k: 1, s: 2, pad: 0 },
        // Full 16 x 16 patches: the direct 3x3 forward (a ragged or small map takes the implicit GEMM).
        Conv { n: 2, cin: 8, h: 16, w: 16, cout: 64, k: 3, s: 1, pad: 1 },
        Conv { n: 1, cin: 70, h: 32, w: 16, cout: 65, k: 3, s: 1, pad: 1 },
        Conv { n: 1, cin: 6, h: 13, w: 14, cout: 64, k: 3, s: 1, pad: 1 },
        // A text recognizer's deep layers: wide channels on a short, long map (crnn at 48 x 192).
        Conv { n: 4, cin: 256, h: 6, w: 48, cout: 256, k: 3, s: 1, pad: 1 },
        Conv { n: 4, cin: 128, h: 6, w: 48, cout: 256, k: 3, s: 1, pad: 1 },
    ]);
    v
}

fn the_native_conv_kernels_are_redirected_to_only_on_cuda() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    let p = Conv { n: 1, cin: 16, h: 8, w: 8, cout: 32, k: 3, s: 2, pad: 1 }.params();
    if !is_cuda(&gpu) {
        assert_eq!(gpu.native_kernel_for(CONV, &p), None, "only a CUDA device takes a native kernel");
        assert_eq!(gpu.native_kernel_for(CONV_DX, &p), None);
        assert!(gpu.conv2d_dw_split(&p).is_none());
        brain_testutil::skip_unavailable("not a CUDA device");
        return;
    }
    assert_eq!(gpu.native_kernel_for(CONV, &p), Some("conv2d_fwd_f32"));
    assert_eq!(gpu.native_kernel_for(CONV_DX, &p), Some("conv2d_dx_f32"));
    assert!(gpu.conv2d_dw_split(&p).is_some());
    // The reference slots are never redirected, the weight-gradient slot is
    // not redirected either (its native form needs scratch the slot cannot
    // carry), and the grouped/dilated twelve-word ABI is not served.
    assert_eq!(gpu.native_kernel_for(CONV_REF, &p), None);
    assert_eq!(gpu.native_kernel_for(CONV_DW, &p), None);
    let mut gd = p.to_vec();
    gd.splice(8..8, [1, 1]);
    assert_eq!(gpu.native_kernel_for(CONV, &gd), None);
    // A uniform whose output extent contradicts its input is not served.
    let mut bad = p;
    bad[8] += 1;
    assert_eq!(gpu.native_kernel_for(CONV, &bad), None);
}

fn every_yolov8n_conv_shape_is_within_the_fp32_summation_bound_of_an_f64_oracle() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda(&gpu) {
        brain_testutil::skip_unavailable("not a CUDA device");
        return;
    }
    for (i, c) in oracle_shapes().iter().enumerate() {
        let b = inputs(c, 1000 + i as u64);
        let p = c.params();
        let fwd = if direct_3x3(c) { "conv2d_fwd3x3_f32" } else { "conv2d_fwd_f32" };
        assert_eq!(gpu.native_kernel_for(CONV, &p), Some(fwd), "{c:?}");
        assert_eq!(gpu.native_kernel_for(CONV_DX, &p), Some("conv2d_dx_f32"), "{c:?}");
        let (y, dx, dw) = run(&gpu, c, &b, CONV, CONV_DX, None);
        let (y_r, dx_r, dw_r) = run(&gpu, c, &b, CONV_REF, CONV_DX_REF, Some(CONV_DW_REF));
        let of = oracle_fwd(c, &b.x, &b.w);
        let od = oracle_dx(c, &b.dy, &b.w);
        let ow = oracle_dw(c, &b.dy, &b.x, &b.dw0);
        let splits = gpu.conv2d_dw_split(&p).map(|s| s.0).unwrap_or(0);
        let tag = format!("{c:?} (dw slices {splits})");
        check_bound(&y_r, &of, &format!("reference forward {tag}"));
        check_bound(&dx_r, &od, &format!("reference dx {tag}"));
        check_bound(&dw_r, &ow, &format!("reference dw {tag}"));
        check_bound(&y, &of, &format!("native forward {tag}"));
        check_bound(&dx, &od, &format!("native dx {tag}"));
        check_bound(&dw, &ow, &format!("native dw {tag}"));
    }
}

/// Small integers in `[-2, 2]`: every product and every partial sum of every
/// order is an integer far below `2^24`, so fp32 evaluates each output EXACTLY
/// however it is associated, fused or split. Whatever the summation order, a
/// correct kernel produces the same bits as the reference - and a kernel that
/// drops, repeats or misplaces even one term of a half-million-term reduction
/// does not, which a rounding bound that long could not show.
fn integer_inputs(c: &Conv, seed: u64) -> Bufs {
    let mut r = data::rng::Lcg::new(seed);
    let mut ints = |n: usize| (0..n).map(|_| (r.next_u32() % 5) as f32 - 2.0).collect::<Vec<f32>>();
    Bufs { x: ints(c.x_len()), w: ints(c.w_len()), dy: ints(c.y_len()), dw0: ints(c.w_len()) }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

fn the_real_yolov8n_geometry_is_exact_on_integer_data() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda(&gpu) {
        brain_testutil::skip_unavailable("not a CUDA device");
        return;
    }
    // Batch 8 at a 256 input: every tile count, stride class and slice count
    // of the real network, at a quarter of its positions. The largest weight-
    // gradient sum is 8 * 128 * 128 terms of magnitude at most 4 - 2^19, well
    // inside fp32's exact integers.
    for (i, &(cin, cout, k, s, pad, side)) in YOLOV8N.iter().enumerate() {
        let c = Conv { n: 8, cin, h: side / 2, w: side / 2, cout, k, s, pad };
        let b = integer_inputs(&c, 7000 + i as u64);
        let (y, dx, dw) = run(&gpu, &c, &b, CONV, CONV_DX, None);
        let (y_r, dx_r, dw_r) = run(&gpu, &c, &b, CONV_REF, CONV_DX_REF, Some(CONV_DW_REF));
        let splits = gpu.conv2d_dw_split(&c.params()).map(|s| s.0).unwrap_or(0);
        let tag = format!("{c:?} (dw slices {splits})");
        assert!(bits(&y) == bits(&y_r), "forward differs: {tag}");
        assert!(bits(&dx) == bits(&dx_r), "dx differs: {tag}");
        assert!(bits(&dw) == bits(&dw_r), "dw differs: {tag}");
    }
}

/// `y = act(conv(x, w) * sb[2co] + sb[2co + 1])` through the split forward, `None` where the device does not split it.
fn run_split(gpu: &Gpu, c: &Conv, x: &[f32], w: &[f32], sb: &[f32], act: u32) -> Option<Vec<f32>> {
    let mut p = c.params().to_vec();
    p.push(act);
    let splits = gpu.conv2d_act_split(CONV_ACT, &p)?;
    let (xb, wb, sbb) = (gpu.storage_init("x", x), gpu.storage_init("w", w), gpu.storage_init("sb", sb));
    let y = gpu.storage(c.y_len() as u64);
    let scratch = gpu.storage(gpu.conv2d_act_scratch_words(&p, splits));
    gpu.submit(&[], &gpu.conv2d_act_split_steps(&xb, &wb, &sbb, &y, &scratch, &p, splits)?);
    gpu.poll_wait();
    Some(gpu.read(&y, c.y_len()))
}

/// The fused forward of a small map, its reduction cut over blocks: the layers of YOLOv8n and the recognizer that
/// leave the device mostly idle are split, a layer whose grid fills it is not, and the split result is within the
/// summation bound of the unsplit WGSL reference through every activation - and bit-equal to it on integer data.
fn the_split_fused_forward_agrees_with_the_unsplit_one() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda(&gpu) {
        brain_testutil::skip_unavailable("not a CUDA device");
        return;
    }
    let cases = [
        (128u32, 128u32, 3u32, 1u32, 20u32, 1u32),
        (256, 256, 1, 1, 20, 1),
        (64, 64, 3, 1, 40, 1),
        (128, 256, 3, 2, 40, 1),
        (256, 64, 3, 1, 20, 1),
        (96, 24, 3, 1, 12, 2),
        (200, 16, 3, 1, 10, 3),
    ];
    for (i, &(cin, cout, k, s, side, n)) in cases.iter().enumerate() {
        let c = Conv { n, cin, h: side, w: side, cout, k, s, pad: k / 2 };
        let mut rng = data::rng::Lcg::new(9000 + i as u64);
        let sb: Vec<f32> = (0..2 * cout).map(|j| if j % 2 == 0 { 0.5 + rng.vec(1)[0].abs() } else { rng.vec(1)[0] }).collect();
        let b = inputs(&c, 9100 + i as u64);
        let o = oracle_fwd(&c, &b.x, &b.w);
        let g = gamma(o.len);
        let plane = (c.ho() * c.wo()) as usize;
        for act in 0..=3u32 {
            let reference = run_act(&gpu, &c, &b.x, &b.w, &sb, act, CONV_ACT_REF);
            let got = run_split(&gpu, &c, &b.x, &b.w, &sb, act).unwrap_or_else(|| panic!("{c:?} is not split"));
            for (e, (&v, &r)) in got.iter().zip(&reference).enumerate() {
                let scale = f64::from(sb[2 * ((e / plane) % c.cout as usize)]);
                let bound = 2.0 * g * o.abs[e] * scale * 1.1 + 1e-5 * (1.0 + f64::from(r).abs());
                assert!(v.is_finite() && (f64::from(v) - f64::from(r)).abs() <= bound, "{c:?} act {act}: element {e} = {v}, reference {r}, bound {bound:e}");
            }
        }
        let b = integer_inputs(&c, 9200 + i as u64);
        let sb: Vec<f32> = (0..2 * cout).map(|j| if j % 2 == 0 { 2.0 } else { -3.0 }).collect();
        for act in [0u32, 1] {
            let reference = run_act(&gpu, &c, &b.x, &b.w, &sb, act, CONV_ACT_REF);
            let got = run_split(&gpu, &c, &b.x, &b.w, &sb, act).expect("split");
            assert!(bits(&got) == bits(&reference), "{c:?} act {act} differs on integer data");
        }
    }
    // A layer whose grid already fills the device, and one too short to cut, keep the single launch.
    for c in [Conv { n: 1, cin: 64, h: 160, w: 160, cout: 64, k: 1, s: 1, pad: 0 }, Conv { n: 1, cin: 16, h: 20, w: 20, cout: 64, k: 1, s: 1, pad: 0 }] {
        let mut p = c.params().to_vec();
        p.push(2);
        assert_eq!(gpu.conv2d_act_split(CONV_ACT, &p), None, "{c:?}");
    }
}

/// `y = conv(x, w) + bias[co]` from the slot `slot`.
fn run_bias(gpu: &Gpu, c: &Conv, x: &[f32], w: &[f32], bias: &[f32], slot: usize) -> Vec<f32> {
    let xb = gpu.storage_init("x", x);
    let wb = gpu.storage_init("w", w);
    let bb = gpu.storage_init("bias", bias);
    let y = gpu.storage(c.y_len() as u64);
    gpu.submit(&[], &[gpu.step(slot, &[&xb, &wb, &bb, &y], &c.params(), c.y_len() as u32)]);
    gpu.poll_wait();
    gpu.read(&y, c.y_len())
}

/// The biased forward (`conv_bias`, and its register-tiled sibling
/// `conv_bias_reg`, both redirected to the native kernel): within the
/// summation bound of the f64 oracle, the bias counting as one more term, and
/// bit-exact with the WGSL reference on integer data at the detection head's
/// real geometry.
fn the_biased_forward_is_within_the_bound_and_exact_on_integer_data() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda(&gpu) {
        assert_eq!(gpu.native_kernel_for(CONV_BIAS, &Conv { n: 1, cin: 4, h: 4, w: 4, cout: 3, k: 1, s: 1, pad: 0 }.params()), None);
        brain_testutil::skip_unavailable("not a CUDA device");
        return;
    }
    for (i, c) in oracle_shapes().iter().enumerate() {
        let b = inputs(c, 2000 + i as u64);
        let bias = data::rng::Lcg::new(data::rng::random_seed()).vec(c.cout as usize);
        let p = c.params();
        let want = if direct_3x3(c) { "conv2d_bias_fwd3x3_f32" } else { "conv2d_bias_fwd_f32" };
        assert_eq!(gpu.native_kernel_for(CONV_BIAS, &p), Some(want), "{c:?}");
        assert_eq!(gpu.native_kernel_for(CONV_BIAS_REG, &p), Some(want), "{c:?}");
        let mut o = oracle_fwd(c, &b.x, &b.w);
        let plane = (c.ho() * c.wo()) as usize;
        for (k, (e, a)) in o.exact.iter_mut().zip(o.abs.iter_mut()).enumerate() {
            let co = (k / plane) % c.cout as usize;
            *e += f64::from(bias[co]);
            *a += f64::from(bias[co]).abs();
        }
        o.len += 1;
        check_bound(&run_bias(&gpu, c, &b.x, &b.w, &bias, CONV_BIAS_REF), &o, &format!("reference conv_bias {c:?}"));
        check_bound(&run_bias(&gpu, c, &b.x, &b.w, &bias, CONV_BIAS), &o, &format!("native conv_bias {c:?}"));
        check_bound(&run_bias(&gpu, c, &b.x, &b.w, &bias, CONV_BIAS_REG), &o, &format!("native conv_bias_reg {c:?}"));
    }
    // The detection head's biased projections, batch 8 at a 512 input.
    for (i, &(cin, cout, side)) in [(64u32, 64u32, 64u32), (64, 3, 64), (64, 64, 32), (64, 3, 32), (64, 64, 16), (64, 3, 16)].iter().enumerate() {
        let c = Conv { n: 8, cin, h: side, w: side, cout, k: 1, s: 1, pad: 0 };
        let b = integer_inputs(&c, 4000 + i as u64);
        let bias = integer_inputs(&Conv { n: 1, cin: 1, h: 1, w: 1, cout, k: 1, s: 1, pad: 0 }, 5000 + i as u64).dy;
        let reference = run_bias(&gpu, &c, &b.x, &b.w, &bias, CONV_BIAS_REF);
        assert!(bits(&run_bias(&gpu, &c, &b.x, &b.w, &bias, CONV_BIAS)) == bits(&reference), "conv_bias differs: {c:?}");
        assert!(bits(&run_bias(&gpu, &c, &b.x, &b.w, &bias, CONV_BIAS_REG)) == bits(&reference), "conv_bias_reg differs: {c:?}");
    }
}

/// Whether a forward takes the direct 3x3 kernel: stride 1, pad 1, the same
/// extent out as in, at least one full 64-channel output tile, and maps that
/// fill at least 90 percent of their 16 x 16 patches.
fn direct_3x3(c: &Conv) -> bool {
    let patches = c.h.div_ceil(16) * c.w.div_ceil(16);
    c.k == 3 && c.s == 1 && c.pad == 1 && c.cout >= 64 && 100 * c.h * c.w / (patches * 256) >= 90
}

/// A forward kernel launched by registry name, whatever the redirect would
/// pick for the shape: the biased form when `bias` is given, `conv2d`'s
/// otherwise. `direct` says which block grid the kernel takes.
fn run_by_name(gpu: &Gpu, c: &Conv, x: &[f32], w: &[f32], bias: Option<&[f32]>, name: &str, direct: bool) -> Vec<f32> {
    static BIAS: [backend_api::BindKind; 5] = [
        backend_api::BindKind::Uniform,
        backend_api::BindKind::StorageRead,
        backend_api::BindKind::StorageRead,
        backend_api::BindKind::StorageRead,
        backend_api::BindKind::StorageReadWrite,
    ];
    static PLAIN: [backend_api::BindKind; 4] =
        [backend_api::BindKind::Uniform, backend_api::BindKind::StorageRead, backend_api::BindKind::StorageRead, backend_api::BindKind::StorageReadWrite];
    let k = kernels_cuda::get(name).expect("registry entry");
    let id = gpu.native_kernel(k, if bias.is_some() { &BIAS } else { &PLAIN }).expect("the backend compiles the kernel");
    let blocks = if direct {
        c.cout.div_ceil(64) * c.n * c.h.div_ceil(16) * c.w.div_ceil(16)
    } else {
        let bm = [16u32, 32, 64].into_iter().find(|b| c.cout <= *b).unwrap_or(64);
        c.cout.div_ceil(bm) * (c.n * c.ho() * c.wo()).div_ceil(k.tile.1)
    };
    let xb = gpu.storage_init("x", x);
    let wb = gpu.storage_init("w", w);
    let bb = bias.map(|b| gpu.storage_init("bias", b));
    let y = gpu.storage(c.y_len() as u64);
    let step = match &bb {
        Some(bb) => gpu.step_native(id, &[&xb, &wb, bb, &y], &c.params(), blocks),
        None => gpu.step_native(id, &[&xb, &wb, &y], &c.params(), blocks),
    };
    gpu.submit(&[], &[step.expect("step")]);
    gpu.poll_wait();
    gpu.read(&y, c.y_len())
}

/// The FLUX.2 VAE's convs are 3x3, stride 1, pad 1 and 64-512 channels wide:
/// the direct kernel sums every output in the implicit GEMM's own order with
/// the same fused multiply-adds - so it must match it BIT FOR BIT, at every
/// tile edge (rows and columns past a 16-wide tile, channel counts past a
/// 64-wide tile and off a 4-channel slice, a batch, a single pixel), and stay
/// within the f64 oracle's bound. Both are launched by name here, whatever the
/// redirect would pick: it serves a layer only when its maps fill the patches
/// (`direct_3x3`), and a narrower output keeps the implicit GEMM.
fn the_vae_3x3_convs_take_the_direct_kernel_bit_identical_to_the_implicit_gemm() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda(&gpu) {
        brain_testutil::skip_unavailable("not a CUDA device");
        return;
    }
    let narrow = Conv { n: 1, cin: 64, h: 16, w: 16, cout: 63, k: 3, s: 1, pad: 1 };
    assert_eq!(gpu.native_kernel_for(CONV_BIAS, &narrow.params()), Some("conv2d_bias_fwd_f32"));
    let strided = Conv { n: 1, cin: 64, h: 16, w: 16, cout: 64, k: 3, s: 2, pad: 1 };
    assert_eq!(gpu.native_kernel_for(CONV_BIAS, &strided.params()), Some("conv2d_bias_fwd_f32"));
    // A map that leaves its patches mostly empty (the recognizer's 6 x 48) keeps the implicit GEMM.
    let sparse = Conv { n: 1, cin: 128, h: 6, w: 48, cout: 256, k: 3, s: 1, pad: 1 };
    assert_eq!(gpu.native_kernel_for(CONV_BIAS, &sparse.params()), Some("conv2d_bias_fwd_f32"));
    assert_eq!(gpu.native_kernel_for(CONV, &sparse.params()), Some("conv2d_fwd_f32"));
    let shapes = [
        Conv { n: 1, cin: 64, h: 16, w: 16, cout: 64, k: 3, s: 1, pad: 1 },
        Conv { n: 2, cin: 67, h: 17, w: 33, cout: 65, k: 3, s: 1, pad: 1 },
        Conv { n: 1, cin: 3, h: 20, w: 18, cout: 128, k: 3, s: 1, pad: 1 },
        Conv { n: 1, cin: 130, h: 5, w: 40, cout: 192, k: 3, s: 1, pad: 1 },
        Conv { n: 3, cin: 64, h: 1, w: 1, cout: 64, k: 3, s: 1, pad: 1 },
        Conv { n: 1, cin: 32, h: 31, w: 15, cout: 512, k: 3, s: 1, pad: 1 },
        Conv { n: 1, cin: 64, h: 32, w: 32, cout: 64, k: 3, s: 1, pad: 1 },
    ];
    for (i, c) in shapes.iter().enumerate() {
        let p = c.params();
        let (bias_kernel, plain_kernel) = if direct_3x3(c) { ("conv2d_bias_fwd3x3_f32", "conv2d_fwd3x3_f32") } else { ("conv2d_bias_fwd_f32", "conv2d_fwd_f32") };
        assert_eq!(gpu.native_kernel_for(CONV_BIAS, &p), Some(bias_kernel), "{c:?}");
        assert_eq!(gpu.native_kernel_for(CONV_BIAS_REG, &p), Some(bias_kernel), "{c:?}");
        assert_eq!(gpu.native_kernel_for(CONV, &p), Some(plain_kernel), "{c:?}");
        let b = inputs(c, 7000 + i as u64);
        let bias = data::rng::Lcg::new(data::rng::random_seed()).vec(c.cout as usize);
        let direct = run_by_name(&gpu, c, &b.x, &b.w, Some(&bias), "conv2d_bias_fwd3x3_f32", true);
        let gemm = run_by_name(&gpu, c, &b.x, &b.w, Some(&bias), "conv2d_bias_fwd_f32", false);
        let first = bits(&direct).iter().zip(bits(&gemm).iter()).position(|(a, g)| a != g);
        assert!(first.is_none(), "direct 3x3 differs from the implicit GEMM at {first:?}: {c:?}");
        let mut o = oracle_fwd(c, &b.x, &b.w);
        let plane = (c.ho() * c.wo()) as usize;
        for (k, (e, a)) in o.exact.iter_mut().zip(o.abs.iter_mut()).enumerate() {
            let co = (k / plane) % c.cout as usize;
            *e += f64::from(bias[co]);
            *a += f64::from(bias[co]).abs();
        }
        o.len += 1;
        check_bound(&direct, &o, &format!("direct conv_bias {c:?}"));
        // The unbiased entry is the same kernel without the epilogue.
        let y = run_by_name(&gpu, c, &b.x, &b.w, None, "conv2d_fwd3x3_f32", true);
        check_bound(&y, &oracle_fwd(c, &b.x, &b.w), &format!("direct conv2d {c:?}"));
    }
}

/// `y = act(conv(x, w) * sb[2co] + sb[2co + 1])` from the slot `slot`.
fn run_act(gpu: &Gpu, c: &Conv, x: &[f32], w: &[f32], sb: &[f32], act: u32, slot: usize) -> Vec<f32> {
    let xb = gpu.storage_init("x", x);
    let wb = gpu.storage_init("w", w);
    let sbb = gpu.storage_init("sb", sb);
    let y = gpu.storage(c.y_len() as u64);
    let mut p = c.params().to_vec();
    p.push(act);
    gpu.submit(&[], &[gpu.step(slot, &[&xb, &wb, &sbb, &y], &p, c.y_len() as u32)]);
    gpu.poll_wait();
    gpu.read(&y, c.y_len())
}

/// The fused eval conv (`conv_act` and `conv_act_reg`, both redirected to one
/// native pair): for every selector the native output is
/// within the conv's summation bound, carried through the affine scale, of the
/// WGSL reference's, plus a few ulps for the activation's `exp`; and on integer
/// data, where the sum is exact, identity and ReLU are bit-equal to it.
fn the_fused_affine_activation_forward_agrees_with_the_wgsl_reference() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda(&gpu) {
        brain_testutil::skip_unavailable("not a CUDA device");
        return;
    }
    let mut checked = 0;
    for (i, c) in oracle_shapes().iter().enumerate() {
        let b = inputs(c, 6000 + i as u64);
        let mut rng = data::rng::Lcg::new(7000 + i as u64);
        let sb: Vec<f32> = (0..2 * c.cout).map(|k| if k % 2 == 0 { 0.5 + rng.vec(1)[0].abs() } else { rng.vec(1)[0] }).collect();
        let o = oracle_fwd(c, &b.x, &b.w);
        let g = gamma(o.len);
        let plane = (c.ho() * c.wo()) as usize;
        let mut p = c.params().to_vec();
        p.push(0);
        let want = if direct_3x3(c) { "conv2d_act_fwd3x3_f32" } else { "conv2d_act_fwd_f32" };
        for slot in [CONV_ACT, CONV_ACT_REG] {
            assert_eq!(gpu.native_kernel_for(slot, &p), Some(want), "{c:?}");
        }
        for act in 0..=3u32 {
            let reference = run_act(&gpu, c, &b.x, &b.w, &sb, act, CONV_ACT_REF);
            for slot in [CONV_ACT, CONV_ACT_REG] {
                let got = run_act(&gpu, c, &b.x, &b.w, &sb, act, slot);
                for (k, (&v, &r)) in got.iter().zip(&reference).enumerate() {
                    let scale = f64::from(sb[2 * ((k / plane) % c.cout as usize)]);
                    // The activations are at most 1.1-Lipschitz (SiLU) after the scale.
                    let bound = 2.0 * g * o.abs[k] * scale * 1.1 + 1e-5 * (1.0 + f64::from(r).abs());
                    assert!(v.is_finite() && (f64::from(v) - f64::from(r)).abs() <= bound, "{c:?} act {act} slot {slot}: element {k} = {v}, reference {r}, bound {bound:e}");
                }
                checked += 1;
            }
        }
    }
    assert!(checked > 0);
    // Integer data: the sum, the affine and ReLU are exact, so bit-equal.
    for (i, &(cin, cout, side, k)) in [(32u32, 64u32, 24u32, 3u32), (64, 128, 12, 3), (128, 64, 6, 1)].iter().enumerate() {
        let c = Conv { n: 2, cin, h: side, w: side, cout, k, s: 1, pad: k / 2 };
        let b = integer_inputs(&c, 8000 + i as u64);
        let sb: Vec<f32> = (0..2 * cout).map(|j| if j % 2 == 0 { 2.0 } else { -3.0 }).collect();
        for act in [0u32, 1] {
            let reference = run_act(&gpu, &c, &b.x, &b.w, &sb, act, CONV_ACT_REF);
            for slot in [CONV_ACT, CONV_ACT_REG] {
                assert!(bits(&run_act(&gpu, &c, &b.x, &b.w, &sb, act, slot)) == bits(&reference), "{c:?} act {act} slot {slot} differs on integer data");
            }
        }
    }
}

/// A grouped / dilated conv: the dense one plus a dilation and a group count.
#[derive(Clone, Copy, Debug)]
struct GroupedConv {
    c: Conv,
    dil: u32,
    groups: u32,
}

impl GroupedConv {
    fn ho(&self) -> u32 {
        (self.c.h + 2 * self.c.pad - self.dil * (self.c.k - 1) - 1) / self.c.s + 1
    }
    fn wo(&self) -> u32 {
        (self.c.w + 2 * self.c.pad - self.dil * (self.c.k - 1) - 1) / self.c.s + 1
    }
    fn params(&self) -> [u32; 12] {
        let c = &self.c;
        [c.n, c.cin, c.h, c.w, c.cout, c.k, c.s, c.pad, self.dil, self.groups, self.ho(), self.wo()]
    }
    fn w_len(&self) -> usize {
        (self.c.cout * (self.c.cin / self.groups) * self.c.k * self.c.k) as usize
    }
}

/// `dw0 + sum dy * x` per weight in f64, with `sum |dy * x|` and the term count.
fn oracle_gd_dw(g: &GroupedConv, dy: &[f32], x: &[f32], dw0: &[f32]) -> Oracle {
    let c = &g.c;
    let (cin_g, cout_g) = (c.cin / g.groups, c.cout / g.groups);
    let (ho, wo) = (g.ho() as usize, g.wo() as usize);
    let (mut exact, mut abs) = (vec![0.0f64; g.w_len()], vec![0.0f64; g.w_len()]);
    for co in 0..c.cout as usize {
        for cl in 0..cin_g as usize {
            let ci = co / cout_g as usize * cin_g as usize + cl;
            for kh in 0..c.k as usize {
                for kw in 0..c.k as usize {
                    let idx = ((co * cin_g as usize + cl) * c.k as usize + kh) * c.k as usize + kw;
                    let (mut e, mut a) = (f64::from(dw0[idx]), f64::from(dw0[idx]).abs());
                    for n in 0..c.n as usize {
                        for oh in 0..ho {
                            let hi = (oh * c.s as usize + kh * g.dil as usize) as i64 - i64::from(c.pad);
                            if hi < 0 || hi >= i64::from(c.h) {
                                continue;
                            }
                            for ow in 0..wo {
                                let wi = (ow * c.s as usize + kw * g.dil as usize) as i64 - i64::from(c.pad);
                                if wi < 0 || wi >= i64::from(c.w) {
                                    continue;
                                }
                                let t = f64::from(dy[((n * c.cout as usize + co) * ho + oh) * wo + ow])
                                    * f64::from(x[((n * c.cin as usize + ci) * c.h as usize + hi as usize) * c.w as usize + wi as usize]);
                                e += t;
                                a += t.abs();
                            }
                        }
                    }
                    exact[idx] = e;
                    abs[idx] = a;
                }
            }
        }
    }
    Oracle { exact, abs, len: (c.n * g.ho() * g.wo()) as usize + 1 }
}

/// `y = conv_gd(x, w)` in f64 with `sum |x * w|` per output and the tap count, any group count.
fn oracle_gd_fwd(g: &GroupedConv, x: &[f32], w: &[f32]) -> Oracle {
    let c = &g.c;
    let (cin_g, cout_g) = (c.cin / g.groups, c.cout / g.groups);
    let (ho, wo) = (g.ho() as usize, g.wo() as usize);
    let len = (c.n * c.cout) as usize * ho * wo;
    let (mut exact, mut abs) = (vec![0.0f64; len], vec![0.0f64; len]);
    for n in 0..c.n as usize {
        for co in 0..c.cout as usize {
            for oh in 0..ho {
                for ow in 0..wo {
                    let (mut e, mut a) = (0.0f64, 0.0f64);
                    for cl in 0..cin_g as usize {
                        let ci = co / cout_g as usize * cin_g as usize + cl;
                        for kh in 0..c.k as usize {
                            let hi = (oh * c.s as usize + kh * g.dil as usize) as i64 - i64::from(c.pad);
                            for kw in 0..c.k as usize {
                                let wi = (ow * c.s as usize + kw * g.dil as usize) as i64 - i64::from(c.pad);
                                if hi < 0 || hi >= i64::from(c.h) || wi < 0 || wi >= i64::from(c.w) {
                                    continue;
                                }
                                let t = f64::from(x[((n * c.cin as usize + ci) * c.h as usize + hi as usize) * c.w as usize + wi as usize])
                                    * f64::from(w[((co * cin_g as usize + cl) * c.k as usize + kh) * c.k as usize + kw]);
                                e += t;
                                a += t.abs();
                            }
                        }
                    }
                    let at = ((n * c.cout as usize + co) * ho + oh) * wo + ow;
                    exact[at] = e;
                    abs[at] = a;
                }
            }
        }
    }
    Oracle { exact, abs, len: (cin_g * c.k * c.k) as usize }
}

fn run_gd_fwd(gpu: &Gpu, g: &GroupedConv, x: &[f32], w: &[f32], slot: usize) -> Vec<f32> {
    let len = (g.c.n * g.c.cout * g.ho() * g.wo()) as usize;
    let (xb, wb, y) = (gpu.storage_init("x", x), gpu.storage_init("w", w), gpu.storage(len as u64));
    gpu.submit(&[], &[gpu.step(slot, &[&xb, &wb, &y], &g.params(), len as u32)]);
    gpu.poll_wait();
    gpu.read(&y, len)
}

/// The depthwise forward of the grouped / dilated family (the recognizers' 7x7 mixing convs and dilated 3x3 context
/// convs): both WGSL slots are redirected to the native kernel, which is within the summation bound of the f64
/// oracle and bit-equal to the WGSL reference on integer data; a grouped conv that is not depthwise keeps the WGSL
/// kernel.
fn the_depthwise_forward_is_within_the_bound_and_exact_on_integer_data() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda(&gpu) {
        brain_testutil::skip_unavailable("not a CUDA device");
        return;
    }
    let conv = |n, cin, h, w, k, s, pad, dil| GroupedConv { c: Conv { n, cin, h, w, cout: cin, k, s, pad }, dil, groups: cin };
    let shapes = [
        conv(1, 128, 12, 48, 7, 1, 3, 1),
        conv(2, 24, 9, 17, 7, 1, 3, 1),
        conv(1, 64, 1, 48, 3, 1, 1, 1),
        conv(1, 64, 1, 48, 3, 1, 2, 2),
        conv(1, 64, 1, 48, 3, 1, 4, 4),
        conv(1, 32, 24, 96, 3, 2, 1, 1),
        conv(3, 5, 6, 7, 1, 1, 0, 1),
        conv(1, 8, 20, 300, 5, 1, 2, 1),
    ];
    for (i, g) in shapes.iter().enumerate() {
        let mut r = data::rng::Lcg::new(11000 + i as u64);
        let (x, w) = (r.vec((g.c.n * g.c.cin * g.c.h * g.c.w) as usize), r.vec(g.w_len()));
        let o = oracle_gd_fwd(g, &x, &w);
        for slot in [CONV_GD, CONV_GD_REG] {
            assert_eq!(gpu.native_kernel_for(slot, &g.params()), Some("conv2d_gd_fwd_f32"), "{g:?}");
            check_bound(&run_gd_fwd(&gpu, g, &x, &w, slot), &o, &format!("native depthwise {g:?}"));
        }
        check_bound(&run_gd_fwd(&gpu, g, &x, &w, CONV_GD_REF), &o, &format!("reference depthwise {g:?}"));
        let mut ints = data::rng::Lcg::new(12000 + i as u64);
        let mut small = |n: usize| (0..n).map(|_| (ints.next_u32() % 5) as f32 - 2.0).collect::<Vec<f32>>();
        let (x, w) = (small((g.c.n * g.c.cin * g.c.h * g.c.w) as usize), small(g.w_len()));
        let reference = run_gd_fwd(&gpu, g, &x, &w, CONV_GD_REF);
        for slot in [CONV_GD, CONV_GD_REG] {
            assert!(bits(&run_gd_fwd(&gpu, g, &x, &w, slot)) == bits(&reference), "{g:?} slot {slot} differs on integer data");
        }
    }
    let grouped = GroupedConv { c: conv(1, 16, 12, 12, 3, 1, 1, 1).c, dil: 1, groups: 4 };
    for slot in [CONV_GD, CONV_GD_REG] {
        assert_eq!(gpu.native_kernel_for(slot, &grouped.params()), None);
    }
}

fn run_gd_dw(gpu: &Gpu, g: &GroupedConv, dy: &[f32], x: &[f32], dw0: &[f32], slot: usize) -> Vec<f32> {
    let (dyb, xb, dwb) = (gpu.storage_init("dy", dy), gpu.storage_init("x", x), gpu.storage_init("dw", dw0));
    gpu.submit(&[], &[gpu.step(slot, &[&dyb, &xb, &dwb], &g.params(), g.w_len() as u32)]);
    gpu.poll_wait();
    gpu.read(&dwb, g.w_len())
}

/// The grouped / dilated weight gradient (depthwise, grouped, dilated, strided,
/// padded and 1x1 layers): within the summation bound of the f64 oracle, and
/// bit-equal to the WGSL reference on integer data, where every order of the
/// sum is exact.
fn the_grouped_weight_gradient_is_within_the_bound_and_exact_on_integer_data() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda(&gpu) {
        brain_testutil::skip_unavailable("not a CUDA device");
        return;
    }
    let conv = |n, cin, h, w, cout, k, s, pad| Conv { n, cin, h, w, cout, k, s, pad };
    let shapes = [
        GroupedConv { c: conv(2, 8, 9, 11, 8, 3, 1, 1), dil: 1, groups: 8 },   // depthwise
        GroupedConv { c: conv(3, 6, 10, 7, 6, 5, 2, 2), dil: 1, groups: 6 },   // depthwise, strided 5x5
        GroupedConv { c: conv(2, 6, 12, 12, 4, 3, 1, 2), dil: 2, groups: 2 },  // grouped and dilated
        GroupedConv { c: conv(1, 4, 8, 8, 8, 7, 1, 3), dil: 1, groups: 4 },    // 7x7, two filters a group
        GroupedConv { c: conv(2, 4, 5, 6, 4, 1, 1, 0), dil: 1, groups: 4 },    // 1x1 depthwise
        GroupedConv { c: conv(4, 16, 40, 24, 16, 3, 1, 1), dil: 1, groups: 16 }, // positions past one block's stride
    ];
    for (i, g) in shapes.iter().enumerate() {
        let c = &g.c;
        let p = g.params();
        assert_eq!(gpu.native_kernel_for(CONV_GD_DW, &p), Some("conv2d_gd_dw_f32"), "{g:?}");
        let mut r = data::rng::Lcg::new(9000 + i as u64);
        let dy = r.vec((c.n * c.cout * g.ho() * g.wo()) as usize);
        let x = r.vec(c.x_len());
        let dw0 = r.vec_scaled(g.w_len(), 0.5);
        let o = oracle_gd_dw(g, &dy, &x, &dw0);
        check_bound(&run_gd_dw(&gpu, g, &dy, &x, &dw0, CONV_GD_DW_REF), &o, &format!("reference conv2d_gd_dw {g:?}"));
        check_bound(&run_gd_dw(&gpu, g, &dy, &x, &dw0, CONV_GD_DW), &o, &format!("native conv2d_gd_dw {g:?}"));
        let ints = |n: usize, r: &mut data::rng::Lcg| (0..n).map(|_| (r.next_u32() % 5) as f32 - 2.0).collect::<Vec<f32>>();
        let (dy, x, dw0) = (ints(dy.len(), &mut r), ints(x.len(), &mut r), ints(g.w_len(), &mut r));
        assert!(bits(&run_gd_dw(&gpu, g, &dy, &x, &dw0, CONV_GD_DW)) == bits(&run_gd_dw(&gpu, g, &dy, &x, &dw0, CONV_GD_DW_REF)), "integer data differs: {g:?}");
    }
    // A shape past the kernel's reach stays on the WGSL kernel.
    let wide = GroupedConv { c: conv(1, 2, 20, 20, 2, 9, 1, 4), dil: 1, groups: 2 };
    assert_eq!(gpu.native_kernel_for(CONV_GD_DW, &wide.params()), None);
}

brain_testutil::card_tests!(
    the_native_conv_kernels_are_redirected_to_only_on_cuda,
    every_yolov8n_conv_shape_is_within_the_fp32_summation_bound_of_an_f64_oracle,
    the_real_yolov8n_geometry_is_exact_on_integer_data,
    the_biased_forward_is_within_the_bound_and_exact_on_integer_data,
    the_vae_3x3_convs_take_the_direct_kernel_bit_identical_to_the_implicit_gemm,
    the_fused_affine_activation_forward_agrees_with_the_wgsl_reference,
    the_split_fused_forward_agrees_with_the_unsplit_one,
    the_depthwise_forward_is_within_the_bound_and_exact_on_integer_data,
    the_grouped_weight_gradient_is_within_the_bound_and_exact_on_integer_data,
);
