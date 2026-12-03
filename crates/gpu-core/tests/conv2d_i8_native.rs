// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The gate for the native int8 convolution (`kernels_cuda`, `cu/conv2d_i8.cu`) that
//! `Gpu::conv2d_i8_steps` builds: the activation quantiser, the dp4a forward with its dequantising
//! epilogue, and the split forward with its reduction.
//!
//! Swedish Embedded AB implements low-latency int8 inference for convolutional detectors on GPUs
//! without tensor cores. If your team needs expertise in bringing a vision model onto the packed
//! dot product of the card it already owns, you can procure our services by sending an email to
//! info@swedishembedded.com.
//!
//! # The bar
//!
//! The integer sum of a convolution is exact in any order, so the host oracle (an `i64` sum over
//! the same quantised operands) is matched to the bit when the epilogue is the identity with unit
//! scale. Where the epilogue dequantises and applies an activation, the only fp32 rounding left is
//! the affine's single fused multiply-add and the activation's own: each output is held to a
//! relative bound of 1e-6 (SiLU and sigmoid through `exp`, a few ulp) of the f64 oracle plus a
//! small absolute floor. The split form must equal the whole form to the bit, whatever the run
//! count.

use gpu_core::Gpu;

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
    fn params(&self, act: u32) -> Vec<u32> {
        vec![self.n, self.cin, self.h, self.w, self.cout, self.k, self.s, self.pad, self.ho(), self.wo(), act]
    }
    fn y_len(&self) -> usize {
        (self.n * self.cout * self.ho() * self.wo()) as usize
    }
}

/// The activation quantiser's definition: `clamp(rint(x * inv_scale), -127, 127)`.
fn quantize(x: f32, inv_scale: f32) -> i8 {
    (x * inv_scale).round_ties_even().clamp(-127.0, 127.0) as i8
}

/// Packs four consecutive `i8` of `q` (zero past its end) into the little-endian word the kernels read.
fn word(q: &[i8]) -> u32 {
    (0..4).fold(0u32, |w, j| w | u32::from(q.get(j).copied().unwrap_or(0) as u8) << (8 * j))
}

/// `[N, C, H, W]` quantised activations to channels-last words `[N*H*W, C/4]`.
fn pack_activations(c: &Conv, xq: &[i8]) -> Vec<u32> {
    let (hw, cw) = ((c.h * c.w) as usize, (c.cin / 4) as usize);
    let mut out = vec![0u32; c.n as usize * hw * cw];
    for n in 0..c.n as usize {
        for p in 0..hw {
            for g in 0..cw {
                let q: Vec<i8> = (0..4).map(|j| xq[(n * c.cin as usize + 4 * g + j) * hw + p]).collect();
                out[(n * hw + p) * cw + g] = word(&q);
            }
        }
    }
    out
}

/// `[Cout, Cin, K, K]` int8 weights to `[Cout, K*K*Cin/4]` words, tap major.
fn pack_weights(c: &Conv, w: &[i8]) -> Vec<u32> {
    let (kk, cin, cw) = ((c.k * c.k) as usize, c.cin as usize, (c.cin / 4) as usize);
    let mut out = vec![0u32; c.cout as usize * kk * cw];
    for co in 0..c.cout as usize {
        for tap in 0..kk {
            for g in 0..cw {
                let q: Vec<i8> = (0..4).map(|j| w[(co * cin + 4 * g + j) * kk + tap]).collect();
                out[(co * kk + tap) * cw + g] = word(&q);
            }
        }
    }
    out
}

/// The exact integer sum of every output, `[N, Cout, Ho, Wo]`.
fn oracle_sums(c: &Conv, xq: &[i8], w: &[i8]) -> Vec<i64> {
    let (h, wd, ho, wo, k) = (c.h as usize, c.w as usize, c.ho() as usize, c.wo() as usize, c.k as usize);
    let (cin, cout) = (c.cin as usize, c.cout as usize);
    let mut y = vec![0i64; c.y_len()];
    for n in 0..c.n as usize {
        for co in 0..cout {
            for oy in 0..ho {
                for ox in 0..wo {
                    let mut sum = 0i64;
                    for ci in 0..cin {
                        for ky in 0..k {
                            for kx in 0..k {
                                let (iy, ix) = ((oy * c.s as usize + ky) as i64 - i64::from(c.pad), (ox * c.s as usize + kx) as i64 - i64::from(c.pad));
                                if iy < 0 || ix < 0 || iy >= h as i64 || ix >= wd as i64 {
                                    continue;
                                }
                                let xv = xq[((n * cin + ci) * h + iy as usize) * wd + ix as usize];
                                sum += i64::from(xv) * i64::from(w[((co * cin + ci) * k + ky) * k + kx]);
                            }
                        }
                    }
                    y[((n * cout + co) * ho + oy) * wo + ox] = sum;
                }
            }
        }
    }
    y
}

fn activation(z: f64, act: u32) -> f64 {
    match act {
        1 => z.max(0.0),
        2 => z / (1.0 + (-z).exp()),
        3 => 1.0 / (1.0 + (-z).exp()),
        _ => z,
    }
}

/// Random int8 data over `[-range, range]`.
fn ints(n: usize, range: i32, r: &mut data::rng::Lcg) -> Vec<i8> {
    (0..n).map(|_| ((r.next_u32() % (2 * range as u32 + 1)) as i32 - range) as i8).collect()
}

struct Case {
    x: Vec<f32>,
    inv_scale: f32,
    xq: Vec<i8>,
    w: Vec<i8>,
    esb: Vec<f32>,
}

/// Activations spread over `[-2, 6)` (a post-SiLU map's range, with negative outliers clipped by the scale), a
/// calibration scale that clips a few of them, and weights over the whole int8 range.
fn case(c: &Conv, seed: u64, esb: impl Fn(usize) -> (f32, f32)) -> Case {
    let mut r = data::rng::Lcg::new(seed);
    let x: Vec<f32> = r.vec((c.n * c.cin * c.h * c.w) as usize).into_iter().map(|v| 2.0 + 4.0 * v).collect();
    let inv_scale = 127.0 / 5.0;
    let xq = x.iter().map(|&v| quantize(v, inv_scale)).collect();
    let w = ints((c.cout * c.cin * c.k * c.k) as usize, 127, &mut r);
    let esb = (0..c.cout as usize).flat_map(|co| {
        let (s, b) = esb(co);
        [s, b]
    });
    Case { x, inv_scale, xq, w, esb: esb.collect() }
}

fn run(gpu: &Gpu, c: &Conv, k: &Case, act: u32, splits: Option<u32>) -> Vec<f32> {
    let p = c.params(act);
    let (x, wq, esb) = (gpu.storage_init("x", &k.x), gpu.storage_init("wq", &pack_weights(c, &k.w).iter().map(|&w| f32::from_bits(w)).collect::<Vec<_>>()), gpu.storage_init("esb", &k.esb));
    let xq = gpu.storage(gpu.conv2d_i8_input_words(&p));
    let y = gpu.storage(c.y_len() as u64);
    let part = splits.map(|s| gpu.storage(gpu.conv2d_i8_scratch_words(&p, s)));
    let steps = gpu.conv2d_i8_steps(&x, &xq, &wq, &esb, &y, part.as_ref(), &p, k.inv_scale, splits).unwrap_or_else(|| panic!("{c:?} is not served"));
    gpu.submit(&[], &steps);
    gpu.poll_wait();
    gpu.read(&y, c.y_len())
}

/// Layers of YOLOv8n and the shapes around them: a 1x1 and a 3x3 at stride 1 and 2, both row tiles (Cout up to 32
/// and wider), a ragged channel tail (24, 80), a map whose positions are not a multiple of four, a batch of two.
const SHAPES: &[Conv] = &[
    Conv { n: 1, cin: 32, h: 40, w: 40, cout: 32, k: 1, s: 1, pad: 0 },
    Conv { n: 1, cin: 16, h: 40, w: 40, cout: 16, k: 3, s: 1, pad: 1 },
    Conv { n: 1, cin: 64, h: 40, w: 40, cout: 128, k: 3, s: 2, pad: 1 },
    Conv { n: 1, cin: 128, h: 20, w: 20, cout: 128, k: 3, s: 1, pad: 1 },
    Conv { n: 1, cin: 256, h: 20, w: 20, cout: 64, k: 3, s: 1, pad: 1 },
    Conv { n: 1, cin: 64, h: 20, w: 20, cout: 80, k: 3, s: 1, pad: 1 },
    Conv { n: 2, cin: 48, h: 13, w: 11, cout: 24, k: 3, s: 1, pad: 1 },
    Conv { n: 2, cin: 96, h: 9, w: 7, cout: 40, k: 1, s: 1, pad: 0 },
    Conv { n: 1, cin: 80, h: 17, w: 15, cout: 70, k: 5, s: 2, pad: 2 },
];

/// With a unit scale and zero shift the identity epilogue returns the integer sum itself: the dp4a
/// product, the tap gather over the padding, the channel and position tails of both row tiles and the
/// stores are exact. Operands span the whole int8 range, so sums stay below 2^24 (exactly representable)
/// by keeping the reduction short enough; the longest here is 80 * 25 = 2000 terms of at most 127^2.
fn the_integer_sums_are_exact_through_the_identity_epilogue() {
    let gpu = gpu_core::testgpu::dev(&[]);
    if !is_cuda(&gpu) {
        brain_testutil::skip_unavailable("not a CUDA device");
        return;
    }
    for (i, c) in SHAPES.iter().enumerate() {
        let k = case(c, 100 + i as u64, |_| (1.0, 0.0));
        let oracle = oracle_sums(c, &k.xq, &k.w);
        assert!(oracle.iter().all(|s| s.abs() < 1 << 24), "{c:?} would not be exact in f32");
        let got = run(&gpu, c, &k, 0, None);
        for (e, (&g, &o)) in got.iter().zip(&oracle).enumerate() {
            assert_eq!(g, o as f32, "{c:?}: element {e}");
        }
    }
}

/// The dequantising affine and each activation: every output within 1e-6 relative of the f64 oracle of
/// `act(sum * scale + shift)`, with per-channel scales and shifts that differ.
fn the_epilogue_dequantises_and_activates_within_the_fp32_bound() {
    let gpu = gpu_core::testgpu::dev(&[]);
    if !is_cuda(&gpu) {
        brain_testutil::skip_unavailable("not a CUDA device");
        return;
    }
    for (i, c) in SHAPES.iter().enumerate() {
        let esb = |co: usize| (1.0e-3 * (1.0 + (co % 7) as f32), 0.3 * (co % 5) as f32 - 0.6);
        let k = case(c, 200 + i as u64, esb);
        let oracle = oracle_sums(c, &k.xq, &k.w);
        let plane = (c.ho() * c.wo()) as usize;
        for act in 0..=3u32 {
            let got = run(&gpu, c, &k, act, None);
            for (e, (&g, &o)) in got.iter().zip(&oracle).enumerate() {
                let co = (e / plane) % c.cout as usize;
                let want = activation(o as f64 * f64::from(k.esb[2 * co]) + f64::from(k.esb[2 * co + 1]), act);
                let bound = 1e-6 * want.abs() + 1e-6;
                assert!(g.is_finite() && (f64::from(g) - want).abs() <= bound, "{c:?} act {act}: element {e} = {g}, oracle {want}");
            }
        }
    }
}

/// The quantiser: each word holds `clamp(rint(x * inv_scale), -127, 127)` of four channels at one position,
/// channels-last, exactly as the host computes it - including the clipped outliers and the ties.
fn the_quantiser_packs_channels_last_words_exactly() {
    let gpu = gpu_core::testgpu::dev(&[]);
    if !is_cuda(&gpu) {
        brain_testutil::skip_unavailable("not a CUDA device");
        return;
    }
    let c = Conv { n: 2, cin: 32, h: 7, w: 5, cout: 16, k: 1, s: 1, pad: 0 };
    let mut k = case(&c, 300, |_| (1.0, 0.0));
    // Exact ties, both signs and values far past the clip.
    for (j, v) in [0.5f32, 1.5, 2.5, -0.5, -1.5, 100.0, -100.0, 0.0].iter().enumerate() {
        k.x[j * 37] = *v / k.inv_scale;
    }
    k.xq = k.x.iter().map(|&v| quantize(v, k.inv_scale)).collect();
    let p = c.params(0);
    let (x, xq) = (gpu.storage_init("x", &k.x), gpu.storage(gpu.conv2d_i8_input_words(&p)));
    let step = gpu.fused_step(gpu_core::Fused::ConvI8Quant, &[&x, &xq], &[c.n, c.cin, c.h * c.w, gpu_core::f(k.inv_scale)]).expect("served");
    gpu.submit(&[], &[step]);
    gpu.poll_wait();
    let got: Vec<u32> = gpu.read(&xq, gpu.conv2d_i8_input_words(&p) as usize).iter().map(|v| v.to_bits()).collect();
    assert_eq!(got, pack_activations(&c, &k.xq));
}

/// A split forward is bit-identical to the whole one for every run count the device would pick and for
/// counts it would not, and the layers that leave the device idle are the ones it splits.
fn the_split_forward_is_bit_identical_to_the_whole_one() {
    let gpu = gpu_core::testgpu::dev(&[]);
    if !is_cuda(&gpu) {
        brain_testutil::skip_unavailable("not a CUDA device");
        return;
    }
    let esb = |co: usize| (2.0e-3 * (1.0 + (co % 3) as f32), 0.1 * (co % 4) as f32);
    for (i, c) in SHAPES.iter().enumerate() {
        let k = case(c, 400 + i as u64, esb);
        let whole = run(&gpu, c, &k, 2, None);
        let chosen = gpu.conv2d_i8_split(&c.params(2));
        for splits in [chosen, Some(2), Some(3)].into_iter().flatten() {
            let kw = c.k * c.k * c.cin / 4;
            // Only counts that leave no run empty are dispatched.
            let chunks = kw.div_ceil(16);
            let run_len = chunks.div_ceil(splits);
            if chunks.div_ceil(run_len) != splits {
                continue;
            }
            let part = run(&gpu, c, &k, 2, Some(splits));
            assert_eq!(part.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), whole.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{c:?} split {splits}");
        }
    }
    let small = Conv { n: 1, cin: 256, h: 20, w: 20, cout: 128, k: 3, s: 1, pad: 1 };
    assert!(gpu.conv2d_i8_split(&small.params(2)).is_some(), "a 20x20 map leaves the device idle");
    let wide = Conv { n: 1, cin: 64, h: 160, w: 160, cout: 64, k: 1, s: 1, pad: 0 };
    assert_eq!(gpu.conv2d_i8_split(&wide.params(2)), None, "a 160x160 map fills it");
}

/// A convolution the kernel does not serve is declined, never mis-computed: input channels that are not a
/// multiple of 16 (the stem), a grouped uniform, an activation selector past the four.
fn shapes_the_kernel_does_not_serve_are_declined() {
    let gpu = gpu_core::testgpu::dev(&[]);
    if !is_cuda(&gpu) {
        brain_testutil::skip_unavailable("not a CUDA device");
        return;
    }
    let stem = Conv { n: 1, cin: 3, h: 64, w: 64, cout: 16, k: 3, s: 2, pad: 1 };
    assert!(!gpu.conv2d_i8_serves(&stem.params(2)));
    let ok = Conv { n: 1, cin: 16, h: 8, w: 8, cout: 16, k: 3, s: 1, pad: 1 };
    assert!(gpu.conv2d_i8_serves(&ok.params(2)));
    assert!(!gpu.conv2d_i8_serves(&ok.params(4)));
    assert!(!gpu.conv2d_i8_serves(&ok.params(2)[..10]));
}

brain_testutil::card_tests!(
    the_integer_sums_are_exact_through_the_identity_epilogue,
    the_epilogue_dequantises_and_activates_within_the_fp32_bound,
    the_quantiser_packs_channels_last_words_exactly,
    the_split_forward_is_bit_identical_to_the_whole_one,
    shapes_the_kernel_does_not_serve_are_declined,
);
