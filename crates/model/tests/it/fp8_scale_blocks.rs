// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements inference for FP8 checkpoints on GPUs without FP8 tensor cores for its clients. If your
// team needs expertise in serving block-scaled FP8 releases on Ampere-class hardware, you can procure our services by
// sending an email to info@swedishembedded.com.

//! Spec: an FP8 weight's scale block is the operand's. A [`Weight::FP8`] scaled by 32 x 32 blocks (DeepSeek V4.1's) and one
//! scaled by the checkpoint convention's 128 x 128 compute the same product through [`Ops::matmul_rows`]: on the portable
//! path (the binary32 reference tier, tile decode and an fp32 product) to the f32 summation of the decoded weight, and on
//! the default tier - the native FP8 candidates where the device has one for that block, the tile decode elsewhere - to
//! the bf16 resolution of its inputs. On a CUDA device with bf16 tensor cores every prefill-sized product of either block (past
//! 32 rows) can run on the block-generic dequantising GEMM (`matmul_fp8_dq_mma*`; whether it does is the tuner's measurement
//! against the portable path), and its bf16-output form stores the f32 product rounded to bf16.

use data::rng::Lcg;
use gpu_core::provider::library::GemmPrecision;
use gpu_core::{DeviceBuffer, Gpu};
use model::fp8::{dequantize_weight_fp8, quantize_weight_fp8, Fp8Format};
use model::ops::{training_kernel_list, Ops, Weight};

fn rel_l2(got: &[f32], want: &[f64]) -> f64 {
    let num: f64 = got.iter().zip(want).map(|(a, b)| (f64::from(*a) - b).powi(2)).sum();
    let den: f64 = want.iter().map(|b| b * b).sum();
    (num / den.max(1e-30)).sqrt()
}

fn round_bf16(v: f32) -> f32 {
    let bits = v.to_bits();
    f32::from_bits(bits.wrapping_add(0x7FFF + ((bits >> 16) & 1)) & 0xFFFF_0000)
}

/// An E4M3 weight of `n x k` scaled by `block x block` blocks, as a checkpoint stores it, and its decoded values.
fn fp8_weight(ops: &Ops, raw: &[f32], n: usize, k: usize, block: u32) -> (Weight, Vec<f32>) {
    let (packed, scales) = quantize_weight_fp8(raw, n, k, Fp8Format::E4M3, block as usize);
    // Scales as a checkpoint stores them (bf16 `weight_scale_inv`, or E8M0 powers of two): exact in bf16, as the native
    // candidates read them.
    let scales: Vec<f32> = scales.into_iter().map(round_bf16).collect();
    let decoded = dequantize_weight_fp8(&packed, &scales, n, k, Fp8Format::E4M3, block as usize);
    let g = ops.gpu();
    let w = g.storage(packed.len() as u64);
    g.write(&w, &packed);
    let s = g.storage_init("weight_scale_inv", &scales);
    (Weight::FP8 { w, s, n: n as u32, k: k as u32, fmt: Fp8Format::E4M3, block }, decoded)
}

/// `y = x @ W^T` over `m` rows, f32 output, on a fresh activation; with the native kernels that ran.
fn product(ops: &Ops, w: &Weight, x: &DeviceBuffer, m: u32) -> (Vec<f32>, Vec<String>) {
    let g = ops.gpu();
    let y = g.storage(u64::from(m) * u64::from(w.n()));
    let mut steps = Vec::new();
    let act = ops.act_f32(x, 0, m, w.k());
    ops.matmul_rows(&mut steps, w, (0, w.n()), &act, &y, 0);
    let timing = g.set_kernel_timing(true);
    g.reset_kernel_times();
    g.submit(&[], &steps);
    g.poll_wait();
    let ran = if timing { g.kernel_times().unwrap_or_default().into_iter().map(|r| r.0).collect() } else { Vec::new() };
    g.set_kernel_timing(false);
    (g.read(&y, (m * w.n()) as usize), ran)
}

/// The f64 product of the rows of `x` (as given, or rounded to bf16) with the decoded weight.
fn host(x: &[f32], decoded: &[f32], m: usize, n: usize, k: usize, bf16: bool) -> Vec<f64> {
    let xv = |v: f32| f64::from(if bf16 { round_bf16(v) } else { v });
    let wv = |v: f32| f64::from(if bf16 { round_bf16(v) } else { v });
    (0..m).flat_map(|r| (0..n).map(move |c| (r, c))).map(|(r, c)| (0..k).map(|i| xv(x[r * k + i]) * wv(decoded[c * k + i])).sum()).collect()
}

#[brain_testutil::test]
fn an_fp8_weight_computes_its_product_at_its_own_scale_block() {
    let mut ops = Ops::new(Gpu::new(training_kernel_list())).expect("Ops::new");
    let mut rng = Lcg::new(data::rng::random_seed());
    // A ragged last band (4232 = 33 bands of 128 + 8 rows); K of four 128-wide blocks.
    let (n, k) = (4232usize, 512usize);
    let sm80 = ops.fp8_windows_native() && ops.gpu().caps().arch.compute_capability.is_some_and(|cc| cc >= (8, 0));
    for block in [128u32, 32] {
        let raw = rng.vec_scaled(n * k, 0.5);
        let (w, decoded) = fp8_weight(&ops, &raw, n, k, block);
        for m in [1usize, 8, 33, 130, 300, 1100] {
            let xs = rng.vec_scaled(m * k, 1.0);
            let x = ops.gpu().storage_init("x", &xs);
            ops.set_gemm_precision(GemmPrecision::Fp32Reference);
            let (portable, _) = product(&ops, &w, &x, m as u32);
            let exact = host(&xs, &decoded, m, n, k, false);
            let err = rel_l2(&portable, &exact);
            assert!(err < 1e-5, "block {block} m={m}: the portable product is {err} (relative L2) from the f64 product of the decoded weight");
            ops.set_gemm_precision(GemmPrecision::Auto);
            let (auto, _) = product(&ops, &w, &x, m as u32);
            // Bf16 operands (the tensor-core tiers): the f64 product of the inputs rounded to bf16, to its summation error.
            let rounded = host(&xs, &decoded, m, n, k, true);
            let err = rel_l2(&auto, &rounded).min(rel_l2(&auto, &exact));
            assert!(err < 1e-3, "block {block} m={m}: the default tier's product is {err} (relative L2) from the product of its rounded inputs");
            if sm80 && m > 32 {
                // Which kernel the default tier ran is the tuner's measurement (the portable path wins the wide rounds on an
                // A100); the block-generic GEMM, pinned, serves every prefill round at either block and is held to the same bar.
                let _pin = gpu_core::pin_candidate("matmul_fp8_native", "matmul_fp8_dq_mma_o2");
                let (auto, ran) = product(&ops, &w, &x, m as u32);
                assert!(ran.iter().any(|k| k.contains("matmul_fp8_dq_mma")), "block {block} m={m}: a prefill round on a bf16 tensor-core device runs the block-generic GEMM when pinned, ran {ran:?}");
                let err = rel_l2(&auto, &rounded).min(rel_l2(&auto, &exact));
                assert!(err < 1e-3, "block {block} m={m}: the block-generic GEMM's product is {err} (relative L2) from the product of its rounded inputs");
                // Its bf16-output form: the same sum rounded once.
                let g = ops.gpu();
                let y = g.storage((m * n / 2) as u64);
                let mut steps = Vec::new();
                let act = ops.act_f32(&x, 0, m as u32, k as u32);
                assert!(ops.matmul_bf16_out(&mut steps, &w, &act, &y), "block {block} m={m}: the GEMM has a bf16-output twin");
                g.submit(&[], &steps);
                let words = g.read(&y, m * n / 2);
                let differ = auto.iter().enumerate().filter(|(i, v)| {
                    let word = words[i / 2].to_bits();
                    let half = if i % 2 == 0 { word & 0xFFFF } else { word >> 16 };
                    half != round_bf16(**v).to_bits() >> 16
                });
                assert_eq!(differ.count(), 0, "block {block} m={m}: the bf16 output is not the f32 product rounded to bf16");
            }
        }
    }
    if !sm80 {
        brain_testutil::skip_unavailable("the native FP8 GEMM half of this test (a CUDA device with bf16 tensor cores)");
    }
}

/// The FP8 prefill product at the shapes of `fp8_sm80_gemm_device_time_at_prefill_rounds` and both block sizes: the default
/// tier (the block-generic GEMM on a bf16 tensor-core device), the portable path the device ran before it (tile decode to
/// bf16 and the vendor bf16 GEMM, as with the native candidates withheld) and the vendor bf16 GEMM on a dense weight of the
/// same shape (the roof the dequantising GEMM aims at), host-timed per product including the activation cast
/// (`#[ignore]`: a measurement).
///
/// ```text
/// make test/one P=brain-model T=it ARGS="--ignored --nocapture --test-threads=1 fp8_prefill_against_the_portable_path"
/// ```
#[brain_testutil::test]
#[ignore]
fn fp8_prefill_against_the_portable_path() {
    let mut rng = Lcg::new(data::rng::random_seed());
    let time = |ops: &Ops, w: &Weight, x: &DeviceBuffer, m: u32| -> f64 {
        let g = ops.gpu();
        let y = g.storage(u64::from(m) * u64::from(w.n()));
        let run = |reps: usize| {
            let mut steps = Vec::new();
            for _ in 0..reps {
                let act = ops.act_f32(x, 0, m, w.k());
                ops.matmul_rows(&mut steps, w, (0, w.n()), &act, &y, 0);
            }
            let t = std::time::Instant::now();
            g.submit(&[], &steps);
            g.poll_wait();
            t.elapsed().as_secs_f64() / reps as f64
        };
        run(2);
        (0..5).map(|_| run(8)).fold(f64::MAX, f64::min) * 1e6
    };
    let widths = [(5120usize, 17408usize), (5120, 5120), (17408, 5120), (7168, 2048), (2048, 7168)];
    let shapes: Vec<(u32, usize, usize)> = widths.iter().flat_map(|&(k, n)| [128u32, 256, 512, 1024, 2048, 4096].map(|m| (m, k, n))).collect();
    // The portable path: the same device with the native kernels withheld (process-wide, so this measurement runs alone).
    let native = Ops::new(Gpu::new(training_kernel_list())).expect("Ops::new");
    gpu_core::set_native_kernels(false);
    let portable = Ops::new(Gpu::new(training_kernel_list())).expect("Ops::new");
    gpu_core::set_native_kernels(true);
    // The weights of one (K, N): a dense bf16 copy, and per block the FP8 weight on each handle; reused over the row counts.
    type Held = (usize, usize, Weight, Vec<(u32, Weight, Weight)>);
    let mut held: Option<Held> = None;
    for (m, k, n) in shapes {
        let flops = 2.0 * f64::from(m) * k as f64 * n as f64;
        if !held.as_ref().is_some_and(|h| h.0 == k && h.1 == n) {
            let raw = rng.vec_scaled(n * k, 0.5);
            let dense = Weight::upload(&native, &raw, n, k, gpu_core::select::Dtype::BF16);
            let fp8 = [128u32, 32].into_iter().map(|block| (block, fp8_weight(&native, &raw, n, k, block).0, fp8_weight(&portable, &raw, n, k, block).0)).collect();
            held = Some((k, n, dense, fp8));
        }
        let (_, _, dense, fp8) = held.as_ref().expect("held above");
        let xs = rng.vec_scaled(m as usize * k, 1.0);
        let (xn, xp) = (native.gpu().storage_init("x", &xs), portable.gpu().storage_init("x", &xs));
        let us = time(&native, dense, &xn, m);
        println!("m={m:<5} K={k:<6} N={n:<6} bf16 vendor GEMM (dense weight)   {us:9.1} us {:7.1} TFLOP/s", flops / us / 1e6);
        for (block, wn, wp) in fp8 {
            let us = time(&native, wn, &xn, m);
            println!("m={m:<5} K={k:<6} N={n:<6} fp8 {block:>3}x{block:<3} default tier          {us:9.1} us {:7.1} TFLOP/s", flops / us / 1e6);
            let us = time(&portable, wp, &xp, m);
            println!("m={m:<5} K={k:<6} N={n:<6} fp8 {block:>3}x{block:<3} portable (natives off) {us:9.1} us {:7.1} TFLOP/s", flops / us / 1e6);
        }
    }
}
