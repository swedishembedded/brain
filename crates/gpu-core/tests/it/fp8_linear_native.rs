// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The gate for the native candidates of the FP8 linear (`matmul_fp8_dq_stream_*` for decode batches up to 128 rows,
//! `matmul_fp8_dq_wgmma` for the Hopper rounds, `matmul_fp8_dq_mma*` for the rounds of any device with bf16 tensor cores
//! and any scale block): E4M3 weight bytes times their block scale (128 x 128, or the weight's own, such as DeepSeek V4.1's
//! 32 x 32) become bf16 in registers (or shared memory), the activations are bf16 rows, the accumulation is one f32 sum
//! across K.
//!
//! Swedish Embedded AB implements tensor-core inference kernels for FP8 checkpoints for its clients. If your team needs
//! expertise in serving FP8 releases natively on Hopper without converting them, you can procure our services by sending
//! an email to info@swedishembedded.com.
//!
//! The claim is the precision admission rule of `gpu_core::native_tune`: a candidate's error against the f64 reference of
//! the STORED representation (fp32 activations as produced, weights `decode(byte) * block scale`) stays within eight times
//! the error of rounding its own inputs to their storage resolution (bf16 rows, bf16 weights). `native_check_fp8_shape`
//! applies it to a synthetic problem of any shape, so this gate covers what the autotuner's grid does not: ragged `n`
//! (a last band of fewer than 128 weight rows), row counts at every tile edge, `K` of one scale block and of many. The random
//! weight bytes cover every finite E4M3 code, the subnormals (`0x01..=0x07`) included, which the decode must get exactly.
//!
//! ```text
//! BRAIN_DEVICE=gpu1 BRAIN_BACKEND=cuda cargo test --release --offline -p brain-gpu-core --test fp8_linear_native -- --nocapture
//! ```

use gpu_core::{Gpu, NativeVerdict};

const KERNELS: &[(&str, &str)] = &[("matmul_fp8_gemv", kernels::MATMUL_FP8_GEMV)];

fn is_cuda_hopper(gpu: &Gpu) -> bool {
    gpu.kind() == "cuda" && gpu.caps().arch.compute_capability.is_some_and(|cc| cc >= kernels_cuda::WGMMA_MIN_CC)
}

/// Whether this is a CUDA device with warp-level bf16 tensor cores (compute capability 8.0): the floor of the block-generic
/// dequantising GEMM (`matmul_fp8_dq_mma*`), the FP8 candidate of a device without warpgroup MMA.
fn is_cuda_sm80(gpu: &Gpu) -> bool {
    gpu.kind() == "cuda" && gpu.caps().arch.compute_capability.is_some_and(|cc| cc >= kernels_cuda::MMA_S8_MIN_CC)
}

/// Every candidate that serves a shape passes the admission rule on it. Returns the candidates that served some shape.
fn admitted_everywhere(gpu: &Gpu, shapes: &[[u32; 3]]) -> std::collections::BTreeSet<String> {
    admitted_everywhere_at(gpu, shapes, gpu_core::FP8_BLOCK_128)
}

/// [`admitted_everywhere`] on weights scaled by `block`.
fn admitted_everywhere_at(gpu: &Gpu, shapes: &[[u32; 3]], block: gpu_core::Fp8Block) -> std::collections::BTreeSet<String> {
    let mut seen = std::collections::BTreeSet::new();
    for &params in shapes {
        let verdicts = gpu_core::native_check_fp8_shape(gpu, params, block);
        assert!(!verdicts.is_empty(), "no FP8 candidate serves m={} kg={} n={} at block {block:?}", params[0], params[1], params[2]);
        for (name, v) in &verdicts {
            seen.insert(name.clone());
            assert!(!matches!(v, NativeVerdict::Rejected(_)), "{name} at m={} kg={} n={} block {block:?}: {v:?}", params[0], params[1], params[2]);
        }
    }
    seen
}

/// The block-generic dequantising GEMM passes the admission rule at the checkpoint convention's 128 x 128 blocks and at
/// DeepSeek V4.1's 32 x 32 (and at a band of 96 rows by 32 columns, a geometry no release uses, to keep the band and column
/// indices apart), on ragged shapes: rows at every edge of its 128-row tile and of its warps' 64, a last band of weight rows
/// short of 128 and of 32, K of one 64-deep k-tile, of a ragged last scale block (K = 192 at 128-wide blocks) and of many. A
/// geometry the kernel cannot read (a band that splits a warp's 32 rows) is served by no candidate, so its product stays on
/// the portable path.
#[brain_testutil::test]
fn the_sm80_gemm_passes_the_admission_rule_on_ragged_shapes_at_both_block_sizes() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda_sm80(&gpu) {
        brain_testutil::skip_unavailable("the dequantising FP8 GEMM is registered for a CUDA device with bf16 tensor cores (compute capability 8.0)");
        return;
    }
    let mut shapes = Vec::new();
    // Ragged last bands of 17, 33 and 1 rows, narrow weights (a band or two, a ragged one of 31 rows) and rounds past 1024
    // rows: the kernel serves every shape it computes correctly, and the tuner decides by measurement where the portable path
    // is faster.
    for m in [33u32, 64, 65, 127, 128, 129, 255, 300, 1000, 1024, 1025, 2048] {
        for (kg, n) in [(16u32, 4113u32), (48, 4129), (160, 4096), (160, 4225), (1280, 5120), (160, 31), (1280, 256)] {
            shapes.push([m, kg, n]);
        }
    }
    for block in [gpu_core::FP8_BLOCK_128, (32, 32), (96, 32)] {
        let served = admitted_everywhere_at(&gpu, &shapes, block);
        assert!(served.contains("matmul_fp8_dq_mma_o2"), "the GEMM served none of the shapes at block {block:?}: {served:?}");
        if block != gpu_core::FP8_BLOCK_128 {
            assert!(served.iter().all(|k| k.starts_with("matmul_fp8_dq_mma")), "only the block-generic GEMM reads a {block:?} block: {served:?}");
        }
    }
    for block in [(16u32, 32u32), (32, 8)] {
        assert!(gpu_core::native_check_fp8_shape(&gpu, [300, 1280, 4224], block).is_empty(), "a {block:?} block is served by no candidate");
    }
    // A decode row of a 32 x 32-scaled weight: no candidate, the portable kernels keep it.
    assert!(gpu_core::native_check_fp8_shape(&gpu, [8, 1280, 4224], (32, 32)).is_empty());
}

/// The portable path the tuner times against the native candidates (the weight decoded to bf16, then the vendor bf16 GEMM)
/// passes the same admission rule on the FP8 weights at both square block sizes and on the int8 prefill slot's group-32
/// weights, on ragged shapes: a candidate that computed a wrong answer would win the classes where it is fast.
#[brain_testutil::test]
fn the_portable_path_passes_the_admission_rule_it_is_timed_under() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda_sm80(&gpu) {
        brain_testutil::skip_unavailable("the portable path the tuner times is the vendor library's bf16 GEMM, on a CUDA device with bf16 tensor cores");
        return;
    }
    // Widths whole 8-element rows, as the library's operands are (a ragged last scale band of 8 and of 40 rows).
    for m in [33u32, 129, 300, 1025] {
        for (kg, n) in [(16u32, 4104u32), (160, 40), (1280, 4096)] {
            for block in [Some(gpu_core::FP8_BLOCK_128), Some((32, 32)), None] {
                let v = gpu_core::native_check_portable(&gpu, [m, kg, n], block, false);
                assert!(matches!(v, Some(NativeVerdict::Timed { .. })), "m={m} kg={kg} n={n} block {block:?}: {v:?}");
            }
        }
    }
}

/// The bf16-output twins of the block-generic GEMM store their bases' f32 rows rounded to bf16, at both block sizes.
#[brain_testutil::test]
fn the_sm80_gemm_bf16_output_twins_store_their_bases_rows_rounded_to_bf16() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda_sm80(&gpu) {
        brain_testutil::skip_unavailable("the dequantising FP8 GEMM is registered for a CUDA device with bf16 tensor cores (compute capability 8.0)");
        return;
    }
    for block in [gpu_core::FP8_BLOCK_128, (32, 32)] {
        let mut seen = std::collections::BTreeSet::new();
        for m in [33u32, 129, 300] {
            for (kg, n) in [(16u32, 4114u32), (160, 4226), (1280, 5120)] {
                for (twin, differ) in gpu_core::native_check_fp8_bf16_out(&gpu, [m, kg, n], block) {
                    assert_eq!(differ, 0, "{twin} at m={m} kg={kg} n={n} block {block:?}: {differ} elements differ from the base rounded to bf16");
                    seen.insert(twin);
                }
            }
        }
        assert!(seen.contains("matmul_fp8_dq_mma_o2_bf16o"), "the twin served none of the shapes at block {block:?}: {seen:?}");
    }
}

/// Device time and tensor-core rate of the block-generic dequantising GEMM at prefill rounds of a 27B's gate/up, attention and
/// down projections (`(rows, K, N)`) and DeepSeek V4.1's (hidden 7168, query up-projection 1536 -> 24576), at both
/// block sizes, timed as the autotuner times a class (median launch on one weight copy) (`#[ignore]`: a measurement). The
/// portable path's time and the vendor bf16 GEMM's are `model`'s `fp8_scale_blocks::fp8_prefill_against_the_portable_path`.
///
/// ```text
/// make test/one P=brain-gpu-core T=it ARGS="--ignored --nocapture --test-threads=1 fp8_sm80_gemm_device_time_at_prefill_rounds"
/// ```
#[brain_testutil::test]
#[ignore]
fn fp8_sm80_gemm_device_time_at_prefill_rounds() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda_sm80(&gpu) {
        brain_testutil::skip_unavailable("the dequantising FP8 GEMM is registered for a CUDA device with bf16 tensor cores (compute capability 8.0)");
        return;
    }
    // Where the portable path is faster (on an A100 past 1024 rows and on narrow weights) the tuner measures it so and names it
    // for the class (`gpu_core::NATIVE_PORTABLE`); `model`'s `fp8_prefill_against_the_portable_path` times both here.
    for (m, k, n) in [(1024u32, 5120u32, 17408u32), (1024, 5120, 5120), (1024, 17408, 5120), (256, 5120, 17408), (1024, 2048, 7168), (1024, 1536, 24576)] {
        for block in [gpu_core::FP8_BLOCK_128, (32, 32)] {
            for (name, v) in gpu_core::native_time_fp8_candidates(&gpu, [m, k / 4, n], block, "dq_mma") {
                match v {
                    NativeVerdict::Timed { us, .. } => {
                        println!("m={m:<5} K={k:<6} N={n:<6} block {:>3}x{:<3} {name:24} {us:9.1} us {:7.1} TFLOP/s", block.0, block.1, 2.0 * f64::from(m) * f64::from(k) * f64::from(n) / us / 1e6)
                    }
                    NativeVerdict::Rejected(why) => println!("m={m:<5} K={k:<6} N={n:<6} block {block:?} {name:24} REJECTED {why}"),
                }
            }
        }
    }
}

#[brain_testutil::test]
fn the_streaming_candidates_pass_the_admission_rule_on_ragged_shapes() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda_hopper(&gpu) {
        brain_testutil::skip_unavailable("the FP8 candidates are registered for a CUDA device with warpgroup tensor cores");
        return;
    }
    let mut shapes = Vec::new();
    // Rows at every tile boundary of 8, 16, 24, 32, 48, 64, widths with a ragged last band and K from one scale block to many.
    for m in [1u32, 2, 5, 8, 9, 16, 17, 24, 25, 32, 33, 48, 49, 64] {
        for (kg, n) in [(32u32, 17u32), (32, 128), (64, 9), (160, 64), (1280, 130), (1280, 5120), (4352, 64)] {
            shapes.push([m, kg, n]);
        }
    }
    // The wide streaming kernels.
    for m in [65u32, 96, 97, 128] {
        for (kg, n) in [(32u32, 17u32), (1280, 130), (1280, 260)] {
            shapes.push([m, kg, n]);
        }
    }
    let served = admitted_everywhere(&gpu, &shapes);
    for kernel in ["matmul_fp8_dq_stream_r1", "matmul_fp8_dq_stream_r2", "matmul_fp8_dq_stream_r4", "matmul_fp8_dq_stream_q2", "matmul_fp8_dq_stream_q4"] {
        assert!(served.contains(kernel), "{kernel} served none of the shapes: {served:?}");
    }
    for kernel in [
        "matmul_fp8_gemv_f16_a1w4d3b3",
        "matmul_fp8_gemv_f16_a1w4d4b5",
        "matmul_fp8_gemv_f16_a1w2d6b6",
        "matmul_fp8_gemv_f16_a2w4d4b3",
        "matmul_fp8_gemv_f16x_t8w8d2b1",
        "matmul_fp8_gemv_f16x_t4w4d3b3",
        "matmul_fp8_wgmma_swap_n64b64",
        "matmul_fp8_wgmma_swap_n64b64s2",
        "matmul_fp8_wgmma_swap_n64b64s4",
        "matmul_fp8_wgmma_swap_n32b64",
        "matmul_fp8_wgmma_swap_n32b64s2",
        "matmul_fp8_wgmma_swap_n32b64s4",
        "matmul_fp8_wgmma_swap_n64b128s2",
        "matmul_fp8_wgmma_swap_tma_bn136c1",
        "matmul_fp8_wgmma_swap_tma_bn144c1",
    ] {
        assert!(served.contains(kernel), "{kernel} served none of the shapes: {served:?}");
    }
}

#[brain_testutil::test]
fn the_wgmma_gemms_pass_the_admission_rule_on_ragged_shapes() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda_hopper(&gpu) {
        brain_testutil::skip_unavailable("the FP8 candidates are registered for a CUDA device with warpgroup tensor cores");
        return;
    }
    let mut shapes = Vec::new();
    for m in [33u32, 127, 128, 129, 255, 300, 1000, 2300] {
        for (kg, n) in [(32u32, 17u32), (32, 127), (160, 128), (160, 129), (1280, 260), (4352, 130)] {
            shapes.push([m, kg, n]);
        }
    }
    // More tiles than the persistent grid has blocks, the last round at most half full: the 128 x 256 kernel splits those tiles into column halves.
    // The last band of weight rows is 100 wide (the second half of its tile is out of range) and the last band of rows ragged.
    for (m, kg, n) in [(1000u32, 160u32, 5220u32), (300, 160, 12000), (1000, 160, 5120)] {
        shapes.push([m, kg, n]);
    }
    let served = admitted_everywhere(&gpu, &shapes);
    for kernel in ["matmul_fp8_dq_wgmma", "matmul_fp8_wgmma", "matmul_fp8_wgmma_tma", "matmul_fp8_wgmma_tma_n256"] {
        assert!(served.contains(kernel), "{kernel} served none of the shapes: {served:?}");
    }
}

/// The tensor-memory-accelerator decode candidates at the widths and depths of the served 27B (tile counts that wrap the persistent grid more than
/// once, a long K that keeps the ring turning over, a last tile that ends inside a scale block), at the row counts a batch reaches.
#[brain_testutil::test]
fn the_tma_decode_candidates_pass_the_admission_rule_on_the_served_shapes() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda_hopper(&gpu) {
        brain_testutil::skip_unavailable("the FP8 candidates are registered for a CUDA device with warpgroup tensor cores");
        return;
    }
    let mut shapes = Vec::new();
    for m in [1u32, 2, 5, 8, 15, 16, 17, 33, 48, 64] {
        for (kg, n) in [(1280u32, 34816u32), (1280, 17408), (1280, 16384), (1280, 10240), (1280, 12288), (4352, 5120), (1536, 5120), (1280, 6144), (1280, 1000)] {
            shapes.push([m, kg, n]);
        }
    }
    let served = admitted_everywhere(&gpu, &shapes);
    for kernel in ["matmul_fp8_wgmma_swap_tma_bn136c1", "matmul_fp8_wgmma_swap_tma_bn144c1"] {
        assert!(served.contains(kernel), "{kernel} served none of the shapes: {served:?}");
    }
}

/// The bf16-output twin of the large-tile GEMM stores exactly their base's f32 rows rounded to bf16 - ragged rows, ragged `n`
/// (a last band of fewer than 128 or 256 weight rows) and K of one scale block and of many: they differ in the store alone.
#[brain_testutil::test]
fn the_bf16_output_twins_store_their_bases_rows_rounded_to_bf16() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda_hopper(&gpu) {
        brain_testutil::skip_unavailable("the FP8 candidates are registered for a CUDA device with warpgroup tensor cores");
        return;
    }
    let mut seen = std::collections::BTreeSet::new();
    for m in [33u32, 127, 129, 300, 768, 1000] {
        for (kg, n) in [(32u32, 18u32), (32, 128), (160, 130), (1280, 264), (1280, 5120), (4352, 1032)] {
            for (twin, differ) in gpu_core::native_check_fp8_bf16_out(&gpu, [m, kg, n], gpu_core::FP8_BLOCK_128) {
                assert_eq!(differ, 0, "{twin} at m={m} kg={kg} n={n}: {differ} elements differ from the base rounded to bf16");
                seen.insert(twin);
            }
        }
    }
    assert!(seen.contains("matmul_fp8_wgmma_tma_n256_bf16o"), "the twin served none of the shapes: {seen:?}");
}

/// Achieved weight bandwidth of every FP8 candidate at the production decode shapes (`#[ignore]`: a measurement).
///
/// ```text
/// make test/one P=gpu-core T=fp8_linear_native ARGS="--ignored --nocapture fp8_decode_bandwidth"
/// ```
#[brain_testutil::test]
#[ignore]
fn fp8_decode_bandwidth() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda_hopper(&gpu) {
        brain_testutil::skip_unavailable("the FP8 candidates are registered for a CUDA device with warpgroup tensor cores");
        return;
    }
    println!("read roof (GB/s, launch floor us): {:?}", gpu_core::native_read_roof(&gpu));
    for (label, k, n) in [("gate/up 5120x34816", 5120u32, 34816u32), ("gate 5120x17408", 5120, 17408), ("down 17408x5120", 17408, 5120), ("qkv 5120x10240", 5120, 10240), ("out 6144x5120", 6144, 5120)] {
        for m in [1u32, 4, 16] {
            for (name, v) in gpu_core::native_time_fp8_shape(&gpu, [m, k / 4, n], gpu_core::FP8_BLOCK_128) {
                println!("{label:22} m={m:<3} {name:28} {v:?}");
            }
        }
    }
}

/// Achieved weight bandwidth (rows 32-64) and tensor-core rate (prefill rows) of every FP8 candidate at the production
/// shapes (`#[ignore]`: a measurement).
///
/// ```text
/// make test/one P=brain-gpu-core T=fp8_linear_native ARGS="--ignored --nocapture fp8_batch_and_prefill_rate"
/// ```
#[brain_testutil::test]
#[ignore]
fn fp8_batch_and_prefill_rate() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda_hopper(&gpu) {
        brain_testutil::skip_unavailable("the FP8 candidates are registered for a CUDA device with warpgroup tensor cores");
        return;
    }
    let shapes = [("gate/up 5120x34816", 5120u32, 34816u32), ("gate 5120x17408", 5120, 17408), ("down 17408x5120", 17408, 5120), ("qkv 5120x10240", 5120, 10240), ("out 6144x5120", 6144, 5120)];
    for rows in [&[1u32, 4, 8, 16, 32, 48, 64][..], &[512, 768, 2048, 8192][..]] {
        for (label, k, n) in shapes {
            for &m in rows {
                for (name, v) in gpu_core::native_time_fp8_shape(&gpu, [m, k / 4, n], gpu_core::FP8_BLOCK_128) {
                    println!("{label:22} m={m:<5} {name:28} {v:?}");
                }
            }
        }
    }
}

/// A Gated DeltaNet layer's `in_proj_qkv` (10240 rows) and `in_proj_z` (6144 rows) at the decode widths: the best candidate
/// of each product against the best candidate of the ONE product over their 16384 rows (`#[ignore]`: a measurement).
///
/// ```text
/// make test/one P=brain-gpu-core T=fp8_linear_native ARGS="--ignored --nocapture fp8_qkvz_one_product_against_two"
/// ```
#[brain_testutil::test]
#[ignore]
fn fp8_qkvz_one_product_against_two() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda_hopper(&gpu) {
        brain_testutil::skip_unavailable("the FP8 candidates are registered for a CUDA device with warpgroup tensor cores");
        return;
    }
    let best = |m: u32, n: u32| {
        gpu_core::native_time_fp8_shape(&gpu, [m, 5120 / 4, n], gpu_core::FP8_BLOCK_128)
            .into_iter()
            .filter_map(|(name, v)| match v {
                NativeVerdict::Timed { us, gbs, .. } => Some((us, gbs, name)),
                NativeVerdict::Rejected(_) => None,
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .expect("a candidate serves the shape")
    };
    for m in [1u32, 4, 8, 16, 24, 32, 48, 64, 96, 128] {
        let (qkv, z, both) = (best(m, 10240), best(m, 6144), best(m, 16384));
        println!(
            "m={m:<4} qkv {:6.1} us {:5.0} GB/s {:28} | z {:6.1} us {:5.0} GB/s {:28} | sum {:6.1} us | one product {:6.1} us {:5.0} GB/s {}",
            qkv.0,
            qkv.1,
            qkv.2,
            z.0,
            z.1,
            z.2,
            qkv.0 + z.0,
            both.0,
            both.1,
            both.2
        );
    }
}

/// Every FP8 candidate at the widths of one tuning class (`#[ignore]`: a measurement). The tuned table names ONE winner for a
/// class of `K` and weight bytes, timed at one representative width; the widths a model serves inside the class can rank the
/// candidates differently, and this lists the ranking at each.
///
/// ```text
/// make test/one P=brain-gpu-core T=fp8_linear_native ARGS="--ignored --nocapture fp8_class_widths"
/// ```
#[brain_testutil::test]
#[ignore]
fn fp8_class_widths() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda_hopper(&gpu) {
        brain_testutil::skip_unavailable("the FP8 candidates are registered for a CUDA device with warpgroup tensor cores");
        return;
    }
    gpu.prepare_fp8_linear();
    for line in gpu_core::native_selection_report().lines().filter(|l| l.starts_with("matmul_fp8_native") && l.contains("5120")) {
        println!("tuned: {}", line.chars().take(110).collect::<String>());
    }
    for m in [16u32, 32, 64] {
        for n in [1024u32, 6144, 10240, 12288, 16384, 17408] {
            let mut timed: Vec<(f64, String)> = gpu_core::native_time_fp8_shape(&gpu, [m, 5120 / 4, n], gpu_core::FP8_BLOCK_128)
                .into_iter()
                .filter_map(|(name, v)| match v {
                    NativeVerdict::Timed { us, .. } => Some((us, name)),
                    NativeVerdict::Rejected(_) => None,
                })
                .collect();
            timed.sort_by(|a, b| a.0.total_cmp(&b.0));
            let top: Vec<String> = timed.iter().take(4).map(|(us, name)| format!("{name} {us:.1}")).collect();
            println!("m={m:<3} n={n:<6} {}", top.join(" | "));
        }
    }
}

/// Tensor-core rate (TFLOPS) of the persistent TMA candidates at the production prefill shapes (`#[ignore]`: a measurement).
///
/// ```text
/// make test/one P=brain-gpu-core T=fp8_linear_native ARGS="--ignored --nocapture fp8_prefill_tflops"
/// ```
#[brain_testutil::test]
#[ignore]
fn fp8_prefill_tflops() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda_hopper(&gpu) {
        brain_testutil::skip_unavailable("the FP8 candidates are registered for a CUDA device with warpgroup tensor cores");
        return;
    }
    let shapes = [("gate/up 5120x34816", 5120u32, 34816u32), ("down 17408x5120", 17408, 5120), ("qkv 5120x10240", 5120, 10240), ("qkv 5120x12288", 5120, 12288), ("out 6144x5120", 6144, 5120), ("gdn-in 5120x16384", 5120, 16384)];
    for m in [768u32, 2048, 4096, 8192, 31000] {
        for (label, k, n) in shapes {
            let flops = 2.0 * f64::from(m) * f64::from(k) * f64::from(n);
            for (name, v) in gpu_core::native_time_fp8_candidates(&gpu, [m, k / 4, n], gpu_core::FP8_BLOCK_128, "tma") {
                match v {
                    gpu_core::NativeVerdict::Timed { us, .. } => println!("{label:20} m={m:<6} {name:28} {us:9.1} us {:7.1} TFLOPS", flops / us / 1e6),
                    gpu_core::NativeVerdict::Rejected(why) => println!("{label:20} m={m:<6} {name:28} REJECTED {why}"),
                }
            }
        }
    }
}

/// The bf16-output twins against their bases at the mixed-iteration rows (`#[ignore]`: a measurement).
///
/// ```text
/// make test/one P=brain-gpu-core T=fp8_linear_native ARGS="--ignored --nocapture fp8_bf16_out_rate"
/// ```
#[brain_testutil::test]
#[ignore]
fn fp8_bf16_out_rate() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda_hopper(&gpu) {
        brain_testutil::skip_unavailable("the FP8 candidates are registered for a CUDA device with warpgroup tensor cores");
        return;
    }
    let shapes = [("gate/up 5120x34816", 5120u32, 34816u32), ("gate 5120x17408", 5120, 17408), ("down 17408x5120", 17408, 5120), ("qkv 5120x10240", 5120, 10240), ("out 6144x5120", 6144, 5120)];
    for m in [640u32, 768, 2048, 4096, 8192] {
        for (label, k, n) in shapes {
            for (twin, base, bf16) in gpu_core::native_time_fp8_bf16_out(&gpu, [m, k / 4, n], gpu_core::FP8_BLOCK_128) {
                println!("{label:20} m={m:<5} {twin:34} f32 out {base:8.1} us   bf16 out {bf16:8.1} us   {:+.1} %", 100.0 * (bf16 / base - 1.0));
            }
        }
    }
}

/// One candidate at one shape, for `ncu -k regex:<kernel> -c 1` (`#[ignore]`: a profiling entry). Edit the two constants.
#[brain_testutil::test]
#[ignore]
fn fp8_one_candidate() {
    const CANDIDATE: &str = "matmul_fp8_wgmma_tma_n256";
    const SHAPE: [u32; 3] = [8192, 5120 / 4, 34816];
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda_hopper(&gpu) {
        brain_testutil::skip_unavailable("the FP8 candidates are registered for a CUDA device with warpgroup tensor cores");
        return;
    }
    for (name, v) in gpu_core::native_time_fp8_candidates(&gpu, SHAPE, gpu_core::FP8_BLOCK_128, CANDIDATE) {
        println!("{name:28} {v:?}");
    }
}

/// Back-to-back launches of every tensor-map decode candidate over the decode widths and the wide products, the
/// workload under which the removed two-consumer form faulted (Xid 13, knowledge 410): a reproducer to run against any
/// new swap candidate before it may join (`#[ignore]`: a stress run of a minute).
///
/// ```text
/// BRAIN_DEVICE=gpu0 BRAIN_BACKEND=cuda make test/one P=brain-gpu-core T=fp8_linear_native ARGS="--ignored --nocapture swap_tma_back_to_back_stress"
/// ```
#[brain_testutil::test]
#[ignore]
fn swap_tma_back_to_back_stress() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda_hopper(&gpu) {
        brain_testutil::skip_unavailable("the FP8 candidates are registered for a CUDA device with warpgroup tensor cores");
        return;
    }
    // 5120 x 34816 and 5120 x 17408 are the fused gate|up weight and a lone gate; 5120 x 14336 the fused q|k|v of an attention layer.
    for (k, n) in [(5120u32, 34816u32), (5120, 17408), (5120, 14336), (17408, 16384), (5120, 16384)] {
        for round in 0..30u32 {
            for m in [1u32, 2, 4, 8, 16, 17, 24, 32, 48, 64] {
                let _ = gpu_core::native_time_fp8_candidates(&gpu, [m, k / 4, n], gpu_core::FP8_BLOCK_128, "swap_tma");
            }
            if round % 10 == 0 {
                eprintln!("swap_tma_back_to_back_stress: k={k} n={n} round {round}");
            }
        }
    }
}

/// Back-to-back launches of the persistent prefill candidates over the prefill row counts and the production products,
/// the workload under which a two-consumer swap form faulted (Xid 13, knowledge 410): a new or changed prefill kernel
/// runs it clean for several minutes before it lands, then `dmesg | grep -i xid` stays empty (`#[ignore]`: a stress run).
///
/// ```text
/// BRAIN_DEVICE=gpu0 BRAIN_BACKEND=cuda make test/one P=brain-gpu-core T=fp8_linear_native ARGS="--ignored --nocapture prefill_tma_back_to_back_stress"
/// ```
#[brain_testutil::test]
#[ignore]
fn prefill_tma_back_to_back_stress() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    if !is_cuda_hopper(&gpu) {
        brain_testutil::skip_unavailable("the FP8 candidates are registered for a CUDA device with warpgroup tensor cores");
        return;
    }
    let shapes = [(5120u32, 34816u32), (17408, 5120), (5120, 10240), (5120, 12288), (6144, 5120), (5120, 16384)];
    for round in 0..20u32 {
        for m in [768u32, 2048, 4096, 8192, 129, 2300] {
            for (k, n) in shapes {
                let _ = gpu_core::native_time_fp8_candidates(&gpu, [m, k / 4, n], gpu_core::FP8_BLOCK_128, "tma");
            }
        }
        eprintln!("prefill_tma_back_to_back_stress: round {round}");
    }
}
