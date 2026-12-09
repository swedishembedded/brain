// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The gate for the grouped expert GEMMs over banks held as stored (`gpu_core::GROUPED_DQ_SLOTS`: the forward and the
//! frozen-bank input gradient over MXFP4 or FP8-tile experts) and for the MXFP4 decode GEMV's native twins.
//!
//! The claim is the admission rule of `gpu_core::native_tune` against the f64 product of the bf16 rows and the stored
//! weights: the inputs are exact in bf16 (every E2M1 or E4M3 weight times its power-of-two scale is, and so is a DeepSeek
//! V4.1 quantised activation), so each candidate and the portable path (the bank decoded to f32 by `weight_decode`, then the
//! tensor-core grouped slot) stays within eight times the bf16 resolution of the products (each term rounded to bf16 once)
//! on rounds with an expert without rows, one with two experts' worth, ragged tails, row counts at every sub-tile edge and
//! widths of no 128-row tile. The MXFP4 GEMV (CUDA-core fused multiply-adds) is held to eight times the fp32 floor. The ignored tests
//! time every alternative at the DeepSeek-V4.1 routed-expert shape.
//!
//! ```text
//! cargo test --release --offline -p brain-gpu-core --test it -- grouped_dq_native --nocapture --include-ignored --device gpu0 --backend cuda
//! ```

use gpu_core::{Gpu, NativeVerdict, StoredBank, GROUPED_TC_SLOTS};

/// The tensor-core grouped slots (the portable path's GEMMs and what makes a handle hold the stored-bank slots), the two
/// `weight_decode` tiers and the MXFP4 GEMV at every row capacity.
fn kernels() -> &'static [(&'static str, &'static str)] {
    static LIST: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();
    LIST.get_or_init(build_kernels)
}

fn build_kernels() -> Vec<(&'static str, &'static str)> {
    let decode = |f: kernels::template::DecodeFormat| kernels::template::interned("weight_decode", kernels::WEIGHT_DECODE, &[("FMT", f as u32)]).expect("weight_decode has FMT");
    let mut list = vec![
        (GROUPED_TC_SLOTS[0], kernels::MATMUL_REG3_GROUPED),
        (GROUPED_TC_SLOTS[1], kernels::MATMUL_GROUPED_NN),
        (GROUPED_TC_SLOTS[2], kernels::MATMUL_GROUPED_DW),
        decode(kernels::template::DecodeFormat::Mxfp4),
        decode(kernels::template::DecodeFormat::Fp8E4m3),
    ];
    list.extend(kernels::template::gemv_variants().into_iter().filter(|(n, _)| n.starts_with("matmul_mxfp4_gemv")));
    list
}

/// Whether this device compiles the candidates: a CUDA device at their floor.
fn has_candidates(gpu: &Gpu) -> bool {
    let cc = gpu.caps().arch.compute_capability.unwrap_or((0, 0));
    gpu.kind() == "cuda" && kernels_cuda::get_at("matmul_grouped_dq_fp4_nt_x128", cc).is_some()
}

/// Every candidate of both directions and both formats, and the portable path, is admitted on ragged rounds; a device at the
/// candidates' floor offers a native candidate for each.
#[brain_testutil::test]
fn every_stored_bank_candidate_is_admitted_against_the_f64_product() {
    let gpu = gpu_core::testgpu::dev(kernels());
    // (experts, rows an expert, k, n): one row an expert, sub-tile edges, a weight of no whole 128-row tile, deep k.
    let shapes = [(4, 1, 256, 160), (5, 9, 384, 96), (4, 33, 512, 256), (4, 130, 640, 288), (4, 260, 2304, 128)];
    for dir in 0..2 {
        for bank in [StoredBank::Mxfp4, StoredBank::Fp8Tile32] {
            for (e, per, k, n) in shapes {
                let verdicts = gpu_core::native_check_grouped_dq(&gpu, dir, bank, e, per, k, n);
                let what = format!("dir {dir} {bank:?} e={e} per={per} k={k} n={n}");
                assert!(verdicts.iter().any(|(name, _)| name == gpu_core::NATIVE_PORTABLE), "{what}: the portable path is always an alternative: {verdicts:?}");
                for (name, v) in &verdicts {
                    assert!(!matches!(v, NativeVerdict::Rejected(_)), "{what} {name}: {v:?}");
                }
                if has_candidates(&gpu) {
                    assert!(verdicts.iter().any(|(name, _)| name.starts_with("matmul_grouped_dq_")), "{what}: no candidate on a device at the floor: {verdicts:?}");
                }
            }
        }
    }
}

/// The MXFP4 GEMV's native twins and the WGSL kernel agree with the f64 product at every row capacity.
#[brain_testutil::test]
fn every_mxfp4_gemv_candidate_is_admitted_against_the_f64_product() {
    let gpu = gpu_core::testgpu::dev(kernels());
    if !gpu.caps().workgroup_reductions {
        brain_testutil::skip_unavailable("the MXFP4 GEMV is a workgroup-cooperative kernel (`@cpu no`): no reference to admit against on the CPU JIT");
        return;
    }
    for m in [1, 2, 3, 4, 5, 8] {
        for (k, n) in [(256, 96), (640, 33), (5120, 2304)] {
            let verdicts = gpu_core::native_time_mxfp4_gemv(&gpu, m, k, n, false);
            assert!(verdicts.iter().any(|(name, _)| name == gpu_core::NATIVE_REFERENCE), "m={m} k={k} n={n}: the WGSL kernel is an alternative: {verdicts:?}");
            for (name, v) in &verdicts {
                assert!(!matches!(v, NativeVerdict::Rejected(_)), "m={m} k={k} n={n} {name}: {v:?}");
            }
            if has_candidates(&gpu) {
                assert!(verdicts.iter().any(|(name, _)| name.starts_with("matmul_mxfp4_gemv")), "m={m}: no native twin: {verdicts:?}");
            }
        }
    }
}

/// The device's measured bf16 tensor-core and memory roofs on an A100 (`large-models.md` Measured), for the printed fractions.
const BF16_ROOF_TFLOPS: f64 = 283.0;
const HBM_ROOF_GBS: f64 = 1768.0;

/// The per-GEMM rates at the DeepSeek-V4.1 routed-expert shape (hidden 5120, expert width 2304, MXFP4 experts) of one
/// expert-parallel rank of four (96 experts), at 1, 8, 32 and 256 rows an expert (a decode step, batched decode, a prefill
/// or training round): every alternative, its TFLOP/s and stored-bank GB/s and their fractions of the roofs.
#[brain_testutil::test]
#[ignore = "measurement: run by hand on the card to grade"]
fn time_the_stored_bank_gemms_at_the_v41_shape() {
    let gpu = gpu_core::testgpu::dev(kernels());
    let (d, ff, experts) = (5120u32, 2304u32, 96u32);
    // (what, direction, k, n) of the bank `W[e]` (n x k) as the forward and the frozen backward use it.
    let gemms = [("fwd w1/w3", 0, d, ff), ("fwd w2", 0, ff, d), ("dX through w2", 1, ff, d), ("dX through w1/w3", 1, d, ff)];
    for (bank, pers) in [(StoredBank::Mxfp4, &[1u32, 8, 32, 256][..]), (StoredBank::Fp8Tile32, &[8u32, 256][..])] {
        let per_weight = if bank == StoredBank::Mxfp4 { 0.5 + 1.0 / 32.0 } else { 1.0 };
        for &per in pers {
            for (what, dir, k, n) in gemms {
                let bank_bytes = f64::from(experts) * f64::from(n) * f64::from(k) * per_weight;
                for (name, v, tflops) in gpu_core::native_time_grouped_dq(&gpu, dir, bank, experts, per, k, n) {
                    match v {
                        NativeVerdict::Timed { us, min_us, .. } => {
                            let gbs = bank_bytes / (us * 1e-6) / 1e9;
                            println!(
                                "{bank:?} rows/expert {per:<4} {what:<17} k={k:<5} n={n:<5} {name:<32} {us:>9.1} us (min {min_us:>8.1})  {tflops:>6.1} TFLOP/s ({:>4.1} % bf16)  bank {gbs:>6.0} GB/s ({:>4.1} % HBM)",
                                100.0 * tflops / BF16_ROOF_TFLOPS,
                                100.0 * gbs / HBM_ROOF_GBS
                            );
                        }
                        NativeVerdict::Rejected(why) => println!("{bank:?} rows/expert {per:<4} {what:<17} {name:<32} REJECTED {why}"),
                    }
                }
            }
        }
    }
}

/// The MXFP4 decode GEMV at one expert's projections and the dense widths: every alternative's GB/s of the stored weight.
#[brain_testutil::test]
#[ignore = "measurement: run by hand on the card to grade"]
fn time_the_mxfp4_gemv_at_the_v41_shapes() {
    let gpu = gpu_core::testgpu::dev(kernels());
    for (k, n) in [(5120u32, 2304u32), (2304, 5120), (5120, 18432)] {
        let bytes = f64::from(n) * f64::from(k) * (0.5 + 1.0 / 32.0);
        for m in [1u32, 2, 4, 8] {
            for (name, v) in gpu_core::native_time_mxfp4_gemv(&gpu, m, k, n, true) {
                match v {
                    NativeVerdict::Timed { us, min_us, .. } => {
                        let gbs = bytes / (us * 1e-6) / 1e9;
                        println!("mxfp4 gemv m={m} k={k:<5} n={n:<5} {name:<24} {us:>8.1} us (min {min_us:>7.1})  {gbs:>6.0} GB/s ({:>4.1} % HBM)", 100.0 * gbs / HBM_ROOF_GBS);
                    }
                    NativeVerdict::Rejected(why) => println!("mxfp4 gemv m={m} k={k} n={n} {name} REJECTED {why}"),
                }
            }
        }
    }
}
