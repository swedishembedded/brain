// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The gate for the grouped expert GEMMs' tensor-core slots (`gpu_core::GROUPED_TC_SLOTS`): the forward
//! (`matmul_reg3_grouped#tc`), the input gradient (`matmul_grouped_nn#tc`) and the weight gradient
//! (`matmul_grouped_dw#tc`), whose native candidates (`matmul_grouped_bf16_{nt,nn,dw}`) multiply bf16 operands rounded
//! from the fp32 buffers with fp32 accumulation.
//!
//! The claim is not bit identity with the WGSL references (the arithmetic differs by design) but the admission rule of
//! `gpu_core::native_tune`: over the sampled outputs of a synthetic round (an expert without rows, one with two experts'
//! worth, ragged tails), a candidate's error against the f64 product of the fp32 operands stays within eight times the
//! error of rounding both operands to bf16. `native_check_grouped` applies that rule at shapes the tuner's grid does not
//! reach: dimensions of no tile and no 16-byte vector, row counts at every tile edge. The WGSL reference passes the same
//! rule, and on a device without a candidate (below compute capability 8.0, or a backend that compiles no native
//! kernel) it is the slot's only alternative. The ignored test times both at the DeepSeek-V4.1 expert-parallel shape.
//!
//! ```text
//! cargo test --release --offline -p brain-gpu-core --test it -- grouped_tc_native --nocapture --include-ignored --device gpu0 --backend cuda
//! ```

use gpu_core::{Gpu, NativeVerdict, GROUPED_TC_SLOTS};

const KERNELS: &[(&str, &str)] = &[
    (GROUPED_TC_SLOTS[0], kernels::MATMUL_REG3_GROUPED),
    (GROUPED_TC_SLOTS[1], kernels::MATMUL_GROUPED_NN),
    (GROUPED_TC_SLOTS[2], kernels::MATMUL_GROUPED_DW),
];

/// Whether this device compiles the candidates: a CUDA device at their floor.
fn has_candidates(gpu: &Gpu) -> bool {
    let cc = gpu.caps().arch.compute_capability.unwrap_or((0, 0));
    gpu.kind() == "cuda" && ["matmul_grouped_bf16_nt", "matmul_grouped_bf16_nn", "matmul_grouped_bf16_dw"].iter().all(|n| kernels_cuda::get(n).is_some_and(|k| k.min_cc <= cc))
}

/// Every alternative of every slot is admitted on ragged rounds, and a device at the candidates' floor offers its native
/// candidate on each.
#[brain_testutil::test]
fn every_grouped_candidate_is_admitted_against_the_f64_product() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    // (rows an expert, contraction, output width): odd widths (scalar staging), whole tiles, a deep contraction.
    let shapes = [(16, 72, 136), (37, 130, 258), (129, 136, 72), (200, 512, 384), (300, 1024, 2304)];
    for slot in GROUPED_TC_SLOTS {
        for (per, k, n) in shapes {
            let verdicts = gpu_core::native_check_grouped(&gpu, slot, per, k, n);
            assert!(verdicts.iter().any(|(name, _)| name == gpu_core::NATIVE_REFERENCE), "{slot} per={per} k={k} n={n}: the WGSL reference is always an alternative: {verdicts:?}");
            for (name, v) in &verdicts {
                assert!(!matches!(v, NativeVerdict::Rejected(_)), "{slot} {name} per={per} k={k} n={n}: {v:?}");
            }
            if has_candidates(&gpu) {
                assert!(verdicts.iter().any(|(name, _)| name.starts_with("matmul_grouped_bf16_")), "{slot}: no tensor-core candidate on a device at its floor: {verdicts:?}");
            }
        }
    }
}

/// The per-GEMM rates at the DeepSeek-V4.1 routed-expert shape of one expert-parallel rank on four cards: 96 experts of
/// hidden 5120 and width 2304, about 256 rows an expert (4096 tokens a rank, top-6 of 384). Prints one line per GEMM
/// and alternative.
#[brain_testutil::test]
#[ignore = "measurement: run by hand on the card to grade"]
fn time_the_grouped_gemms_at_the_v41_expert_parallel_shape() {
    let gpu = gpu_core::testgpu::dev(KERNELS);
    let (d, ff, experts, per) = (5120, 2304, 96, 256);
    // (what, slot, contraction, width) as `model::moe` dispatches them.
    let gemms = [
        ("forward gate / up", 0, d, ff),
        ("forward down", 0, ff, d),
        ("input gradient through down", 1, d, ff),
        ("input gradient through gate / up", 1, ff, d),
        ("weight gradient of down", 2, ff, d),
        ("weight gradient of gate / up", 2, d, ff),
    ];
    for (what, slot, k, n) in gemms {
        for (name, v, tflops) in gpu_core::native_time_grouped(&gpu, GROUPED_TC_SLOTS[slot], experts, per, k, n) {
            match v {
                NativeVerdict::Timed { us, min_us, .. } => println!("{what:<34} k={k:<5} n={n:<5} {name:<24} {us:>10.1} us (min {min_us:.1})  {tflops:>7.1} TFLOP/s"),
                NativeVerdict::Rejected(why) => println!("{what:<34} k={k:<5} n={n:<5} {name:<24} REJECTED {why}"),
            }
        }
    }
}
