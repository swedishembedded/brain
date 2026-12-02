// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! A prefill-sized int8 linear whose shape class the autotuner measured faster on the portable path (the weight decoded to
//! bf16, then the vendor bf16 GEMM) than on every native prefill candidate runs that path: `Ops::matmul` asks
//! `Gpu::int8_linear_portable` and takes the tile decode instead of the CUDA provider's native GEMM, and the product is the
//! linear's to the bf16 resolution of its operands.
//!
//! Swedish Embedded AB implements self-tuning quantized inference for its clients. If your team needs expertise in letting
//! each accelerator choose by measurement between its native kernels and its vendor library, you can procure our services
//! by sending an email to info@swedishembedded.com.
//!
//! ```text
//! BRAIN_DEVICE=gpu0 make test/one P=brain-model T=it ARGS="--test-threads=1 int8_portable_path"
//! ```

use data::rng::Lcg;
use model::ops::{training_kernel_list, Ops, Weight};

#[brain_testutil::test]
fn an_int8_class_named_portable_runs_the_decode_and_the_library_gemm() {
    let ops = Ops::new(gpu_core::Gpu::new(training_kernel_list())).expect("Ops::new");
    let g = ops.gpu();
    let (m, n, k) = (100usize, 1024usize, 1024usize);
    // The class's choice, pinned: on a device that timed the portable path it is what the measurement names where the
    // library is faster.
    let _pin = gpu_core::pin_candidate("matmul_i8_prefill", gpu_core::NATIVE_PORTABLE);
    if !g.int8_linear_portable(&[m as u32, k as u32 / 4, n as u32]) {
        return brain_testutil::skip_unavailable("the int8 prefill slot is tuned against the portable path on a CUDA device with a vendor bf16 GEMM");
    }
    let mut rng = Lcg::new(data::rng::random_seed());
    let raw: Vec<f32> = rng.vec_scaled(n * k, 0.5);
    let x: Vec<f32> = rng.vec_scaled(m * k, 1.0);
    let (codes, scales) = model::int8::quantize_weight(&raw, n, k);
    let wb = g.storage(codes.len() as u64);
    g.write(&wb, &codes);
    let weight = Weight::I8 { w: wb, s: g.storage_init("scales", &scales), n: n as u32, k: k as u32 };
    let decoded = model::int8::dequantize_weight(&codes, &scales, n, k);

    let xb = g.storage_init("x", &x);
    let y = g.storage((m * n) as u64);
    let mut steps = Vec::new();
    let act = ops.act(&mut steps, &xb, 0, m as u32, k as u32);
    ops.matmul(&mut steps, &weight, &act, &y, 0);
    let ran: Vec<String> = steps.iter().filter_map(|s| s.lowering().map(|l| l.physical.to_string())).collect();
    assert!(ran.iter().any(|name| name.contains("weight_dequant_bf16")), "the weight is decoded to bf16: {ran:?}");
    assert!(!ran.iter().any(|name| name.contains("matmul_i8")), "no native int8 GEMM runs: {ran:?}");
    g.submit(&[], &steps);
    let got = g.read(&y, m * n);

    // The linear on the stored weight, in f64; the path rounds both operands to bf16, so it is held to that resolution.
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for r in 0..m {
        for c in 0..n {
            let want: f64 = (0..k).map(|i| f64::from(x[r * k + i]) * f64::from(decoded[c * k + i])).sum();
            num += (f64::from(got[r * n + c]) - want).powi(2);
            den += want * want;
        }
    }
    let err = (num / den).sqrt();
    assert!(err < 1e-2, "relative L2 error {err} from the stored linear");
}
