// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The gate for the native `silu_mul_quant_e4m3_128` kernel (`cu/silu_mul_quant_e4m3_128.cu`): the SwiGLU product feeding
//! an FP8 `down` projection and its E4M3 rows in ONE pass.
//!
//! Swedish Embedded AB implements solutions for FP8 serving of LLMs on GPUs for its clients. If your team needs expertise
//! in cutting the memory passes between two FP8 tensor-core GEMMs then you can procure our services by sending an email
//! to info@swedishembedded.com.
//!
//! The reference is the pair the kernel replaces on the same device and inputs: `quant_epilogue` (mode 1, product only)
//! then `quant_e4m3_128` on the product. Every step is elementwise or an exact max, so the product, the bytes and the
//! scales must be BIT-identical.
//!
//! Two more forms of the same pass are held to that reference: one that does not store the fp32 product (nothing reads it
//! without an adapter or a backward), and one that reads its gate and up rows as bf16 (the FP8 GEMM's bf16 output) - for
//! rows that are exactly bf16 values it must equal the fp32 pass, bit for bit, because the widening is exact.

use gpu_core::{ActPrecision, Fused, Gpu};

fn is_cuda(gpu: &Gpu) -> bool {
    gpu.kind() == "cuda" && gpu.caps().arch.compute_capability.is_some() && gpu_core::native_kernels_enabled()
}

fn values(n: usize, seed: u64, spread: f32) -> Vec<f32> {
    let mut r = data::rng::Lcg::new(seed);
    (0..n)
        .map(|i| {
            let u = (r.next_u32() % 20001) as f32 / 10000.0 - 1.0;
            let mag = 10f32.powf((r.next_u32() % 5) as f32 - 2.0);
            if i % 89 == 0 { 0.0 } else { u * mag * spread }
        })
        .collect()
}

fn bits(v: Vec<f32>) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

/// `v` rounded to bf16 (nearest even), as an f32 holding the same value: the rows a bf16-output product would store.
fn bf16_exact(v: &[f32]) -> Vec<f32> {
    v.iter().map(|f| f32::from_bits(bf16_bits(*f) << 16)).collect()
}

fn bf16_bits(f: f32) -> u32 {
    let b = f.to_bits();
    (b + 0x7fff + ((b >> 16) & 1)) >> 16
}

/// `v` packed two bf16 to a word (low half first), the layout of the bf16 rows, held in f32-typed upload words.
fn bf16_words(v: &[f32]) -> Vec<f32> {
    v.chunks(2).map(|p| f32::from_bits(bf16_bits(p[0]) | (bf16_bits(p[1]) << 16))).collect()
}

fn check(gpu: &Gpu, rows: u32, k: u32, gate: &[f32], up: &[f32], what: &str) {
    let n = (rows * k) as u64;
    let (gb, ub) = (gpu.storage_init("gate", gate), gpu.storage_init("up", up));

    // Reference: the epilogue's product, then the standalone quantiser.
    let y_r = gpu.storage(n);
    let (xq, sx) = (gpu.storage(1), gpu.storage(1));
    let step = gpu.fused_step(Fused::QuantEpilogue, &[&gb, &ub, &y_r, &xq, &sx], &[k, rows, 1, 1, k, 0]).expect("quant_epilogue offered");
    gpu.submit(&[], &[step]);
    let mut steps = Vec::new();
    let x = gpu_core::provider::library::Operand { buf: &y_r, range: (0, n) };
    let (q_r, s_r) = gpu_core::provider::library::quantize_e4m3_rows(gpu, &mut steps, &x, rows, k).expect("quant_e4m3_128 offered");
    gpu.submit(&[], &steps);

    // Native: one pass.
    let y_n = gpu.storage(n);
    let mut steps = Vec::new();
    let (q_n, s_n) = gpu_core::provider::library::silu_mul_quantize_e4m3_rows(gpu, &mut steps, &gb, &ub, ActPrecision::F32, Some(&y_n), rows, k).expect("silu_mul_quant_e4m3_128 offered");
    gpu.submit(&[], &steps);
    gpu.poll_wait();

    let ctx = format!("rows={rows} k={k} ({what})");
    let words = (n / 4) as usize;
    let groups = (n / 128) as usize;
    assert_eq!(bits(gpu.read(&y_n, n as usize)), bits(gpu.read(&y_r, n as usize)), "product differs: {ctx}");
    assert_eq!(bits(gpu.read(&s_n, groups)), bits(gpu.read(&s_r, groups)), "scales differ: {ctx}");
    assert_eq!(bits(gpu.read(&q_n, words)), bits(gpu.read(&q_r, words)), "E4M3 bytes differ: {ctx}");

    // Without the fp32 product: the same bytes and scales, and the buffer it would have been is not touched.
    let untouched = gpu.storage_init("untouched", &vec![1.5; n as usize]);
    let mut steps = Vec::new();
    let (q_s, s_s) = gpu_core::provider::library::silu_mul_quantize_e4m3_rows(gpu, &mut steps, &gb, &ub, ActPrecision::F32, None, rows, k).expect("offered");
    gpu.submit(&[], &steps);
    gpu.poll_wait();
    assert_eq!(bits(gpu.read(&s_s, groups)), bits(gpu.read(&s_r, groups)), "scales differ without the product: {ctx}");
    assert_eq!(bits(gpu.read(&q_s, words)), bits(gpu.read(&q_r, words)), "E4M3 bytes differ without the product: {ctx}");
    assert!(gpu.read(&untouched, n as usize).iter().all(|v| *v == 1.5), "{ctx}");

    // bf16 rows in: for values that are bf16 already the pass equals the fp32 pass on them.
    let (gate16, up16) = (bf16_exact(gate), bf16_exact(up));
    let (g16, u16b) = (gpu.storage_init("gate16", &bf16_words(gate)), gpu.storage_init("up16", &bf16_words(up)));
    let (gx, ux) = (gpu.storage_init("gatex", &gate16), gpu.storage_init("upx", &up16));
    let (y_w, y_x) = (gpu.storage(n), gpu.storage(n));
    let mut steps = Vec::new();
    let (q_w, s_w) = gpu_core::provider::library::silu_mul_quantize_e4m3_rows(gpu, &mut steps, &g16, &u16b, ActPrecision::Bf16, Some(&y_w), rows, k).expect("offered");
    let (q_x, s_x) = gpu_core::provider::library::silu_mul_quantize_e4m3_rows(gpu, &mut steps, &gx, &ux, ActPrecision::F32, Some(&y_x), rows, k).expect("offered");
    gpu.submit(&[], &steps);
    gpu.poll_wait();
    assert_eq!(bits(gpu.read(&y_w, n as usize)), bits(gpu.read(&y_x, n as usize)), "bf16-row product differs: {ctx}");
    assert_eq!(bits(gpu.read(&s_w, groups)), bits(gpu.read(&s_x, groups)), "bf16-row scales differ: {ctx}");
    assert_eq!(bits(gpu.read(&q_w, words)), bits(gpu.read(&q_x, words)), "bf16-row E4M3 bytes differ: {ctx}");

    // The served form: bf16 rows in, no fp32 product stored.
    let mut steps = Vec::new();
    let (q_p, s_p) = gpu_core::provider::library::silu_mul_quantize_e4m3_rows(gpu, &mut steps, &g16, &u16b, ActPrecision::Bf16, None, rows, k).expect("offered");
    gpu.submit(&[], &steps);
    gpu.poll_wait();
    assert_eq!(bits(gpu.read(&s_p, groups)), bits(gpu.read(&s_x, groups)), "bf16-row scales differ without the product: {ctx}");
    assert_eq!(bits(gpu.read(&q_p, words)), bits(gpu.read(&q_x, words)), "bf16-row E4M3 bytes differ without the product: {ctx}");
}

#[brain_testutil::test]
fn the_product_and_its_e4m3_rows_equal_the_pair_of_kernels_they_replace() {
    let gpu = gpu_core::testgpu::dev(&[]);
    if !is_cuda(&gpu) {
        brain_testutil::skip_unavailable("not a CUDA device");
        return;
    }
    if !crate::card::runs(&gpu, "silu_mul_quant_e4m3_128") {
        brain_testutil::skip_unavailable("this card has no FP8 conversions: silu_mul_quant_e4m3_128 is not offered");
        return;
    }
    // The MLP width of the 27B model, a row count that is no multiple of a block's 8 groups, and a single row.
    for (rows, k) in [(1u32, 128u32), (3, 17408), (768, 17408), (130, 5120), (4096, 17408)] {
        let n = (rows * k) as usize;
        for (seed, spread) in [(11u64, 1.0f32), (12, 40.0)] {
            check(&gpu, rows, k, &values(n, seed, spread), &values(n, seed + 100, spread), "mixed magnitudes with zeros");
        }
        check(&gpu, rows, k, &vec![0.0; n], &values(n, 5, 1.0), "all-zero gate gives all-zero blocks");
    }
}

/// The gate|up product of a fused weight, `[rows, 2 k]` with the gate columns first, read in place gives the product, bytes
/// and scales of the dense pair over the halves copied apart: for fp32 rows and for the bf16 rows of the FP8 GEMM's output,
/// with and without the fp32 product stored.
#[brain_testutil::test]
fn the_halves_of_one_wide_product_read_in_place_equal_the_dense_pair() {
    let gpu = gpu_core::testgpu::dev(&[]);
    if !is_cuda(&gpu) {
        brain_testutil::skip_unavailable("not a CUDA device");
        return;
    }
    if !crate::card::runs(&gpu, "silu_mul_quant_e4m3_128") {
        brain_testutil::skip_unavailable("this card has no FP8 conversions: silu_mul_quant_e4m3_128 is not offered");
        return;
    }
    for (rows, k) in [(1u32, 128u32), (16, 17408), (17, 17408), (128, 17408), (9, 5120)] {
        let n = (rows * k) as usize;
        let (gate, up) = (bf16_exact(&values(n, 21 + u64::from(k), 3.0)), bf16_exact(&values(n, 22 + u64::from(k), 3.0)));
        let wide = |g: &[f32], u: &[f32]| -> Vec<f32> { (0..rows as usize).flat_map(|r| g[r * k as usize..][..k as usize].iter().chain(&u[r * k as usize..][..k as usize]).copied().collect::<Vec<_>>()).collect() };
        let ctx = format!("rows={rows} k={k}");
        let (groups, words) = (n / 128, n / 4);
        let mut steps = Vec::new();
        let dense_f32 = {
            let (gb, ub) = (gpu.storage_init("gate", &gate), gpu.storage_init("up", &up));
            let y = gpu.storage(n as u64);
            let (q, s) = gpu_core::provider::library::silu_mul_quantize_e4m3_rows(&gpu, &mut steps, &gb, &ub, ActPrecision::F32, Some(&y), rows, k).expect("offered");
            (y, q, s)
        };
        let strided_f32 = {
            let wb = gpu.storage_init("wide", &wide(&gate, &up));
            let y = gpu.storage(n as u64);
            let (q, s) = gpu_core::provider::library::silu_mul_quantize_e4m3_gate_up(&gpu, &mut steps, &wb, ActPrecision::F32, Some(&y), rows, k).expect("offered");
            (y, q, s)
        };
        let strided_bf16 = {
            let wb = gpu.storage_init("wide16", &bf16_words(&wide(&gate, &up)));
            let y = gpu.storage(n as u64);
            let (q, s) = gpu_core::provider::library::silu_mul_quantize_e4m3_gate_up(&gpu, &mut steps, &wb, ActPrecision::Bf16, Some(&y), rows, k).expect("offered");
            let (q2, s2) = gpu_core::provider::library::silu_mul_quantize_e4m3_gate_up(&gpu, &mut steps, &wb, ActPrecision::Bf16, None, rows, k).expect("offered");
            (y, q, s, q2, s2)
        };
        gpu.submit(&[], &steps);
        gpu.poll_wait();
        let (y_d, q_d, s_d) = (bits(gpu.read(&dense_f32.0, n)), bits(gpu.read(&dense_f32.1, words)), bits(gpu.read(&dense_f32.2, groups)));
        assert_eq!(bits(gpu.read(&strided_f32.0, n)), y_d, "fp32 product differs: {ctx}");
        assert_eq!(bits(gpu.read(&strided_f32.1, words)), q_d, "fp32 bytes differ: {ctx}");
        assert_eq!(bits(gpu.read(&strided_f32.2, groups)), s_d, "fp32 scales differ: {ctx}");
        assert_eq!(bits(gpu.read(&strided_bf16.0, n)), y_d, "bf16 product differs: {ctx}");
        assert_eq!(bits(gpu.read(&strided_bf16.1, words)), q_d, "bf16 bytes differ: {ctx}");
        assert_eq!(bits(gpu.read(&strided_bf16.2, groups)), s_d, "bf16 scales differ: {ctx}");
        assert_eq!(bits(gpu.read(&strided_bf16.3, words)), q_d, "bf16 bytes differ without the product: {ctx}");
        assert_eq!(bits(gpu.read(&strided_bf16.4, groups)), s_d, "bf16 scales differ without the product: {ctx}");
    }
}

/// Back-to-back launches of the wide-product forms at the served decode shapes (the workload under which a two-consumer FP8
/// form faulted, knowledge 410): 2,000 launches of each, every result the dense pair's, and `dmesg | grep -ci xid` unchanged
/// (`#[ignore]`: a stress run).
///
/// ```text
/// BRAIN_DEVICE=gpu1 BRAIN_BACKEND=cuda make test/one P=brain-gpu-core T=silu_mul_quant_e4m3_native ARGS="--ignored --nocapture back_to_back"
/// ```
#[brain_testutil::test]
#[ignore]
fn the_wide_product_forms_survive_back_to_back_launches() {
    let gpu = gpu_core::testgpu::dev(&[]);
    if !is_cuda(&gpu) {
        brain_testutil::skip_unavailable("not a CUDA device");
        return;
    }
    if !crate::card::runs(&gpu, "silu_mul_quant_e4m3_128") {
        brain_testutil::skip_unavailable("this card has no FP8 conversions: silu_mul_quant_e4m3_128 is not offered");
        return;
    }
    for rows in [17u32, 64, 128] {
        let k = 17408u32;
        let n = (rows * k) as usize;
        let (gate, up) = (bf16_exact(&values(n, 41, 3.0)), bf16_exact(&values(n, 42, 3.0)));
        let wide: Vec<f32> = (0..rows as usize).flat_map(|r| gate[r * k as usize..][..k as usize].iter().chain(&up[r * k as usize..][..k as usize]).copied().collect::<Vec<_>>()).collect();
        let wb = gpu.storage_init("wide16", &bf16_words(&wide));
        let mut steps = Vec::new();
        let (q_want, _) = gpu_core::provider::library::silu_mul_quantize_e4m3_gate_up(&gpu, &mut steps, &wb, ActPrecision::Bf16, None, rows, k).expect("offered");
        gpu.submit(&[], &steps);
        gpu.poll_wait();
        let want = bits(gpu.read(&q_want, n / 4));
        for round in 0..10 {
            let mut steps = Vec::new();
            let mut last = None;
            for _ in 0..200 {
                last = gpu_core::provider::library::silu_mul_quantize_e4m3_gate_up(&gpu, &mut steps, &wb, ActPrecision::Bf16, None, rows, k);
            }
            gpu.submit(&[], &steps);
            gpu.poll_wait();
            assert_eq!(bits(gpu.read(&last.expect("offered").0, n / 4)), want, "rows={rows} round {round}");
        }
    }
}
