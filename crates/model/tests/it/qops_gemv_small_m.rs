// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements fast decode for FP8 and NVFP4 checkpoints for its clients. If your team needs
// expertise in bandwidth-bound quantized GEMVs on one accelerator then you can procure our services by sending an
// email to info@swedishembedded.com.

//! Spec: a stored FP8 or NVFP4 weight multiplied against up to `GEMV_MAX_ROWS` activation rows is read by its own
//! float-read kernel (no decoded scratch), and the product equals the host product of the exact decoded weight, for
//! every row count, a row window that does not start at 0 and a ragged row count; above the row cap the tile decode
//! answers instead and agrees. Where the vendor library has the tile product (the default) the FP8 cap is two rows, since
//! the tile product reads the weight once for more rows than that (an NVFP4 weight: one where the tensor-core product takes over
//! from the second row, four without it, since the tile product writes the whole weight as bf16 first); while the library
//! declines (a recording that is replayed as a graph), or has no tensor-core product at all (a device below its floor, the
//! fp32 reference tier), the other GEMVs serve all `GEMV_MAX_ROWS`, and so does the dense bf16 GEMV, which serves one row
//! where the tile product is offered.

use checkpoint::packed::{CodecRegistry, QuantEncoding, TensorDescriptor, TensorSink, Tile};
use data::rng::Lcg;
use gpu_core::Gpu;
use model::ops::{training_kernel_list, DeviceWeightSink, Ops, Weight, GEMV_MAX_ROWS};


fn decode_weight(ops: &Ops, w: &Weight) -> Vec<f32> {
    let g = ops.gpu();
    let out = g.storage((w.n() * w.k()) as u64);
    let mut steps = Vec::new();
    ops.decode_tile(&mut steps, w, 0, w.n(), &out);
    g.submit(&[], &steps);
    g.read(&out, (w.n() * w.k()) as usize)
}

/// `y[mi, c] = sum_k x[mi, k] * wd[first + c, k]` in f64, with the root of the sum of squared terms beside each
/// (the scale rounding errors of any summation order are measured against).
fn host_product(x: &[f32], m: usize, k: usize, wd: &[f32], first: usize, count: usize) -> Vec<(f64, f64)> {
    let mut y = vec![(0f64, 0f64); m * count];
    for mi in 0..m {
        for c in 0..count {
            let terms: Vec<f64> = (0..k).map(|i| x[mi * k + i] as f64 * wd[(first + c) * k + i] as f64).collect();
            y[mi * count + c] = (terms.iter().sum(), terms.iter().map(|t| t * t).sum::<f64>().sqrt());
        }
    }
    y
}

fn check(ops: &Ops, w: &Weight, label: &str) {
    // With the library present the FP8 GEMV serves two rows; the NVFP4 GEMV one where the tensor-core product takes over from the
    // second row, and four where it does not (the tile product writes the whole weight as bf16 first).
    let gemv_rows = match w {
        Weight::Micro { .. } if ops.gpu().has_fused(gpu_core::Fused::MatmulNvfp4Mma8) => 1,
        _ if ops.gpu().declines_library() || !matches!(ops.gemm_path(), gpu_core::provider::library::GemmPath::Bf16TensorCore) => GEMV_MAX_ROWS as usize,
        Weight::Micro { .. } => 4,
        _ => 2,
    };
    let (n, k) = (w.n() as usize, w.k() as usize);
    let g = ops.gpu();
    let wd = decode_weight(ops, w);
    let mut rng = Lcg::new(data::rng::random_seed());
    for (m, first, count) in [(1usize, 0usize, n), (2, 0, n), (5, 3, n - 17), (GEMV_MAX_ROWS as usize, 0, n), (GEMV_MAX_ROWS as usize + 1, 0, n)] {
        let x = rng.vec_scaled(m * k, 1.0);
        let xb = g.storage_init("x", &x);
        let y = g.storage((m * count) as u64);
        let mut steps = Vec::new();
        let act = ops.act_f32(&xb, 0, m as u32, k as u32);
        ops.matmul_rows(&mut steps, w, (first as u32, count as u32), &act, &y, 0);
        // A device with native FP8 linears (sm_90) serves the rows its tuned table names a candidate for on that
        // candidate, which also reads the stored bytes but against the activation rounded to bf16 (or E4M3).
        let native_linear = g.cost_of(&steps).by_kernel.keys().any(|name| name.starts_with("native:") && !name.contains("cast"));
        g.submit(&[], &steps);
        let got = g.read(&y, m * count);
        let want = host_product(&x, m, k, &wd, first, count);
        for (i, (a, (b, scale))) in got.iter().zip(&want).enumerate() {
            // The GEMV accumulates in f32; the tile decode above the row cap and a native linear multiply on tensor
            // cores from bf16 (or narrower) operands.
            let tol = if m > gemv_rows || native_linear { 2e-2 * scale } else { 1e-5 * scale } + 1e-6;
            assert!((*a as f64 - b).abs() <= tol, "{label} m={m} first={first}: element {i} is {a}, host product {b} (scale {scale})");
        }
    }
}

/// A short weight (one 4-row round per workgroup) and a tall one (the grid walks several rounds per workgroup, as the
/// LM head does).
const SHAPES: [(usize, usize); 2] = [(37, 512), (4500, 128)];

#[brain_testutil::test]
fn stored_fp8_and_nvfp4_weights_multiply_few_rows_by_their_own_kernels() {
    let ops = Ops::new(Gpu::new(training_kernel_list())).expect("Ops::new");
    if !ops.gpu().caps().workgroup_reductions {
        return brain_testutil::skip_unavailable("the GEMV kernels need workgroup barriers (not the CPU JIT)");
    }
    for declines_library in [false, true] {
        ops.gpu().set_declines_library(declines_library);
        check_shapes(&ops);
    }
}

fn check_shapes(ops: &Ops) {
    for (n, k) in SHAPES {
        let raw = Lcg::new(data::rng::random_seed()).vec_scaled(n * k, 0.5);
        let fp8 = Weight::upload(ops, &raw, n, k, gpu_core::select::Dtype::F8E4M3);
        assert!(matches!(fp8, Weight::FP8 { .. }));
        check(ops, &fp8, &format!("fp8 [{n}, {k}]"));

        // NVFP4 from random valid bytes: E2M1 codes anywhere, E4M3 scales of ordinary magnitude, a tensor scale.
        let enc = QuantEncoding::nvfp4();
        let desc = TensorDescriptor::new("w", vec![n as u64, k as u64], enc.clone());
        let mut rng = Lcg::new(data::rng::random_seed());
        let payload: Vec<u8> = (0..desc.payload_bytes()).map(|_| rng.next_u32() as u8).collect();
        let scales = [1.5f32.to_le_bytes().to_vec(), (0..desc.scale_bytes(1)).map(|_| 0x30 + (rng.next_u32() % 0x20) as u8).collect::<Vec<u8>>()];
        let tile = Tile { elems: 0..desc.numel(), payload: &payload, scales: vec![&scales[0], &scales[1]] };
        let mut sink = DeviceWeightSink::new(ops);
        sink.begin(&desc).unwrap();
        sink.write_tile(&desc, &tile).unwrap();
        sink.finish(&desc).unwrap();
        let nvfp4 = sink.take_weight().unwrap();
        // The oracle of the tier is the reference codec: the device decode and the GEMV agree with it.
        let mut want = Vec::new();
        CodecRegistry::reference().decoder(&enc).unwrap().decode_tile(&desc, &tile, &mut want).unwrap();
        assert!(decode_weight(ops, &nvfp4).iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
        check(ops, &nvfp4, &format!("nvfp4 [{n}, {k}]"));
    }
}

/// Without the library's bf16 tensor-core tile product (a device below its floor, or the fp32 reference tier pinned),
/// the tile decode writes the whole weight out as f32 and multiplies it by the fp32 kernels at every row count, so the
/// FP8 GEMV serves every decode row count up to `GEMV_MAX_ROWS`. Capped at two rows there, a four-sequence decode step of
/// an FP8 checkpoint decoded every weight on every step.
#[brain_testutil::test]
fn without_the_tensor_core_tile_product_the_fp8_gemv_serves_every_decode_row_count() {
    let mut ops = Ops::new(Gpu::new(training_kernel_list())).expect("Ops::new");
    if !ops.gpu().caps().workgroup_reductions {
        return brain_testutil::skip_unavailable("the GEMV kernels need workgroup barriers (not the CPU JIT)");
    }
    ops.set_gemm_precision(gpu_core::provider::library::GemmPrecision::Fp32Reference);
    assert!(!matches!(ops.gemm_path(), gpu_core::provider::library::GemmPath::Bf16TensorCore));
    let g = ops.gpu();
    if !g.set_kernel_timing(true) {
        return brain_testutil::skip_unavailable("the backend cannot name the kernels it ran");
    }
    let (n, k) = (64usize, 512usize);
    let raw = Lcg::new(data::rng::random_seed()).vec_scaled(n * k, 0.5);
    let w = Weight::upload(&ops, &raw, n, k, gpu_core::select::Dtype::F8E4M3);
    assert!(matches!(w, Weight::FP8 { .. }));
    for m in [4usize, GEMV_MAX_ROWS as usize] {
        let x = g.storage_init("x", &Lcg::new(data::rng::random_seed()).vec_scaled(m * k, 1.0));
        let y = g.storage((m * n) as u64);
        let mut steps = Vec::new();
        ops.matmul_rows(&mut steps, &w, (0, n as u32), &ops.act_f32(&x, 0, m as u32, k as u32), &y, 0);
        g.reset_kernel_times();
        g.submit(&[], &steps);
        g.poll_wait();
        let ran: Vec<String> = g.kernel_times().unwrap_or_default().into_iter().map(|(name, _, _)| name).collect();
        assert!(ran.iter().any(|name| name.contains("fp8_gemv")), "m={m}: the FP8 GEMV did not run: {ran:?}");
        assert!(!ran.iter().any(|name| name.starts_with("weight_decode")), "m={m}: the weight was decoded first: {ran:?}");
    }
}

/// Without the library's bf16 tensor-core tile product (a device below its floor, or the fp32 reference tier pinned) a
/// dense bf16 weight is read by its own GEMV at every decode row count up to `GEMV_MAX_ROWS`, not only at one row: the
/// product it otherwise falls to is the portable skinny GEMM, which a four-sequence decode step ran at a third of the
/// GEMV's rate. The product still equals the host product of the stored weight to f32 rounding of the sum.
#[brain_testutil::test]
fn without_the_tensor_core_tile_product_the_bf16_gemv_serves_every_decode_row_count() {
    let mut ops = Ops::new(Gpu::new(training_kernel_list())).expect("Ops::new");
    if !ops.gpu().caps().workgroup_reductions {
        return brain_testutil::skip_unavailable("the GEMV kernels need workgroup barriers (not the CPU JIT)");
    }
    ops.set_gemm_precision(gpu_core::provider::library::GemmPrecision::Fp32Reference);
    let g = ops.gpu();
    if !g.set_kernel_timing(true) {
        return brain_testutil::skip_unavailable("the backend cannot name the kernels it ran");
    }
    let (n, k) = (70usize, 1032usize);
    let raw = Lcg::new(data::rng::random_seed()).vec_scaled(n * k, 0.5);
    let w = Weight::upload(&ops, &raw, n, k, gpu_core::select::Dtype::BF16);
    assert!(matches!(w, Weight::BF16 { .. }));
    let wd = decode_weight(&ops, &w);
    for m in 1..=GEMV_MAX_ROWS as usize {
        let x = Lcg::new(data::rng::random_seed()).vec_scaled(m * k, 1.0);
        let xb = g.storage_init("x", &x);
        let y = g.storage((m * n) as u64);
        let mut steps = Vec::new();
        ops.matmul_rows(&mut steps, &w, (0, n as u32), &ops.act_f32(&xb, 0, m as u32, k as u32), &y, 0);
        g.reset_kernel_times();
        g.submit(&[], &steps);
        g.poll_wait();
        let ran: Vec<String> = g.kernel_times().unwrap_or_default().into_iter().map(|(name, _, _)| name).collect();
        assert!(ran.iter().all(|name| name.contains("bf16_gemv")), "m={m}: the bf16 GEMV did not serve the product alone: {ran:?}");
        let got = g.read(&y, m * n);
        for (i, (a, (b, scale))) in got.iter().zip(host_product(&x, m, k, &wd, 0, n)).enumerate() {
            assert!((f64::from(*a) - b).abs() <= 1e-5 * scale + 1e-6, "m={m}: element {i} is {a}, host product {b} (scale {scale})");
        }
    }
}

/// Device time of a dense bf16 product at one to eight rows through `Ops`, at the bf16 shapes of a sparse-MoE decoder with
/// gated residual streams (`[n, k]`: the streams' down and up mix, the GDN gate projections, an indexer projection), the
/// kernel that ran named beside it (`#[ignore]`d: a measurement, not a gate; `--ignored --nocapture`). Each weight is
/// rotated through enough copies that every call meets it cold.
#[brain_testutil::test]
#[ignore = "a measurement; run explicitly with --ignored --nocapture"]
fn measure_dense_bf16_products_at_decode_row_counts() {
    let ops = Ops::new(Gpu::new(training_kernel_list())).expect("Ops::new");
    let g = ops.gpu();
    if !g.set_kernel_timing(true) {
        return brain_testutil::skip_unavailable("the backend cannot time kernels");
    }
    println!("library tile product: {}", matches!(ops.gemm_path(), gpu_core::provider::library::GemmPath::Bf16TensorCore) && !g.declines_library());
    for (n, k) in [(256usize, 8192usize), (8192, 256), (640, 2048), (32, 2048)] {
        let copies = (64usize << 20).div_ceil(n * k * 2).max(2);
        let ws: Vec<Weight> = (0..copies).map(|_| Weight::upload(&ops, &Lcg::new(data::rng::random_seed()).vec_scaled(n * k, 0.5), n, k, gpu_core::select::Dtype::BF16)).collect();
        for m in 1..=GEMV_MAX_ROWS as usize {
            let xb = g.storage_init("x", &Lcg::new(data::rng::random_seed()).vec_scaled(m * k, 1.0));
            let y = g.storage((m * n) as u64);
            let mut best = f64::INFINITY;
            let mut names = Vec::new();
            for t in 0..6 {
                let mut steps = Vec::new();
                for w in &ws {
                    ops.matmul_rows(&mut steps, w, (0, n as u32), &ops.act_f32(&xb, 0, m as u32, k as u32), &y, 0);
                }
                g.reset_kernel_times();
                g.submit(&[], &steps);
                g.poll_wait();
                let rows = g.kernel_times().unwrap_or_default();
                if t > 0 {
                    best = best.min(rows.iter().map(|r| r.1).sum::<f64>() * 1e3 / copies as f64);
                }
                names = rows.into_iter().map(|r| r.0).collect();
            }
            println!("[{n:>5}, {k:>5}] m={m}  {best:>8.1} us  {:>6.0} GB/s  {names:?}", (n * k * 2) as f64 / (best * 1e-6) / 1e9);
        }
    }
}
