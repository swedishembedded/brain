// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements memory-bounded full-weight training of language models on small accelerators for
// its clients. If your team needs expertise in low-rank gradient formation and projected optimizer updates, then
// you can procure our services by sending an email to info@swedishembedded.com.

//! Spec of the projected weight gradient (`model::projgrad`, `ResidentFullFt` projected tensors).
//!
//! * a basis is orthonormal to 1e-5, deterministic under its seed, exact through its byte form, captures the
//!   subspace the activations live in, and a fit with too few samples (or hostile bytes) is refused by name;
//! * at equal `Q` the projected gradient `S = Gamma^T (X Q)` equals the gradient of `B` in brain's frozen-A LoRA
//!   backward (`A = Q^T`, scale 1) and the f64 reference;
//! * the projected path holds no `[d, k]` gradient: the build is smaller by exactly the dense gradient less `S`,
//!   and a backward's peak live bytes stay far below one dense gradient;
//! * the tiled update adds exactly `-eta S Q^T` to a weight, and one optimizer step on a fixed batch lowers the
//!   loss (the optimizer in the basis is specified in `projected_optimizer`).

use std::collections::HashMap;

use data::rng::Lcg;
use gpu_core::{DeviceBuffer, Gpu};
use model::adapter::device::{lora_names, LoraCfg};
use model::adapter::exec::{AdapterRuntime, ParamAccess};
use model::ops::{extend_kernel_list, training_kernel_list};
use model::projgrad::{Basis, BasisError, BasisFit, ORTHONORMAL_TOLERANCE};
use model::resident_ft::{ResidentFullFt, ResidentSpec};

use crate::projected_kit::{config, live, ops_on, roomy, subspace_activations, upload};

const D: usize = 64;
const K: usize = 128;
const RANK: usize = 8;
const M: usize = 16;

/// The training kernels plus the ones an adapter's backward dispatches (`axpy`, `grad_scale`).
fn adapter_kernels() -> &'static [(&'static str, &'static str)] {
    static LIST: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        let mut list = training_kernel_list().to_vec();
        extend_kernel_list(&mut list, model::adapter::merged::KERNELS);
        extend_kernel_list(&mut list, &[("grad_scale", kernels::GRAD_SCALE)]);
        list
    })
}

fn fit_cfg(seed: u64) -> BasisFit {
    BasisFit { rank: RANK, oversample: 4, seed }
}

#[brain_testutil::test]
fn a_fitted_basis_is_orthonormal_deterministic_exact_and_refuses_what_it_cannot_fit() {
    let mut rng = Lcg::random();
    let samples = 64;
    let x = subspace_activations(&mut rng, samples, K, RANK);

    let basis = Basis::fit(&x, samples, K, &fit_cfg(11)).unwrap();
    assert_eq!((basis.rank(), basis.width()), (RANK, K));
    assert!(basis.orthonormality_error() <= ORTHONORMAL_TOLERANCE, "orthonormality {}", basis.orthonormality_error());

    // The same seed and activations give the identical basis; another seed a different sketch.
    assert_eq!(basis, Basis::fit(&x, samples, K, &fit_cfg(11)).unwrap());
    assert_ne!(basis, Basis::fit(&x, samples, K, &fit_cfg(12)).unwrap());

    // Activations of rank RANK are captured up to the sketch's own error (a random basis would miss the fraction
    // 1 - RANK / K), measured at under 1e-5 over repeated draws.
    let (mut total, mut outside) = (0f64, 0f64);
    for n in 0..samples {
        let row = &x[n * K..(n + 1) * K];
        let inside: f64 = (0..RANK).map(|j| (0..K).map(|i| basis.rows()[j * K + i] as f64 * row[i] as f64).sum::<f64>().powi(2)).sum();
        let norm: f64 = row.iter().map(|v| (*v as f64).powi(2)).sum();
        total += norm;
        outside += norm - inside;
    }
    assert!(outside / total < 1e-4, "the basis misses {} of the activation energy", outside / total);

    // The byte form is exact, and bytes that are not a basis are refused rather than trusted.
    let bytes = basis.to_bytes();
    assert_eq!(Basis::from_bytes(&bytes).unwrap(), basis);
    assert!(matches!(Basis::from_bytes(&bytes[..bytes.len() - 4]), Err(BasisError::Malformed(_))));
    let mut skewed = bytes.clone();
    skewed[24..28].copy_from_slice(&0.5f32.to_le_bytes());
    assert!(matches!(Basis::from_bytes(&skewed), Err(BasisError::NotOrthonormal { .. })));

    let too_few = Basis::fit(&x[..(2 * (RANK + 4) - 1) * K], 2 * (RANK + 4) - 1, K, &fit_cfg(11)).unwrap_err();
    assert!(matches!(too_few, BasisError::TooFewSamples { needed: 24, .. }));
    assert!(too_few.to_string().contains("at least 2 (rank + oversample) = 24"), "{too_few}");
}

/// The `[D, K]` upstream-gradient and activation pair every gradient test shares.
fn batch(rng: &mut Lcg) -> (Vec<f32>, Vec<f32>) {
    (rng.vec_scaled(M * K, 1.0), rng.vec_scaled(M * D, 1.0))
}

/// `S = Gamma^T (X Q)` in f64, `[D, RANK]`.
fn reference_s(x: &[f32], gamma: &[f32], basis: &Basis) -> Vec<f64> {
    let xq: Vec<f64> = (0..M * RANK).map(|p| (0..K).map(|i| x[(p / RANK) * K + i] as f64 * basis.rows()[(p % RANK) * K + i] as f64).sum()).collect();
    (0..D * RANK).map(|p| (0..M).map(|m| gamma[m * D + p / RANK] as f64 * xq[m * RANK + p % RANK]).sum()).collect()
}

fn max_rel(got: &[f32], want: &[f64]) -> f64 {
    let peak = want.iter().fold(1e-12f64, |a, v| a.max(v.abs()));
    got.iter().zip(want).fold(0f64, |a, (g, w)| a.max((*g as f64 - w).abs())) / peak
}

struct LoraBuffers(HashMap<String, DeviceBuffer>, HashMap<String, DeviceBuffer>);

impl ParamAccess for LoraBuffers {
    fn weight(&self, name: &str) -> &DeviceBuffer {
        &self.0[name]
    }
    fn grad(&self, name: &str) -> Option<&DeviceBuffer> {
        self.1.get(name)
    }
}

/// Spec: at equal `Q` the projected gradient is the gradient of `B` in brain's frozen-A LoRA backward, with
/// `A = Q^T` and scale `alpha / rank = 1`.
#[brain_testutil::test]
fn the_projected_gradient_is_the_frozen_a_lora_gradient() {
    let gpu = Gpu::new(adapter_kernels());
    let ops = ops_on(gpu.share());
    let mut rng = Lcg::random();
    let (x_host, gamma_host) = batch(&mut rng);
    let basis = Basis::fit(&subspace_activations(&mut rng, 64, K, RANK + 2), 64, K, &fit_cfg(5)).unwrap();
    let want = reference_s(&x_host, &gamma_host, &basis);
    let (x, gamma) = (upload(&gpu, &x_host), upload(&gpu, &gamma_host));

    // The adapter path: A = Q^T frozen (no gradient buffer), B zero and trained.
    let mut cfg = LoraCfg::new(RANK as u32, RANK as f32, vec!["wq".into()]);
    cfg.freeze_a = true;
    let runtime = AdapterRuntime::new(&gpu, &cfg, M as u32, D as u32);
    let (a_name, b_name) = lora_names("blk.wq");
    let params = LoraBuffers(
        HashMap::from([(a_name, upload(&gpu, basis.rows())), (b_name.clone(), upload(&gpu, &vec![0f32; D * RANK]))]),
        HashMap::from([(b_name.clone(), upload(&gpu, &vec![0f32; D * RANK]))]),
    );
    let dx = upload(&gpu, &vec![0f32; M * K]);
    let mut steps = Vec::new();
    runtime.backward(runtime.reference_gemm(), &mut steps, &params, "blk.wq", &gamma, &x, &dx, M as u32, K as u32, D as u32, &|_, _| {});
    gpu.submit(&[], &steps);
    let lora_b = gpu.read(&params.1[&b_name], D * RANK);

    // The projected path: no adapter, no dense gradient.
    let s_out = gpu.storage((D * RANK) as u64);
    let mut steps = Vec::new();
    basis.upload(&ops).accumulate_grad(&ops, &mut steps, &x, &gamma, M as u32, D as u32, &s_out);
    gpu.submit(&[], &steps);
    let projected = gpu.read(&s_out, D * RANK);

    assert!(max_rel(&projected, &want) < 1e-5, "projected S vs f64 reference: {}", max_rel(&projected, &want));
    assert!(max_rel(&lora_b, &want) < 1e-5, "frozen-A LoRA gradient of B vs f64 reference: {}", max_rel(&lora_b, &want));
    let lora_f64: Vec<f64> = lora_b.iter().map(|v| *v as f64).collect();
    assert!(max_rel(&projected, &lora_f64) < 1e-5, "projected S vs the LoRA gradient: {}", max_rel(&projected, &lora_f64));
}

/// Spec: a projected tensor holds `[d, rank]`, not `[d, k]`; the backward's peak stays far below one dense
/// gradient; one projected SGD step lowers the loss and moves the weight by exactly `-eta S Q^T`.
#[brain_testutil::test]
fn a_projected_tensor_holds_no_dense_gradient_and_trains() {
    let own = gpu_core::testgpu::private(training_kernel_list());
    let ops = ops_on(own.share());
    let gpu = ops.gpu();
    let mut rng = Lcg::random();
    let teacher = rng.vec_scaled(D * K, 0.3);
    let init = HashMap::from([("l.weight".to_string(), rng.vec_scaled(D * K, 0.3))]);
    let (x_host, _) = batch(&mut rng);
    let target = matmul_nt(&x_host, &teacher);
    // A fit needs 2 (rank + p) rows; the batch of M = 16 rows serves rank 4 with p = 4.
    let basis = Basis::fit(&x_host, M, K, &BasisFit { rank: 4, oversample: 4, seed: 3 }).unwrap();
    let rank = basis.rank() as u32;

    let build = |spec: ResidentSpec| -> (ResidentFullFt, u64) {
        let before = live(gpu);
        // 100 elements a tile: tiles straddle rows of 128, so the tiled update is checked across row boundaries.
        let ft = ResidentFullFt::new(&ops, config(100), vec![spec], &init, &roomy()).unwrap();
        let held = live(gpu) - before;
        (ft, held)
    };
    let (dense, dense_held) = build(ResidentSpec::linear("l.weight", D as u32, K as u32, 0));
    drop(dense);
    let (mut ft, projected_held) = build(ResidentSpec::linear("l.weight", D as u32, K as u32, 0).projected(rank));
    // The basis's own [rank, k] buffer is allocated with the build, so a backward recorded once binds it for good.
    let basis_bytes = 4 * (rank as usize * K) as u64;
    assert_eq!(dense_held - projected_held + basis_bytes, 4 * (D * (K - rank as usize)) as u64, "the build holds [d, rank] and the [rank, k] basis where the dense one holds [d, k]");
    ft.set_basis(0, &basis).unwrap();
    assert!(ft.set_basis(0, &Basis::fit(&x_host, M, K, &BasisFit { rank: 2, oversample: 2, seed: 3 }).unwrap()).is_err(), "a basis of another rank is refused");

    let x = upload(gpu, &x_host);
    let predict = |ft: &ResidentFullFt| -> Vec<f32> {
        let y = gpu.storage((M * D) as u64);
        let mut s = Vec::new();
        let act = ops.act_f32(&x, 0, M as u32, K as u32);
        ops.matmul_rows(&mut s, ft.weight(0), (0, D as u32), &act, &y, 0);
        gpu.submit(&[], &s);
        gpu.read(&y, M * D)
    };
    let loss = |y: &[f32]| y.iter().zip(&target).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / (2.0 * M as f64);

    let y = predict(&ft);
    let before = loss(&y);
    let gamma_host: Vec<f32> = y.iter().zip(&target).map(|(a, b)| (a - b) / M as f32).collect();
    let gamma = upload(gpu, &gamma_host);

    let resting = live(gpu);
    gpu.reset_memory_peak();
    let mut s = Vec::new();
    ft.weight_grad(&ops, &mut s, 0, &x, &gamma, M as u32);
    gpu.submit(&[], &s);
    let peak = gpu.memory_usage().unwrap().peak_live - resting;
    assert!(peak < (4 * D * K / 4) as u64, "the backward's peak grew by {peak} bytes; one dense gradient is {}", 4 * D * K);

    let s_host = ft.read_grad(gpu, 0);
    assert_eq!(s_host.len(), D * rank as usize);
    let basis_r = ft.basis(0).unwrap().clone();
    let xq: Vec<f64> = (0..M * rank as usize).map(|p| (0..K).map(|i| x_host[(p / rank as usize) * K + i] as f64 * basis_r.rows()[(p % rank as usize) * K + i] as f64).sum()).collect();
    let want_s: Vec<f64> = (0..D * rank as usize).map(|p| (0..M).map(|m| gamma_host[m * D + p / rank as usize] as f64 * xq[m * rank as usize + p % rank as usize]).sum()).collect();
    assert!(max_rel(&s_host, &want_s) < 1e-4, "S vs reference: {}", max_rel(&s_host, &want_s));

    // `Basis::apply_range` adds `-eta S Q^T` to tiles of any length: tiles of 100 straddle the rows of K = 128.
    let w0 = ft.read_master(&ops, 0).unwrap();
    let eta = 0.05f32;
    let mut applied = w0.clone();
    for (c, tile) in applied.chunks_mut(100).enumerate() {
        basis_r.apply_range(tile, c * 100, &s_host, -eta);
    }
    let mut expected = w0.clone();
    for (p, e) in expected.iter_mut().enumerate() {
        let (row, col) = (p / K, p % K);
        *e -= eta * (0..rank as usize).map(|t| s_host[row * rank as usize + t] * basis_r.rows()[t * K + col]).sum::<f32>();
    }
    let off = applied.iter().zip(&expected).map(|(a, b)| ((a - b) as f64).abs()).fold(0f64, f64::max);
    assert!(off < 1e-6, "the tiled update is -eta S Q^T: off {off}");

    // One optimizer step on the build moves the weight, lowers the loss and zeroes the gradient.
    ft.step(&ops, eta, None, 1.0).unwrap();
    let w1 = ft.read_master(&ops, 0).unwrap();
    let moved = w1.iter().zip(&w0).map(|(a, b)| ((a - b) as f64).abs()).fold(0f64, f64::max);
    assert!(moved > 1e-4, "the step moved the weight by {moved}");
    assert!(loss(&predict(&ft)) < before, "one projected step lowers the loss ({before} -> {})", loss(&predict(&ft)));
    assert!(ft.read_grad(gpu, 0).iter().all(|v| *v == 0.0), "the step zeroes the gradient");
}

fn matmul_nt(x: &[f32], w: &[f32]) -> Vec<f32> {
    let mut y = vec![0f32; M * D];
    for m in 0..M {
        for d in 0..D {
            y[m * D + d] = (0..K).map(|i| x[m * K + i] * w[d * K + i]).sum();
        }
    }
    y
}
