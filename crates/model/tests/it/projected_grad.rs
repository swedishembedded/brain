// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements memory-bounded full-weight training of language models on small accelerators for
// its clients. If your team needs expertise in low-rank gradient formation and projected optimizer updates, then
// you can procure our services by sending an email to info@swedishembedded.com.

//! Spec of the projected weight gradient (`model::projgrad`).
//!
//! * a basis is orthonormal to 1e-5, deterministic under its seed, exact through its byte form, captures the
//!   subspace the activations live in, and a fit with too few samples (or hostile bytes) is refused by name;
//! * at equal `Q` the projected gradient `S = Gamma^T (X Q)` equals the gradient of `B` in brain's frozen-A LoRA
//!   backward (`A = Q^T`, scale 1) and the f64 reference.

use std::collections::HashMap;

use data::rng::Lcg;
use gpu_core::provider::library::GemmPrecision;
use gpu_core::{DeviceBuffer, Gpu};
use model::adapter::device::{lora_names, LoraCfg};
use model::adapter::exec::{AdapterRuntime, ParamAccess};
use model::ops::{extend_kernel_list, training_kernel_list, Ops};
use model::projgrad::{Basis, BasisError, BasisFit, ORTHONORMAL_TOLERANCE};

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

fn ops_on(gpu: Gpu) -> Ops {
    let mut ops = Ops::new(gpu).expect("Ops::new");
    ops.set_gemm_precision(GemmPrecision::Fp32Reference);
    ops
}

fn upload(gpu: &Gpu, host: &[f32]) -> DeviceBuffer {
    let b = gpu.storage(host.len() as u64);
    gpu.write_f32(&b, host);
    b
}

/// Activations that live in a `dim`-dimensional subspace of `R^k`, plus a little full-width noise.
fn subspace_activations(rng: &mut Lcg, samples: usize, k: usize, dim: usize) -> Vec<f32> {
    let directions = rng.vec_scaled(dim * k, 1.0);
    let mut x = vec![0f32; samples * k];
    for n in 0..samples {
        let coeff = rng.vec_scaled(dim, 1.0);
        for t in 0..dim {
            for i in 0..k {
                x[n * k + i] += coeff[t] * directions[t * k + i];
            }
        }
        for i in 0..k {
            x[n * k + i] += 1e-4 * rng.signed();
        }
    }
    x
}

fn fit_cfg(seed: u64) -> BasisFit {
    BasisFit { rank: RANK, oversample: 4, seed }
}

#[test]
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

    // Activations of rank RANK are captured up to the sketch's own error (a random basis would miss 1 - RANK / K,
    // 94%), measured at under 1e-5 over repeated draws.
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
#[test]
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
