// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements memory-bounded full-weight training of language models on small accelerators for
// its clients. If your team needs expertise in verifying low-rank gradient formation against finite differences,
// then you can procure our services by sending an email to info@swedishembedded.com.

//! Finite-difference gate for the **projected weight gradient** (`model::projgrad`).
//!
//! A two-layer toy `Z = tanh(X W1^T) W2^T` with a squared-error loss against a fixed target. `W2` is frozen. `W1`
//! is trained only in an orthonormal basis `Q`: the parameter checked is the coefficient matrix `B [d, rank]` of
//! `W1 = W1_0 + B Q^T`, and its analytic gradient is the projected weight gradient `S = Gamma^T (X Q)` formed by
//! [`model::projgrad::DeviceBasis::accumulate_grad`] from the upstream gradient `Gamma` that the host `tanh` and
//! `W2` backward hand it. `Gamma` is not constant (the `tanh` makes it depend on `B`), so a wrong contraction, a
//! transposed `Q` or a wrong accumulation shows as a disagreement with the differences of the model's own forward.
//! `B` is small enough to check every entry ([`crate::elementwise_check`]).

use std::cell::RefCell;

use data::rng::Rng;
use gpu_core::select::Dtype;
use gpu_core::{DeviceBuffer, Gpu};
use model::ops::{Ops, Weight};
use model::projgrad::{Basis, BasisFit, DeviceBasis};

use crate::{elementwise_check, CheckModel, Report};

const M: usize = 16;
const K: usize = 16;
const D: usize = 6;
const OUT: usize = 5;
const RANK: usize = 3;

struct Harness {
    g: Gpu,
    ops: Ops,
    x_buf: DeviceBuffer,
    w1: Vec<f32>,
    w2: Vec<f32>,
    target: Vec<f32>,
    basis: Basis,
    device_basis: DeviceBasis,
    b: RefCell<Vec<f32>>,
    s_buf: DeviceBuffer,
}

impl Harness {
    fn new(seed: u64) -> Harness {
        let g = gpu_core::testgpu::dev(model::ops::kernel_list());
        let mut ops = Ops::new(g.share()).expect("Ops::new: full facade kernel set must be registered");
        // A gradient check differentiates the exact arithmetic: the fp32 reference tier.
        ops.set_gemm_precision(gpu_core::provider::library::GemmPrecision::Fp32Reference);
        let mut rng = Rng::new(seed ^ 0xB3);
        let mut init = |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| (rng.next_f32() - 0.5) * scale).collect() };
        let x = init(M * K, 2.0);
        let basis = Basis::fit(&x, M, K, &BasisFit { rank: RANK, oversample: 5, seed }).expect("the toy batch is enough rows for the fit");
        Harness {
            x_buf: g.storage_init("x", &x),
            w1: init(D * K, 1.0),
            w2: init(OUT * D, 1.0),
            target: init(M * OUT, 1.0),
            device_basis: basis.upload(&ops),
            basis,
            b: RefCell::new(init(D * RANK, 0.5)),
            s_buf: g.storage((D * RANK) as u64),
            ops,
            g,
        }
    }

    /// `W1_0 + B Q^T`, `[D, K]`.
    fn effective_w1(&self) -> Vec<f32> {
        let b = self.b.borrow();
        let mut w = self.w1.clone();
        self.basis.apply_range(&mut w, 0, &b, 1.0);
        w
    }

    /// The forward on the host after the device product: `(tanh activations [M, D], outputs [M, OUT])`.
    fn forward(&self) -> (Vec<f32>, Vec<f32>) {
        let w = Weight::upload(&self.ops, &self.effective_w1(), D, K, Dtype::F32);
        let h = self.g.storage((M * D) as u64);
        let mut s = Vec::new();
        let act = self.ops.act_f32(&self.x_buf, 0, M as u32, K as u32);
        self.ops.matmul_rows(&mut s, &w, (0, D as u32), &act, &h, 0);
        self.g.submit(&[], &s);
        let a: Vec<f32> = self.g.read(&h, M * D).iter().map(|v| v.tanh()).collect();
        let z = (0..M * OUT).map(|p| (0..D).map(|d| a[(p / OUT) * D + d] * self.w2[(p % OUT) * D + d]).sum()).collect();
        (a, z)
    }
}

impl CheckModel for Harness {
    fn param_names(&self) -> Vec<String> {
        vec!["b".into()]
    }

    fn read_weight(&self, name: &str) -> Vec<f32> {
        assert_eq!(name, "b", "projected_grad harness: unknown parameter {name}");
        self.b.borrow().clone()
    }

    fn write_weight(&self, name: &str, data: &[f32]) {
        assert_eq!(name, "b", "projected_grad harness: unknown parameter {name}");
        assert_eq!(data.len(), D * RANK, "b: size mismatch");
        *self.b.borrow_mut() = data.to_vec();
    }

    fn read_grad(&self, name: &str) -> Vec<f32> {
        assert_eq!(name, "b", "projected_grad harness: unknown parameter {name}");
        self.g.read(&self.s_buf, D * RANK)
    }

    fn loss(&self) -> f32 {
        let (_, z) = self.forward();
        // f64 accumulation: the central difference subtracts two nearby losses.
        (z.iter().zip(&self.target).map(|(a, t)| ((a - t) as f64).powi(2)).sum::<f64>() / (2.0 * M as f64)) as f32
    }

    fn zero_grads(&self) {
        self.g.write_f32(&self.s_buf, &[0.0; D * RANK]);
    }

    fn backward(&self) {
        let (a, z) = self.forward();
        // dZ = (Z - T) / M; dA = dZ W2; Gamma = dA * (1 - A^2) is the gradient at the pre-activation.
        let dz: Vec<f32> = z.iter().zip(&self.target).map(|(z, t)| (z - t) / M as f32).collect();
        let gamma: Vec<f32> = (0..M * D)
            .map(|p| {
                let da: f32 = (0..OUT).map(|o| dz[(p / D) * OUT + o] * self.w2[o * D + p % D]).sum();
                da * (1.0 - a[p] * a[p])
            })
            .collect();
        let gamma_buf = self.g.storage_init("gamma", &gamma);
        let mut s = Vec::new();
        self.device_basis.accumulate_grad(&self.ops, &mut s, &self.x_buf, &gamma_buf, M as u32, D as u32, &self.s_buf);
        self.g.submit(&[&self.s_buf], &s);
    }
}

/// **The gate.** Every entry of the coefficient matrix `B` of a projected linear, checked by central differences
/// of the toy model's own forward against `S = Gamma^T (X Q)`.
pub fn check_projected_grad(seed: u64) -> Report {
    elementwise_check(&Harness::new(seed), "b", 1e-2)
}
