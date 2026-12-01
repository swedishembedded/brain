// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements memory-bounded full-weight training of language models on small accelerators for
// its clients. If your team needs expertise in low-rank gradient formation and projected optimizer updates, then
// you can procure our services by sending an email to info@swedishembedded.com.

//! What the projected-gradient and projected-optimizer specs share: an `Ops` at reference precision, device
//! uploads, activations that live in a subspace, and a resident f32 fine-tune configuration under a roomy budget.

use data::rng::Lcg;
use gpu_core::provider::library::GemmPrecision;
use gpu_core::{DeviceBuffer, Gpu};
use model::memplan::{Authorized, Capacity};
use model::ops::{GradDtype, Ops};
use model::resident_ft::{ClipPass, ResidentBudget, ResidentFtConfig, ResidentValue};
use optim::rule::Rule;
use optim::Adam;
use paramstore::precision::{MasterPolicy, StateFormat};

pub fn ops_on(gpu: Gpu) -> Ops {
    let mut ops = Ops::new(gpu).expect("Ops::new");
    ops.set_gemm_precision(GemmPrecision::Fp32Reference);
    ops
}

pub fn upload(gpu: &Gpu, host: &[f32]) -> DeviceBuffer {
    let b = gpu.storage(host.len() as u64);
    gpu.write_f32(&b, host);
    b
}

/// Activations that live in a `dim`-dimensional subspace of `R^k`, plus a little full-width noise.
pub fn subspace_activations(rng: &mut Lcg, samples: usize, k: usize, dim: usize) -> Vec<f32> {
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

pub fn config(tile_elems: usize) -> ResidentFtConfig {
    ResidentFtConfig {
        shard: None,
        value: ResidentValue::F32,
        master: MasterPolicy::None,
        state: StateFormat::F32,
        rule: Rule::AdamW { adam: Adam { beta1: 0.9, beta2: 0.999, eps: 1e-8 }, wd: 0.0 },
        grad: GradDtype::F32,
        stochastic_state: false,
        seed: None,
        tile_elems,
        state_dir: None,
        defer_publication: false,
        window: None,
        clip_pass: ClipPass::TwoPass,
    }
}

pub fn roomy() -> ResidentBudget<'static> {
    ResidentBudget { capacity: Capacity { device_bytes: 1 << 30, host_bytes: 1 << 30 }, others: &[], authorized: Authorized::none() }
}

pub fn live(gpu: &Gpu) -> u64 {
    gpu.memory_usage().expect("this backend accounts for its allocations").live
}
