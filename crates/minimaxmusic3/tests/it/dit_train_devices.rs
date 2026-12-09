// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements training stacks whose fast GPU kernels are checked against a host reference for
// its clients. If your team needs expertise in cross-backend gradient verification then you can procure our services
// by sending an email to info@swedishembedded.com.

//! The DiT trainer's gradients on the device the binary's `--device` names against the CPU trainer's
//! (`-- --device gpu0 --backend cuda`, or `--device software`; the CPU when none is named).

use std::collections::BTreeSet;

use data::rng::Lcg;
use minimaxmusic3::config::DitConfig;
use minimaxmusic3::dit_train::{random_weights, Trainer, PIPELINES};

/// A config whose GEMM output dims clear `block::pick_gemm`'s measured tile-fill crossover (`m >= 8` rows, `n >= 128`
/// cols), so the backward really dispatches `matmul_dx_reg`/`matmul_dw_reg` instead of the naive pair, and its 9
/// rows: `DitConfig::tiny` is far below it and exercises only the naive arm, which is why the gate runs both.
fn tiled_config() -> (DitConfig, usize) {
    let cfg = DitConfig { in_channels: 4, condition_dim: 6, num_layers: 1, num_attention_heads: 2, attention_head_dim: 64, ff_inner_dim: 128, rotary_dim: 32, fourier_embedding_dim: 8 };
    (cfg, 8)
}

/// Every parameter's gradient of one step, and the kernels the step dispatched.
fn step(t: &Trainer) -> (Vec<(String, Vec<f32>)>, BTreeSet<String>) {
    t.gpu().reset_ops_counters();
    t.zero_grads();
    let _ = t.loss();
    t.backward();
    let counters = t.gpu().ops_counters();
    let seen = counters.by_kernel.keys().chain(counters.uncovered.keys()).cloned().collect();
    (t.param_names().into_iter().map(|n| (n.clone(), t.read_grad(&n))).collect(), seen)
}

/// The trainer's fast GEMM tier is gated on the device's queried capabilities, so `backend-cpu` never reaches the
/// register-tiled forward kernel. Run the SAME graph on the test device and require every gradient to agree with the
/// CPU trainer's, at a shape below the tile-fill crossover and one above it.
///
/// This is what keeps the fast tier honest: `matmul_reg3`/`matmul_gemv`/`matmul_dx_reg`/`matmul_dw_reg` carry
/// workgroup barriers the CPU JIT refuses, so on `backend-cpu` they are correct only because that backend routes them
/// to its native GEMMs by name. A kernel that fell out of both would return an untouched, all-zero gradient buffer
/// that every finite-difference check on the naive arm still passes. The dispatch assertions stop the gate from
/// covering the naive arm twice: the backward's (device-blind `pick_gemm`) on every device, the forward's fast tier
/// on a GPU, the only device that has it.
#[brain_testutil::test]
fn gradients_match_between_the_cpu_and_the_test_device() {
    for (label, cfg, length) in [("below the tile crossover", DitConfig::tiny(), 3usize), ("above it", tiled_config().0, tiled_config().1)] {
        let w = random_weights(&cfg, 71);
        let mut r = Lcg::new(data::rng::random_seed());
        let latents = r.vec_scaled(cfg.in_channels as usize * length, 0.3);
        let condition = r.vec_scaled(length * cfg.condition_dim as usize, 0.3);
        let target = r.vec_scaled(cfg.in_channels as usize * length, 0.3);

        let host = Trainer::new(cfg, &w, latents.clone(), condition.clone(), 0.4, length, target.clone());
        let dev = Trainer::new_on(gpu_core::testgpu::dev(&PIPELINES), cfg, &w, latents, condition, 0.4, length, target);
        let (ga, seen_cpu) = step(&host);
        let (gb, seen_dev) = step(&dev);

        if label == "above it" {
            for seen in [&seen_cpu, &seen_dev] {
                assert!(seen.contains("matmul_dx_reg"), "{label}: the register-tiled dX kernel was never dispatched");
                assert!(seen.contains("matmul_dw_reg"), "{label}: the register-tiled dW kernel was never dispatched");
            }
            if brain_testutil::device::device().is_gpu() {
                assert!(seen_dev.contains("matmul_reg3") || seen_dev.contains("matmul_gemv"), "{label}: the device forward stayed on the naive `matmul` - the fast tier is unreachable");
            } else {
                eprintln!("dit_train_devices: no GPU named (--device), so the device forward's fast tier is not checked");
            }
        }

        assert_eq!(ga.len(), gb.len());
        for ((na, a), (nb, b)) in ga.iter().zip(&gb) {
            assert_eq!(na, nb);
            assert!(a.iter().any(|v| v.abs() > 0.0), "{label}: gradient for {na} is all-zero on the host - the comparison would be vacuous");
            let scale = a.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
            let worst = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            assert!(worst <= 1e-3 * scale, "{label}: gradient for {na} diverged across backends: max|delta|={worst}, scale={scale}");
        }
    }
}
