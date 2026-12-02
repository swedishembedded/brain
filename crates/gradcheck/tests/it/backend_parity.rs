// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Cross-backend forward parity (#10): brain's from-scratch Qwen3 forward must
//! produce the same logits on the CPU backend and on the device the command
//! line names (`--device gpu0 --backend cuda`), for the same weights + input.
//! Together with the gradcheck suite running green on those backends (analytic
//! grads == finite differences) and the TTS NPU==CPU parity tests, this is the
//! CPU == GPU == NPU parity gate.
//!
//! The CPU is built under `gpu_core::with_backend`; the device is the process's
//! own, so the same model is built twice in one process and the logits diffed.
//! A run that names no GPU compares nothing and says which flags to pass.

use std::collections::HashMap;

use gpu_core::Backend;
use qwen3::{Qwen, QwenConfig};

fn logits(cfg: &QwenConfig, init: &HashMap<String, Vec<f32>>, x: &[u32]) -> Vec<f32> {
    // batch 1 (logits_all requires it); the model + its Gpu drop at end of scope.
    let m = Qwen::new(cfg.clone(), 1, x.len() as u32, init);
    m.logits_all(x)
}

#[brain_testutil::test]
fn cpu_gpu_forward_parity() {
    if brain_testutil::gpu_tests_skipped() {
        return;
    }
    let device = brain_testutil::device::device();
    if !device.is_gpu() {
        brain_testutil::skip_unavailable("compares the CPU with the device the command line names, and it named none: pass --device gpuN --backend cuda");
        return;
    }
    let cfg = QwenConfig::tiny();
    let init = qwen3::init_weights(&cfg, 7);
    let x: Vec<u32> = (0..12).map(|i| ((i * 5 + 1) % 23) as u32).collect();

    let lc = gpu_core::with_backend(Backend::Cpu, || logits(&cfg, &init, &x));
    let lg = logits(&cfg, &init, &x);
    let name = format!("{} {}", device.device, device.backend.as_deref().unwrap_or(""));
    assert_eq!(lc.len(), lg.len(), "{name}: logit count mismatch across backends");

    let maxd = lc.iter().zip(&lg).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    let scale = lc.iter().fold(1f32, |m, &v| m.max(v.abs()));
    let rel = maxd / scale;
    eprintln!("CPU vs {name} forward logits: max-abs {maxd:.3e}, scale {scale:.2e}, rel {rel:.3e} ({} logits)", lc.len());
    // fp32 GPU vs CPU reduction-order differences only.
    assert!(rel < 5e-3, "{name}: cross-backend logits diverge: max-abs {maxd}, rel {rel}");
}
