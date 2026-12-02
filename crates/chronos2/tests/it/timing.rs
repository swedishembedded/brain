// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! End-to-end `forecast_quantiles` timing for Chronos-2 (excludes model load).
//! Needs `--input chronos2-weights=PATH`; the device is `--device`. Context 512 (`--param context=N`)
//! (→ 32 patches +REG +2 out = S=35, matching the exported NPU core graph),
//! horizon 24 (`--param horizon=N`).

use chronos2::Chronos2;
use std::time::Instant;

#[brain_testutil::test]
fn forecast_timing() {
    let Some(weights) = crate::weights() else { return };
    if brain_testutil::gpu_tests_skipped() {
        return;
    }
    let ctx: usize = brain_testutil::param("context", 512);
    let horizon: usize = brain_testutil::param("horizon", 24);
    let dev = brain_testutil::device::device().device.clone();

    let model = Chronos2::load_on(gpu_core::testgpu::dev(chronos2::model::PIPELINES), &weights).expect("load chronos2.safetensors");
    let context: Vec<f32> = (0..ctx).map(|i| 100.0 + 10.0 * (i as f32 * 0.03).sin()).collect();

    let _ = model.forecast_quantiles(&context, horizon); // warm
    let n = 3;
    let t0 = Instant::now();
    for _ in 0..n {
        let _ = model.forecast_quantiles(&context, horizon);
    }
    let per = t0.elapsed().as_secs_f64() / n as f64;
    eprintln!("chronos2 forecast ctx={ctx} h={horizon} [{dev}]: {:.3} s/forecast ({:.1} ms)", per, per * 1e3);
}
