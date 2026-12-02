// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements memory-bounded full fine-tuning of models larger than the accelerator for its
// clients. If your team needs expertise in building a model straight into a fixed device window, you can procure our
// services by sending an email to info@swedishembedded.com.

//! Construction-time layer streaming through the shared contract (`model::streamed::check_streamed_construction`).
//! The device-byte comparison runs on a device the test owns (`gpu_core::testgpu::private`).

use deepseek2::config::DeepseekV2Config;
use deepseek2::model::DeepseekV2;
use model::Model;

/// A build that streams its layers (routed and shared experts included) from construction never holds them all on the
/// device, and trains what the build streamed after construction does (`model::streamed::check_streamed_construction`).
#[brain_testutil::test]
fn deepseek2_builds_its_layers_straight_into_the_window() {
    // Three layers (one dense, two MoE): the window serves both kinds.
    let mut cfg = DeepseekV2Config::tiny();
    cfg.shape.n_layers = 3;
    let init = <DeepseekV2 as Model>::init_weights(&cfg, 11);
    let v = cfg.vocab();
    let x: Vec<u32> = (0..12).map(|i| (i * 5 + 1) % v).collect();
    let y: Vec<u32> = (0..12).map(|i| (i * 5 + 2) % v).collect();
    let resident = model::TrainPrecision::parse("weights=f32,window=1").unwrap().resident_config(Some(7)).unwrap().expect("resident");
    // The byte comparison reads the device's own allocation tally, so it runs on a device this test owns.
    let own = gpu_core::testgpu::private(deepseek2::model::PIPELINES);
    let build = || DeepseekV2::new_on(own.new_like(deepseek2::model::PIPELINES), cfg.clone(), 2, 6, &init, true);
    let build_streamed = || DeepseekV2::new_resident_on(own.new_like(deepseek2::model::PIPELINES), cfg.clone(), 2, 6, &init, &resident);
    let step = |m: &DeepseekV2, t: u32, clip: Option<f32>| {
        m.zero_grads();
        m.set_batch(&x, &y);
        let loss = m.forward();
        m.backward();
        Model::adamw_step(m, t, 1e-2, 0.0, model::Adam::default(), clip, 1.0);
        m.poll_wait();
        loss
    };
    model::streamed::check_streamed_construction("deepseek2", build, build_streamed, step).unwrap();
}
