// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving restructuring of diffusion transformers for its clients. If your
// team needs expertise in changing how a model dispatches its linears without moving its numbers then you can procure
// our services by sending an email to info@swedishembedded.com.

//! The FLUX.1 forward's numbers and dispatches, pinned at a fixed tiny model on the device the binary's `--device`
//! names (the CPU by default), at each weight tier the model builds (fp32, and int8 with its fp32 boundary linears):
//! the predicted tokens of a Kontext-shaped call (text, a generated image and one reference) and the per-kernel census
//! of what that forward dispatched (kernel name, calls, and the work its parameters describe). Not a parity test (that
//! is `dit_parity`): a characterization of what the forward computes today, so a change to how it dispatches has to
//! leave both where they were (`brain_testutil::pinned`). The census is exact by nature; the outputs are compared
//! within `REL` of their norm, and each run prints its bit digest so a refactor that must not move a bit compares
//! them (`-- --param pins=exact` also requires every bit, on the host the digests were recorded on).

use brain_testutil::pinned::{assert_device_pinned, assert_device_text_pinned, text_digest, PerBackend, Pins};
use data::rng::Lcg;
use flux1::{position_ids, Flux1Config, Flux1Model, Precision};

/// Within this fraction of a tensor's pinned norm in its backend's own table: a backend reorders no reduction
/// between runs, so this only absorbs another host's math library.
const REL: f64 = 1e-6;

/// Every sliced width a multiple of 64 floats and 64 text rows, which the int8 tier's binding alignment needs.
fn tiny() -> Flux1Config {
    Flux1Config {
        in_channels: 64,
        context_in_dim: 128,
        vec_in_dim: 64,
        hidden: 128,
        n_heads: 2,
        depth_double: 2,
        depth_single: 2,
        axes_dim: [8, 28, 28],
        ..Flux1Config::dev()
    }
}

/// Every tensor of the manifest drawn independently, so two linears of one shape hold different weights and a
/// linear wired to the wrong one moves the output.
fn tensors(cfg: &Flux1Config) -> flux1::Tensors {
    // seed: frozen - the pins below were measured at this draw
    let mut rng = Lcg::new(0xf1);
    let mut ts = flux1::Tensors::new();
    for (name, shape) in cfg.tensor_manifest() {
        let n: usize = shape.iter().product();
        let (base, amp) = if name.ends_with(".scale") { (1.0, 0.1) } else { (0.0, 0.08) };
        let data: Vec<f32> = (0..n).map(|_| base + rng.scaled(amp)).collect();
        ts.insert(name, (shape, data));
    }
    ts
}

/// The predicted noise span and the dispatch census of one forward at `precision`.
fn forward(precision: Precision) -> (Vec<f32>, Vec<String>) {
    let cfg = tiny();
    let gpu = gpu_core::testgpu::dev(&flux1::KERNELS);
    let (nt, n_img) = (64usize, 4 * 4 + 2 * 2);
    let model = Flux1Model::new_with(&cfg, &tensors(&cfg), gpu, (nt + n_img) as u32, precision);
    let ids = position_ids(nt, 4, 4, &[(2, 2)]);
    let img: Vec<f32> = (0..n_img * cfg.in_channels).map(|i| (i as f32 * 0.7).sin()).collect();
    let ctx: Vec<f32> = (0..nt * cfg.context_in_dim).map(|i| (i as f32 * 0.3).cos()).collect();
    let pooled: Vec<f32> = (0..cfg.vec_in_dim).map(|i| (i as f32 * 0.11).sin()).collect();
    let recording = gpu_core::cost::Recording::live();
    let out = model.forward(&img, &ctx, &pooled, 0.7, 3.5, &ids, 16);
    (out, census(recording.take()))
}

/// One line per dispatched kernel: its name, calls and the work its parameters describe.
fn census(report: gpu_core::cost::CostReport) -> Vec<String> {
    let covered = report.by_kernel.iter().map(|(name, k)| format!("{name} calls={} flops={} int_ops={} bytes={}", k.calls, k.cost.flops, k.cost.int_ops, k.cost.bytes));
    let uncovered = report.uncovered.iter().map(|(name, calls)| format!("{name} calls={calls} (no cost formula)"));
    covered.chain(uncovered).collect()
}

fn check(what: &str, precision: Precision, pins: &PerBackend, census_pin: &PerBackend<u64>) {
    let (out, lines) = forward(precision);
    println!("{what}: census {:#018x}", text_digest(&lines));
    assert_device_pinned(what, &[("out".to_string(), out)], pins, REL);
    assert_device_text_pinned(&format!("{what} census"), &lines, census_pin);
}

#[brain_testutil::test]
fn the_fp32_forward_stays_pinned() {
    check("flux1 fp32 forward", Precision::F32, F32, F32_CENSUS);
}

#[brain_testutil::test]
fn the_int8_forward_stays_pinned() {
    check("flux1 int8 forward", Precision::Int8, INT8, INT8_CENSUS);
}

const F32: &PerBackend = &[
("cpu", Pins { bits: 0xad729a97711071a3, tensors: &[("out", 1.6399882094761097e1, -2.066431747749448e0)] }),
("software", Pins { bits: 0x271c0f95d7c40480, tensors: &[("out", 1.6399882876641648e1, -2.066425444558263e0)] }),
];
const F32_CENSUS: &PerBackend<u64> = &[("cpu", 0x4a80c0f42d97d3fc), ("software", 0xc03405d0aca3dbfe)];
const INT8: &PerBackend = &[
("cpu", Pins { bits: 0xe7721f2636e55103, tensors: &[("out", 1.6399097140044464e1, -2.0465184655040503e0)] }),
("software", Pins { bits: 0xc43d87ec2289afc2, tensors: &[("out", 1.6395983094085032e1, -2.08083426207304e0)] }),
];
const INT8_CENSUS: &PerBackend<u64> = &[("cpu", 0x0403b5889721d3dc), ("software", 0xf1ec1816e868ebf1)];
