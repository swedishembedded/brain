// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving restructuring of diffusion transformers for its clients. If your
// team needs expertise in changing how a model dispatches its linears without moving its numbers then you can procure
// our services by sending an email to info@swedishembedded.com.

//! The FLUX.2 forward's numbers and dispatches, pinned at a fixed tiny model on the CPU backend, at each weight tier
//! the model builds: fp32, int8 (its double-block `mlp.2` and boundary linears at fp32), int8 over a two-sample batch
//! with different timesteps, and int8 with a LoRA adapter applied as a runtime correction. Each pins the predicted
//! tokens and the per-kernel census of what the forward dispatched (kernel name, calls, and the work its parameters
//! describe). Not a parity test (that is `dit_parity`): a characterization of what the forward computes today, so a
//! change to how its linears are held or dispatched has to leave both where they were (`brain_testutil::pinned`;
//! `-- --param pins=exact` also requires every bit, on the host the digests were recorded on).

use brain_testutil::pinned::{assert_device_pinned, assert_device_text_pinned, text_digest, PerBackend, Pins};
use data::rng::Lcg;
use flux2::lora::{LoraAdapter, HostLoraCfg};
use flux2::modelgrad::Cfg;
use flux2::{position_ids, DitWeights, Flux2Config, Flux2Model, Precision, Sample};
use gpu_core::Gpu;

/// Within this fraction of a tensor's pinned norm in its backend's own table: a backend reorders no reduction
/// between runs, so this only absorbs another host's math library.
const REL: f64 = 1e-6;

/// The smallest FLUX.2 the int8 tier's binding alignment admits (text rows, hidden and mlp widths multiples of 64).
fn tiny() -> Flux2Config {
    Flux2Config { in_channels: 8, context_in_dim: 12, hidden: 64, n_heads: 2, depth_double: 2, depth_single: 2, axes_dim: [8, 8, 8, 8], txt_len: 64, ..Flux2Config::klein_4b() }
}

/// Every tensor of the manifest drawn independently, so two linears of one shape hold different weights and a
/// linear wired to the wrong one moves the output.
fn tensors(cfg: &Flux2Config) -> flux2::Tensors {
    // seed: frozen - the pins below were measured at this draw
    let mut rng = Lcg::new(0xf2);
    let mut ts = flux2::Tensors::new();
    for (name, shape) in cfg.tensor_manifest() {
        let n: usize = shape.iter().product();
        let (base, amp) = if name.ends_with(".scale") { (1.0, 0.1) } else { (0.0, 0.08) };
        let data: Vec<f32> = (0..n).map(|_| base + rng.scaled(amp)).collect();
        ts.insert(name, (shape, data));
    }
    ts
}

/// A rank-4 adapter over every linear the trainer targets, with `B` drawn non-zero so each correction moves its
/// linear's output.
fn runtime_lora(cfg: &Flux2Config) -> model::lora::RuntimeLora {
    // seed: frozen - the pins below were measured with this adapter
    let mut ad = LoraAdapter::new(&Cfg::from_flux2(cfg, 1, 1), HostLoraCfg::new(4, 0x10a));
    let mut rng = Lcg::new(0xb0);
    for pair in ad.pairs_mut() {
        pair.b.iter_mut().for_each(|v| *v = rng.scaled(0.05));
    }
    model::lora::RuntimeLora::new(ad.runtime_deltas_at(1.0))
}

/// A generated 4x4 image and three 4x4 references: with the 64 text rows a sample is 128 rows, so every sample's
/// rows (and its int8 activation scales) start on a 256-byte binding boundary.
const N_IMG: usize = 4 * 4 * 4;

/// One sample's packed latents and text, varied by `phase`.
fn sample_inputs(cfg: &Flux2Config, phase: f32) -> (Vec<f32>, Vec<f32>) {
    let img = (0..N_IMG * cfg.in_channels).map(|i| (i as f32 * 0.7 + phase).sin()).collect();
    let ctx = (0..cfg.txt_len * cfg.context_in_dim).map(|i| (i as f32 * 0.3 + phase).cos()).collect();
    (img, ctx)
}

/// The predictions (one tensor per sample) and the dispatch census of one forward over `samples` samples.
fn forward(precision: Precision, samples: usize, lora: bool) -> (Vec<(String, Vec<f32>)>, Vec<String>) {
    let cfg = tiny();
    let gpu = Gpu::new_cpu(&flux2::KERNELS);
    let ts = tensors(&cfg);
    let rt = lora.then(|| runtime_lora(&cfg));
    let n_max = (cfg.txt_len + N_IMG) as u32;
    let model = Flux2Model::new_adapted(&cfg, &DitWeights::Map(&ts), gpu, n_max, samples as u32, precision, rt.as_ref());
    let ids = position_ids(cfg.txt_len, 4, 4, &[(4, 4), (4, 4), (4, 4)]);
    let inputs: Vec<(Vec<f32>, Vec<f32>)> = (0..samples).map(|b| sample_inputs(&cfg, b as f32)).collect();
    let batch: Vec<Sample<'_>> = inputs.iter().enumerate().map(|(b, (img, ctx))| Sample { img_tokens: img, ctx, t: 0.7 - 0.2 * b as f32 }).collect();
    let recording = gpu_core::cost::Recording::live();
    let outs = model.forward_batch(&batch, &ids, 16);
    (outs.into_iter().enumerate().map(|(b, o)| (format!("out{b}"), o)).collect(), census(recording.take()))
}

/// One line per dispatched kernel: its name, calls and the work its parameters describe.
fn census(report: gpu_core::cost::CostReport) -> Vec<String> {
    let covered = report.by_kernel.iter().map(|(name, k)| format!("{name} calls={} flops={} int_ops={} bytes={}", k.calls, k.cost.flops, k.cost.int_ops, k.cost.bytes));
    let uncovered = report.uncovered.iter().map(|(name, calls)| format!("{name} calls={calls} (no cost formula)"));
    covered.chain(uncovered).collect()
}

fn check(what: &str, (precision, samples, lora): (Precision, usize, bool), pins: &PerBackend, census_pin: &PerBackend<u64>) {
    let (outs, lines) = forward(precision, samples, lora);
    println!("{what}: census {:#018x}", text_digest(&lines));
    assert_device_pinned(what, &outs, pins, REL);
    assert_device_text_pinned(&format!("{what} census"), &lines, census_pin);
}

#[brain_testutil::test]
fn the_fp32_forward_stays_pinned() {
    check("flux2 fp32 forward", (Precision::F32, 1, false), F32, F32_CENSUS);
}

#[brain_testutil::test]
fn the_int8_forward_stays_pinned() {
    check("flux2 int8 forward", (Precision::Int8, 1, false), INT8, INT8_CENSUS);
}

#[brain_testutil::test]
fn the_int8_batched_forward_stays_pinned() {
    check("flux2 int8 batched forward", (Precision::Int8, 2, false), INT8_BATCH, INT8_BATCH_CENSUS);
}

#[brain_testutil::test]
fn the_int8_runtime_lora_forward_stays_pinned() {
    check("flux2 int8 runtime-LoRA forward", (Precision::Int8, 1, true), INT8_LORA, INT8_LORA_CENSUS);
}

const F32: &PerBackend = &[
("cpu", Pins { bits: 0xe74fd999130db460, tensors: &[("out0", 5.072369595739474e0, -6.832368571311235e0)] }),
("software", Pins { bits: 0xe74fd999130db460, tensors: &[("out0", 5.072369595739474e0, -6.832368571311235e0)] }),
];
const F32_CENSUS: &PerBackend<u64> = &[("cpu", 0x3cb48fa5941412ce), ("software", 0x3cb48fa5941412ce)];
const INT8: &PerBackend = &[
("cpu", Pins { bits: 0xfbc0459dc6f3c984, tensors: &[("out0", 5.072220947319889e0, -6.832593083381653e0)] }),
("software", Pins { bits: 0xfbc0459dc6f3c984, tensors: &[("out0", 5.072220947319889e0, -6.832593083381653e0)] }),
];
const INT8_CENSUS: &PerBackend<u64> = &[("cpu", 0x87b18c4b2f36b347), ("software", 0x87b18c4b2f36b347)];
const INT8_BATCH: &PerBackend = &[
("cpu", Pins { bits: 0xb900ac3802b46747, tensors: &[("out0", 5.072220947319889e0, -6.832593083381653e0), ("out1", 5.1297003816028965e0, -7.423701170831919e0)] }),
("software", Pins {
    bits: 0xb900ac3802b46747,
    tensors: &[
        ("out0", 5.072220947319889e0, -6.832593083381653e0),
        ("out1", 5.1297003816028965e0, -7.423701170831919e0),
    ],
}),
];
const INT8_BATCH_CENSUS: &PerBackend<u64> = &[("cpu", 0x72610631ec22f44e), ("software", 0x72610631ec22f44e)];
const INT8_LORA: &PerBackend = &[
("cpu", Pins { bits: 0xef8a891740250d7d, tensors: &[("out0", 5.071063895916961e0, -6.829323962330818e0)] }),
("software", Pins { bits: 0xef8a891740250d7d, tensors: &[("out0", 5.071063895916961e0, -6.829323962330818e0)] }),
];
const INT8_LORA_CENSUS: &PerBackend<u64> = &[("cpu", 0xa4c571a7c79ec82c), ("software", 0xa4c571a7c79ec82c)];
