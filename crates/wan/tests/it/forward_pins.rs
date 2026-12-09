// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving restructuring of video diffusion transformers for its clients.
// If your team needs expertise in changing how a model dispatches its linears without moving its numbers then you can
// procure our services by sending an email to info@swedishembedded.com.

//! The Wan device stack's numbers and dispatches, pinned at a fixed tiny model on the CPU backend, at each weight tier
//! the engine builds: fp32, int8, int4, and int8 with a LoRA adapter applied as a runtime correction. Each pins the
//! prediction and the per-kernel census of what the forward dispatched (kernel name, calls, and the work its
//! parameters describe). Not a parity test (that is `dit_parity`): a characterization of what the stack computes
//! today, so a change to how its linears are held or dispatched has to leave both where they were
//! (`brain_testutil::pinned`; `-- --param pins=exact` also requires every bit, on the host the digests were recorded
//! on).

use std::collections::HashMap;

use brain_testutil::pinned::{assert_device_pinned, assert_device_text_pinned, text_digest, PerBackend, Pins};
use data::rng::Lcg;
use model::adapter::{BaseStorage, Delivery};
use model::lora::RuntimeLora;
use wan::config::WanConfig;
use wan::dev::{WanDitDev, WanDtype};
use wan::import::dit_manifest;
use wan::lora::{LoraAdapter, HostLoraCfg};
use wan::model::Tensors;
use wan::modelgrad::{grads, make_flow_batch, Cfg, ModelWeights};

/// Within this fraction of a tensor's pinned norm in its backend's own table: a backend reorders no reduction
/// between runs, so this only absorbs another host's math library.
const REL: f64 = 1e-6;

/// Widths a multiple of the int8/int4 group (32); 72 latent tokens (past the skinny-row GEMV's 32, so the video rows
/// take the register tile where the device has one) against 5 text rows (which take the GEMV).
fn cfg() -> Cfg {
    Cfg { dim: 32, ffn_dim: 64, n_heads: 4, latent: (3, 8, 12), ..Cfg::tiny() }
}

fn wan_cfg(c: &Cfg) -> WanConfig {
    WanConfig {
        name: "tiny-forward-pins",
        dim: c.dim,
        ffn_dim: c.ffn_dim,
        num_heads: c.n_heads,
        num_layers: c.n_layers,
        in_channels: c.in_channels,
        out_channels: c.out_channels,
        text_dim: c.text_dim,
        text_len: c.text_len,
        freq_dim: c.freq_dim,
        ..WanConfig::t2v_1_3b()
    }
}

/// Every tensor drawn independently, so two linears of one shape hold different weights; norm gains near one.
fn tensors(wc: &WanConfig) -> Tensors {
    // seed: frozen - the pins below were measured at this draw
    let mut rng = Lcg::new(0xa1);
    let mut t: Tensors = HashMap::new();
    for (name, shape) in dit_manifest(wc) {
        let n: usize = shape.iter().product();
        let gain = name.contains("norm_q") || name.contains("norm_k") || name.ends_with("norm3.weight");
        let v: Vec<f32> = (0..n).map(|_| if gain { 1.0 } else { 0.0 } + rng.scaled(0.1)).collect();
        t.insert(name, (shape, v));
    }
    t
}

/// A rank-4 adapter after two training steps, so every `B` is non-zero and each correction moves its linear.
fn runtime_lora(c: &Cfg, ts: &Tensors) -> RuntimeLora {
    let base = ModelWeights::from_tensors(c, ts).expect("host weights");
    // seed: frozen - the pins below were measured with this adapter
    let mut ad = LoraAdapter::new(c, HostLoraCfg::new(4, 0x10a));
    let x0: Vec<f32> = (0..c.latent_len()).map(|i| ((i % 23) as f32 / 23.0 - 0.5) * 1.1).collect();
    let noise: Vec<f32> = (0..x0.len()).map(|i| ((i % 13) as f32 / 13.0 - 0.5) * 0.8).collect();
    let rows = c.text_len - 1;
    let ctx: Vec<f32> = (0..rows * c.text_dim).map(|i| ((i % 7) as f32 / 7.0 - 0.5) * 1.4).collect();
    let b = make_flow_batch(c, &x0, &ctx, rows, 0.5, &noise);
    for _ in 0..2 {
        let (_l, g) = grads(c, &ad.apply(&base), &b);
        ad.step(&g, 5e-2);
    }
    match ad.delivery(BaseStorage::Quantized, 1.0).expect("lora has a runtime form") {
        Delivery::Runtime(d) => d,
        Delivery::Fold(_) => panic!("a quantized base must not fold"),
    }
}

/// The device the stack is built on.
fn device() -> Option<&'static str> {
    Some("cpu")
}

/// The prediction and the dispatch census of one forward at `dtype`.
fn forward(dtype: WanDtype, lora: bool) -> (Vec<f32>, Vec<String>) {
    let c = cfg();
    let wc = wan_cfg(&c);
    let ts = tensors(&wc);
    let rt = lora.then(|| runtime_lora(&c, &ts));
    let (lf, lh, lw) = c.latent;
    let dev = WanDitDev::build_adapted(&wc, &ts, lf as u32, lh as u32, lw as u32, device(), &[], dtype, rt.as_ref()).expect("build");
    let rows = c.text_len - 1;
    let ctx: Vec<f32> = (0..rows * c.text_dim).map(|i| ((i % 11) as f32 / 11.0 - 0.5) * 1.2).collect();
    dev.set_context(&ctx, rows);
    let latent: Vec<f32> = (0..c.in_channels * lf * lh * lw).map(|i| ((i % 29) as f32 / 29.0 - 0.5) * 1.3).collect();
    let recording = gpu_core::cost::Recording::live();
    let out = dev.forward(&latent, 500.0);
    (out, census(recording.take()))
}

/// One line per dispatched kernel: its name, calls and the work its parameters describe.
fn census(report: gpu_core::cost::CostReport) -> Vec<String> {
    let covered = report.by_kernel.iter().map(|(name, k)| format!("{name} calls={} flops={} int_ops={} bytes={}", k.calls, k.cost.flops, k.cost.int_ops, k.cost.bytes));
    let uncovered = report.uncovered.iter().map(|(name, calls)| format!("{name} calls={calls} (no cost formula)"));
    covered.chain(uncovered).collect()
}

fn check(what: &str, (dtype, lora): (WanDtype, bool), pins: &PerBackend, census_pin: &PerBackend<u64>) {
    let (out, lines) = forward(dtype, lora);
    println!("{what}: census {:#018x}", text_digest(&lines));
    assert_device_pinned(what, &[("out".to_string(), out)], pins, REL);
    assert_device_text_pinned(&format!("{what} census"), &lines, census_pin);
}

#[brain_testutil::test]
fn the_fp32_forward_stays_pinned() {
    check("wan fp32 forward", (WanDtype::F32, false), F32, F32_CENSUS);
}

#[brain_testutil::test]
fn the_int8_forward_stays_pinned() {
    check("wan int8 forward", (WanDtype::Int8, false), INT8, INT8_CENSUS);
}

#[brain_testutil::test]
fn the_int4_forward_stays_pinned() {
    check("wan int4 forward", (WanDtype::Int4, false), INT4, INT4_CENSUS);
}

#[brain_testutil::test]
fn the_int8_runtime_lora_forward_stays_pinned() {
    check("wan int8 runtime-LoRA forward", (WanDtype::Int8, true), INT8_LORA, INT8_LORA_CENSUS);
}

const F32: &PerBackend = &[
("cpu", Pins { bits: 0xb92783c3af6825b8, tensors: &[("out", 8.310313829534312e0, -3.4246523769106716e0)] }),
("software", Pins { bits: 0xb92783c3af6825b8, tensors: &[("out", 8.310313829534312e0, -3.4246523769106716e0)] }),
];
const F32_CENSUS: &PerBackend<u64> = &[("cpu", 0x8679e5418898a86d), ("software", 0x8679e5418898a86d)];
const INT8: &PerBackend = &[
("cpu", Pins { bits: 0xdce3ef3c4580a6f3, tensors: &[("out", 8.31187494454015e0, -3.422742980066687e0)] }),
("software", Pins { bits: 0xdce3ef3c4580a6f3, tensors: &[("out", 8.31187494454015e0, -3.422742980066687e0)] }),
];
const INT8_CENSUS: &PerBackend<u64> = &[("cpu", 0x8c349c4da08ab29e), ("software", 0x8c349c4da08ab29e)];
const INT4: &PerBackend = &[
("cpu", Pins { bits: 0x514a09a3a1c08fa8, tensors: &[("out", 8.246603038543656e0, -3.5821700284723192e0)] }),
("software", Pins { bits: 0x514a09a3a1c08fa8, tensors: &[("out", 8.246603038543656e0, -3.5821700284723192e0)] }),
];
const INT4_CENSUS: &PerBackend<u64> = &[("cpu", 0xeb54b5bf102d8bf7), ("software", 0xeb54b5bf102d8bf7)];
const INT8_LORA: &PerBackend = &[
("cpu", Pins { bits: 0x06eb8c6b58bb3c91, tensors: &[("out", 7.730325409765408e0, -3.740774940000847e0)] }),
("software", Pins { bits: 0x06eb8c6b58bb3c91, tensors: &[("out", 7.730325409765408e0, -3.740774940000847e0)] }),
];
const INT8_LORA_CENSUS: &PerBackend<u64> = &[("cpu", 0x753bb440092f7319), ("software", 0x753bb440092f7319)];
