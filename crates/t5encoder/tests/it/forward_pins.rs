// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving restructuring of text encoders for its clients. If your team
// needs expertise in changing how a model dispatches its linears without moving its numbers then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The T5 encoder's numbers and dispatches, pinned at a fixed tiny model on the device the binary's `--device` names
//! (the CPU by default), for the shared-bias T5 v1.1 topology and the per-block-bias, key-masked umT5 one: the last
//! hidden state and the per-kernel census of what the forward dispatched (kernel name, calls, and the work its
//! parameters describe). Not a parity test (that is `parity`): a characterization of what the encoder computes today,
//! so a change to how it dispatches has to leave both where they were (`brain_testutil::pinned`). The census is exact
//! by nature; each run prints its bit digest, so a refactor that must not move a bit compares them (`-- --param
//! pins=exact` also requires every bit, on the host the digests were recorded on).

use std::collections::HashMap;

use brain_testutil::pinned::{assert_device_pinned, assert_device_text_pinned, text_digest, PerBackend, Pins};
use data::rng::Lcg;
use gpu_core::Gpu;
use t5encoder::config::T5Config;
use t5encoder::model::T5Encoder;

/// Within this fraction of a tensor's pinned norm in its backend's own table: a backend reorders no reduction
/// between runs, so this only absorbs another host's math library.
const REL: f64 = 1e-6;

/// Toy dims whose linears land on both sides of the tile threshold: 16 rows against output widths of 64 (naive) and
/// 128 or 384 (tile).
fn tiny(base: T5Config) -> T5Config {
    T5Config { vocab: 256, d_model: 64, d_ff: 128, d_kv: 64, layers: 2, heads: 2, ..base }
}

/// Every tensor drawn independently, so two linears of one shape hold different weights.
fn init(cfg: &T5Config) -> HashMap<String, Vec<f32>> {
    // seed: frozen - the pins below were measured at this draw
    let mut rng = Lcg::new(0x75);
    cfg.tensor_manifest()
        .into_iter()
        .map(|(name, shape)| {
            let n: usize = shape.iter().product();
            let base = if name.contains("norm") { 1.0 } else { 0.0 };
            (name, (0..n).map(|_| base + rng.scaled(0.1)).collect())
        })
        .collect()
}

/// The device the encoder is built on.
fn device() -> Gpu {
    gpu_core::testgpu::dev(&t5encoder::model::PIPELINES)
}

/// The last hidden state and the dispatch census of one forward over two 8-token rows (the second padded at its
/// tail where the config masks keys).
fn forward(cfg: T5Config) -> (Vec<f32>, Vec<String>) {
    let (b, t) = (2u32, 8u32);
    let m = T5Encoder::new_on(device(), cfg.clone(), b, t, &init(&cfg));
    let ids: Vec<u32> = (0..b * t).map(|i| (i * 7 + 3) % cfg.vocab).collect();
    m.set_tokens(&ids);
    if cfg.masked {
        m.set_mask(&(0..b * t).map(|i| u32::from(i < t + 5)).collect::<Vec<_>>());
    }
    let recording = gpu_core::cost::Recording::live();
    m.forward();
    let census = census(recording.take());
    (m.read_hidden(), census)
}

/// One line per dispatched kernel: its name, calls and the work its parameters describe.
fn census(report: gpu_core::cost::CostReport) -> Vec<String> {
    let covered = report.by_kernel.iter().map(|(name, k)| format!("{name} calls={} flops={} int_ops={} bytes={}", k.calls, k.cost.flops, k.cost.int_ops, k.cost.bytes));
    let uncovered = report.uncovered.iter().map(|(name, calls)| format!("{name} calls={calls} (no cost formula)"));
    covered.chain(uncovered).collect()
}

fn check(what: &str, cfg: T5Config, pins: &PerBackend, census_pin: &PerBackend<u64>) {
    let (out, lines) = forward(cfg);
    println!("{what}: census {:#018x}", text_digest(&lines));
    assert_device_pinned(what, &[("hidden".to_string(), out)], pins, REL);
    assert_device_text_pinned(&format!("{what} census"), &lines, census_pin);
}

#[brain_testutil::test]
fn the_t5_forward_stays_pinned() {
    check("t5encoder t5 forward", tiny(T5Config::xxl()), T5, T5_CENSUS);
}

#[brain_testutil::test]
fn the_umt5_forward_stays_pinned() {
    check("t5encoder umt5 forward", tiny(T5Config::umt5_xxl()), UMT5, UMT5_CENSUS);
}

const T5: &PerBackend = &[
("cpu", Pins { bits: 0xa89b55c1b4301ca6, tensors: &[("hidden", 3.217775399248553e1, -1.891110555792693e1)] }),
("software", Pins { bits: 0xaf6e7fb8fdb33757, tensors: &[("hidden", 3.2177754044217814e1, -1.8911094384966418e1)] }),
];
const T5_CENSUS: &PerBackend<u64> = &[("cpu", 0x78fd50a2c32ec9e8), ("software", 0x913b291a2ed29558)];
const UMT5: &PerBackend = &[
("cpu", Pins { bits: 0x9f84678755f5775d, tensors: &[("hidden", 3.1895573423459137e1, -4.351497251845285e1)] }),
("software", Pins { bits: 0x7973c4fc8187a940, tensors: &[("hidden", 3.1895574452081966e1, -4.351493475268944e1)] }),
];
const UMT5_CENSUS: &PerBackend<u64> = &[("cpu", 0x30366b351032cabb), ("software", 0x28529e6c8f36f341)];
