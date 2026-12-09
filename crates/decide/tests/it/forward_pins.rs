// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving restructuring of decision models for its clients. If your team
// needs expertise in changing how a model dispatches its kernels without moving its numbers then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The decision model's numbers and dispatches, pinned at a fixed tiny encoder and head on the device the binary's
//! `--device` names (the CPU by default): one training step's option scores, final hidden states and every parameter
//! gradient of both halves, and the per-kernel census of what the step dispatched (kernel name, calls, and the work
//! its parameters describe). Not a parity test (that is `parity.rs` and the finite-difference gradcheck): a
//! characterization, so a change to how the model dispatches has to leave both where they were
//! (`brain_testutil::pinned`; `-- --param pins=exact` also requires every bit, on the host the digests were recorded
//! on).

use brain_testutil::pinned::{assert_device_pinned, assert_device_text_pinned, text_digest, PerBackend, Pins};
use decide::config::EncoderConfig;
use decide::head::{tensor_manifest as head_manifest, Head};
use decide::init::{init_head, init_weights};
use decide::kern::PIPELINES;
use decide::model::Encoder;

/// Within this fraction of a tensor's pinned norm in its backend's own table: a backend reorders no reduction
/// between runs, so this only absorbs another host's math library.
const REL: f64 = 1e-6;

/// One state span and two option spans of different lengths, so the ragged attention and the head's gathers both run.
const SPANS: &[(u32, u32)] = &[(0, 8), (8, 5), (13, 6)];

/// One line per dispatched kernel: its name, calls and the work its parameters describe.
fn census(report: gpu_core::cost::CostReport) -> Vec<String> {
    let covered = report.by_kernel.iter().map(|(name, k)| format!("{name} calls={} flops={} int_ops={} bytes={}", k.calls, k.cost.flops, k.cost.int_ops, k.cost.bytes));
    let uncovered = report.uncovered.iter().map(|(name, calls)| format!("{name} calls={calls} (no cost formula)"));
    covered.chain(uncovered).collect()
}

/// The option scores, the encoder's output and every parameter gradient of one forward and backward through both
/// halves, the head seeding the encoder's reverse pass as `Decide::accumulate` does.
#[brain_testutil::test]
fn the_training_step_stays_pinned() {
    let cfg = EncoderConfig::tiny();
    let rows: u32 = SPANS.iter().map(|&(_, l)| l).sum();
    let max_span = SPANS.iter().map(|&(_, l)| l).max().expect("SPANS is not empty");
    let gpu = gpu_core::testgpu::dev(&PIPELINES);
    // seed: frozen - the pins below were measured at this init
    let mut enc = Encoder::new_train_on(gpu.share(), cfg.clone(), rows, max_span, &init_weights(&cfg, 0x5d1));
    // seed: frozen - the pins below were measured at this init
    let mut head = Head::new_on(gpu, cfg.clone(), rows, 2, &init_head(&cfg, 0x5d2), true);
    let ids: Vec<u32> = (0..rows).map(|i| (i * 7 + 3) % cfg.vocab).collect();
    let types: Vec<u32> = (0..rows).map(|i| u32::from(i >= SPANS[1].0)).collect();
    let state_rows: Vec<u32> = (0..SPANS[0].1).collect();
    let cls_rows: Vec<u32> = SPANS[1..].iter().map(|&(row0, _)| row0).collect();

    let recording = gpu_core::cost::Recording::live();
    enc.zero_grads();
    head.zero_grads();
    enc.set_batch(&ids, &types, SPANS);
    enc.forward();
    enc.poll_wait();
    head.set_call(enc.hidden_buf(), Some(enc.seed_buf()), &state_rows, &cls_rows);
    let scores = head.forward();
    head.clear_seed(enc.seed_buf());
    head.backward(&[0.3, -0.7]);
    head.poll_wait();
    enc.prepare_reverse();
    enc.backward_seeded();
    enc.poll_wait();
    let lines = census(recording.take());

    let mut outs = vec![("scores".to_string(), scores), ("hidden".to_string(), enc.hidden())];
    outs.extend(cfg.tensor_manifest().into_iter().map(|(name, _)| {
        let g = enc.read_grad(&name);
        (name, g)
    }));
    outs.extend(head_manifest(&cfg).into_iter().map(|(name, _)| {
        let g = head.read_grad(&name);
        (name, g)
    }));
    println!("decide training step: census {:#018x}", text_digest(&lines));
    assert_device_pinned("decide training step", &outs, TRAIN_STEP, REL);
    assert_device_text_pinned("decide training step census", &lines, TRAIN_STEP_CENSUS);
}

/// The encoder and the head each build a `model::ops::Ops` on their `Gpu`, which needs the whole façade set.
#[brain_testutil::test]
fn the_pipeline_list_holds_the_facade_set() {
    model::ops::assert_kernel_list_complete(&PIPELINES);
}

const TRAIN_STEP: &PerBackend = &[
("cpu", Pins {
    bits: 0xc897c606649ffab2,
    tensors: &[
        ("scores", 4.1859485422226833e-1, -5.772994607686996e-1),
        ("hidden", 3.487119127905868e1, 2.6042358661841718e1),
        ("tok.weight", 2.7040553208137244e0, -1.4394477013150322e0),
        ("pos.weight", 1.6139054314420744e0, 2.007681735107326e0),
        ("type.weight", 2.0862863640932865e0, 5.817134159151465e-1),
        ("emb_ln.weight", 6.36708333962645e-2, 6.109970484249061e-2),
        ("emb_ln.bias", 6.882534535870394e-2, 7.617056902381591e-2),
        ("blocks.0.qkv.weight", 6.022194519141199e-2, -2.14637419164605e-2),
        ("blocks.0.qkv.bias", 1.0437400999863252e-2, 1.3129906703532868e-3),
        ("blocks.0.proj.weight", 6.055160327898301e-2, -5.2162976980554276e-2),
        ("blocks.0.proj.bias", 6.871087226848961e-2, 7.534081545600202e-2),
        ("blocks.0.ln1.weight", 6.407782567161656e-2, 6.0075437773775775e-2),
        ("blocks.0.ln1.bias", 6.876500274645556e-2, 7.54526956443442e-2),
        ("blocks.0.fc1.weight", 2.8583529839812116e-2, -6.388815573268403e-2),
        ("blocks.0.fc1.bias", 4.144099288825236e-3, -1.1587497865548357e-3),
        ("blocks.0.fc2.weight", 2.267258392672736e-2, 8.821023890277502e-4),
        ("blocks.0.fc2.bias", 6.886529962617255e-2, 7.567485937761376e-2),
        ("blocks.0.ln2.weight", 6.399295819894919e-2, 5.7921781906770775e-2),
        ("blocks.0.ln2.bias", 6.877360427185358e-2, 7.52951799731818e-2),
        ("blocks.1.qkv.weight", 6.425785179022434e-2, 2.0025871873810774e-2),
        ("blocks.1.qkv.bias", 1.1600035519570017e-2, 2.239414917945215e-3),
        ("blocks.1.proj.weight", 5.979460771256367e-2, 3.169809633573095e-2),
        ("blocks.1.proj.bias", 6.895139087951219e-2, 7.334858921240084e-2),
        ("blocks.1.ln1.weight", 6.43561082310168e-2, 5.7982348851510324e-2),
        ("blocks.1.ln1.bias", 6.895666852347326e-2, 7.331454171799123e-2),
        ("blocks.1.fc1.weight", 2.0813663155822695e-2, -1.9918251285162114e-2),
        ("blocks.1.fc1.bias", 2.4004331363287946e-3, -5.414277111412957e-4),
        ("blocks.1.fc2.weight", 2.521443565424004e-2, -5.7542409608686285e-3),
        ("blocks.1.fc2.bias", 6.883911066413355e-2, 7.246813629171811e-2),
        ("blocks.1.ln2.weight", 6.833704634337383e-2, 4.618468839908019e-2),
        ("blocks.1.ln2.bias", 6.975179673748724e-2, 6.1506580328568816e-2),
        ("head.wq.weight", 3.2319542321970034e0, -1.454053734029003e0),
        ("head.wq.bias", 3.020338004246757e-1, -6.351219490170479e-3),
        ("head.wkv.weight", 1.5504368595098343e0, -9.467625321537128e-1),
        ("head.wkv.bias", 3.0224012163185965e-1, -9.51290563943985e-3),
        ("head.ln.weight", 6.583926426076361e-2, 6.768051144717901e-2),
        ("head.ln.bias", 6.676372787586618e-2, 6.134499089966994e-3),
        ("head.score.weight", 3.77429346314524e0, -1.7768096346408129e0),
        ("head.score.bias", 3.999999761581421e-1, -3.999999761581421e-1),
    ],
}),
];
const TRAIN_STEP_CENSUS: &PerBackend<u64> = &[("cpu", 0x5f156f3e307a8246)];
