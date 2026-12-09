// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving restructuring of speech-synthesis models for its clients. If
// your team needs expertise in changing how a model dispatches its linears without moving its numbers then you can
// procure our services by sending an email to info@swedishembedded.com.

//! The Talker generation engine's and the MTP code predictor's numbers and dispatches, pinned at fixed small models
//! on the CPU backend: the Talker's full forward and its KV-cached decode, the MTP's full forward and its KV-cached
//! residual generation, and one MTP training step (loss and every parameter gradient). Each pins the tensors and the
//! per-kernel census of what the pass dispatched (kernel name, calls, and the work its parameters describe). Not a
//! parity test (that is `kv_step_matches_full_recompute` and the MTP gradient check): a characterization, so a change
//! to how the linears are dispatched has to leave both where they were (`brain_testutil::pinned`). Each run prints its
//! bit digest, so a refactor that must not move a bit compares them.

use std::collections::HashMap;

use brain_testutil::pinned::{assert_pinned, assert_text_pinned, text_digest, Pins};
use data::rng::Rng;

use crate::config::{MtpConfig, TalkerConfig};
use crate::gen::TalkerGen;
use crate::mtp::{MtpModel, PIPELINES as MTP_PIPELINES, TRAIN_PIPELINES as MTP_TRAIN_PIPELINES};

/// Within this fraction of a tensor's pinned norm: the CPU backend reorders no reduction between runs, so this only
/// absorbs another host's math library.
const REL: f64 = 1e-6;

/// Talker rows of the full forward: past the 32-row decode regime, so a device with workgroup barriers runs the
/// register tile there and the GEMV in the one-row decode.
const TALKER_ROWS: usize = 40;

/// One line per dispatched kernel: its name, calls and the work its parameters describe.
fn census(report: gpu_core::cost::CostReport) -> Vec<String> {
    let covered = report.by_kernel.iter().map(|(name, k)| format!("{name} calls={} flops={} int_ops={} bytes={}", k.calls, k.cost.flops, k.cost.int_ops, k.cost.bytes));
    let uncovered = report.uncovered.iter().map(|(name, calls)| format!("{name} calls={calls} (no cost formula)"));
    covered.chain(uncovered).collect()
}

/// Run `f` under a dispatch recording and pin its tensors and census.
fn check(what: &str, pins: &Pins, census_pin: u64, f: impl FnOnce() -> Vec<(String, Vec<f32>)>) {
    let recording = gpu_core::cost::Recording::live();
    let outs = f();
    let lines = census(recording.take());
    println!("{what}: census {:#018x}", text_digest(&lines));
    assert_pinned(what, &outs, pins, REL);
    assert_text_pinned(&format!("{what} census"), &lines, census_pin);
}

/// `n` Gaussian values at `scale` from `rng`.
fn gaussian(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| rng.next_gaussian() as f32 * scale).collect()
}

/// The tiny Talker with small random weights and unit norm gains.
fn talker() -> TalkerGen {
    let cfg = TalkerConfig::tiny();
    // seed: frozen - the pins below were measured at this init
    let mut rng = Rng::new(0x7a1c);
    let map: HashMap<String, Vec<f32>> = TalkerGen::decoder_param_list(&cfg)
        .into_iter()
        .map(|(name, count)| {
            let v = if name.contains("ln") || name.ends_with("norm.weight") { vec![1.0; count] } else { gaussian(&mut rng, count, 0.08) };
            (name, v)
        })
        .collect();
    TalkerGen::from_decoder_map(cfg, &map, TALKER_ROWS as u32 + 8)
}

/// The final-norm hidden states of one full forward over [`TALKER_ROWS`] input embeddings.
#[test]
fn the_talker_forward_stays_pinned() {
    let tg = talker();
    let embeds = gaussian(&mut Rng::new(0x51), TALKER_ROWS * tg.d(), 1.0);
    check("qwen3tts talker forward", &TALKER_FORWARD, TALKER_FORWARD_CENSUS, || vec![("hidden".to_string(), tg.forward(&embeds))]);
}

/// Six KV-cached decode steps: each step's final-norm hidden row.
#[test]
fn the_talker_kv_decode_stays_pinned() {
    let tg = talker();
    let d = tg.d();
    let embeds = gaussian(&mut Rng::new(0x52), 6 * d, 1.0);
    tg.reset_cache();
    check("qwen3tts talker kv decode", &TALKER_DECODE, TALKER_DECODE_CENSUS, || {
        (0..6).map(|i| (format!("step{i}"), tg.step(&embeds[i * d..(i + 1) * d]))).collect()
    });
}

/// The MTP's whole logit block over one assembled frame, and its KV-cached greedy residual generation.
#[test]
fn the_mtp_forward_stays_pinned() {
    let cfg = MtpConfig::tiny();
    let e = cfg.embedding_dim as usize;
    // seed: frozen - the pins below were measured at this init
    let m = MtpModel::new_synthetic_on(gpu_core::testgpu::dev(&MTP_PIPELINES), cfg.clone(), 0x3d);
    let mut rng = Rng::new(0x53);
    let (hidden, cb0) = (gaussian(&mut rng, e, 1.0), gaussian(&mut rng, e, 1.0));
    let residual: Vec<u32> = (0..cfg.num_code_groups - 2).map(|i| (i * 5 + 2) % cfg.vocab).collect();
    check("qwen3tts mtp forward", &MTP_FORWARD, MTP_FORWARD_CENSUS, || {
        let logits = m.logits(&m.assemble(&hidden, &cb0, &residual));
        let (codes, sum) = m.generate_residuals(&hidden, &cb0);
        vec![("logits".to_string(), logits), ("codes".to_string(), codes.into_iter().map(|c| c as f32).collect()), ("residual_sum".to_string(), sum)]
    });
}

/// One MTP training step on one frame: the loss and every parameter's gradient.
#[test]
fn the_mtp_training_step_stays_pinned() {
    let cfg = MtpConfig::tiny();
    let e = cfg.embedding_dim as usize;
    // seed: frozen - the pins below were measured at this init and frame
    let mut m = MtpModel::new_trainable_on(gpu_core::testgpu::dev(&MTP_TRAIN_PIPELINES), cfg.clone(), 0x3e);
    let mut rng = Rng::new(0x54);
    let (hidden, cb0) = (gaussian(&mut rng, e, 1.0), gaussian(&mut rng, e, 1.0));
    let targets: Vec<u32> = (0..cfg.n_residual()).map(|i| (i * 7 + 3) % cfg.vocab).collect();
    m.set_frame_batch(&hidden, &cb0, &targets);
    check("qwen3tts mtp training step", &MTP_TRAIN_STEP, MTP_TRAIN_STEP_CENSUS, || {
        m.zero_grads();
        let loss = m.forward();
        m.backward();
        m.poll_wait();
        let mut outs = vec![("loss".to_string(), vec![loss])];
        outs.extend(m.param_names().into_iter().map(|name| {
            let g = m.read_grad(&name);
            (name, g)
        }));
        outs
    });
}

/// The Talker and the MTP each build a `model::ops::Ops` on their device, which needs the whole façade set.
#[test]
fn the_pipeline_lists_hold_the_facade_set() {
    model::ops::assert_kernel_list_complete(&crate::gen::PIPELINES);
    model::ops::assert_kernel_list_complete(&MTP_PIPELINES);
    model::ops::assert_kernel_list_complete(&MTP_TRAIN_PIPELINES);
}

const TALKER_FORWARD: Pins = Pins {
    bits: 0x2f677aac1b86d8d6,
    tensors: &[
        ("hidden", 2.5298208709623307e1, -1.3577130013611168e1),
    ],
};
const TALKER_FORWARD_CENSUS: u64 = 0x3f5d1633b5a2fb00;
const TALKER_DECODE: Pins = Pins {
    bits: 0xccf6e16582298cf7,
    tensors: &[
        ("step0", 3.999997679904258e0, 7.0132392309606075e0),
        ("step1", 3.999996642567171e0, 7.100695304572582e0),
        ("step2", 3.9999962245526315e0, 4.270509049296379e0),
        ("step3", 3.9999982078382392e0, 8.610824763774872e0),
        ("step4", 3.99999850198164e0, 5.759002603590488e-1),
        ("step5", 3.9999980914039566e0, -5.463044676929712e0),
    ],
};
const TALKER_DECODE_CENSUS: u64 = 0x7a2f3181ff2ba5f9;
const MTP_FORWARD: Pins = Pins {
    bits: 0x3db3963b8e5e9a8d,
    tensors: &[
        ("logits", 7.179102898309366e-1, -8.75811455771327e-2),
        ("codes", 1.96468827043885e1, 0e0),
        ("residual_sum", 1.234495015126089e-1, -1.5118745039217174e-1),
    ],
};
const MTP_FORWARD_CENSUS: u64 = 0xebd3e7d9e182584a;
const MTP_TRAIN_STEP: Pins = Pins {
    bits: 0xbe358869ffb89d68,
    tensors: &[
        ("loss", 3.2277371883392334e0, 3.2277371883392334e0),
        ("blocks.0.ln1.weight", 9.843922187215746e-3, -1.521796264569275e-3),
        ("blocks.0.attn.wq.weight", 3.056803685068446e-1, -3.242629078013124e-1),
        ("blocks.0.attn.wk.weight", 2.789898608608336e-1, -6.395675454405136e-2),
        ("blocks.0.attn.wv.weight", 4.093884623283907e-1, 1.1989471816923469e-1),
        ("blocks.0.attn.q_norm.weight", 3.8981600655986046e-3, -1.1699304741341621e-4),
        ("blocks.0.attn.k_norm.weight", 3.8281070313002344e-3, -3.0042100115679204e-4),
        ("blocks.0.attn.wo.weight", 7.737170348767295e-1, 3.34561532799853e-1),
        ("blocks.0.ln2.weight", 4.1626618398214895e-4, 5.617359506686626e-4),
        ("blocks.0.mlp.gate.weight", 1.9315968634493457e-2, 1.0854301715880865e-2),
        ("blocks.0.mlp.up.weight", 1.825234161394467e-2, -2.9004894054196484e-3),
        ("blocks.0.mlp.down.weight", 3.839183759535136e-2, 4.487459097754254e-2),
        ("blocks.1.ln1.weight", 8.711559083746774e-3, 4.5375818699540105e-3),
        ("blocks.1.attn.wq.weight", 1.2828899605271382e-1, -3.1641511447378434e-1),
        ("blocks.1.attn.wk.weight", 1.5797892584030696e-1, -1.3584479391283821e-2),
        ("blocks.1.attn.wv.weight", 3.5264955540200155e-1, 2.408449471113272e-2),
        ("blocks.1.attn.q_norm.weight", 2.4524147074577694e-3, 3.2229053613264114e-3),
        ("blocks.1.attn.k_norm.weight", 3.191420204559916e-3, 2.9190492496127263e-3),
        ("blocks.1.attn.wo.weight", 6.3732153956018e-1, 2.8132644985453226e-1),
        ("blocks.1.ln2.weight", 4.860777477600301e-4, 7.607284323967178e-4),
        ("blocks.1.mlp.gate.weight", 1.8611487396060937e-2, 1.0765195726605725e-2),
        ("blocks.1.mlp.up.weight", 2.1195365036764387e-2, 3.524391555220063e-2),
        ("blocks.1.mlp.down.weight", 3.914900678588176e-2, -3.9173205421320745e-2),
        ("norm.weight", 6.401791202434241e-2, 1.1495393700897694e-1),
        ("codec_embedding.0.weight", 1.5308233863919298e0, 1.3093001544475555e0),
        ("lm_head.0.weight", 1.3120571802313956e0, 9.568973561399616e-1),
        ("codec_embedding.1.weight", 1.4973305652520794e0, 1.772615909576416e0),
        ("lm_head.1.weight", 1.307766915983493e0, 1.6190424557717051e0),
        ("codec_embedding.2.weight", 0e0, 0e0),
        ("lm_head.2.weight", 1.304726815712629e0, -1.2284384199883789e0),
    ],
};
const MTP_TRAIN_STEP_CENSUS: u64 = 0x79ec43f11066782b;
