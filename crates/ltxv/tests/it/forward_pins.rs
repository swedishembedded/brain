// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving restructuring of video diffusion transformers for its clients.
// If your team needs expertise in changing how a model dispatches its linears without moving its numbers then you can
// procure our services by sending an email to info@swedishembedded.com.

//! The LTX DiT's numbers and dispatches, pinned at fixed tiny models on the CPU backend, on every block path the
//! engine runs: the fp32 video stack (plain, and gated attention behind an embeddings connector), its int8 and int4
//! quantized-compute twins, the int8 stack with a LoRA adapter applied as a runtime correction, and the audio-visual stack in fp32 and in int8 (the
//! streamed production path). Each pins the output and the per-kernel census of what the forward dispatched (kernel
//! name, calls, and the work its parameters describe). Not a parity test (that is `dit_parity` / `av_dit_parity`): a
//! characterization, so a change to how the blocks' linears are held or dispatched has to leave both where they were
//! (`brain_testutil::pinned`; `-- --param pins=exact` also requires every bit, on the host the digests were recorded
//! on).

use brain_testutil::pinned::{assert_device_pinned, assert_device_text_pinned, text_digest, PerBackend, Pins};
use data::rng::Lcg;
use ltxv::block::{GenerationCache, QTier, NO_PERTURBATIONS};
use ltxv::dit::{random_av_tiny_weights, random_tiny_weights};
use ltxv::config::LtxAvDitConfig;
use ltxv::modelgrad::Cfg;
use ltxv::{LtxAvDit, LtxDit, LtxDitConfig};

/// Within this fraction of a tensor's pinned norm in its backend's own table: a backend reorders no reduction
/// between runs, so this only absorbs another host's math library.
const REL: f64 = 1e-6;

/// The device every model is built on.
fn device() -> Option<&'static str> {
    Some("cpu")
}

/// One line per dispatched kernel: its name, calls and the work its parameters describe.
fn census(report: gpu_core::cost::CostReport) -> Vec<String> {
    let covered = report.by_kernel.iter().map(|(name, k)| format!("{name} calls={} flops={} int_ops={} bytes={}", k.calls, k.cost.flops, k.cost.int_ops, k.cost.bytes));
    let uncovered = report.uncovered.iter().map(|(name, calls)| format!("{name} calls={calls} (no cost formula)"));
    covered.chain(uncovered).collect()
}

/// Run `f` under a dispatch recording and pin its outputs and census.
fn check(what: &str, pins: &PerBackend, census_pin: &PerBackend<u64>, f: impl FnOnce() -> Vec<(String, Vec<f32>)>) {
    let recording = gpu_core::cost::Recording::live();
    let outs = f();
    let lines = census(recording.take());
    println!("{what}: census {:#018x}", text_digest(&lines));
    assert_device_pinned(what, &outs, pins, REL);
    assert_device_text_pinned(&format!("{what} census"), &lines, census_pin);
}

/// One video-only forward's inputs: random per token, so attention weights matter.
struct Video {
    latent: Vec<f32>,
    timesteps: Vec<f32>,
    positions: Vec<f32>,
    mask: Vec<f32>,
    context: Vec<f32>,
    context_len: usize,
    t: usize,
}

impl Video {
    fn new(cfg: &LtxDitConfig) -> Video {
        // 40 tokens, past the skinny-row GEMV's 32 so the tile serves the token rows on a device that has one; six
        // context rows (which take the GEMV), a multiple of the gated configuration's embeddings-connector registers.
        let (t, context_len) = (40usize, 6usize);
        // seed: frozen - the pins below were measured with these inputs
        let mut rng = Lcg::new(0x7e0);
        let latent = rng.vec_scaled(t * cfg.in_channels as usize, 1.0);
        let context = rng.vec_scaled(context_len * cfg.cross_attention_dim as usize, 1.0);
        let timesteps = (0..t).map(|i| 0.2 + 0.05 * (i % 5) as f32).collect();
        let mut mask = vec![0f32; t];
        mask[0] = 1.0;
        Video { latent, timesteps, positions: Cfg::from_ltx(cfg, t, context_len).simple_positions(), mask, context, context_len, t }
    }

    fn fp32(&self, m: &LtxDit) -> Vec<(String, Vec<f32>)> {
        vec![("out".into(), m.forward(&self.latent, &self.timesteps, &self.positions, &self.mask, &self.context, self.context_len, self.t, &vec![1.0; self.context_len]).out)]
    }

    fn quant(&self, m: &LtxDit, tier: QTier) -> Vec<(String, Vec<f32>)> {
        vec![("out".into(), m.forward_q(&self.latent, &self.timesteps, &self.positions, &self.mask, &self.context, self.context_len, self.t, &vec![1.0; self.context_len], tier).out)]
    }
}

fn video_model(cfg: LtxDitConfig) -> LtxDit {
    // seed: frozen - the pins below were measured at this draw
    LtxDit::new(cfg, random_tiny_weights(&cfg, 0x17c5), device())
}

#[brain_testutil::test]
fn the_fp32_video_forward_stays_pinned() {
    let cfg = LtxDitConfig::tiny();
    let (m, v) = (video_model(cfg), Video::new(&cfg));
    check("ltxv fp32 video forward", FP32_VIDEO, FP32_VIDEO_CENSUS, || v.fp32(&m));
}

#[brain_testutil::test]
fn the_fp32_gated_video_forward_stays_pinned() {
    let cfg = LtxDitConfig::tiny_gated();
    let (m, v) = (video_model(cfg), Video::new(&cfg));
    check("ltxv fp32 gated video forward", FP32_GATED_VIDEO, FP32_GATED_VIDEO_CENSUS, || v.fp32(&m));
}

#[brain_testutil::test]
fn the_int8_video_forward_stays_pinned() {
    let cfg = LtxDitConfig::tiny();
    let (m, v) = (video_model(cfg), Video::new(&cfg));
    check("ltxv int8 video forward", INT8_VIDEO, INT8_VIDEO_CENSUS, || v.quant(&m, QTier::Int8));
}

#[brain_testutil::test]
fn the_int4_video_forward_stays_pinned() {
    let cfg = LtxDitConfig::tiny();
    let (m, v) = (video_model(cfg), Video::new(&cfg));
    check("ltxv int4 video forward", INT4_VIDEO, INT4_VIDEO_CENSUS, || v.quant(&m, QTier::Int4));
}

/// A rank-4 PEFT adapter over a self-attention query, a cross-attention value, an output projection and the FFN's
/// down projection, applied to the int8 stack as runtime corrections.
#[brain_testutil::test]
fn the_int8_runtime_lora_video_forward_stays_pinned() {
    let cfg = LtxDitConfig::tiny();
    let d = cfg.inner_dim as usize;
    let targets = [
        ("transformer_blocks.0.attn1.to_q.weight", d, d),
        ("transformer_blocks.0.attn2.to_v.weight", d, d),
        ("transformer_blocks.1.attn1.to_out.0.weight", d, d),
        ("transformer_blocks.1.ff.net.2.weight", d, 4 * d),
    ];
    // seed: frozen - the pins below were measured with this adapter
    let mut rng = Lcg::new(0x10a);
    let mut tensors = Vec::new();
    for (key, out, inn) in targets {
        let stem = key.strip_suffix(".weight").expect("a weight key");
        tensors.push((format!("diffusion_model.{stem}.lora_A.weight"), vec![4u64, inn as u64], rng.vec_scaled(4 * inn, 0.5)));
        tensors.push((format!("diffusion_model.{stem}.lora_B.weight"), vec![out as u64, 4u64], rng.vec_scaled(out * 4, 0.5)));
    }
    let path = std::env::temp_dir().join(format!("brain-ltxv-forward-pins-{}.safetensors", std::process::id()));
    checkpoint::st::save_safetensors(path.to_str().expect("utf-8 temp path"), &tensors, &serde_json::json!({}), None).expect("write the adapter");
    let adapter = ltxv::lora::runtime_adapter(&[model::adapter::AdapterSpec { path: path.to_string_lossy().into_owned(), scale: 1.0 }]).expect("read the adapter");
    std::fs::remove_file(&path).ok();
    let m = video_model(cfg).with_adapter(adapter).expect("the adapter's targets exist");
    let v = Video::new(&cfg);
    check("ltxv int8 runtime-LoRA video forward", INT8_LORA_VIDEO, INT8_LORA_VIDEO_CENSUS, || v.quant(&m, QTier::Int8));
}

/// One audio-visual forward's inputs for `cfg`, random per token.
struct AudioVisual {
    v_latent: Vec<f32>,
    v_timesteps: Vec<f32>,
    v_positions: Vec<f32>,
    v_mask: Vec<f32>,
    v_context: Vec<f32>,
    a_latent: Vec<f32>,
    a_timesteps: Vec<f32>,
    a_positions: Vec<f32>,
    a_context: Vec<f32>,
    valid: Vec<f32>,
    tv: usize,
    ta: usize,
    context_len: usize,
}

impl AudioVisual {
    fn new(cfg: &LtxAvDitConfig) -> AudioVisual {
        // Token counts past the skinny-row GEMV's 32, as for the video stack.
        let (tv, ta, context_len) = (36usize, 34usize, 4usize);
        let ac = ltxv::av_modelgrad::AvCfg::from_av(cfg, tv, context_len, ta, context_len);
        // seed: frozen - the pins below were measured with these inputs
        let mut rng = Lcg::new(0xa7);
        let mut v_mask = vec![0f32; tv];
        v_mask[0] = 1.0;
        AudioVisual {
            v_latent: rng.vec_scaled(tv * cfg.video.in_channels as usize, 1.0),
            v_timesteps: (0..tv).map(|i| 0.3 + 0.05 * i as f32).collect(),
            v_positions: ac.simple_positions_v(),
            v_mask,
            v_context: rng.vec_scaled(context_len * cfg.video.cross_attention_dim as usize, 1.0),
            a_latent: rng.vec_scaled(ta * cfg.audio.in_channels as usize, 1.0),
            a_timesteps: (0..ta).map(|i| 0.35 + 0.05 * i as f32).collect(),
            a_positions: ac.simple_positions_a(),
            a_context: rng.vec_scaled(context_len * cfg.audio.cross_attention_dim as usize, 1.0),
            valid: vec![1.0; context_len],
            tv,
            ta,
            context_len,
        }
    }
}

#[brain_testutil::test]
fn the_fp32_audio_visual_forward_stays_pinned() {
    let cfg = LtxAvDitConfig::tiny();
    let i = AudioVisual::new(&cfg);
    // seed: frozen - the pins below were measured at this draw
    let m = LtxAvDit::new(cfg, random_av_tiny_weights(&cfg, 0xa7d), device());
    check("ltxv fp32 audio-visual forward", FP32_AUDIO_VISUAL, FP32_AUDIO_VISUAL_CENSUS, || {
        #[rustfmt::skip]
        let taps = m.forward(&i.v_latent, &i.v_timesteps, &i.v_positions, &i.v_mask, &i.v_context, i.context_len, i.tv, 0.6, &i.valid,
            &i.a_latent, &i.a_timesteps, &i.a_positions, &i.a_context, i.context_len, i.ta, 0.55, &i.valid);
        vec![("video".into(), taps.video.out), ("audio".into(), taps.audio.out)]
    });
}

#[brain_testutil::test]
fn the_int8_audio_visual_forward_stays_pinned() {
    let cfg = LtxAvDitConfig::tiny();
    let i = AudioVisual::new(&cfg);
    // seed: frozen - the pins below were measured at this draw
    let w = random_av_tiny_weights(&cfg, 0xa7d);
    let head = ltxv::dit::load_av_head_tensors_from_source(&w, &cfg);
    let step = ltxv::dit::AvStreamedStep {
        perturbations: &NO_PERTURBATIONS,
        reference_attention: None,
        v_latent: &i.v_latent,
        v_timesteps: &i.v_timesteps,
        v_positions: &i.v_positions,
        v_keyframes_mask: &i.v_mask,
        v_context: &i.v_context,
        v_context_len: i.context_len,
        tv: i.tv,
        v_sigma: 0.6,
        v_context_valid: &i.valid,
        a_latent: &i.a_latent,
        a_timesteps: &i.a_timesteps,
        a_positions: &i.a_positions,
        a_context: &i.a_context,
        a_context_len: i.context_len,
        ta: i.ta,
        a_sigma: 0.55,
        a_context_valid: &i.valid,
    };
    let session = ltxv::devres::AvDitSession::transient(device());
    let cache = GenerationCache::default();
    check("ltxv int8 audio-visual forward", INT8_AUDIO_VISUAL, INT8_AUDIO_VISUAL_CENSUS, || {
        let (v, a) = ltxv::dit::av_forward_q_streamed_in(&session, &cfg, &w, &head, QTier::Int8, &step, &cache);
        vec![("video".into(), v), ("audio".into(), a)]
    });
}

const FP32_VIDEO: &PerBackend = &[
("cpu", Pins { bits: 0x4d183f2a7b178f55, tensors: &[("out", 1.1513950417366088e1, -7.692925918483525e0)] }),
("software", Pins { bits: 0x4d183f2a7b178f55, tensors: &[("out", 1.1513950417366088e1, -7.692925918483525e0)] }),
];
const FP32_VIDEO_CENSUS: &PerBackend<u64> = &[("cpu", 0x49c499e3b64de401), ("software", 0x49c499e3b64de401)];
const FP32_GATED_VIDEO: &PerBackend = &[
("cpu", Pins { bits: 0x4f9842f629d49e96, tensors: &[("out", 6.968611956735209e0, 6.919844655727502e0)] }),
("software", Pins { bits: 0x4f9842f629d49e96, tensors: &[("out", 6.968611956735209e0, 6.919844655727502e0)] }),
];
const FP32_GATED_VIDEO_CENSUS: &PerBackend<u64> = &[("cpu", 0x298b83d1e23b597c), ("software", 0x298b83d1e23b597c)];
const INT8_VIDEO: &PerBackend = &[
("cpu", Pins { bits: 0xd7c22ad9b9aa6bb3, tensors: &[("out", 1.151395506242671e1, -7.692947416217066e0)] }),
("software", Pins { bits: 0xd7c22ad9b9aa6bb3, tensors: &[("out", 1.151395506242671e1, -7.692947416217066e0)] }),
];
const INT8_VIDEO_CENSUS: &PerBackend<u64> = &[("cpu", 0x850340412ca2fc45), ("software", 0x850340412ca2fc45)];
const INT4_VIDEO: &PerBackend = &[
("cpu", Pins { bits: 0xa6911ce909e67d6d, tensors: &[("out", 1.1513944883994213e1, -7.708978322480107e0)] }),
("software", Pins { bits: 0xa6911ce909e67d6d, tensors: &[("out", 1.1513944883994213e1, -7.708978322480107e0)] }),
];
const INT4_VIDEO_CENSUS: &PerBackend<u64> = &[("cpu", 0xbe60ca1805af3fbc), ("software", 0xbe60ca1805af3fbc)];
const INT8_LORA_VIDEO: &PerBackend = &[
("cpu", Pins { bits: 0xdd79b8dd9ee00830, tensors: &[("out", 1.1523587586953893e1, -6.730768408742733e0)] }),
("software", Pins { bits: 0xdd79b8dd9ee00830, tensors: &[("out", 1.1523587586953893e1, -6.730768408742733e0)] }),
];
const INT8_LORA_VIDEO_CENSUS: &PerBackend<u64> = &[("cpu", 0xe1c665479841f906), ("software", 0xe1c665479841f906)];
const FP32_AUDIO_VISUAL: &PerBackend = &[
("cpu", Pins { bits: 0x7ae2e45b6d0466a0, tensors: &[("video", 1.0524688754436927e1, 8.529779231757857e0), ("audio", 7.530564074175308e0, 8.488589910033625e0)] }),
("software", Pins {
    bits: 0x7ae2e45b6d0466a0,
    tensors: &[
        ("video", 1.0524688754436927e1, 8.529779231757857e0),
        ("audio", 7.530564074175308e0, 8.488589910033625e0),
    ],
}),
];
const FP32_AUDIO_VISUAL_CENSUS: &PerBackend<u64> = &[("cpu", 0x089973382ab791cc), ("software", 0x089973382ab791cc)];
const INT8_AUDIO_VISUAL: &PerBackend = &[
("cpu", Pins { bits: 0x4e7993f379f9e754, tensors: &[("video", 1.052467078958669e1, 8.529878088476835e0), ("audio", 7.530558909789647e0, 8.48867376317503e0)] }),
("software", Pins {
    bits: 0x4e7993f379f9e754,
    tensors: &[
        ("video", 1.052467078958669e1, 8.529878088476835e0),
        ("audio", 7.530558909789647e0, 8.48867376317503e0),
    ],
}),
];
const INT8_AUDIO_VISUAL_CENSUS: &PerBackend<u64> = &[("cpu", 0x2e56a674cf53efb2), ("software", 0x2e56a674cf53efb2)];
