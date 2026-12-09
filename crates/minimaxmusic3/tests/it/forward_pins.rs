// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving restructuring of music-generation models for its clients. If
// your team needs expertise in changing how a model dispatches its linears without moving its numbers then you can
// procure our services by sending an email to info@swedishembedded.com.

//! The DiT's, its trainer's and the RVQ depth decoder's numbers and dispatches, pinned at fixed small models,
//! one table per backend: one served DiT forward, one trainer step (loss, output and every parameter gradient) and four
//! KV-cached depth-decoder steps over two lockstep sequences. Each pins the tensors and the per-kernel census of what
//! the pass dispatched (kernel name, calls, and the work its parameters describe). Not a parity test (those are the
//! reference-parity ladder and the gradient checks): a characterization, so a change to how the linears are dispatched
//! has to leave both where they were (`brain_testutil::pinned`). Each run prints its bit digest, so a refactor that
//! must not move a bit compares them.

use brain_testutil::pinned::{assert_device_pinned, assert_device_text_pinned, text_digest, PerBackend, Pins};
use data::rng::Lcg;

use minimaxmusic3::config::{DepthDecoderConfig, DitConfig};
use minimaxmusic3::{depth_decoder, dit, dit_train};

/// Within this fraction of a tensor's pinned norm: a backend reorders no reduction between runs, so this only
/// absorbs another host's math library.
const REL: f64 = 1e-6;

/// Latent frames of the DiT passes: `length + 1` rows is past the 32-row decode regime, so a device with workgroup
/// barriers runs the register tile there.
const LENGTH: usize = 40;

/// One line per dispatched kernel: its name, calls and the work its parameters describe.
fn census(report: gpu_core::cost::CostReport) -> Vec<String> {
    let covered = report.by_kernel.iter().map(|(name, k)| format!("{name} calls={} flops={} int_ops={} bytes={}", k.calls, k.cost.flops, k.cost.int_ops, k.cost.bytes));
    let uncovered = report.uncovered.iter().map(|(name, calls)| format!("{name} calls={calls} (no cost formula)"));
    covered.chain(uncovered).collect()
}

/// Run `f` under a dispatch recording and pin its tensors and census.
fn check(what: &str, pins: &PerBackend, census_pin: &PerBackend<u64>, f: impl FnOnce() -> Vec<(String, Vec<f32>)>) {
    let recording = gpu_core::cost::Recording::live();
    let outs = f();
    let lines = census(recording.take());
    println!("{what}: census {:#018x}", text_digest(&lines));
    assert_device_pinned(what, &outs, pins, REL);
    assert_device_text_pinned(&format!("{what} census"), &lines, census_pin);
}

/// Latents, condition and target of one [`LENGTH`]-frame chunk at `cfg`.
fn chunk(cfg: &DitConfig, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut r = Lcg::new(seed);
    let cin = cfg.in_channels as usize;
    (r.vec_scaled(cin * LENGTH, 0.3), r.vec_scaled(LENGTH * cfg.condition_dim as usize, 0.3), r.vec_scaled(cin * LENGTH, 0.3))
}

/// The served forward's predicted velocity over one chunk.
#[brain_testutil::test]
fn the_dit_forward_stays_pinned() {
    let cfg = DitConfig::tiny();
    // seed: frozen - the pins below were measured at these weights and this chunk
    let (w, (latents, condition, _)) = (dit_train::random_weights(&cfg, 0x31), chunk(&cfg, 0x32));
    let gpu = gpu_core::testgpu::dev(&dit::PIPELINES);
    check("minimaxmusic3 dit forward", DIT_FORWARD, DIT_FORWARD_CENSUS, || vec![("velocity".to_string(), dit::forward(&gpu, &cfg, &w, &latents, &condition, 0.4, LENGTH))]);
}

/// One trainer step at widths whose backward fills the register tile (128 columns): the loss, the forward's output
/// and every parameter's gradient.
#[brain_testutil::test]
fn the_dit_training_step_stays_pinned() {
    let cfg = DitConfig { num_layers: 1, attention_head_dim: 64, ff_inner_dim: 128, rotary_dim: 32, ..DitConfig::tiny() };
    // seed: frozen - the pins below were measured at these weights and this chunk
    let (w, (latents, condition, target)) = (dit_train::random_weights(&cfg, 0x33), chunk(&cfg, 0x34));
    let t = dit_train::Trainer::new_on(gpu_core::testgpu::dev(&dit_train::PIPELINES), cfg, &w, latents, condition, 0.4, LENGTH, target);
    check("minimaxmusic3 dit training step", DIT_TRAIN_STEP, DIT_TRAIN_STEP_CENSUS, || {
        t.zero_grads();
        let loss = t.loss();
        t.backward();
        let mut outs = vec![("loss".to_string(), vec![loss]), ("output".to_string(), t.output())];
        outs.extend(t.param_names().into_iter().map(|name| {
            let g = t.read_grad(&name);
            (name, g)
        }));
        outs
    });
}

/// Four KV-cached depth-decoder steps over two lockstep sequences: each step's normalized hidden rows.
#[brain_testutil::test]
fn the_depth_decoder_steps_stay_pinned() {
    let cfg = DepthDecoderConfig::tiny();
    let d = cfg.hidden_size as usize;
    // seed: frozen - the pins below were measured at these weights and inputs
    let w = depth_decoder::random_weights(&cfg, 0x35);
    let inputs = Lcg::new(0x36).vec_scaled(4 * 2 * d, 1.0);
    let gpu = gpu_core::testgpu::dev(&depth_decoder::PIPELINES);
    let mut res = depth_decoder::Resident::new(&gpu, &cfg, &w, 2);
    check("minimaxmusic3 depth decoder steps", DEPTH_STEPS, DEPTH_STEPS_CENSUS, || {
        (0..4)
            .map(|i| {
                let rows: Vec<&[f32]> = inputs[i * 2 * d..(i + 1) * 2 * d].chunks(d).collect();
                (format!("step{i}"), res.step(&gpu, &cfg, &w, &rows).concat())
            })
            .collect()
    });
}

/// The DiT, its trainer and the depth decoder each build a `model::ops::Ops` on their device, which needs the whole
/// façade set.
#[brain_testutil::test]
fn the_pipeline_lists_hold_the_facade_set() {
    model::ops::assert_kernel_list_complete(&dit::PIPELINES);
    model::ops::assert_kernel_list_complete(&dit_train::PIPELINES);
    model::ops::assert_kernel_list_complete(&depth_decoder::PIPELINES);
}

const DIT_FORWARD: &PerBackend = &[
("cpu", Pins {
    bits: 0x12e9a5aa16041cb8,
    tensors: &[
        ("velocity", 1.309333856502028e0, 2.2501362301409245e-1),
    ],
}),
("software", Pins {
    bits: 0x138aeb1889ae419e,
    tensors: &[
        ("velocity", 1.3093338671250505e0, 2.2501355689018965e-1),
    ],
}),
];
const DIT_FORWARD_CENSUS: &PerBackend<u64> = &[("cpu", 0x8d3fd58223ea6bf2), ("software", 0x3d649a35f5532fda)];
const DIT_TRAIN_STEP: &PerBackend = &[
("cpu", Pins {
    bits: 0x2c29b3f523eda74e,
    tensors: &[
        ("loss", 3.2139201164245605e0, 3.2139201164245605e0),
        ("output", 3.188073956798783e1, 1.6338070958852768e1),
        ("preprocess_conv.weight", 5.734811348517729e0, -4.7164082061499357e-1),
        ("proj_in.weight", 1.6843813530687946e1, -1.4374691772041842e1),
        ("time_proj.weight", 1.8439093330267592e-1, -1.1434575915336609e-1),
        ("time_embed.linear_1.weight", 9.649533005051407e-1, -3.21237777981878e-1),
        ("time_embed.linear_1.bias", 4.8247664550307784e-1, -1.4366462198086083e-1),
        ("time_embed.linear_2.weight", 1.1530830222763193e0, 1.2185147262052851e0),
        ("time_embed.linear_2.bias", 8.764337465091951e-1, 1.593493968481198e0),
        ("proj_out.weight", 9.820907473897247e0, 6.92573640239425e0),
        ("postprocess_conv.weight", 3.6284293913288073e0, -1.6385890543460846e-2),
        ("blocks.0.norm1.weight", 2.0083296478153914e0, -1.9559915061108768e0),
        ("blocks.0.norm1.bias", 4.307728868792809e0, 6.813061201479286e0),
        ("blocks.0.attn.to_q", 9.36157318650949e0, 3.6519223958603106e0),
        ("blocks.0.attn.to_k", 9.66797812073695e0, 1.9898454260648577e1),
        ("blocks.0.attn.to_v", 1.1900890049799987e1, -6.820072093105409e0),
        ("blocks.0.attn.to_out", 1.2201843727063206e1, 1.0658865584056912e1),
        ("blocks.0.norm2.weight", 1.716801784991878e0, -2.1694385455921292e0),
        ("blocks.0.norm2.bias", 1.77101942073867e0, 4.8126629111357033e-1),
        ("blocks.0.ff_in.weight", 1.0517717382462772e1, -1.4452931641848409e1),
        ("blocks.0.ff_in.bias", 1.2569813923194249e0, 9.753090283775236e-1),
        ("blocks.0.ff_out.weight", 7.110861561115343e0, -6.314256240002578e-1),
        ("blocks.0.ff_out.bias", 6.195317376135024e-1, 2.654072867007926e-1),
    ],
}),
("software", Pins {
    bits: 0x9f18458f0de00d72,
    tensors: &[
        ("loss", 3.213921308517456e0, 3.213921308517456e0),
        ("output", 3.1880746791074472e1, 1.633805935829878e1),
        ("preprocess_conv.weight", 5.734812297056718e0, -4.7164343437179923e-1),
        ("proj_in.weight", 1.6843822811897404e1, -1.4374732128693722e1),
        ("time_proj.weight", 1.8439119082335023e-1, -1.1434480920433998e-1),
        ("time_embed.linear_1.weight", 9.649557564433132e-1, -3.2123919779769494e-1),
        ("time_embed.linear_1.bias", 4.8247787253645313e-1, -1.4366631527082063e-1),
        ("time_embed.linear_2.weight", 1.1530856581441e0, 1.2185149910942528e0),
        ("time_embed.linear_2.bias", 8.764357501249371e-1, 1.5934963333420455e0),
        ("proj_out.weight", 9.820912869379983e0, 6.925725871464238e0),
        ("postprocess_conv.weight", 3.628430854512575e0, -1.63835808634758e-2),
        ("blocks.0.norm1.weight", 2.0083303192032753e0, -1.9559827693738043e0),
        ("blocks.0.norm1.bias", 4.307731365289586e0, 6.813064604066312e0),
        ("blocks.0.attn.to_q", 9.361575663137437e0, 3.6519400372562814e0),
        ("blocks.0.attn.to_k", 9.667981732469832e0, 1.9898459164673113e1),
        ("blocks.0.attn.to_v", 1.1900898541169958e1, -6.820094267066452e0),
        ("blocks.0.attn.to_out", 1.2201853105063416e1, 1.0658880329508975e1),
        ("blocks.0.norm2.weight", 1.7168025832038034e0, -2.1694396797101945e0),
        ("blocks.0.norm2.bias", 1.771020176268051e0, 4.812651688698679e-1),
        ("blocks.0.ff_in.weight", 1.051772422682315e1, -1.4452940119511368e1),
        ("blocks.0.ff_in.bias", 1.2569821308683222e0, 9.753088955185376e-1),
        ("blocks.0.ff_out.weight", 7.110863862561471e0, -6.314225574733427e-1),
        ("blocks.0.ff_out.bias", 6.195319353698321e-1, 2.6540707773528993e-1),
    ],
}),
];
const DIT_TRAIN_STEP_CENSUS: &PerBackend<u64> = &[("cpu", 0x144f4a32694f6702), ("software", 0x70912cb9c48020ea)];
const DEPTH_STEPS: &PerBackend = &[
("cpu", Pins {
    bits: 0x925e00177aac918a,
    tensors: &[
        ("step0", 3.9999929703726407e0, -2.918236903846264e0),
        ("step1", 3.999993477207233e0, 3.7860834510065615e0),
        ("step2", 3.99999392878004e0, -2.83060010522604e0),
        ("step3", 3.9999953202849614e0, -5.536768734455109e-1),
    ],
}),
("software", Pins {
    bits: 0x3e4cec32a56a16d2,
    tensors: &[
        ("step0", 3.999992967723744e0, -2.9182368144392967e0),
        ("step1", 3.9999930823557315e0, 3.786082842387259e0),
        ("step2", 3.999993883598997e0, -2.8306003510951996e0),
        ("step3", 3.99999519671967e0, -5.536764860153198e-1),
    ],
}),
];
const DEPTH_STEPS_CENSUS: &PerBackend<u64> = &[("cpu", 0x5f162e9cd789bb22), ("software", 0x1facf9ef19b4768e)];
