// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving restructuring of vision-language encoders for its clients. If
// your team needs expertise in changing how a model dispatches its linears without moving its numbers then you can
// procure our services by sending an email to info@swedishembedded.com.

//! The CLIP text tower's and the EVA vision tower's numbers and dispatches, pinned at fixed tiny models on the device
//! the binary's `--device` names (the CPU by default): the text tower's last hidden state and pooled output (CLIP-L's quick-GELU form, and bigG's erf-GELU with a
//! projection), its every parameter gradient after one backward of the trainable build, and the vision tower's
//! output. Each pins the tensors and the per-kernel census of what the pass dispatched (kernel name, calls, and the
//! work its parameters describe). Not a parity test (that is `parity`): a characterization, so a change to how the
//! towers' linears are dispatched has to leave both where they were (`brain_testutil::pinned`). The census is exact
//! by nature; each run prints its bit digest, so a refactor that must not move a bit compares them (`-- --param
//! pins=exact` also requires every bit, on the host the digests were recorded on).

use std::collections::HashMap;

use brain_testutil::pinned::{assert_device_pinned, assert_device_text_pinned, text_digest, PerBackend, Pins};
use clip::config::{ClipTextConfig, EvaVisionConfig, TextAct};
use clip::model::{ClipText, EvaVision, TEXT_PIPELINES, VISION_PIPELINES};
use data::rng::Lcg;
use gpu_core::Gpu;

/// Within this fraction of a tensor's pinned norm in its backend's own table: a backend reorders no reduction
/// between runs, so this only absorbs another host's math library.
const REL: f64 = 1e-6;

/// Widths whose linears land on both sides of the register tile's threshold (8 rows and 128 output columns): over
/// 16 token rows the fused qkv and fc1 fill a tile and proj and fc2 do not; the 2-row projection never does.
fn text_cfg(act: TextAct, projection: Option<u32>) -> ClipTextConfig {
    ClipTextConfig { hidden: 64, intermediate: 128, layers: 2, heads: 2, max_positions: 10, vocab: 23, act, eps: 1e-5, projection, bos_id: 21, eos_id: 22, pad_id: 22 }
}

fn text_device() -> Gpu {
    gpu_core::testgpu::dev(&TEXT_PIPELINES)
}

fn vision_device() -> Gpu {
    gpu_core::testgpu::dev(&VISION_PIPELINES)
}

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

const B: u32 = 2;
const T: u32 = 8;

fn text_forward(cfg: ClipTextConfig) -> Vec<(String, Vec<f32>)> {
    // seed: frozen - the pins below were measured at this init
    let init = clip::init::init_text_weights(&cfg, 0xc11);
    let m = ClipText::new_on(text_device(), cfg.clone(), B, T, &init);
    m.set_tokens(&clip::init::fixed_tokens(&cfg, B, T));
    m.forward();
    let mut outs = vec![("hidden".into(), m.read_hidden()), ("pooled".into(), m.read_pooled())];
    outs.extend(m.read_text_embeds().map(|e| ("text_embeds".to_string(), e)));
    outs
}

#[brain_testutil::test]
fn the_quick_gelu_text_forward_stays_pinned() {
    check("clip quick-gelu text forward", QUICK_GELU_TEXT, QUICK_GELU_TEXT_CENSUS, || text_forward(text_cfg(TextAct::QuickGelu, None)));
}

#[brain_testutil::test]
fn the_projected_erf_gelu_text_forward_stays_pinned() {
    check("clip projected text forward", PROJECTED_TEXT, PROJECTED_TEXT_CENSUS, || text_forward(text_cfg(TextAct::GeluErf, Some(128))));
}

/// Every parameter's gradient after one forward and backward of the trainable build, seeded with fixed adjoints of
/// the hidden state and the projected output.
#[brain_testutil::test]
fn the_text_backward_stays_pinned() {
    let cfg = text_cfg(TextAct::GeluErf, Some(128));
    // seed: frozen - the pins below were measured at this init and these adjoints
    let init = clip::init::init_text_weights(&cfg, 0xc11);
    let m = ClipText::new_train_on(text_device(), cfg.clone(), B, T, &init);
    m.set_tokens(&clip::init::fixed_tokens(&cfg, B, T));
    let mut rng = Lcg::new(0xd0);
    let d_hidden = rng.vec_scaled((B * T * cfg.hidden) as usize, 1.0);
    let d_out = rng.vec_scaled((B * 128) as usize, 1.0);
    check("clip text backward", TEXT_BACKWARD, TEXT_BACKWARD_CENSUS, || {
        m.forward();
        m.zero_grads();
        m.backward(&d_hidden, &d_out);
        m.poll_wait();
        let mut names: Vec<String> = m.ps.params.iter().map(|(k, _)| k.clone()).collect();
        names.sort();
        names.into_iter().map(|n| { let g = m.read_grad(&n); (n, g) }).collect()
    });
}

#[brain_testutil::test]
fn the_eva_vision_forward_stays_pinned() {
    // 2 x 17 token rows: qkv, proj, w1, w2 and w3 fill a tile, the per-sample cls head does not.
    let cfg = EvaVisionConfig { image_size: 16, patch: 4, width: 128, layers: 2, heads: 4, mlp_hidden: 192, embed_dim: 64, eps: 1e-6, pt_seq_len: 4, rope_theta: 10000.0, mean: [0.0; 3], std: [1.0; 3] };
    // seed: frozen - the pins below were measured at this draw
    let mut rng = Lcg::new(0xe7a);
    let w: HashMap<String, Vec<f32>> = cfg.tensor_manifest().into_iter().map(|(n, s)| { let len = s.iter().product(); (n, rng.vec_scaled(len, 0.1)) }).collect();
    let px = rng.vec_scaled((2 * 3 * cfg.image_size * cfg.image_size) as usize, 1.0);
    let m = EvaVision::new_on(vision_device(), cfg, 2, &w);
    check("clip eva vision forward", EVA_VISION, EVA_VISION_CENSUS, || {
        m.set_pixels(&px);
        m.forward();
        vec![("head".into(), m.read_head_out())]
    });
}

const QUICK_GELU_TEXT: &PerBackend = &[
("cpu", Pins {
    bits: 0x8ed249d456445c44,
    tensors: &[
        ("hidden", 3.1834067948343982e1, -7.111894863657653e0),
        ("pooled", 1.1305270753205836e1, -2.9734029738232493e1),
    ],
}),
("software", Pins {
    bits: 0x58e55621b85b592f,
    tensors: &[
        ("hidden", 3.1834068677501097e1, -7.111898587085307e0),
        ("pooled", 1.1305271530835055e1, -2.9734034014865756e1),
    ],
}),
];
const QUICK_GELU_TEXT_CENSUS: &PerBackend<u64> = &[("cpu", 0x32edffc23e645685), ("software", 0xd5431e7c6367738b)];
const PROJECTED_TEXT: &PerBackend = &[
("cpu", Pins {
    bits: 0x36d8b106bba2c36d,
    tensors: &[
        ("hidden", 3.183480425279619e1, -7.08670187741518e0),
        ("pooled", 1.13072415063333e1, -2.9996996136382222e1),
        ("text_embeds", 1.5543338938429073e1, -1.3295860379934311e1),
    ],
}),
("software", Pins {
    bits: 0x28f2c4f8a9357eb5,
    tensors: &[
        ("hidden", 3.18348044029615e1, -7.086695468053222e0),
        ("pooled", 1.1307242768858458e1, -2.9996997160837054e1),
        ("text_embeds", 1.5543341004244965e1, -1.3295858794823289e1),
    ],
}),
];
const PROJECTED_TEXT_CENSUS: &PerBackend<u64> = &[("cpu", 0x394b3970a3a2aa54), ("software", 0x8b4580e3e11dc804)];
const TEXT_BACKWARD: &PerBackend = &[
("cpu", Pins {
    bits: 0x47d2f4904481026a,
    tensors: &[
        ("blocks.0.fc1.bias", 1.5733789684489818e1, 9.942506853491068e0),
        ("blocks.0.fc1.weight", 1.1150234774222606e2, 8.502832724165637e1),
        ("blocks.0.fc2.bias", 2.2578692094114746e1, 1.8175634294748306e1),
        ("blocks.0.fc2.weight", 1.521102761148267e2, 2.358544501895085e2),
        ("blocks.0.ln1.bias", 3.331394224490757e1, 5.41698931530118e1),
        ("blocks.0.ln1.weight", 2.21721713982312e1, -2.6278063915669918e1),
        ("blocks.0.ln2.bias", 1.415135916717499e1, 3.2094478458166122e0),
        ("blocks.0.ln2.weight", 1.3558112882826512e1, -1.5597538195550442e1),
        ("blocks.0.proj.bias", 2.674799476880446e1, 2.3491664201021194e1),
        ("blocks.0.proj.weight", 1.3804632957788215e2, 1.2137701624585316e2),
        ("blocks.0.qkv.bias", 3.2135330663922396e1, 3.9953199922456406e1),
        ("blocks.0.qkv.weight", 1.8707932361756122e2, 3.89483231442282e2),
        ("blocks.1.fc1.bias", 1.014933342263401e1, 1.5679257363080978e-1),
        ("blocks.1.fc1.weight", 8.00540294621065e1, -9.924809132376686e1),
        ("blocks.1.fc2.bias", 1.3246422560207948e1, 1.783945555984974e1),
        ("blocks.1.fc2.weight", 1.0572649282240725e2, 1.5425327824545093e1),
        ("blocks.1.ln1.bias", 1.6125916586657084e1, 1.0465422302484512e1),
        ("blocks.1.ln1.weight", 1.2891882374305718e1, 6.939400788396597e0),
        ("blocks.1.ln2.bias", 1.035771801195448e1, -7.732064060866833e0),
        ("blocks.1.ln2.weight", 9.217562032397138e0, 1.372720468789339e0),
        ("blocks.1.proj.bias", 1.466565831673143e1, 1.121388766169548e1),
        ("blocks.1.proj.weight", 8.782385173732861e1, 3.9657864103559405e1),
        ("blocks.1.qkv.bias", 1.6543572016389298e1, 3.717190006270539e1),
        ("blocks.1.qkv.weight", 1.0673364772790582e2, 1.737175491533708e1),
        ("final_norm.bias", 1.8143643491058565e1, 1.833475512266159e1),
        ("final_norm.weight", 2.0376672886269112e1, 6.5957575142383575e0),
        ("pos.weight", 4.728402230542348e1, -4.491337728127837e1),
        ("text_projection.weight", 7.162933265913342e1, -9.148319521103986e1),
        ("tok.weight", 4.7228146686903145e1, -9.99341302011162e1),
    ],
}),
("software", Pins {
    bits: 0x63681e9cd95bf0ef,
    tensors: &[
        ("blocks.0.fc1.bias", 1.5733790798431293e1, 9.942517066374421e0),
        ("blocks.0.fc1.weight", 1.1150234815251186e2, 8.502839196892455e1),
        ("blocks.0.fc2.bias", 2.257869231439508e1, 1.817563420534134e1),
        ("blocks.0.fc2.weight", 1.5211027079556905e2, 2.3585450487979688e2),
        ("blocks.0.ln1.bias", 3.331393911362681e1, 5.4169890351593494e1),
        ("blocks.0.ln1.weight", 2.2172172856480323e1, -2.6278073973953724e1),
        ("blocks.0.ln2.bias", 1.4151361725371038e1, 3.2094390392303467e0),
        ("blocks.0.ln2.weight", 1.3558115120843075e1, -1.5597532033920288e1),
        ("blocks.0.proj.bias", 2.674799458681663e1, 2.349165853857994e1),
        ("blocks.0.proj.weight", 1.3804633547309606e2, 1.2137693828903139e2),
        ("blocks.0.qkv.bias", 3.2135329388308875e1, 3.995320181408897e1),
        ("blocks.0.qkv.weight", 1.8707933738409096e2, 3.894830165700987e2),
        ("blocks.1.fc1.bias", 1.0149333149289648e1, 1.5678713843226433e-1),
        ("blocks.1.fc1.weight", 8.00540335805208e1, -9.924810359359253e1),
        ("blocks.1.fc2.bias", 1.324642163202702e1, 1.7839456260204315e1),
        ("blocks.1.fc2.weight", 1.0572649631055465e2, 1.5425413281656802e1),
        ("blocks.1.ln1.bias", 1.6125917364385074e1, 1.0465422458946705e1),
        ("blocks.1.ln1.weight", 1.2891883210822494e1, 6.939406655728817e0),
        ("blocks.1.ln2.bias", 1.035771848089459e1, -7.73206802457571e0),
        ("blocks.1.ln2.weight", 9.217562813459502e0, 1.3727257251739502e0),
        ("blocks.1.proj.bias", 1.4665657693323809e1, 1.121388828754425e1),
        ("blocks.1.proj.weight", 8.782386272351512e1, 3.965786868426949e1),
        ("blocks.1.qkv.bias", 1.6543571852249837e1, 3.717188604793046e1),
        ("blocks.1.qkv.weight", 1.0673366497188886e2, 1.737173045729287e1),
        ("final_norm.bias", 1.8143643491058565e1, 1.833475512266159e1),
        ("final_norm.weight", 2.03766739422905e1, 6.5957580134272575e0),
        ("pos.weight", 4.728402495272916e1, -4.491336712613702e1),
        ("text_projection.weight", 7.162934067827507e1, -9.148316632816568e1),
        ("tok.weight", 4.7228149746610605e1, -9.993415975011885e1),
    ],
}),
];
const TEXT_BACKWARD_CENSUS: &PerBackend<u64> = &[("cpu", 0xfe38b2e495d2f51b), ("software", 0x84dafdbe389a964b)];
const EVA_VISION: &PerBackend = &[
("cpu", Pins {
    bits: 0xd8d3a2caedb47a3a,
    tensors: &[
        ("head", 9.222775339999667e-1, 1.0877505810931325e0),
    ],
}),
("software", Pins { bits: 0x9b2fd69978ddf34e, tensors: &[("head", 9.222776069553219e-1, 1.0877506979741156e0)] }),
];
const EVA_VISION_CENSUS: &PerBackend<u64> = &[("cpu", 0xacf87c7d9fc421b3), ("software", 0x079ddee23a36a345)];
