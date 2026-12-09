// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving restructuring of language models for its clients. If your team
// needs expertise in changing how a model dispatches its linears without moving its numbers then you can procure our
// services by sending an email to info@swedishembedded.com.

//! GPT-2's numbers and dispatches, pinned at a fixed small model on the device the binary's `--device` names (the
//! CPU by default): one training step (loss, logits and every parameter gradient) and the KV-cached decode (the
//! hidden row of each step). Each pins the tensors and the per-kernel census of what the pass dispatched (kernel
//! name, calls, and the work its parameters describe). Not a parity test (that is `kv_decode` and the gradchecks): a
//! characterization, so a change to how the model's linears are dispatched has to leave both where they were
//! (`brain_testutil::pinned`; `-- --param pins=exact` also requires every bit, on the host the digests were recorded
//! on).

use std::collections::HashMap;

use brain_testutil::pinned::{assert_device_pinned, assert_device_text_pinned, text_digest, PerBackend, Pins};
use data::rng::Lcg;
use gpt2::model::{Gpt, GptConfig, IGNORE, PIPELINES};

/// Within this fraction of a tensor's pinned norm in its backend's own table: a backend reorders no reduction
/// between runs, so this only absorbs another host's math library.
const REL: f64 = 1e-6;

const B: u32 = 2;
const T: u32 = 16;

/// Widths whose linears land on both sides of the register tile's threshold (8 rows and 128 output columns): over
/// the 32 token rows every block linear and the head fill a tile; the decode's one-row products never do.
fn cfg() -> GptConfig {
    GptConfig { vocab: 160, block_size: T, n_layers: 2, d_model: 128, n_heads: 4, d_ff: 256 }
}

/// Small random weights, unit LayerNorm gains.
fn init(cfg: &GptConfig) -> HashMap<String, Vec<f32>> {
    // seed: frozen - the pins below were measured at this init
    let mut rng = Lcg::new(0x9b2);
    cfg.param_list()
        .into_iter()
        .map(|(name, numel)| {
            let base = if name.ends_with("ln1.weight") || name.ends_with("ln2.weight") || name == "ln.weight" { 1.0 } else { 0.0 };
            (name, rng.vec_scaled(numel, 0.08).into_iter().map(|v| base + v).collect())
        })
        .collect()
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

fn tokens(cfg: &GptConfig, n: u32) -> Vec<u32> {
    (0..n).map(|i| (i * 7 + 3) % cfg.vocab).collect()
}

/// The loss, the logits and every parameter's gradient of one forward and backward, every position but each
/// sequence's first supervised.
#[brain_testutil::test]
fn the_training_step_stays_pinned() {
    let cfg = cfg();
    let x = tokens(&cfg, B * T);
    let y: Vec<u32> = (0..B * T).map(|i| if i % T == 0 { IGNORE } else { x[((i + 1) % (B * T)) as usize] }).collect();
    let m = Gpt::new_on(gpu_core::testgpu::dev(&PIPELINES), cfg.clone(), B, T, &init(&cfg));
    m.set_batch(&x, &y);
    check("gpt2 training step", TRAIN_STEP, TRAIN_STEP_CENSUS, || {
        m.zero_grads();
        let loss = m.forward();
        m.backward();
        m.poll_wait();
        let mut outs = vec![("loss".to_string(), vec![loss]), ("logits".to_string(), m.logits_host())];
        outs.extend(cfg.param_list().into_iter().map(|(name, _)| {
            let g = m.read_grad(&name);
            (name, g)
        }));
        outs
    });
}

/// Six KV-cached decode steps: each step's final-LayerNorm hidden row.
#[brain_testutil::test]
fn the_kv_decode_stays_pinned() {
    let cfg = cfg();
    let m = Gpt::new_on(gpu_core::testgpu::dev(&PIPELINES), cfg.clone(), 1, T, &init(&cfg));
    m.reset_cache();
    check("gpt2 kv decode", DECODE, DECODE_CENSUS, || tokens(&cfg, 6).into_iter().enumerate().map(|(i, tok)| (format!("step{i}"), m.step(tok))).collect());
}

const TRAIN_STEP: &PerBackend = &[
("cpu", Pins {
    bits: 0x82a0070d8fc82ef9,
    tensors: &[
        ("loss", 5.299848556518555e0, 5.299848556518555e0),
        ("logits", 3.6274693836827225e1, -3.1851848885416985e1),
        ("tok.weight", 2.2631001745743125e0, -3.3997706346925725e0),
        ("pos.weight", 1.0785487250846275e0, 7.675020431051962e-1),
        ("blocks.0.ln1.weight", 6.571571356558004e-2, -2.4500249390257522e-2),
        ("blocks.0.ln1.bias", 1.4163488604206406e-1, -1.1293862832826562e-1),
        ("blocks.0.attn.qkv.weight", 1.394162957917649e0, -1.5971726410608085e0),
        ("blocks.0.attn.qkv.bias", 2.632232188921455e-1, 7.697260808628315e-2),
        ("blocks.0.attn.out.weight", 1.427158274729042e0, -2.716677981412431e0),
        ("blocks.0.attn.out.bias", 4.8755975807936186e-1, 3.0309822084382176e-1),
        ("blocks.0.ln2.weight", 6.486797448661615e-2, -2.6761716784676537e-2),
        ("blocks.0.ln2.bias", 5.82026065791941e-2, -3.631148509157356e-2),
        ("blocks.0.mlp.fc.weight", 1.495110541875421e0, -1.1409513629712364e0),
        ("blocks.0.mlp.fc.bias", 1.3086356029421145e-1, 2.4433748752926476e-2),
        ("blocks.0.mlp.proj.weight", 1.4512047882672e0, -4.641888370747438e-1),
        ("blocks.0.mlp.proj.bias", 2.895209565323723e-1, 6.118990329559892e-1),
        ("blocks.1.ln1.weight", 4.876546744622255e-2, -2.611830589012243e-2),
        ("blocks.1.ln1.bias", 5.00244294561973e-2, 7.866211160944658e-2),
        ("blocks.1.attn.qkv.weight", 1.103958019253181e0, 1.1893978108521992e0),
        ("blocks.1.attn.qkv.bias", 1.1329883291788705e-1, -6.775416653292154e-2),
        ("blocks.1.attn.out.weight", 1.1129920503653494e0, 1.308225388264873e0),
        ("blocks.1.attn.out.bias", 2.2711951037097497e-1, 2.994278222322464e-1),
        ("blocks.1.ln2.weight", 3.702368605471989e-2, 4.898221763141919e-2),
        ("blocks.1.ln2.bias", 4.128596498995384e-2, 1.398253939987626e-2),
        ("blocks.1.mlp.fc.weight", 1.0092753957825473e0, -1.9829089213385487e-1),
        ("blocks.1.mlp.fc.bias", 8.493091536619414e-2, 1.0640973858244251e-1),
        ("blocks.1.mlp.proj.weight", 9.733987416712269e-1, 1.2690469285714698e0),
        ("blocks.1.mlp.proj.bias", 1.931018253590689e-1, 2.875000956992153e-1),
        ("ln.weight", 9.485366943055877e-2, 2.736848969652783e-2),
        ("ln.bias", 8.368823432968939e-2, 9.794796048663557e-2),
    ],
}),
("software", Pins {
    bits: 0x7a8fafb4be60a969,
    tensors: &[
        ("loss", 5.299848556518555e0, 5.299848556518555e0),
        ("logits", 3.6274692768984714e1, -3.1851857302594e1),
        ("tok.weight", 2.2631000612583834e0, -3.3997727316256032e0),
        ("pos.weight", 1.0785486151333257e0, 7.67502658534795e-1),
        ("blocks.0.ln1.weight", 6.571571088157334e-2, -2.4500169442035258e-2),
        ("blocks.0.ln1.bias", 1.416348597539535e-1, -1.129385719250422e-1),
        ("blocks.0.attn.qkv.weight", 1.3941628525542078e0, -1.5971722508227515e0),
        ("blocks.0.attn.qkv.bias", 2.632231558223321e-1, 7.697256845649036e-2),
        ("blocks.0.attn.out.weight", 1.4271582557015883e0, -2.7166791518920945e0),
        ("blocks.0.attn.out.bias", 4.8755972704786327e-1, 3.0309811467304826e-1),
        ("blocks.0.ln2.weight", 6.48679656289273e-2, -2.6761688175611198e-2),
        ("blocks.0.ln2.bias", 5.820261055642689e-2, -3.631143669190351e-2),
        ("blocks.0.mlp.fc.weight", 1.4951103405198114e0, -1.140952057951381e0),
        ("blocks.0.mlp.fc.bias", 1.308635446452687e-1, 2.4433734215563163e-2),
        ("blocks.0.mlp.proj.weight", 1.4512046253267594e0, -4.641887019074602e-1),
        ("blocks.0.mlp.proj.bias", 2.8952094463599654e-1, 6.11898658098653e-1),
        ("blocks.1.ln1.weight", 4.876546164004332e-2, -2.6118251760635758e-2),
        ("blocks.1.ln1.bias", 5.002443249715843e-2, 7.866198325791629e-2),
        ("blocks.1.attn.qkv.weight", 1.103957942419046e0, 1.189397308463242e0),
        ("blocks.1.attn.qkv.bias", 1.1329883335525176e-1, -6.775412705389527e-2),
        ("blocks.1.attn.out.weight", 1.1129918635221192e0, 1.30822546042873e0),
        ("blocks.1.attn.out.bias", 2.2711948622847614e-1, 2.9942792013753206e-1),
        ("blocks.1.ln2.weight", 3.702368510244199e-2, 4.8982178734149784e-2),
        ("blocks.1.ln2.bias", 4.128596151573153e-2, 1.3982523101731203e-2),
        ("blocks.1.mlp.fc.weight", 1.0092753792324347e0, -1.982899551792343e-1),
        ("blocks.1.mlp.fc.bias", 8.49309100477297e-2, 1.0640973443514667e-1),
        ("blocks.1.mlp.proj.weight", 9.73398780331932e-1, 1.269046658880825e0),
        ("blocks.1.mlp.proj.bias", 1.9310181507208768e-1, 2.87500127684325e-1),
        ("ln.weight", 9.485366698945084e-2, 2.736849219945725e-2),
        ("ln.bias", 8.368823417461056e-2, 9.794798897928558e-2),
    ],
}),
];
const TRAIN_STEP_CENSUS: &PerBackend<u64> = &[("cpu", 0x0df07b1597c0e568), ("software", 0x91fdbc1f13653d08)];
const DECODE: &PerBackend = &[
("cpu", Pins {
    bits: 0xa09a612daeff787b,
    tensors: &[
        ("step0", 1.1192916149207827e1, -2.4519788548350334e0),
        ("step1", 1.1189478756098886e1, 5.62478818744421e0),
        ("step2", 1.1220957930438633e1, -3.5335720106959343e0),
        ("step3", 1.1194892109114306e1, -8.834993522614241e-1),
        ("step4", 1.1102574346133395e1, -1.0017013140022755e0),
        ("step5", 1.1140992178790194e1, -1.0810670191422105e1),
    ],
}),
("software", Pins {
    bits: 0xe2c5b70babe90af9,
    tensors: &[
        ("step0", 1.1192916127249712e1, -2.4519805274903774e0),
        ("step1", 1.1189479779403527e1, 5.624785304069519e0),
        ("step2", 1.1220957155341367e1, -3.5335760302841663e0),
        ("step3", 1.1194892249912536e1, -8.834962798282504e-1),
        ("step4", 1.1102574287076145e1, -1.0017089508473873e0),
        ("step5", 1.1140990582544008e1, -1.0810665760189295e1),
    ],
}),
];
const DECODE_CENSUS: &PerBackend<u64> = &[("cpu", 0x3a5618355cca9edb), ("software", 0x0e6a7088f6294f4b)];

/// The model builds a `model::ops::Ops` on its device, which needs the whole façade set.
#[brain_testutil::test]
fn the_pipeline_list_holds_the_facade_set() {
    model::ops::assert_kernel_list_complete(&PIPELINES);
}
