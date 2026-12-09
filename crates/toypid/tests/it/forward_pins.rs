// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving restructuring of control transformers for its clients. If your
// team needs expertise in changing how a model dispatches its kernels without moving its numbers then you can procure
// our services by sending an email to info@swedishembedded.com.

//! The control transformer's numbers and dispatches, pinned at a fixed small model on the device the binary's
//! `--device` names (the CPU by default): one training step's loss, logits and every parameter gradient, and the
//! per-kernel census of what the step dispatched (kernel name, calls, and the work its parameters describe). Not a
//! parity test (that is the finite-difference gradcheck): a characterization, so a change to how the model dispatches
//! has to leave both where they were (`brain_testutil::pinned`; `-- --param pins=exact` also requires every bit, on the
//! host the digests were recorded on).

use brain_testutil::pinned::{assert_device_pinned, assert_device_text_pinned, text_digest, PerBackend, Pins};
use toypid::data::init_weights;
use toypid::{Pid, PidConfig, PIPELINES};

/// Within this fraction of a tensor's pinned norm in its backend's own table: a backend reorders no reduction
/// between runs, so this only absorbs another host's math library.
const REL: f64 = 1e-6;

/// One line per dispatched kernel: its name, calls and the work its parameters describe.
fn census(report: gpu_core::cost::CostReport) -> Vec<String> {
    let covered = report.by_kernel.iter().map(|(name, k)| format!("{name} calls={} flops={} int_ops={} bytes={}", k.calls, k.cost.flops, k.cost.int_ops, k.cost.bytes));
    let uncovered = report.uncovered.iter().map(|(name, calls)| format!("{name} calls={calls} (no cost formula)"));
    covered.chain(uncovered).collect()
}

/// The loss, the logits and every parameter's gradient of one forward and backward over two 16-step sequences.
#[brain_testutil::test]
fn the_training_step_stays_pinned() {
    let cfg = PidConfig { block_size: 16, n_layers: 2, d_model: 32, n_heads: 4, d_ff: 64, ..PidConfig::default_small() };
    // seed: frozen - the pins below were measured at this init
    let init = init_weights(&cfg, 0x91d);
    let (b, t) = (2u32, 16u32);
    let m = Pid::new_on(gpu_core::testgpu::dev(&PIPELINES), cfg.clone(), b, t, &init);
    let x: Vec<u32> = (0..b * t).map(|i| (i * 7 + 3) % cfg.vocab).collect();
    let y: Vec<u32> = (0..b * t).map(|i| (i * 5 + 1) % cfg.u_bins).collect();
    m.set_batch(&x, &y);
    let recording = gpu_core::cost::Recording::live();
    m.zero_grads();
    let loss = m.forward();
    m.backward();
    m.poll_wait();
    let lines = census(recording.take());
    let mut outs = vec![("loss".to_string(), vec![loss]), ("logits".to_string(), m.read_logits())];
    outs.extend(cfg.param_list().into_iter().map(|(name, _)| {
        let g = m.read_grad(&name);
        (name, g)
    }));
    println!("toypid training step: census {:#018x}", text_digest(&lines));
    assert_device_pinned("toypid training step", &outs, TRAIN_STEP, REL);
    assert_device_text_pinned("toypid training step census", &lines, TRAIN_STEP_CENSUS);
}

/// The model builds a `model::ops::Ops` on its `Gpu`, which needs the whole façade set.
#[brain_testutil::test]
fn the_pipeline_list_holds_the_facade_set() {
    model::ops::assert_kernel_list_complete(&PIPELINES);
}

const TRAIN_STEP: &PerBackend = &[
("cpu", Pins {
    bits: 0x32ab3957bee9e18f,
    tensors: &[
        ("loss", 4.4357147216796875e0, 4.4357147216796875e0),
        ("logits", 5.858868576353726e0, 1.3120049331337214e-1),
        ("tok.weight", 7.191295931231878e-1, -6.505824430496432e-2),
        ("pos.weight", 7.200489036334309e-1, -3.3145248133223504e-1),
        ("blocks.0.ln1.weight", 3.959252803614437e-3, -1.0880138943321072e-3),
        ("blocks.0.ln1.bias", 7.867320677156418e-3, -1.002746753511019e-2),
        ("blocks.0.attn.qkv.weight", 2.0499774839923962e-1, -3.259387562695899e-1),
        ("blocks.0.attn.qkv.bias", 7.569209592200452e-2, 2.2628073282731975e-2),
        ("blocks.0.attn.out.weight", 2.2301307316846714e-1, 1.9800663267960772e-1),
        ("blocks.0.attn.out.bias", 7.491735618068213e-1, 3.87715470045805e-1),
        ("blocks.0.ln2.weight", 1.14559626990488e-3, -1.4311140739664552e-3),
        ("blocks.0.ln2.bias", 8.152345442392282e-4, 5.827807244713767e-4),
        ("blocks.0.ffn.value.weight", 3.5195669150736936e-2, 4.4074613805832996e-2),
        ("blocks.0.ffn.value.bias", 6.2570810437080375e-3, -7.870227309467737e-4),
        ("blocks.0.ffn.gate.weight", 3.396224695123198e-2, -1.0619896388334382e-2),
        ("blocks.0.ffn.gate.bias", 5.145058717502397e-3, -5.304423764755484e-3),
        ("blocks.0.ffn.down.weight", 3.524955458941865e-2, 8.421161049682269e-3),
        ("blocks.0.ffn.down.bias", 7.518046784154663e-1, 3.7010705191642046e-1),
        ("blocks.1.ln1.weight", 4.158502913135973e-3, 1.1430335835029837e-3),
        ("blocks.1.ln1.bias", 9.339981434608189e-3, 2.925577777205035e-3),
        ("blocks.1.attn.qkv.weight", 2.2444542355236655e-1, -8.540329942392333e-2),
        ("blocks.1.attn.qkv.bias", 8.586651179336131e-2, 1.873723762934887e-2),
        ("blocks.1.attn.out.weight", 1.8663020468392907e-1, -1.6406801230914425e-1),
        ("blocks.1.attn.out.bias", 6.145743897827266e-1, 2.4044702295213938e-1),
        ("blocks.1.ln2.weight", 1.187302337910307e-3, 1.650751342822332e-3),
        ("blocks.1.ln2.bias", 8.975927177858219e-4, 5.839442728756694e-4),
        ("blocks.1.ffn.value.weight", 3.1600463626164366e-2, -6.051955912789708e-2),
        ("blocks.1.ffn.value.bias", 5.2826498388914974e-3, -6.50478016177658e-3),
        ("blocks.1.ffn.gate.weight", 3.430169116460707e-2, -1.9050583425951118e-2),
        ("blocks.1.ffn.gate.bias", 5.7549275975259185e-3, -5.220100686528895e-3),
        ("blocks.1.ffn.down.weight", 3.408936692783072e-2, 1.2942699947643632e-2),
        ("blocks.1.ffn.down.bias", 6.085047116942907e-1, 2.1165800001472235e-1),
        ("ln.weight", 1.8822244673643275e-2, 7.565690073533915e-3),
        ("ln.bias", 1.7778429704635196e-2, -1.7528521129861474e-4),
        ("u_head.weight", 9.767019867919127e-1, 5.454914108449884e-1),
        ("u_head.bias", 1.3723125639263722e-1, -1.9942706637084484e-1),
    ],
}),
("software", Pins {
    bits: 0xcdff11cd4b7d1824,
    tensors: &[
        ("loss", 4.4357147216796875e0, 4.4357147216796875e0),
        ("logits", 5.858868607064725e0, 1.312016078736633e-1),
        ("tok.weight", 7.1912960830746e-1, -6.505840641329996e-2),
        ("pos.weight", 7.200489189346628e-1, -3.314526241738349e-1),
        ("blocks.0.ln1.weight", 3.959253151583361e-3, -1.0880091031140182e-3),
        ("blocks.0.ln1.bias", 7.867320163654398e-3, -1.0027464890299598e-2),
        ("blocks.0.attn.qkv.weight", 2.0499772881508013e-1, -3.259384980633655e-1),
        ("blocks.0.attn.qkv.bias", 7.569209114676459e-2, 2.2628090811164014e-2),
        ("blocks.0.attn.out.weight", 2.2301307964097186e-1, 1.9800653786660405e-1),
        ("blocks.0.attn.out.bias", 7.491736455225727e-1, 3.877155240625143e-1),
        ("blocks.0.ln2.weight", 1.1455957887437673e-3, -1.4311153436210589e-3),
        ("blocks.0.ln2.bias", 8.152346832873886e-4, 5.827805853186874e-4),
        ("blocks.0.ffn.value.weight", 3.519565965816413e-2, 4.407463630673192e-2),
        ("blocks.0.ffn.value.bias", 6.2570804636072185e-3, -7.870205154176801e-4),
        ("blocks.0.ffn.gate.weight", 3.3962241191603106e-2, -1.0619921650686592e-2),
        ("blocks.0.ffn.gate.bias", 5.145058251860418e-3, -5.304424623318482e-3),
        ("blocks.0.ffn.down.weight", 3.524954922685716e-2, 8.421202328008803e-3),
        ("blocks.0.ffn.down.bias", 7.518048241279783e-1, 3.7010714830830693e-1),
        ("blocks.1.ln1.weight", 4.158503128698221e-3, 1.143041121395072e-3),
        ("blocks.1.ln1.bias", 9.339981565415765e-3, 2.925581793533638e-3),
        ("blocks.1.attn.qkv.weight", 2.2444545551656292e-1, -8.540334937314498e-2),
        ("blocks.1.attn.qkv.bias", 8.586652890958238e-2, 1.873716535579817e-2),
        ("blocks.1.attn.out.weight", 1.8663020401723127e-1, -1.6406805130827706e-1),
        ("blocks.1.attn.out.bias", 6.145745129344492e-1, 2.4044690281152725e-1),
        ("blocks.1.ln2.weight", 1.187302385516563e-3, 1.650750500630238e-3),
        ("blocks.1.ln2.bias", 8.975929048961261e-4, 5.839450477651553e-4),
        ("blocks.1.ffn.value.weight", 3.160045535362855e-2, -6.051954348890831e-2),
        ("blocks.1.ffn.value.bias", 5.282649116970277e-3, -6.504776665678946e-3),
        ("blocks.1.ffn.gate.weight", 3.430168269564766e-2, -1.905054846974963e-2),
        ("blocks.1.ffn.gate.bias", 5.754926893799039e-3, -5.220101019403955e-3),
        ("blocks.1.ffn.down.weight", 3.408936063855133e-2, 1.294268138804e-2),
        ("blocks.1.ffn.down.bias", 6.085048354167545e-1, 2.1165800094604492e-1),
        ("ln.weight", 1.8822243733726374e-2, 7.565677551610861e-3),
        ("ln.bias", 1.7778430382655735e-2, -1.752871903590858e-4),
        ("u_head.weight", 9.767019868058883e-1, 5.454919392759621e-1),
        ("u_head.bias", 1.3723125817252477e-1, -1.9942706171423197e-1),
    ],
}),
];
const TRAIN_STEP_CENSUS: &PerBackend<u64> = &[("cpu", 0xcc2a1e45c5a53e96), ("software", 0x3d1fc588f12b19a4)];
