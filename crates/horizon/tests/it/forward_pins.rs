// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving restructuring of clinical time-to-event models for its
// clients. If your team needs expertise in changing how a model dispatches its linears without moving its numbers
// then you can procure our services by sending an email to info@swedishembedded.com.

//! Horizon's numbers and dispatches, pinned at fixed small models on the device the binary's `--device` names (the
//! CPU by default), one training step per head and backbone the model builds: the set encoder with a forecast head,
//! the additive baseline, and the visit backbones (the continuous-time state, attention over visits, and a hybrid
//! Gated DeltaNet/attention stack). Each pins the loss, the log-hazards and every parameter gradient, and the
//! per-kernel census of what the step dispatched (kernel name, calls, and the work its parameters describe). Not a
//! parity test (that is `parity`): a characterization, so a change to how the model dispatches has to leave both
//! where they were (`brain_testutil::pinned`). The census is exact by nature; each run prints its bit digest, so a
//! refactor that must not move a bit compares them (`-- --param pins=exact` also requires every bit, on the host the
//! digests were recorded on).

use brain_testutil::pinned::{assert_device_pinned, assert_device_text_pinned, text_digest, PerBackend, Pins};
use data::rng::Rng;
use horizon::batch::assemble;
use horizon::encode::{encode, Encoded};
use horizon::synthetic::drifting::{self, Gaps};
use horizon::vocab::{FitOptions, Vocab};
use horizon::{Backbone, Horizon, HorizonConfig, Mixer, StackConfig, PIPELINES};
use model::Model as _;

/// Within this fraction of a tensor's pinned norm in its backend's own table: a backend reorders no reduction
/// between runs, so this only absorbs another host's math library.
const REL: f64 = 1e-6;

/// Subjects per batch.
const B: u32 = 32;

/// One line per dispatched kernel: its name, calls and the work its parameters describe.
fn census(report: gpu_core::cost::CostReport) -> Vec<String> {
    let covered = report.by_kernel.iter().map(|(name, k)| format!("{name} calls={} flops={} int_ops={} bytes={}", k.calls, k.cost.flops, k.cost.int_ops, k.cost.bytes));
    let uncovered = report.uncovered.iter().map(|(name, calls)| format!("{name} calls={calls} (no cost formula)"));
    covered.chain(uncovered).collect()
}

/// One training step of the model `shape` configures, pinned: its loss, log-hazards and every parameter gradient,
/// and the census of the step's dispatches. The widths put the 256 token rows' linears over a register tile and the
/// per-subject heads under one.
fn check(what: &str, pins: &PerBackend, census_pin: &PerBackend<u64>, shape: impl FnOnce(&mut HorizonConfig)) {
    let gaps = Gaps { last: (0.0, 2.0), between: (0.5, 3.0), visits: (1, 5) };
    // seed: frozen - the pins below were measured on this population, batch draw and init
    let (subjects, _) = drifting::population(200, 5, &gaps, 6.0);
    let codes = vec![drifting::CODE.to_string()];
    let vocab = Vocab::fit(&subjects, &codes, &codes, &FitOptions { knots: 9, min_count: 1 }).unwrap();
    let mut cfg = HorizonConfig::tiny(vocab.len(), 1);
    cfg.d_model = 128;
    cfg.n_heads = 4;
    cfg.d_ff = 256;
    cfg.max_tokens = 8;
    shape(&mut cfg);
    let encoded: Vec<Encoded> = subjects.iter().take(30).map(|s| encode(s, &vocab, &cfg)).collect();
    let refs: Vec<&Encoded> = encoded.iter().collect();
    let batch = assemble(&cfg, &refs, B as usize, 0.4, &mut Rng::new(0x40));
    let init = horizon::init_weights(&cfg, 3);
    let m = Horizon::new_on(gpu_core::testgpu::dev(&PIPELINES), cfg, B, &init);
    let recording = gpu_core::cost::Recording::live();
    m.zero_grads();
    m.set_batch(&batch);
    let loss = m.forward();
    m.backward();
    m.poll_wait();
    let mut outs = vec![("loss".to_string(), vec![loss]), ("log_hazards".to_string(), m.read_log_hazards())];
    let mut names: Vec<String> = m.ps.params.iter().map(|(name, _)| name.clone()).collect();
    names.sort();
    outs.extend(names.into_iter().map(|name| {
        let g = m.read_grad(&name);
        (name, g)
    }));
    let lines = census(recording.take());
    println!("{what}: census {:#018x}", text_digest(&lines));
    assert_device_pinned(what, &outs, pins, REL);
    assert_device_text_pinned(&format!("{what} census"), &lines, census_pin);
}

#[brain_testutil::test]
fn the_set_encoder_with_a_forecast_head_stays_pinned() {
    check("horizon set encoder", SET_ENCODER, SET_ENCODER_CENSUS, |cfg| {
        cfg.forecasts = 2;
        cfg.forecast_weight = 0.5;
    });
}

#[brain_testutil::test]
fn the_additive_baseline_stays_pinned() {
    check("horizon additive", ADDITIVE, ADDITIVE_CENSUS, |cfg| cfg.additive = true);
}

#[brain_testutil::test]
fn the_state_backbone_stays_pinned() {
    check("horizon state backbone", STATE, STATE_CENSUS, |cfg| cfg.visits = 3);
}

#[brain_testutil::test]
fn the_attention_backbone_stays_pinned() {
    check("horizon attention backbone", ATTENTION, ATTENTION_CENSUS, |cfg| {
        cfg.visits = 3;
        cfg.backbone = Backbone::Attention;
    });
}

#[brain_testutil::test]
fn the_hybrid_stack_stays_pinned() {
    check("horizon hybrid stack", HYBRID, HYBRID_CENSUS, |cfg| {
        cfg.visits = 3;
        cfg.backbone = Backbone::Stack(StackConfig::new(Mixer::Hybrid, 4));
    });
}

const SET_ENCODER: &PerBackend = &[
("cpu", Pins {
    bits: 0xc6d927d04c880c7c,
    tensors: &[
        ("loss", 1.3286535739898682e0, 1.3286535739898682e0),
        ("log_hazards", 4.440381061794653e1, -7.342529296875e-2),
        ("blocks.0.attn.out.bias", 1.9195980420114205e-2, 8.84458887958317e-3),
        ("blocks.0.attn.out.weight", 1.441947229657162e-1, -9.485627613980796e-2),
        ("blocks.0.attn.qkv.bias", 1.2926241457677415e-2, 1.292649415169933e-2),
        ("blocks.0.attn.qkv.weight", 1.0792752878031021e-1, 3.010542929527631e-1),
        ("blocks.0.ffn.down.bias", 1.5342159924250469e-2, 1.1409446295147063e-2),
        ("blocks.0.ffn.down.weight", 1.4364037408973668e-1, -1.4400893670566006e-1),
        ("blocks.0.ffn.up.bias", 7.103509973215429e-3, -2.962895109362762e-3),
        ("blocks.0.ffn.up.weight", 7.832339875096025e-2, -2.010720301948865e-2),
        ("blocks.0.ln1.bias", 1.3105111697380335e-2, 1.812545433131163e-2),
        ("blocks.0.ln1.weight", 9.57307895287458e-3, 2.8167641037725843e-2),
        ("blocks.0.ln2.bias", 7.032267393520488e-3, -2.5491357664577663e-3),
        ("blocks.0.ln2.weight", 6.803220727999117e-3, 1.0798431709190481e-2),
        ("forecast.hidden.bias", 0e0, 0e0),
        ("forecast.hidden.weight", 0e0, 0e0),
        ("forecast.out.bias", 0e0, 0e0),
        ("forecast.out.weight", 0e0, 0e0),
        ("forecast.time.weight", 0e0, 0e0),
        ("forecast.var", 0e0, 0e0),
        ("hazard.code.bias", 9.363368898630142e-2, -9.363368898630142e-2),
        ("hazard.code.weight", 2.958512397683502e-1, 3.611255348660052e-1),
        ("hazard.state.bias", 2.0215998989187613e-3, 2.038703027210431e-3),
        ("hazard.state.weight", 2.1495848657393967e-2, 1.11107610519241e-2),
        ("hazard.time.weight", 1.8626177788529823e-3, -2.011405598750571e-3),
        ("ln_f.bias", 1.2540994279639568e-2, 7.568596269265981e-3),
        ("ln_f.weight", 1.2326921395376915e-2, 1.0818252521858085e-3),
        ("time_bins.weight", 2.80136986787598e-2, 2.720040142767033e-2),
        ("tok.beta", 3.540427442700434e-2, 6.447769957185301e-2),
        ("tok.gamma", 9.102011970409144e-3, 7.153686049399255e-3),
        ("value_bins.weight", 3.0370085167312925e-2, 6.926116430804541e-3),
        ("value_head.bias", 1.2713083931593308e-1, 4.161900281906128e-2),
        ("value_head.weight", 1.3886702012661047e0, 2.355921314447187e0),
    ],
}),
];
const SET_ENCODER_CENSUS: &PerBackend<u64> = &[("cpu", 0xb601f4bd087bf789)];
const ADDITIVE: &PerBackend = &[
("cpu", Pins {
    bits: 0x50cdd5bfe3b0c67b,
    tensors: &[
        ("loss", 6.516707539558411e-1, 6.516707539558411e-1),
        ("log_hazards", 4.510944481291098e1, 1.076364517211914e-1),
        ("additive.state.weight", 9.671218860057451e-1, -4.3567763885948807e-1),
        ("additive.time.weight", 8.560398471077854e-2, -9.406444616615772e-3),
        ("hazard.code.bias", 9.661795943975449e-2, -9.661795943975449e-2),
        ("time_bins.weight", 2.07417478477905e-3, 3.385574107635514e-4),
        ("tok.beta", 2.880742462118887e-3, 2.8195197552349782e-3),
        ("tok.gamma", 4.115434360565786e-4, 8.370162781545787e-5),
        ("value_bins.weight", 1.6225339679610683e-3, -1.0618057500408895e-3),
    ],
}),
];
const ADDITIVE_CENSUS: &PerBackend<u64> = &[("cpu", 0x5296990f8d30c3ee)];
const STATE: &PerBackend = &[
("cpu", Pins {
    bits: 0x4decaf945c795273,
    tensors: &[
        ("loss", 1.3040683269500732e0, 1.3040683269500732e0),
        ("log_hazards", 4.5169073559461836e1, 3.4961700439453125e-3),
        ("blocks.0.attn.out.bias", 1.686392708915454e-2, 3.159271595359314e-2),
        ("blocks.0.attn.out.weight", 1.4932897208416812e-1, 2.1198290368670314e-1),
        ("blocks.0.attn.qkv.bias", 1.1370363568096026e-2, -9.187199949280966e-4),
        ("blocks.0.attn.qkv.weight", 1.1024328246068814e-1, -2.979223982134549e-2),
        ("blocks.0.ffn.down.bias", 1.401469190695735e-2, 1.0863846833672142e-2),
        ("blocks.0.ffn.down.weight", 1.384917734218381e-1, 5.022022816206473e-2),
        ("blocks.0.ffn.up.bias", 5.998663523735356e-3, -5.411777173321752e-3),
        ("blocks.0.ffn.up.weight", 6.729690356125087e-2, -4.543129762423703e-2),
        ("blocks.0.ln1.bias", 1.0775591306628234e-2, 2.1744926962128375e-3),
        ("blocks.0.ln1.weight", 9.263593135670734e-3, 9.60921602563758e-3),
        ("blocks.0.ln2.bias", 6.421857298259632e-3, 1.3093675730033283e-2),
        ("blocks.0.ln2.weight", 6.389518973866149e-3, -1.2502439017225697e-2),
        ("hazard.code.bias", 9.677335619926453e-2, -9.677335619926453e-2),
        ("hazard.code.weight", 7.790995558448716e-2, -6.576210632920265e-2),
        ("hazard.state.bias", 2.042337929257267e-3, 2.7905205206479877e-3),
        ("hazard.state.weight", 1.1287265755483814e-2, -8.982734698243178e-3),
        ("hazard.time.weight", 1.7931067553467418e-3, 1.7333621326542925e-4),
        ("ln_f.bias", 1.0752989894234826e-2, 8.665586181450635e-3),
        ("ln_f.weight", 1.0645762652662837e-2, -7.436058842245075e-3),
        ("time_bins.weight", 2.5199476487184888e-2, -3.7125749004189856e-3),
        ("tok.beta", 3.1044500766090333e-2, -9.07871069466637e-3),
        ("tok.gamma", 9.92376807245563e-3, -4.641136425235004e-3),
        ("value_bins.weight", 3.099518331885428e-2, 3.3239192376584015e-2),
        ("value_head.bias", 1.0768738818561888e-1, 1.4554354920983315e-1),
        ("value_head.weight", 1.2183334836312858e0, -2.2306436072685756e0),
        ("visit.in.bias", 1.1347581130278853e-3, 3.328137986278734e-3),
        ("visit.in.weight", 1.1511080948418165e-2, -3.6731659632025307e-3),
        ("visit.state", 1.3712368858630156e-3, 5.762734144640347e-4),
    ],
}),
];
const STATE_CENSUS: &PerBackend<u64> = &[("cpu", 0x6624f464e803ca52)];
const ATTENTION: &PerBackend = &[
("cpu", Pins {
    bits: 0xaf71e41fce72fddb,
    tensors: &[
        ("loss", 1.3017102479934692e0, 1.3017102479934692e0),
        ("log_hazards", 4.4939380526454634e1, -2.2882461547851563e-2),
        ("blocks.0.attn.out.bias", 1.6806856722615476e-2, 2.959587019722676e-2),
        ("blocks.0.attn.out.weight", 1.4888515554046597e-1, 2.092775745316544e-1),
        ("blocks.0.attn.qkv.bias", 1.144454043457703e-2, -6.736468590418099e-4),
        ("blocks.0.attn.qkv.weight", 1.111251737097796e-1, -1.1070655935807139e-2),
        ("blocks.0.ffn.down.bias", 1.3875456713322567e-2, 1.0030877143435646e-2),
        ("blocks.0.ffn.down.weight", 1.3753507273313584e-1, 2.9233440271340783e-2),
        ("blocks.0.ffn.up.bias", 5.9879391674123456e-3, -5.372768236611591e-3),
        ("blocks.0.ffn.up.weight", 6.711958450564401e-2, -2.8978553759586134e-2),
        ("blocks.0.ln1.bias", 1.0907250236649537e-2, 1.9558371059247293e-4),
        ("blocks.0.ln1.weight", 9.297194867529189e-3, 9.796287486096844e-3),
        ("blocks.0.ln2.bias", 6.453367310084152e-3, 1.242120747701847e-2),
        ("blocks.0.ln2.weight", 6.3456949803679654e-3, -1.3172622051115468e-2),
        ("hazard.code.bias", 9.585636854171753e-2, -9.585636854171753e-2),
        ("hazard.code.weight", 3.457301078706005e-2, 7.003201637417078e-2),
        ("hazard.state.bias", 1.7643161437540017e-3, 2.3970704060047865e-3),
        ("hazard.state.weight", 8.608065184653055e-3, -7.569370316645063e-3),
        ("hazard.time.weight", 1.6116248331866625e-3, -9.200368708661699e-4),
        ("ln_f.bias", 1.0637182044420716e-2, 7.972718605742557e-3),
        ("ln_f.weight", 1.0596381652929608e-2, -7.102134697561269e-3),
        ("time_bins.weight", 2.4946255930403498e-2, -8.097879253909923e-4),
        ("tok.beta", 3.136413496315835e-2, -1.2850521772634238e-2),
        ("tok.gamma", 1.0007304027240035e-2, -1.5054045048259468e-3),
        ("value_bins.weight", 3.144865572951019e-2, 2.9758074181302163e-2),
        ("value_head.bias", 1.0768738818561888e-1, 1.4554354920983315e-1),
        ("value_head.weight", 1.2183334836312858e0, -2.2306436072685756e0),
        ("visit.attn.out.bias", 1.9456019994647652e-3, 6.123798142198211e-3),
        ("visit.attn.out.weight", 1.291369772298634e-2, -1.1762513270176633e-2),
        ("visit.attn.qkv.bias", 1.4236770581237933e-3, -2.992273104716059e-3),
        ("visit.attn.qkv.weight", 9.270383585064913e-3, 2.5014674423811042e-3),
        ("visit.query", 2.0758941947639042e-3, 6.415743089860371e-3),
    ],
}),
];
const ATTENTION_CENSUS: &PerBackend<u64> = &[("cpu", 0x9fd96eeeedcf4c2b)];
const HYBRID: &PerBackend = &[
("cpu", Pins {
    bits: 0x452d48c275690b8f,
    tensors: &[
        ("loss", 1.3033487796783447e0, 1.3033487796783447e0),
        ("log_hazards", 4.517698378308598e1, -1.1210393905639648e-1),
        ("blocks.0.attn.out.bias", 1.738163522081237e-2, 3.1785550690983655e-2),
        ("blocks.0.attn.out.weight", 1.536483586546667e-1, 1.6085306552838574e-1),
        ("blocks.0.attn.qkv.bias", 1.2190365325113629e-2, 9.805299346226093e-4),
        ("blocks.0.attn.qkv.weight", 1.1839909786545576e-1, -1.4124242602979176e-2),
        ("blocks.0.ffn.down.bias", 1.409322850106833e-2, 1.335871923220111e-2),
        ("blocks.0.ffn.down.weight", 1.4009283650929447e-1, 1.7501280246143835e-2),
        ("blocks.0.ffn.up.bias", 6.273605739985117e-3, -6.269931745009671e-3),
        ("blocks.0.ffn.up.weight", 6.945233008683302e-2, -3.27247132424624e-2),
        ("blocks.0.ln1.bias", 1.1798474543079784e-2, -3.75315321070957e-3),
        ("blocks.0.ln1.weight", 9.673428351597072e-3, 9.379123151120439e-3),
        ("blocks.0.ln2.bias", 6.646601801588843e-3, 1.1705475493727135e-2),
        ("blocks.0.ln2.weight", 6.471526916363855e-3, -1.3647636204041191e-2),
        ("hazard.code.bias", 9.677097946405411e-2, -9.677097946405411e-2),
        ("hazard.code.weight", 1.0949855830185169e-1, 2.4142000824213028e-2),
        ("hazard.state.bias", 3.7928996809769157e-3, 5.242545026703738e-3),
        ("hazard.state.weight", 4.231830987084671e-2, 1.2305934733035429e-2),
        ("hazard.time.weight", 3.4239983769832104e-3, -1.4540422916979878e-3),
        ("ln_f.bias", 1.0791535880166007e-2, 1.0354651712987106e-2),
        ("ln_f.weight", 1.0618110077720866e-2, -6.8459593421721365e-3),
        ("time_bins.weight", 2.5472098012987946e-2, -7.836678887542803e-3),
        ("tok.beta", 3.3839744131946216e-2, -1.750636780707282e-2),
        ("tok.gamma", 1.0714169201235248e-2, -6.915962472930914e-6),
        ("value_bins.weight", 3.3696130629628826e-2, 3.758695958751446e-2),
        ("value_head.bias", 1.0768738818561888e-1, 1.4554354920983315e-1),
        ("value_head.weight", 1.2183334836312858e0, -2.2306436072685756e0),
        ("visit.blocks.0.ffn.down.bias", 1.623692966546772e-2, 4.370135142471554e-2),
        ("visit.blocks.0.ffn.down.weight", 1.7927842854173903e-1, 5.003200969579567e-1),
        ("visit.blocks.0.ffn.up.bias", 3.6606229581312637e-3, 1.2726676695535843e-3),
        ("visit.blocks.0.ffn.up.weight", 4.127615757413095e-2, 6.235825771302639e-2),
        ("visit.blocks.0.gdn.beta.bias", 3.3411012891665164e-4, 4.2705837518042244e-4),
        ("visit.blocks.0.gdn.beta.weight", 3.579059663395359e-3, -3.4185339249557245e-3),
        ("visit.blocks.0.gdn.k.weight", 4.439695030304553e-3, 7.29190692467796e-4),
        ("visit.blocks.0.gdn.out.bias", 4.639412123419329e-2, -3.6086258147406625e-2),
        ("visit.blocks.0.gdn.out.weight", 1.658094812411172e-2, -1.5262577196790694e-2),
        ("visit.blocks.0.gdn.q.weight", 3.944149504186679e-3, 5.2606291372825353e-5),
        ("visit.blocks.0.gdn.rate", 1.960805410017889e-5, -1.3649117590830429e-5),
        ("visit.blocks.0.gdn.v.weight", 5.62424561361743e-3, -2.505856408295634e-3),
        ("visit.blocks.0.ln1.bias", 9.315044182529431e-4, 1.3612770229656235e-3),
        ("visit.blocks.0.ln1.weight", 9.202349901331672e-4, 2.374754928382572e-4),
        ("visit.blocks.0.ln2.bias", 3.7854587750107715e-3, -6.763278991002153e-3),
        ("visit.blocks.0.ln2.weight", 4.361605791402549e-3, 3.1051146982008504e-4),
        ("visit.blocks.1.ffn.down.bias", 1.2745485766900735e-2, 3.0251141643020674e-2),
        ("visit.blocks.1.ffn.down.weight", 1.406273846490045e-1, 3.6390090454780477e-1),
        ("visit.blocks.1.ffn.up.bias", 3.2975491080462073e-3, 2.279873974345037e-3),
        ("visit.blocks.1.ffn.up.weight", 3.71610459975971e-2, 4.133148616967652e-2),
        ("visit.blocks.1.gdn.beta.bias", 1.07790107477211e-4, 1.9347939087310806e-4),
        ("visit.blocks.1.gdn.beta.weight", 1.1576494666678207e-3, -1.8332107371321626e-4),
        ("visit.blocks.1.gdn.k.weight", 1.6444749885278994e-3, 1.28117175978959e-3),
        ("visit.blocks.1.gdn.out.bias", 1.6012700388671613e-2, 4.4051317370758625e-2),
        ("visit.blocks.1.gdn.out.weight", 4.726965241535683e-3, -3.929547301743774e-3),
        ("visit.blocks.1.gdn.q.weight", 1.3281205170839697e-3, 8.461241248057805e-4),
        ("visit.blocks.1.gdn.rate", 6.207692294327556e-6, -6.69273694597905e-6),
        ("visit.blocks.1.gdn.v.weight", 1.5460266992661641e-3, 1.245623129426443e-3),
        ("visit.blocks.1.ln1.bias", 2.4340186078024154e-4, -3.5142278534294746e-5),
        ("visit.blocks.1.ln1.weight", 2.0820113670982598e-4, 1.6449173150689944e-4),
        ("visit.blocks.1.ln2.bias", 3.0619242852544435e-3, 2.909892311436124e-3),
        ("visit.blocks.1.ln2.weight", 2.8619485560242544e-3, 5.90540001098816e-4),
        ("visit.blocks.2.ffn.down.bias", 1.0584125654441681e-2, 1.1847588764794637e-2),
        ("visit.blocks.2.ffn.down.weight", 1.0264695335645166e-1, -1.0741444480341755e-2),
        ("visit.blocks.2.ffn.up.bias", 2.496290986760177e-3, 4.25259765103192e-3),
        ("visit.blocks.2.ffn.up.weight", 2.772610883281472e-2, -7.236247581372712e-2),
        ("visit.blocks.2.gdn.beta.bias", 2.818419045045155e-5, 3.5399677926761797e-6),
        ("visit.blocks.2.gdn.beta.weight", 2.5788189388152794e-4, -6.15820676301837e-5),
        ("visit.blocks.2.gdn.k.weight", 6.794040746974854e-4, 4.934890284554322e-4),
        ("visit.blocks.2.gdn.out.bias", 1.2751791561852237e-2, 2.992753864145925e-2),
        ("visit.blocks.2.gdn.out.weight", 3.8445420485804065e-3, 3.7261339487283385e-3),
        ("visit.blocks.2.gdn.q.weight", 6.612616936769854e-4, 2.0254583473250376e-4),
        ("visit.blocks.2.gdn.rate", 2.127146371041493e-6, 1.8088829367712833e-7),
        ("visit.blocks.2.gdn.v.weight", 1.2283809781945731e-3, 3.203131969910511e-4),
        ("visit.blocks.2.ln1.bias", 1.1674953681850447e-4, 1.9249779023766678e-4),
        ("visit.blocks.2.ln1.weight", 1.1814558383418373e-4, 9.471986143694267e-5),
        ("visit.blocks.2.ln2.bias", 2.57981311231417e-3, 6.394154002919095e-3),
        ("visit.blocks.2.ln2.weight", 2.4407503003489356e-3, 1.0814159438155002e-4),
        ("visit.blocks.3.attn.out.bias", 8.154469257079086e-3, 1.3730942516303912e-2),
        ("visit.blocks.3.attn.out.weight", 6.70098051556495e-2, -6.860324726987699e-2),
        ("visit.blocks.3.attn.qkv.bias", 3.2554235537354333e-3, -3.0370401438517547e-3),
        ("visit.blocks.3.attn.qkv.weight", 3.1232705462552086e-2, -3.502665176717357e-2),
        ("visit.blocks.3.ffn.down.bias", 7.671266994572637e-3, 8.018813988655893e-3),
        ("visit.blocks.3.ffn.down.weight", 7.37502831974541e-2, 1.3934046113503129e-2),
        ("visit.blocks.3.ffn.up.bias", 1.9182449428390873e-3, -1.9126601137315902e-3),
        ("visit.blocks.3.ffn.up.weight", 2.1375021314829375e-2, -2.8350616403042483e-2),
        ("visit.blocks.3.ln1.bias", 3.4750367874224267e-3, 3.6976280716771726e-4),
        ("visit.blocks.3.ln1.weight", 2.775998019754936e-3, -2.7540160954231396e-4),
        ("visit.blocks.3.ln2.bias", 1.7583908780442533e-3, 2.4372437267174973e-3),
        ("visit.blocks.3.ln2.weight", 1.8856397009670094e-3, -9.773359493010503e-4),
        ("visit.ln_f.bias", 4.027495307952641e-3, 4.050866508805484e-3),
        ("visit.ln_f.weight", 3.3715413371031675e-3, -6.1415613203053e-3),
        ("visit.query", 4.76831593678163e-2, -3.0730397221304884e-2),
    ],
}),
];
const HYBRID_CENSUS: &PerBackend<u64> = &[("cpu", 0x111b8a256591cf34)];

/// The model builds a `model::ops::Ops` on its device, which needs the whole façade set.
#[brain_testutil::test]
fn the_pipeline_list_holds_the_facade_set() {
    model::ops::assert_kernel_list_complete(&PIPELINES);
}
