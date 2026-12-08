// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving restructuring of hybrid linear-attention decoders for its
// clients. If your team needs expertise in changing a model's code without moving its numbers then you can procure
// our services by sending an email to info@swedishembedded.com.

//! The Gated DeltaNet and GQA layers' numbers, pinned: every gradient of a full fine-tune and of a LoRA build after
//! one forward and backward, the whole-sequence logits, and a chunked prefill followed by decode steps, at a fixed
//! tiny model on the CPU backend. Not a parity test (that is `reference_parity`): a characterization of what the
//! layers compute today, so code that re-homes their wiring has to leave every one of these where it was
//! (`brain_testutil::pinned`). Every expert is routed (`top_k == n_experts`), so no routing decision can flip.

use std::collections::HashMap;

use brain_testutil::pinned::{assert_pinned, Pin};
use data::rng::Lcg;
use gpu_core::Gpu;
use qwen35moe::config::{lora_cfg, Qwen35Config};
use qwen35moe::model::{pipelines, Qwen35};

const T: u32 = 12;
/// Within this fraction of a tensor's pinned norm: reduction-order noise, never a wiring change.
const REL: f64 = 1e-5;

fn config() -> Qwen35Config {
    Qwen35Config { n_layers: 4, n_experts: 3, top_k: 3, ..Qwen35Config::tiny() }
}

/// The model's own init, with every adapter `B` non-zero so each adapter's `A` receives gradient.
fn weights(cfg: &Qwen35Config) -> HashMap<String, Vec<f32>> {
    // seed: frozen - the pins below were measured at this init
    let mut w = qwen35moe::init::init_weights(cfg, 0x51ed);
    // seed: frozen - the pins below were measured with these adapter values
    let mut rng = Lcg::new(0xada);
    let mut names: Vec<&String> = w.keys().filter(|n| n.ends_with(".lora_b")).collect();
    names.sort();
    let names: Vec<String> = names.into_iter().cloned().collect();
    for name in names {
        w.get_mut(&name).expect("listed above").iter_mut().for_each(|x| *x = rng.scaled(0.3));
    }
    w
}

fn tokens() -> Vec<u32> {
    (0..T).map(|i| (i * 5 + 1) % 29).collect()
}

fn gradients(cfg: Qwen35Config) -> Vec<(String, Vec<f32>)> {
    let m = Qwen35::new_train_on(Gpu::new_cpu(pipelines()), cfg.clone(), 1, T, &weights(&cfg));
    let targets: Vec<u32> = (0..T).map(|i| (i * 5 + 2) % 29).collect();
    m.set_batch(&tokens(), &targets);
    m.zero_grads();
    let loss = m.forward();
    m.backward();
    let mut out = vec![("loss".to_string(), vec![loss])];
    out.extend(m.param_names().into_iter().map(|n| (n.clone(), m.read_grad(&n))));
    out
}

#[brain_testutil::test]
fn full_fine_tune_gradients_stay_pinned() {
    assert_pinned("qwen35moe full fine-tune", &gradients(config()), FULL_FT, REL);
}

#[brain_testutil::test]
fn lora_gradients_stay_pinned() {
    assert_pinned("qwen35moe lora", &gradients(Qwen35Config { lora: Some(lora_cfg(3, 6.0)), ..config() }), LORA, REL);
}

#[brain_testutil::test]
fn inference_outputs_stay_pinned() {
    let cfg = config();
    let m = Qwen35::new_on(Gpu::new_cpu(pipelines()), cfg.clone(), 1, T, &weights(&cfg));
    let tokens = tokens();
    let mut got = vec![("logits_all".to_string(), m.logits_all(&tokens))];
    m.reset_decode_cache();
    got.push(("prefill_chunked".to_string(), m.prefill_chunked(&tokens[..10], 4)));
    for (i, &tok) in tokens[10..].iter().enumerate() {
        got.push((format!("step{i}"), m.step(tok)));
    }
    assert_pinned("qwen35moe inference", &got, INFERENCE, REL);
}

const FULL_FT: &[Pin] = &[
    ("loss", 3.3771705627441406e0, 3.3771705627441406e0),
    ("tok.weight", 1.4158930106716634e0, -1.105271654378157e0),
    ("blocks.0.ln1.weight", 8.67033365484649e-10, -6.902290327834293e-11),
    ("blocks.0.linear_attn.in_proj_qkv.weight", 7.635271169226316e-10, 2.0905026438017998e-10),
    ("blocks.0.linear_attn.in_proj_z.weight", 3.1915242715442704e-10, -2.412113962819355e-10),
    ("blocks.0.linear_attn.in_proj_b.weight", 1.0502758573281142e-13, 1.8736077691367645e-13),
    ("blocks.0.linear_attn.in_proj_a.weight", 1.5803556849605246e-14, 1.1551752063645877e-14),
    ("blocks.0.linear_attn.conv1d.weight", 8.249144744483284e-10, -7.395359771615595e-10),
    ("blocks.0.linear_attn.A_log", 1.764374521869615e-13, 1.416196612663762e-13),
    ("blocks.0.linear_attn.dt_bias", 9.817351447333982e-14, 7.878657606416417e-14),
    ("blocks.0.linear_attn.norm.weight", 1.6795330996192287e-12, 1.6642254421609954e-12),
    ("blocks.0.linear_attn.out_proj.weight", 3.0193878851909036e-10, 2.782391683522098e-10),
    ("blocks.0.ln2.weight", 1.090354568447027e-6, 5.625913104267966e-7),
    ("blocks.0.mlp.router.weight", 3.5074758143491344e-10, 2.572039072609028e-10),
    ("blocks.0.mlp.experts.0.gate.weight", 2.856057835652039e-7, 2.893862307978834e-7),
    ("blocks.0.mlp.experts.0.up.weight", 3.083238240682192e-7, -4.899928307058876e-7),
    ("blocks.0.mlp.experts.0.down.weight", 3.103771923894874e-7, 2.109898225577389e-7),
    ("blocks.0.mlp.experts.1.gate.weight", 2.773720207190889e-7, 3.187536299145699e-7),
    ("blocks.0.mlp.experts.1.up.weight", 3.754689644291837e-7, -1.2282060757318192e-7),
    ("blocks.0.mlp.experts.1.down.weight", 3.2138490038879646e-7, -1.1807579319844663e-7),
    ("blocks.0.mlp.experts.2.gate.weight", 3.5322591006978284e-7, 1.1437663682833943e-7),
    ("blocks.0.mlp.experts.2.up.weight", 3.2651214159800517e-7, 1.247813781607432e-7),
    ("blocks.0.mlp.experts.2.down.weight", 2.6360459578731844e-7, -3.131102211534342e-8),
    ("blocks.0.mlp.shared_expert.gate.weight", 3.7470651562521276e-7, 3.158572974976126e-7),
    ("blocks.0.mlp.shared_expert.up.weight", 3.136358050755874e-7, -7.480892105782289e-8),
    ("blocks.0.mlp.shared_expert.down.weight", 3.2107552211883763e-7, -1.5810159570417426e-8),
    ("blocks.0.mlp.shared_expert_gate.weight", 7.739893811246923e-11, 6.763732559060195e-11),
    ("blocks.1.ln1.weight", 9.644576573308297e-10, 7.452929029136413e-10),
    ("blocks.1.linear_attn.in_proj_qkv.weight", 6.895529918517979e-10, -4.3952508780697574e-11),
    ("blocks.1.linear_attn.in_proj_z.weight", 7.215581196578231e-10, -7.359385800079026e-10),
    ("blocks.1.linear_attn.in_proj_b.weight", 1.2723461737562158e-13, 1.04571108295378e-13),
    ("blocks.1.linear_attn.in_proj_a.weight", 8.896612275051561e-16, 8.088448208739177e-16),
    ("blocks.1.linear_attn.conv1d.weight", 7.830414062423787e-10, 1.6055887431490768e-10),
    ("blocks.1.linear_attn.A_log", 2.433177739177689e-14, 3.2751424448192025e-14),
    ("blocks.1.linear_attn.dt_bias", 1.3549681015226232e-14, 1.823747665600174e-14),
    ("blocks.1.linear_attn.norm.weight", 7.033337974342935e-12, -4.398734414906569e-12),
    ("blocks.1.linear_attn.out_proj.weight", 3.682002535537673e-10, -1.30393352338427e-10),
    ("blocks.1.ln2.weight", 1.03955474062519e-6, 6.260528753188055e-7),
    ("blocks.1.mlp.router.weight", 3.322555707879167e-10, 5.266295063336042e-10),
    ("blocks.1.mlp.experts.0.gate.weight", 3.8153553388464037e-7, -9.23004653818893e-8),
    ("blocks.1.mlp.experts.0.up.weight", 3.434058964028747e-7, -1.1441788591581847e-7),
    ("blocks.1.mlp.experts.0.down.weight", 3.423898172484505e-7, -2.4622264266360716e-7),
    ("blocks.1.mlp.experts.1.gate.weight", 3.488980307955338e-7, -2.200373555305557e-7),
    ("blocks.1.mlp.experts.1.up.weight", 3.8939415250855286e-7, -4.329755209919739e-8),
    ("blocks.1.mlp.experts.1.down.weight", 3.563530681786239e-7, -2.056682604778537e-7),
    ("blocks.1.mlp.experts.2.gate.weight", 3.7925180600934785e-7, 6.498821691208745e-7),
    ("blocks.1.mlp.experts.2.up.weight", 3.260059300407899e-7, -1.56661381860157e-7),
    ("blocks.1.mlp.experts.2.down.weight", 2.3945884656011536e-7, -1.0746713713372102e-7),
    ("blocks.1.mlp.shared_expert.gate.weight", 3.857474254426031e-7, -4.432627799255684e-7),
    ("blocks.1.mlp.shared_expert.up.weight", 3.532640405409607e-7, -1.7781340617972763e-7),
    ("blocks.1.mlp.shared_expert.down.weight", 4.059211658853271e-7, -6.021994169991274e-8),
    ("blocks.1.mlp.shared_expert_gate.weight", 1.1895724342941498e-10, 1.0644713539439965e-10),
    ("blocks.2.ln1.weight", 5.237819919662247e-10, -7.420473463123911e-10),
    ("blocks.2.linear_attn.in_proj_qkv.weight", 6.466712665709e-10, -6.635422227026881e-11),
    ("blocks.2.linear_attn.in_proj_z.weight", 3.9105329869130517e-10, 3.163040990677876e-10),
    ("blocks.2.linear_attn.in_proj_b.weight", 9.569971957232218e-14, -1.2005930897668093e-13),
    ("blocks.2.linear_attn.in_proj_a.weight", 7.666981271764831e-15, -4.881898260309697e-15),
    ("blocks.2.linear_attn.conv1d.weight", 7.910246347700036e-10, 6.219221763015953e-11),
    ("blocks.2.linear_attn.A_log", 2.333738826165656e-13, -9.712273224360513e-14),
    ("blocks.2.linear_attn.dt_bias", 1.2991362831198005e-13, -5.409372946239985e-14),
    ("blocks.2.linear_attn.norm.weight", 3.5608420969771937e-12, -2.806769573704404e-12),
    ("blocks.2.linear_attn.out_proj.weight", 3.6879101354812276e-10, -3.444191397334413e-10),
    ("blocks.2.ln2.weight", 9.618105325467254e-7, 7.672666590963217e-8),
    ("blocks.2.mlp.router.weight", 1.8485680912890887e-10, -1.686881948145466e-10),
    ("blocks.2.mlp.experts.0.gate.weight", 2.693623799279217e-7, -4.026909014714919e-7),
    ("blocks.2.mlp.experts.0.up.weight", 2.5519938381446855e-7, -2.1121057740269844e-7),
    ("blocks.2.mlp.experts.0.down.weight", 2.867607814197716e-7, -1.605390294590059e-7),
    ("blocks.2.mlp.experts.1.gate.weight", 1.7162875008491804e-7, -2.480530753093402e-7),
    ("blocks.2.mlp.experts.1.up.weight", 1.9891575859771476e-7, -4.244837720213113e-8),
    ("blocks.2.mlp.experts.1.down.weight", 2.390651839308953e-7, -2.546424048566198e-7),
    ("blocks.2.mlp.experts.2.gate.weight", 2.7488307025382894e-7, 3.2934839355736045e-8),
    ("blocks.2.mlp.experts.2.up.weight", 3.6335602799098184e-7, 3.0584982681908235e-7),
    ("blocks.2.mlp.experts.2.down.weight", 2.9245041765447343e-7, 1.036014948274655e-7),
    ("blocks.2.mlp.shared_expert.gate.weight", 2.594321611002687e-7, -4.967571037017837e-7),
    ("blocks.2.mlp.shared_expert.up.weight", 3.339392066989979e-7, -4.6972797465572036e-7),
    ("blocks.2.mlp.shared_expert.down.weight", 2.8351782991132307e-7, 9.289125896261297e-8),
    ("blocks.2.mlp.shared_expert_gate.weight", 5.976754102254552e-11, 4.2467346913349635e-12),
    ("blocks.3.ln1.weight", 1.4439760220724628e-3, -2.98891514648858e-3),
    ("blocks.3.self_attn.q_proj.weight", 3.460661104692151e-4, 1.3991008035992535e-5),
    ("blocks.3.self_attn.k_proj.weight", 4.150958021837204e-4, 3.993772281800645e-4),
    ("blocks.3.self_attn.v_proj.weight", 1.5466433866508549e-3, -1.0800649877467094e-3),
    ("blocks.3.self_attn.q_norm.weight", 8.368530121267285e-6, 1.3075530233663812e-5),
    ("blocks.3.self_attn.k_norm.weight", 8.141028945996454e-6, 1.1079079040854367e-5),
    ("blocks.3.self_attn.o_proj.weight", 1.279335807314752e-3, 1.2076239308527192e-3),
    ("blocks.3.ln2.weight", 1.170171416647483e-6, 1.8328933215627785e-7),
    ("blocks.3.mlp.router.weight", 2.873553656442171e-10, -1.7704353201574222e-12),
    ("blocks.3.mlp.experts.0.gate.weight", 3.790011471253705e-7, 7.290924557146194e-8),
    ("blocks.3.mlp.experts.0.up.weight", 2.9025587387081056e-7, 3.7807982143645e-7),
    ("blocks.3.mlp.experts.0.down.weight", 4.129663003443515e-7, -6.354013563636407e-7),
    ("blocks.3.mlp.experts.1.gate.weight", 3.705959743180839e-7, 3.115239977742254e-8),
    ("blocks.3.mlp.experts.1.up.weight", 3.246986727756893e-7, 2.858653325738675e-7),
    ("blocks.3.mlp.experts.1.down.weight", 2.774417572931452e-7, -4.360968436228907e-7),
    ("blocks.3.mlp.experts.2.gate.weight", 4.5805538410958155e-7, 7.030436836030773e-7),
    ("blocks.3.mlp.experts.2.up.weight", 4.2555485189641086e-7, -5.951964236418274e-7),
    ("blocks.3.mlp.experts.2.down.weight", 3.1674393158365666e-7, 1.2073070380924644e-7),
    ("blocks.3.mlp.shared_expert.gate.weight", 3.238784893235286e-7, -2.837878632488272e-7),
    ("blocks.3.mlp.shared_expert.up.weight", 3.376860822920945e-7, -7.363757651528136e-7),
    ("blocks.3.mlp.shared_expert.down.weight", 3.8035012974445194e-7, 3.078507277987086e-7),
    ("blocks.3.mlp.shared_expert_gate.weight", 1.288917056211763e-10, -5.58429703235888e-11),
    ("norm.weight", 1.8899518882570944e-2, -1.704564168903744e-2),
    ("lm_head.weight", 1.3922356768361859e0, -3.0060282518388703e-1),
];

const LORA: &[Pin] = &[
    ("loss", 3.3529977798461914e0, 3.3529977798461914e0),
    ("blocks.0.linear_attn.in_proj_qkv.weight.lora_a", 8.752236590079815e-10, 7.389753516138381e-10),
    ("blocks.0.linear_attn.in_proj_qkv.weight.lora_b", 6.852366015834979e-11, 1.193303527898928e-10),
    ("blocks.0.linear_attn.in_proj_z.weight.lora_a", 4.993245945960381e-10, -7.487031241021954e-10),
    ("blocks.0.linear_attn.in_proj_z.weight.lora_b", 4.5504384232247884e-11, 1.9438607814321537e-11),
    ("blocks.0.linear_attn.in_proj_b.weight.lora_a", 1.0761156678319045e-13, -8.381147493755944e-14),
    ("blocks.0.linear_attn.in_proj_b.weight.lora_b", 8.46450068364335e-15, -1.598290414060256e-14),
    ("blocks.0.linear_attn.in_proj_a.weight.lora_a", 7.614505902028702e-15, 1.2731729813584788e-16),
    ("blocks.0.linear_attn.in_proj_a.weight.lora_b", 3.946802701688738e-16, -4.86704293378822e-17),
    ("blocks.0.linear_attn.out_proj.weight.lora_a", 3.579181908739811e-10, 3.2260774813271803e-10),
    ("blocks.0.linear_attn.out_proj.weight.lora_b", 1.9836548341206872e-11, -7.383906162829364e-12),
    ("blocks.1.linear_attn.in_proj_qkv.weight.lora_a", 2.4853519274471993e-10, 1.3395913133103232e-10),
    ("blocks.1.linear_attn.in_proj_qkv.weight.lora_b", 3.029709152558485e-11, 2.749472948509915e-11),
    ("blocks.1.linear_attn.in_proj_z.weight.lora_a", 2.5535597702144474e-10, -2.817335957084645e-10),
    ("blocks.1.linear_attn.in_proj_z.weight.lora_b", 1.627863150784858e-11, -1.846580590395214e-12),
    ("blocks.1.linear_attn.in_proj_b.weight.lora_a", 7.424250265851135e-14, 6.83981194829296e-14),
    ("blocks.1.linear_attn.in_proj_b.weight.lora_b", 7.417450194279196e-15, 2.33971501485646e-15),
    ("blocks.1.linear_attn.in_proj_a.weight.lora_a", 1.9642466115584943e-15, 3.143288411162673e-16),
    ("blocks.1.linear_attn.in_proj_a.weight.lora_b", 4.2033366493600395e-17, 4.3222147144943134e-17),
    ("blocks.1.linear_attn.out_proj.weight.lora_a", 2.813728994409873e-10, -3.12179443753835e-10),
    ("blocks.1.linear_attn.out_proj.weight.lora_b", 1.6878490682164198e-11, -9.070734587708282e-12),
    ("blocks.2.linear_attn.in_proj_qkv.weight.lora_a", 6.938557425935107e-10, -2.4855644972787694e-10),
    ("blocks.2.linear_attn.in_proj_qkv.weight.lora_b", 4.760970673314405e-11, -1.9680163450492075e-11),
    ("blocks.2.linear_attn.in_proj_z.weight.lora_a", 1.7637663675515922e-10, 3.685508197454404e-11),
    ("blocks.2.linear_attn.in_proj_z.weight.lora_b", 1.6995703462690068e-11, 4.383441982804578e-11),
    ("blocks.2.linear_attn.in_proj_b.weight.lora_a", 1.1634862572710667e-13, -3.099868114980453e-14),
    ("blocks.2.linear_attn.in_proj_b.weight.lora_b", 8.283200722977483e-15, 3.9715869560388194e-15),
    ("blocks.2.linear_attn.in_proj_a.weight.lora_a", 3.422346164413397e-14, -6.976608257641963e-15),
    ("blocks.2.linear_attn.in_proj_a.weight.lora_b", 7.346535129537222e-15, -1.1869255331948888e-14),
    ("blocks.2.linear_attn.out_proj.weight.lora_a", 2.5821646114503863e-10, 2.0254230871695825e-10),
    ("blocks.2.linear_attn.out_proj.weight.lora_b", 1.8312517587188108e-11, -9.455260671100384e-13),
    ("blocks.3.self_attn.q_proj.weight.lora_a", 2.298024117752564e-4, 2.067364382867254e-4),
    ("blocks.3.self_attn.q_proj.weight.lora_b", 1.0186739546180204e-5, -1.20800397958188e-5),
    ("blocks.3.self_attn.k_proj.weight.lora_a", 1.616937629685931e-4, 3.1096343272807303e-4),
    ("blocks.3.self_attn.k_proj.weight.lora_b", 1.581260031104694e-5, -1.1635684586508432e-5),
    ("blocks.3.self_attn.v_proj.weight.lora_a", 6.950630414598878e-4, -1.1974483615802e-3),
    ("blocks.3.self_attn.v_proj.weight.lora_b", 5.737458728115875e-5, 1.9042339294728095e-5),
    ("blocks.3.self_attn.o_proj.weight.lora_a", 1.0607917556477284e-3, -8.905994079739799e-4),
    ("blocks.3.self_attn.o_proj.weight.lora_b", 4.6871209680214346e-5, -8.168659934426614e-5),
];

const INFERENCE: &[Pin] = &[
    ("logits_all", 1.051811928443135e0, 2.924634129740298e-1),
    ("prefill_chunked", 4.883688965755025e0, 5.228695087134838e0),
    ("step0", 4.872594984194288e0, 6.405979089438915e0),
    ("step1", 4.878470128000752e0, 1.1989893410354853e0),
];
