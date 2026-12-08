// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving restructuring of hybrid linear-attention decoders for its
// clients. If your team needs expertise in changing a model's code without moving its numbers then you can procure
// our services by sending an email to info@swedishembedded.com.

//! The Gated DeltaNet and GQA layers' numbers, pinned: every gradient after one forward and backward of a full
//! fine-tune with the multi-token-prediction head, of one whose Gated DeltaNet layers train in segments, of a LoRA
//! build and of the layer-streamed LoRA trainer, the whole-sequence logits, and a chunked prefill followed by decode
//! steps, at a fixed tiny model on the CPU backend. Not a parity test (that is `golden_parity`): a characterization
//! of what the layers compute today, so code that re-homes their wiring has to leave every one of these where it was
//! (`brain_testutil::pinned`).

use std::collections::HashMap;

use brain_testutil::pinned::{assert_pinned, Pin};
use data::rng::Lcg;
use gpu_core::Gpu;
use qwen35::config::{lora_cfg, Qwen35Config};
use qwen35::model::{pipelines, Qwen35, TrainOpts};
use qwen35::stream_train::StreamTrainer;

const T: u32 = 12;
/// Within this fraction of a tensor's pinned norm: reduction-order noise, never a wiring change.
const REL: f64 = 1e-5;

fn lora_config() -> Qwen35Config {
    Qwen35Config { lora: Some(lora_cfg(3, 6.0)), ..Qwen35Config::tiny() }
}

/// The model's own init, with every adapter `B` non-zero so each adapter's `A` receives gradient.
fn weights(cfg: &Qwen35Config) -> HashMap<String, Vec<f32>> {
    // seed: frozen - the pins below were measured at this init
    let mut w = qwen35::init::init_weights(cfg, 0x51ed);
    // seed: frozen - the pins below were measured with these adapter values
    let mut rng = Lcg::new(0xada);
    let mut names: Vec<String> = w.keys().filter(|n| n.ends_with(".lora_b")).cloned().collect();
    names.sort();
    for name in names {
        w.get_mut(&name).expect("listed above").iter_mut().for_each(|x| *x = rng.scaled(0.3));
    }
    w
}

fn tokens() -> Vec<u32> {
    (0..T).map(|i| (i * 5 + 1) % 29).collect()
}

fn targets() -> Vec<u32> {
    (0..T).map(|i| (i * 5 + 2) % 29).collect()
}

fn gradients(cfg: Qwen35Config, opts: &TrainOpts) -> Vec<(String, Vec<f32>)> {
    let m = Qwen35::new_train_opts_on(Gpu::new_cpu(pipelines()), cfg.clone(), 1, T, &weights(&cfg), opts);
    m.set_batch(&tokens(), &targets());
    m.zero_grads();
    let loss = m.forward();
    m.backward();
    let mut out = vec![("loss".to_string(), vec![loss])];
    out.extend(m.param_names().into_iter().map(|n| (n.clone(), m.read_grad(&n))));
    out
}

#[brain_testutil::test]
fn full_fine_tune_gradients_stay_pinned() {
    let cfg = Qwen35Config { mtp: true, ..Qwen35Config::tiny() };
    assert_pinned("qwen35 full fine-tune", &gradients(cfg, &TrainOpts::default()), FULL_FT, REL);
}

#[brain_testutil::test]
fn segmented_gdn_gradients_stay_pinned() {
    let opts = TrainOpts { gdn_segment_tokens: Some(4), ..TrainOpts::default() };
    assert_pinned("qwen35 segmented", &gradients(Qwen35Config::tiny(), &opts), SEGMENTED, REL);
}

#[brain_testutil::test]
fn lora_gradients_stay_pinned() {
    assert_pinned("qwen35 lora", &gradients(lora_config(), &TrainOpts::default()), LORA, REL);
}

#[brain_testutil::test]
fn streamed_lora_gradients_stay_pinned() {
    let cfg = lora_config();
    let init = weights(&cfg);
    let trainer = StreamTrainer::new_synthetic(Gpu::new_cpu(pipelines()), &cfg, T, 2, &init);
    let x0 = StreamTrainer::embed_synthetic(&init, &tokens(), cfg.d_model as usize);
    let loader = trainer.synthetic_loader(&cfg, &init);
    trainer.lora.zero_grads(&trainer.gpu);
    let loss = trainer.forward_backward(&cfg, &loader, &x0, &targets());
    let mut got = vec![("loss".to_string(), vec![loss])];
    let names = cfg.param_list().into_iter().map(|(n, _)| n).filter(|n| model::adapter::device::is_adapter_param(n));
    got.extend(names.map(|n| {
        let g = trainer.lora.ps.read_grad(&trainer.gpu, &n);
        (n, g)
    }));
    assert_pinned("qwen35 streamed lora", &got, STREAMED_LORA, REL);
}

#[brain_testutil::test]
fn inference_outputs_stay_pinned() {
    let cfg = Qwen35Config::tiny();
    let m = Qwen35::new_on(Gpu::new_cpu(pipelines()), cfg.clone(), 1, T, &weights(&cfg));
    let tokens = tokens();
    let mut got = vec![("logits_all".to_string(), m.logits_all(&tokens))];
    m.reset_decode_cache();
    got.push(("prefill_chunked".to_string(), m.prefill_chunked(&tokens[..10], 4)));
    for (i, &tok) in tokens[10..].iter().enumerate() {
        got.push((format!("step{i}"), m.step(tok)));
    }
    assert_pinned("qwen35 inference", &got, INFERENCE, REL);
}

const FULL_FT: &[Pin] = &[
    ("loss", 6.208204746246338e0, 6.208204746246338e0),
    ("tok.weight", 3.3704000758779533e0, -5.893760251812637e0),
    ("blocks.0.ln1.weight", 6.561236042127303e-8, 6.241824618280489e-8),
    ("blocks.0.linear_attn.in_proj_qkv.weight", 6.437899009736101e-8, 2.2854936664515593e-8),
    ("blocks.0.linear_attn.in_proj_z.weight", 2.9479610713056963e-8, -1.36128027331873e-9),
    ("blocks.0.linear_attn.in_proj_b.weight", 1.9841225392561704e-11, -7.614172044076517e-12),
    ("blocks.0.linear_attn.in_proj_a.weight", 4.9616423683894605e-12, -2.465849604529156e-12),
    ("blocks.0.linear_attn.conv1d.weight", 6.54606619969038e-8, 7.997216350643169e-8),
    ("blocks.0.linear_attn.A_log", 1.4725372621208014e-11, -1.0868330054860727e-11),
    ("blocks.0.linear_attn.dt_bias", 8.19642010599977e-12, -6.04663083793559e-12),
    ("blocks.0.linear_attn.norm.weight", 3.5420496010106306e-10, -1.1199175137602269e-10),
    ("blocks.0.linear_attn.out_proj.weight", 3.090355130867903e-8, 1.2221280458663865e-8),
    ("blocks.0.ln2.weight", 3.7498342696855376e-5, 2.93039480041557e-5),
    ("blocks.0.mlp.gate.weight", 2.5706305501794985e-5, -6.978131840123386e-7),
    ("blocks.0.mlp.up.weight", 2.500587505845492e-5, 1.8226844484197507e-5),
    ("blocks.0.mlp.down.weight", 2.6870132455866955e-5, 3.311653859977559e-5),
    ("blocks.1.ln1.weight", 8.06535174855771e-8, 6.000457211663424e-8),
    ("blocks.1.linear_attn.in_proj_qkv.weight", 7.672150001196808e-8, -6.762231211664791e-8),
    ("blocks.1.linear_attn.in_proj_z.weight", 2.8839929770087474e-8, 1.3807629117711551e-8),
    ("blocks.1.linear_attn.in_proj_b.weight", 2.5512845822717057e-11, -2.5630469729331478e-11),
    ("blocks.1.linear_attn.in_proj_a.weight", 5.445351616492523e-12, 8.19378392705214e-12),
    ("blocks.1.linear_attn.conv1d.weight", 6.792308210090312e-8, 7.233323042962758e-9),
    ("blocks.1.linear_attn.A_log", 5.970868852785937e-11, -5.973555632672015e-11),
    ("blocks.1.linear_attn.dt_bias", 3.3222782083797254e-11, -3.323773928521839e-11),
    ("blocks.1.linear_attn.norm.weight", 3.0861755538235626e-10, -1.1871202881385406e-10),
    ("blocks.1.linear_attn.out_proj.weight", 3.674238755936875e-8, 2.43038159570099e-8),
    ("blocks.1.ln2.weight", 4.356254392266371e-5, -6.813755248913367e-6),
    ("blocks.1.mlp.gate.weight", 2.6397102878535062e-5, 2.9828234891150773e-5),
    ("blocks.1.mlp.up.weight", 2.5833580595646265e-5, -7.566371889422877e-6),
    ("blocks.1.mlp.down.weight", 2.4759789579702942e-5, -1.6457411553316703e-5),
    ("blocks.2.ln1.weight", 6.236584010833458e-8, 6.688428888512732e-8),
    ("blocks.2.linear_attn.in_proj_qkv.weight", 5.6342116623626134e-8, -7.47711558472881e-8),
    ("blocks.2.linear_attn.in_proj_z.weight", 2.7272555926751366e-8, -1.1904491772302757e-8),
    ("blocks.2.linear_attn.in_proj_b.weight", 1.8480831583327424e-11, 9.675569588334777e-12),
    ("blocks.2.linear_attn.in_proj_a.weight", 2.9874763698864176e-12, -5.439281218424224e-12),
    ("blocks.2.linear_attn.conv1d.weight", 5.81786376195031e-8, 1.4098166782432198e-8),
    ("blocks.2.linear_attn.A_log", 5.823644998351508e-11, 3.771670915024788e-12),
    ("blocks.2.linear_attn.dt_bias", 3.2416033290561233e-11, 2.098969847692356e-12),
    ("blocks.2.linear_attn.norm.weight", 3.409219407108851e-10, 4.837462650505303e-10),
    ("blocks.2.linear_attn.out_proj.weight", 2.8757080850017924e-8, 1.788973577811242e-8),
    ("blocks.2.ln2.weight", 3.178423532043177e-5, 1.4121257079224847e-5),
    ("blocks.2.mlp.gate.weight", 2.4271798949972687e-5, 9.090284007085003e-6),
    ("blocks.2.mlp.up.weight", 2.343412554955541e-5, 2.6953985037466224e-5),
    ("blocks.2.mlp.down.weight", 2.314054473826583e-5, 1.1071893169234404e-5),
    ("blocks.3.ln1.weight", 1.1919019771021095e-2, -3.2047165477706585e-3),
    ("blocks.3.self_attn.q_proj.weight", 5.64585332380365e-3, 2.35441508937611e-3),
    ("blocks.3.self_attn.k_proj.weight", 5.167836846067853e-3, 4.757763315785368e-3),
    ("blocks.3.self_attn.v_proj.weight", 1.1150473017771258e-2, -1.2526557744381606e-2),
    ("blocks.3.self_attn.q_norm.weight", 6.510362427154837e-5, -1.3544961549882828e-4),
    ("blocks.3.self_attn.k_norm.weight", 6.520712031058861e-5, -1.3787000203535626e-4),
    ("blocks.3.self_attn.o_proj.weight", 1.099814125632575e-2, 4.316666583150663e-3),
    ("blocks.3.ln2.weight", 4.184100739950221e-5, -1.2267038101754224e-5),
    ("blocks.3.mlp.gate.weight", 2.9922998041786106e-5, -1.2543268246123507e-5),
    ("blocks.3.mlp.up.weight", 2.7817518797565493e-5, 1.3564149694333949e-5),
    ("blocks.3.mlp.down.weight", 3.059254026121411e-5, -2.1018213438805944e-5),
    ("norm.weight", 3.247181331925723e-2, -7.849692105082795e-3),
    ("lm_head.weight", 3.5986717302237046e0, -7.574907497299137e0),
    ("mtp.pre_fc_norm_embedding.weight", 1.4217122505591413e0, 8.023532340303063e-2),
    ("mtp.pre_fc_norm_hidden.weight", 1.4103675001924763e0, 1.1432701796293259e0),
    ("mtp.fc_e.weight", 1.5435124954478994e0, -1.0557313160106787e0),
    ("mtp.fc_h.weight", 1.4340157492376109e0, 2.545620131175383e0),
    ("mtp.layers.0.ln1.weight", 4.829539668831801e-2, 4.3165778122784104e-2),
    ("mtp.layers.0.self_attn.q_proj.weight", 2.0308503242161935e-2, 1.2405769270667014e-2),
    ("mtp.layers.0.self_attn.k_proj.weight", 1.9967807437437587e-2, -3.0139394389323115e-2),
    ("mtp.layers.0.self_attn.v_proj.weight", 4.0696300558730046e-2, 6.29564316089386e-2),
    ("mtp.layers.0.self_attn.q_norm.weight", 1.9654044675125528e-4, -2.755205896391999e-4),
    ("mtp.layers.0.self_attn.k_norm.weight", 1.9382841853733787e-4, -2.6589701678858546e-4),
    ("mtp.layers.0.self_attn.o_proj.weight", 4.693181976810112e-2, 5.161767517449789e-3),
    ("mtp.layers.0.ln2.weight", 1.673504214636191e-4, -4.946412036588299e-5),
    ("mtp.layers.0.mlp.gate.weight", 1.165747052923187e-4, -4.471011456231265e-5),
    ("mtp.layers.0.mlp.up.weight", 1.0861241781117643e-4, -2.4634759285491192e-5),
    ("mtp.layers.0.mlp.down.weight", 1.1861803158074167e-4, -9.625901139487247e-5),
    ("mtp.norm.weight", 2.7509286815757778e-2, 6.070026502129622e-4),
];

const SEGMENTED: &[Pin] = &[
    ("loss", 3.3550875186920166e0, 3.3550875186920166e0),
    ("tok.weight", 2.7253354751458945e0, -5.191279148690228e0),
    ("blocks.0.ln1.weight", 6.280900156052634e-8, 2.7963807880393432e-8),
    ("blocks.0.linear_attn.in_proj_qkv.weight", 6.459395027049752e-8, 4.780205967852479e-10),
    ("blocks.0.linear_attn.in_proj_z.weight", 2.7616930116567297e-8, 1.2845414174486987e-8),
    ("blocks.0.linear_attn.in_proj_b.weight", 1.8759511869652883e-11, -1.4032170222678832e-11),
    ("blocks.0.linear_attn.in_proj_a.weight", 5.030693524340224e-12, -1.797621841182735e-12),
    ("blocks.0.linear_attn.conv1d.weight", 6.512347577508211e-8, 7.74412978023567e-8),
    ("blocks.0.linear_attn.A_log", 1.3277271955149675e-11, -3.460208360443872e-12),
    ("blocks.0.linear_attn.dt_bias", 7.390019677913255e-12, -1.925013478292526e-12),
    ("blocks.0.linear_attn.norm.weight", 3.3758634203232455e-10, -2.6113770347502285e-10),
    ("blocks.0.linear_attn.out_proj.weight", 2.84915009062005e-8, 1.633708476101803e-8),
    ("blocks.0.ln2.weight", 3.309363289576687e-5, 3.0478652590204547e-5),
    ("blocks.0.mlp.gate.weight", 2.441022202916007e-5, -7.5594200645082155e-6),
    ("blocks.0.mlp.up.weight", 2.348455340090253e-5, 1.0637258897119861e-5),
    ("blocks.0.mlp.down.weight", 2.4290576717846266e-5, 2.0812154160165797e-5),
    ("blocks.1.ln1.weight", 6.974588740973792e-8, 3.401469466507434e-8),
    ("blocks.1.linear_attn.in_proj_qkv.weight", 6.420389454706311e-8, -8.586501068995812e-8),
    ("blocks.1.linear_attn.in_proj_z.weight", 2.9186502010719105e-8, 1.4480884962814872e-8),
    ("blocks.1.linear_attn.in_proj_b.weight", 2.7001558933540748e-11, -1.9687099814520327e-11),
    ("blocks.1.linear_attn.in_proj_a.weight", 4.645816626043549e-12, 8.05596198167767e-12),
    ("blocks.1.linear_attn.conv1d.weight", 5.736104448898547e-8, 1.4071798303417343e-8),
    ("blocks.1.linear_attn.A_log", 1.5836649882336814e-11, -1.5844923360867726e-11),
    ("blocks.1.linear_attn.dt_bias", 8.808145586427456e-12, -8.812753819502489e-12),
    ("blocks.1.linear_attn.norm.weight", 2.970151056276668e-10, 3.457100213738462e-10),
    ("blocks.1.linear_attn.out_proj.weight", 3.138828703399634e-8, 3.470263129832477e-8),
    ("blocks.1.ln2.weight", 3.882986021222766e-5, 1.3413589812216742e-6),
    ("blocks.1.mlp.gate.weight", 2.402510712043149e-5, 5.031046267233623e-5),
    ("blocks.1.mlp.up.weight", 2.2978841191234032e-5, -1.9963326378354043e-5),
    ("blocks.1.mlp.down.weight", 2.2377310069839084e-5, -1.3986767734258665e-5),
    ("blocks.2.ln1.weight", 5.8857179701502585e-8, 4.65861588194727e-9),
    ("blocks.2.linear_attn.in_proj_qkv.weight", 5.089411475342404e-8, -5.597162506463016e-8),
    ("blocks.2.linear_attn.in_proj_z.weight", 2.6175902302970746e-8, 7.272657621656262e-9),
    ("blocks.2.linear_attn.in_proj_b.weight", 1.6464616224773416e-11, 8.04207289179346e-12),
    ("blocks.2.linear_attn.in_proj_a.weight", 3.3654489026174965e-12, -6.746729951182453e-12),
    ("blocks.2.linear_attn.conv1d.weight", 4.8269039436210986e-8, 6.105916720150484e-9),
    ("blocks.2.linear_attn.A_log", 8.559488222760738e-11, 5.3097304195103676e-11),
    ("blocks.2.linear_attn.dt_bias", 4.764583295008083e-11, 2.9551082646169514e-11),
    ("blocks.2.linear_attn.norm.weight", 3.3874174416175324e-10, 3.2150942520271786e-10),
    ("blocks.2.linear_attn.out_proj.weight", 2.6270032276610815e-8, 5.699371307229173e-9),
    ("blocks.2.ln2.weight", 2.8085777218925845e-5, 8.763628361663223e-6),
    ("blocks.2.mlp.gate.weight", 2.17239753402916e-5, 1.7172283936078836e-6),
    ("blocks.2.mlp.up.weight", 2.1832403312843805e-5, 3.29602293723287e-5),
    ("blocks.2.mlp.down.weight", 2.0828253561293904e-5, 2.079892173093012e-5),
    ("blocks.3.ln1.weight", 1.1352060347148423e-2, 5.478443650645204e-3),
    ("blocks.3.self_attn.q_proj.weight", 5.158106677673833e-3, 3.3333247625785545e-3),
    ("blocks.3.self_attn.k_proj.weight", 4.939912361246447e-3, 2.098236670992293e-3),
    ("blocks.3.self_attn.v_proj.weight", 1.0587167812324282e-2, -1.2513925676870485e-2),
    ("blocks.3.self_attn.q_norm.weight", 6.694425661884674e-5, -1.2040377447419814e-4),
    ("blocks.3.self_attn.k_norm.weight", 6.699901064078567e-5, -1.25513917993203e-4),
    ("blocks.3.self_attn.o_proj.weight", 9.92763306002734e-3, 3.133054335570762e-3),
    ("blocks.3.ln2.weight", 3.918006078913112e-5, -2.33244063423399e-5),
    ("blocks.3.mlp.gate.weight", 2.7570812148652947e-5, -9.907201365658494e-6),
    ("blocks.3.mlp.up.weight", 2.5086616858196118e-5, 1.5110282908577244e-5),
    ("blocks.3.mlp.down.weight", 2.7631901748643574e-5, -4.5121976154360866e-6),
    ("norm.weight", 3.2471813890097095e-2, -7.849688161513768e-3),
    ("lm_head.weight", 2.7674195054464845e0, -3.9268267569714226e0),
];

const LORA: &[Pin] = &[
    ("loss", 3.365412712097168e0, 3.365412712097168e0),
    ("blocks.0.linear_attn.in_proj_qkv.weight.lora_a", 8.991156204598828e-8, -3.969489351411323e-8),
    ("blocks.0.linear_attn.in_proj_qkv.weight.lora_b", 4.342765808429759e-9, -5.131951951830964e-9),
    ("blocks.0.linear_attn.in_proj_z.weight.lora_a", 3.8611493232418425e-8, 6.050401787395521e-8),
    ("blocks.0.linear_attn.in_proj_z.weight.lora_b", 2.3832687689881247e-9, -1.1536861429291972e-9),
    ("blocks.0.linear_attn.in_proj_b.weight.lora_a", 2.5545056204991157e-11, 3.7397049163512557e-11),
    ("blocks.0.linear_attn.in_proj_b.weight.lora_b", 1.6939927077846495e-12, -1.5106396765007107e-12),
    ("blocks.0.linear_attn.in_proj_a.weight.lora_a", 2.2018087954104603e-12, 1.8119369269441756e-12),
    ("blocks.0.linear_attn.in_proj_a.weight.lora_b", 1.6839545986623833e-13, 1.0536093512194096e-14),
    ("blocks.0.linear_attn.out_proj.weight.lora_a", 2.882339437306173e-8, 1.5343989739381725e-8),
    ("blocks.0.linear_attn.out_proj.weight.lora_b", 2.8031243030675623e-9, -8.285350623898208e-10),
    ("blocks.0.mlp.gate.weight.lora_a", 1.5675946707323004e-5, 3.4446705488022644e-7),
    ("blocks.0.mlp.gate.weight.lora_b", 1.3741917987882446e-6, -3.190482757542412e-6),
    ("blocks.0.mlp.up.weight.lora_a", 2.1062779966908e-5, 2.0423539926039957e-5),
    ("blocks.0.mlp.up.weight.lora_b", 1.277502460969667e-6, 3.9993152707584745e-7),
    ("blocks.0.mlp.down.weight.lora_a", 2.055009136082926e-5, 1.6666085569161382e-5),
    ("blocks.0.mlp.down.weight.lora_b", 1.2078844353170507e-6, -1.4111187185417151e-6),
    ("blocks.1.linear_attn.in_proj_qkv.weight.lora_a", 4.2614163832342315e-8, -9.380530957060242e-8),
    ("blocks.1.linear_attn.in_proj_qkv.weight.lora_b", 2.4294235012932447e-9, -8.929085002173888e-10),
    ("blocks.1.linear_attn.in_proj_z.weight.lora_a", 2.2219604382274564e-8, -1.904188539356491e-8),
    ("blocks.1.linear_attn.in_proj_z.weight.lora_b", 1.4965668046184752e-9, -8.819189247161532e-10),
    ("blocks.1.linear_attn.in_proj_b.weight.lora_a", 1.3604858970418912e-11, -1.502019276718595e-12),
    ("blocks.1.linear_attn.in_proj_b.weight.lora_b", 1.0355675689299102e-12, -4.962510691410666e-13),
    ("blocks.1.linear_attn.in_proj_a.weight.lora_a", 1.854130557864461e-12, -3.1832680062327882e-12),
    ("blocks.1.linear_attn.in_proj_a.weight.lora_b", 7.672283640962864e-14, 4.002641251390307e-14),
    ("blocks.1.linear_attn.out_proj.weight.lora_a", 2.4085001990848594e-8, -2.58239248440012e-8),
    ("blocks.1.linear_attn.out_proj.weight.lora_b", 1.6726142862880708e-9, 1.5066039776422818e-9),
    ("blocks.1.mlp.gate.weight.lora_a", 1.9859707906359418e-5, -7.166350355303219e-6),
    ("blocks.1.mlp.gate.weight.lora_b", 1.0828642440870681e-6, 3.38257309939749e-6),
    ("blocks.1.mlp.up.weight.lora_a", 2.1404576768276477e-5, 1.0914796201633159e-5),
    ("blocks.1.mlp.up.weight.lora_b", 1.3933497567889315e-6, -1.960354648000706e-6),
    ("blocks.1.mlp.down.weight.lora_a", 1.8185184460924897e-5, 5.587233545489845e-6),
    ("blocks.1.mlp.down.weight.lora_b", 1.380446336407311e-6, -2.7603360097661067e-7),
    ("blocks.2.linear_attn.in_proj_qkv.weight.lora_a", 5.07529549046075e-8, 8.346350399549875e-9),
    ("blocks.2.linear_attn.in_proj_qkv.weight.lora_b", 3.283142479102819e-9, -6.524766177763534e-9),
    ("blocks.2.linear_attn.in_proj_z.weight.lora_a", 2.8508674486317474e-8, -2.1857336392205884e-8),
    ("blocks.2.linear_attn.in_proj_z.weight.lora_b", 1.863737004401127e-9, -4.487681166997007e-9),
    ("blocks.2.linear_attn.in_proj_b.weight.lora_a", 2.339250787588225e-11, 1.7816813769369307e-11),
    ("blocks.2.linear_attn.in_proj_b.weight.lora_b", 1.4063850894323796e-12, -6.216522488563993e-13),
    ("blocks.2.linear_attn.in_proj_a.weight.lora_a", 1.1916061878442454e-11, -3.011348317183337e-12),
    ("blocks.2.linear_attn.in_proj_a.weight.lora_b", 5.715773493396827e-13, -7.28245938204587e-13),
    ("blocks.2.linear_attn.out_proj.weight.lora_a", 2.2304620919293852e-8, 1.9250091721177698e-8),
    ("blocks.2.linear_attn.out_proj.weight.lora_b", 2.4803615208715883e-9, 5.553937670009501e-10),
    ("blocks.2.mlp.gate.weight.lora_a", 1.7806757004681235e-5, 1.5401999341690953e-5),
    ("blocks.2.mlp.gate.weight.lora_b", 1.3470690901118728e-6, 7.60474824113011e-7),
    ("blocks.2.mlp.up.weight.lora_a", 1.571565324501614e-5, -3.91983696492737e-5),
    ("blocks.2.mlp.up.weight.lora_b", 1.2037464455078677e-6, -1.0454692718209202e-6),
    ("blocks.2.mlp.down.weight.lora_a", 1.5407237426213496e-5, 3.397470804511471e-5),
    ("blocks.2.mlp.down.weight.lora_b", 1.0869858124255357e-6, 8.73900082520862e-7),
    ("blocks.3.self_attn.q_proj.weight.lora_a", 3.990797561778101e-3, -1.8477113164863113e-3),
    ("blocks.3.self_attn.q_proj.weight.lora_b", 1.9778180163182115e-4, 5.913771227863962e-5),
    ("blocks.3.self_attn.k_proj.weight.lora_a", 2.9616484053567923e-3, -1.1910021609082833e-3),
    ("blocks.3.self_attn.k_proj.weight.lora_b", 2.1441890750090233e-4, -7.527239012006248e-5),
    ("blocks.3.self_attn.v_proj.weight.lora_a", 1.3590548251644107e-2, 1.101272713117396e-2),
    ("blocks.3.self_attn.v_proj.weight.lora_b", 3.5352009980496097e-4, 1.2535178143480152e-4),
    ("blocks.3.self_attn.o_proj.weight.lora_a", 5.662326991684536e-3, 8.541426515648709e-3),
    ("blocks.3.self_attn.o_proj.weight.lora_b", 3.2457365885778613e-4, 4.0851573265854313e-4),
    ("blocks.3.mlp.gate.weight.lora_a", 2.5689533864222375e-5, -1.219706215582761e-6),
    ("blocks.3.mlp.gate.weight.lora_b", 1.5887206216363001e-6, 5.396262306445188e-7),
    ("blocks.3.mlp.up.weight.lora_a", 2.2404639516270087e-5, 5.353873234748008e-7),
    ("blocks.3.mlp.up.weight.lora_b", 1.9498573824996185e-6, -2.08780483279547e-6),
    ("blocks.3.mlp.down.weight.lora_a", 2.263228261149168e-5, -3.156996932784928e-5),
    ("blocks.3.mlp.down.weight.lora_b", 1.413100319564481e-6, 1.2471986269302349e-6),
];

const STREAMED_LORA: &[Pin] = &[
    ("loss", 3.365412950515747e0, 3.365412950515747e0),
    ("blocks.0.linear_attn.in_proj_qkv.weight.lora_a", 8.991156204598828e-8, -3.969489351411323e-8),
    ("blocks.0.linear_attn.in_proj_qkv.weight.lora_b", 4.342765808429759e-9, -5.131951951830964e-9),
    ("blocks.0.linear_attn.in_proj_z.weight.lora_a", 3.8611493232418425e-8, 6.050401787395521e-8),
    ("blocks.0.linear_attn.in_proj_z.weight.lora_b", 2.3832687689881247e-9, -1.1536861429291972e-9),
    ("blocks.0.linear_attn.in_proj_b.weight.lora_a", 2.5545056204991157e-11, 3.7397049163512557e-11),
    ("blocks.0.linear_attn.in_proj_b.weight.lora_b", 1.6939927077846495e-12, -1.5106396765007107e-12),
    ("blocks.0.linear_attn.in_proj_a.weight.lora_a", 2.2018087954104603e-12, 1.8119369269441756e-12),
    ("blocks.0.linear_attn.in_proj_a.weight.lora_b", 1.6839545986623833e-13, 1.0536093512194096e-14),
    ("blocks.0.linear_attn.out_proj.weight.lora_a", 2.882339437306173e-8, 1.5343989739381725e-8),
    ("blocks.0.linear_attn.out_proj.weight.lora_b", 2.8031243030675623e-9, -8.285350623898208e-10),
    ("blocks.0.mlp.gate.weight.lora_a", 1.5675946707323004e-5, 3.4446705488022644e-7),
    ("blocks.0.mlp.gate.weight.lora_b", 1.3741917987882446e-6, -3.190482757542412e-6),
    ("blocks.0.mlp.up.weight.lora_a", 2.1062779966908e-5, 2.0423539926039957e-5),
    ("blocks.0.mlp.up.weight.lora_b", 1.277502460969667e-6, 3.9993152707584745e-7),
    ("blocks.0.mlp.down.weight.lora_a", 2.055009136082926e-5, 1.6666085569161382e-5),
    ("blocks.0.mlp.down.weight.lora_b", 1.2078844353170507e-6, -1.4111187185417151e-6),
    ("blocks.1.linear_attn.in_proj_qkv.weight.lora_a", 4.2614163832342315e-8, -9.380530957060242e-8),
    ("blocks.1.linear_attn.in_proj_qkv.weight.lora_b", 2.4294235012932447e-9, -8.929085002173888e-10),
    ("blocks.1.linear_attn.in_proj_z.weight.lora_a", 2.2219604382274564e-8, -1.904188539356491e-8),
    ("blocks.1.linear_attn.in_proj_z.weight.lora_b", 1.4965668046184752e-9, -8.819189247161532e-10),
    ("blocks.1.linear_attn.in_proj_b.weight.lora_a", 1.3604858970418912e-11, -1.502019276718595e-12),
    ("blocks.1.linear_attn.in_proj_b.weight.lora_b", 1.0355675689299102e-12, -4.962510691410666e-13),
    ("blocks.1.linear_attn.in_proj_a.weight.lora_a", 1.854130557864461e-12, -3.1832680062327882e-12),
    ("blocks.1.linear_attn.in_proj_a.weight.lora_b", 7.672283640962864e-14, 4.002641251390307e-14),
    ("blocks.1.linear_attn.out_proj.weight.lora_a", 2.4085001990848594e-8, -2.58239248440012e-8),
    ("blocks.1.linear_attn.out_proj.weight.lora_b", 1.6726142862880708e-9, 1.5066039776422818e-9),
    ("blocks.1.mlp.gate.weight.lora_a", 1.9859707906359418e-5, -7.166350355303219e-6),
    ("blocks.1.mlp.gate.weight.lora_b", 1.0828642440870681e-6, 3.38257309939749e-6),
    ("blocks.1.mlp.up.weight.lora_a", 2.1404576768276477e-5, 1.0914796201633159e-5),
    ("blocks.1.mlp.up.weight.lora_b", 1.3933497567889315e-6, -1.960354648000706e-6),
    ("blocks.1.mlp.down.weight.lora_a", 1.8185184460924897e-5, 5.587233545489845e-6),
    ("blocks.1.mlp.down.weight.lora_b", 1.380446336407311e-6, -2.7603360097661067e-7),
    ("blocks.2.linear_attn.in_proj_qkv.weight.lora_a", 5.07529549046075e-8, 8.346350399549875e-9),
    ("blocks.2.linear_attn.in_proj_qkv.weight.lora_b", 3.283142479102819e-9, -6.524766177763534e-9),
    ("blocks.2.linear_attn.in_proj_z.weight.lora_a", 2.8508674486317474e-8, -2.1857336392205884e-8),
    ("blocks.2.linear_attn.in_proj_z.weight.lora_b", 1.863737004401127e-9, -4.487681166997007e-9),
    ("blocks.2.linear_attn.in_proj_b.weight.lora_a", 2.339250787588225e-11, 1.7816813769369307e-11),
    ("blocks.2.linear_attn.in_proj_b.weight.lora_b", 1.4063850894323796e-12, -6.216522488563993e-13),
    ("blocks.2.linear_attn.in_proj_a.weight.lora_a", 1.1916061878442454e-11, -3.011348317183337e-12),
    ("blocks.2.linear_attn.in_proj_a.weight.lora_b", 5.715773493396827e-13, -7.28245938204587e-13),
    ("blocks.2.linear_attn.out_proj.weight.lora_a", 2.2304620919293852e-8, 1.9250091721177698e-8),
    ("blocks.2.linear_attn.out_proj.weight.lora_b", 2.4803615208715883e-9, 5.553937670009501e-10),
    ("blocks.2.mlp.gate.weight.lora_a", 1.7806757004681235e-5, 1.5401999341690953e-5),
    ("blocks.2.mlp.gate.weight.lora_b", 1.3470690901118728e-6, 7.60474824113011e-7),
    ("blocks.2.mlp.up.weight.lora_a", 1.571565324501614e-5, -3.91983696492737e-5),
    ("blocks.2.mlp.up.weight.lora_b", 1.2037464455078677e-6, -1.0454692718209202e-6),
    ("blocks.2.mlp.down.weight.lora_a", 1.5407237426213496e-5, 3.397470804511471e-5),
    ("blocks.2.mlp.down.weight.lora_b", 1.0869858124255357e-6, 8.73900082520862e-7),
    ("blocks.3.self_attn.q_proj.weight.lora_a", 3.990797561778101e-3, -1.8477113164863113e-3),
    ("blocks.3.self_attn.q_proj.weight.lora_b", 1.9778180163182115e-4, 5.913771227863962e-5),
    ("blocks.3.self_attn.k_proj.weight.lora_a", 2.9616484053567923e-3, -1.1910021609082833e-3),
    ("blocks.3.self_attn.k_proj.weight.lora_b", 2.1441890750090233e-4, -7.527239012006248e-5),
    ("blocks.3.self_attn.v_proj.weight.lora_a", 1.3590548251644107e-2, 1.101272713117396e-2),
    ("blocks.3.self_attn.v_proj.weight.lora_b", 3.5352009980496097e-4, 1.2535178143480152e-4),
    ("blocks.3.self_attn.o_proj.weight.lora_a", 5.662326991684536e-3, 8.541426515648709e-3),
    ("blocks.3.self_attn.o_proj.weight.lora_b", 3.2457365885778613e-4, 4.0851573265854313e-4),
    ("blocks.3.mlp.gate.weight.lora_a", 2.5689533864222375e-5, -1.219706215582761e-6),
    ("blocks.3.mlp.gate.weight.lora_b", 1.5887206216363001e-6, 5.396262306445188e-7),
    ("blocks.3.mlp.up.weight.lora_a", 2.2404639516270087e-5, 5.353873234748008e-7),
    ("blocks.3.mlp.up.weight.lora_b", 1.9498573824996185e-6, -2.08780483279547e-6),
    ("blocks.3.mlp.down.weight.lora_a", 2.263228261149168e-5, -3.156996932784928e-5),
    ("blocks.3.mlp.down.weight.lora_b", 1.413100319564481e-6, 1.2471986269302349e-6),
];

const INFERENCE: &[Pin] = &[
    ("logits_all", 2.00804601979684e0, 5.710862129926682e-1),
    ("prefill_chunked", 9.761111475155744e0, -1.8073743971064687e1),
    ("step0", 9.75892773599098e0, 4.248104143887758e0),
    ("step1", 9.766591681296333e0, 6.0649883560836315e0),
];
