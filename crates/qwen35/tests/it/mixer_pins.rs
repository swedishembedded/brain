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
//! (`brain_testutil::pinned`; `-- --param pins=exact` also requires every bit, on the host the digests were
//! recorded on).

use std::collections::HashMap;

use brain_testutil::pinned::{assert_pinned, Pins};
use data::rng::Lcg;
use gpu_core::Gpu;
use qwen35::config::{lora_cfg, Qwen35Config};
use qwen35::model::{pipelines, Qwen35, TrainOpts};
use qwen35::stream_train::StreamTrainer;

const T: u32 = 12;
/// Within this fraction of a tensor's pinned norm. Running the same arithmetic in another order (the layer-streamed
/// trainer against the resident one) moved no tensor by more than 7.2e-8 of its norm; a projection backward that
/// overwrites where it should accumulate, or reads the wrong weight, moves the shallowest layer's adapter gradients by
/// over 1e-5 of theirs.
const REL: f64 = 1e-6;

fn lora_config() -> Qwen35Config {
    Qwen35Config { lora: Some(lora_cfg(3, 6.0)), ..Qwen35Config::tiny() }
}

/// The model's own init with three changes, each so that a wrong projection backward in any layer moves the
/// gradients of every layer below it by far more than the tolerance (at the plain init such a change hides under it):
/// every mixer projection is drawn at unit gain (uniform, variance one over its fan-in), so each Gated DeltaNet and
/// attention layer adds a term of the residual's own size; the Gated DeltaNet decay is slow (`A_log = ln 0.05`,
/// `dt_bias = -1`), so the recurrent state carries across tokens and the write strength `in_proj_b` and the decay
/// `in_proj_a` shape the output instead of a scale its gated norm removes; and every adapter `B` is non-zero, so each
/// adapter's `A` receives gradient.
fn weights(cfg: &Qwen35Config) -> HashMap<String, Vec<f32>> {
    // seed: frozen - the pins below were measured at this init
    let mut w = qwen35::init::init_weights(cfg, 0x51ed);
    let fan_in = |name: &str| match name.rsplit_once(".linear_attn.").or_else(|| name.rsplit_once(".self_attn.")).map(|(_, leaf)| leaf) {
        Some("in_proj_qkv.weight" | "in_proj_z.weight" | "in_proj_b.weight" | "in_proj_a.weight" | "q_proj.weight" | "k_proj.weight" | "v_proj.weight") => Some(cfg.d_model),
        Some("out_proj.weight") => Some(cfg.linear_value_dim()),
        Some("o_proj.weight") => Some(cfg.q_dim()),
        _ => None,
    };
    let mut names: Vec<String> = w.keys().cloned().collect();
    names.sort();
    // seed: frozen - the pins below were measured with these values
    let mut rng = Lcg::new(0xada);
    for name in names {
        let v = w.get_mut(&name).expect("listed above");
        match fan_in(&name) {
            Some(k) => v.iter_mut().for_each(|x| *x = rng.scaled((3.0 / k as f32).sqrt())),
            None if name.ends_with(".lora_b") => v.iter_mut().for_each(|x| *x = rng.scaled(0.3)),
            None if name.ends_with(".A_log") => v.fill(0.05f32.ln()),
            None if name.ends_with(".dt_bias") => v.fill(-1.0),
            None => {}
        }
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
    assert_pinned("qwen35 full fine-tune", &gradients(cfg, &TrainOpts::default()), &FULL_FT, REL);
}

#[brain_testutil::test]
fn segmented_gdn_gradients_stay_pinned() {
    let opts = TrainOpts { gdn_segment_tokens: Some(4), ..TrainOpts::default() };
    assert_pinned("qwen35 segmented", &gradients(Qwen35Config::tiny(), &opts), &SEGMENTED, REL);
}

#[brain_testutil::test]
fn lora_gradients_stay_pinned() {
    assert_pinned("qwen35 lora", &gradients(lora_config(), &TrainOpts::default()), &LORA, REL);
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
    // The streamed trainer computes the resident trainer's gradients (`stream_train_equivalence`): its own bits, the
    // resident build's table.
    assert_pinned("qwen35 streamed lora", &got, &Pins { bits: STREAMED_LORA_BITS, tensors: LORA.tensors }, REL);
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
    assert_pinned("qwen35 inference", &got, &INFERENCE, REL);
}

const FULL_FT: Pins = Pins {
    bits: 0x22608d1c85159e81,
    tensors: &[
        ("loss", 6.15830659866333e0, 6.15830659866333e0),
        ("tok.weight", 4.034035019139083e0, -9.414030094514601e0),
        ("blocks.0.ln1.weight", 6.532429885391759e-3, -6.692740702419542e-3),
        ("blocks.0.linear_attn.in_proj_qkv.weight", 5.523772023534072e-4, -6.948674565440682e-5),
        ("blocks.0.linear_attn.in_proj_z.weight", 3.3818973691369675e-4, -4.416346561899043e-4),
        ("blocks.0.linear_attn.in_proj_b.weight", 1.6300711972028655e-6, -3.938933460283234e-6),
        ("blocks.0.linear_attn.in_proj_a.weight", 9.46862151403155e-8, -2.5511344654404605e-8),
        ("blocks.0.linear_attn.conv1d.weight", 4.776149952045328e-3, 8.07324901740003e-3),
        ("blocks.0.linear_attn.A_log", 1.5166926267743617e-6, 1.6474966244572897e-6),
        ("blocks.0.linear_attn.dt_bias", 1.3012929609059128e-6, 1.4128906045129952e-6),
        ("blocks.0.linear_attn.norm.weight", 2.6232164215376078e-5, -4.794445575839745e-5),
        ("blocks.0.linear_attn.out_proj.weight", 3.2718871262078043e-4, -5.826473308006008e-4),
        ("blocks.0.ln2.weight", 4.2023056033249134e-5, 5.7083901417342986e-5),
        ("blocks.0.mlp.gate.weight", 3.027239676133806e-5, 9.969378332377876e-7),
        ("blocks.0.mlp.up.weight", 2.9312790456729002e-5, 1.2105522553249037e-5),
        ("blocks.0.mlp.down.weight", 3.139405277102629e-5, 2.178059662216736e-5),
        ("blocks.1.ln1.weight", 5.422346453458772e-3, 3.2111989239638206e-3),
        ("blocks.1.linear_attn.in_proj_qkv.weight", 5.437218853317137e-4, -7.885791880064483e-4),
        ("blocks.1.linear_attn.in_proj_z.weight", 2.939432157394225e-4, 9.575275876358424e-5),
        ("blocks.1.linear_attn.in_proj_b.weight", 1.627510056303224e-6, 7.608115103890922e-7),
        ("blocks.1.linear_attn.in_proj_a.weight", 5.985177130363716e-8, 1.912275894621132e-8),
        ("blocks.1.linear_attn.conv1d.weight", 4.086274815882889e-3, -3.0700939634584756e-3),
        ("blocks.1.linear_attn.A_log", 1.248537655301606e-6, 8.018324777481212e-7),
        ("blocks.1.linear_attn.dt_bias", 1.0713800245637379e-6, 6.887711023750853e-7),
        ("blocks.1.linear_attn.norm.weight", 2.869074154905092e-5, 3.8097368815215304e-6),
        ("blocks.1.linear_attn.out_proj.weight", 3.117580509076789e-4, 1.5863555194395307e-4),
        ("blocks.1.ln2.weight", 5.031118143073038e-5, -1.2612862292371574e-6),
        ("blocks.1.mlp.gate.weight", 3.0085232136385734e-5, 1.5735985570535134e-5),
        ("blocks.1.mlp.up.weight", 3.11138617723516e-5, -4.0316481769317675e-6),
        ("blocks.1.mlp.down.weight", 2.9442433683342117e-5, -1.5225336651547572e-5),
        ("blocks.2.ln1.weight", 5.717966159935193e-3, 1.2636008611480065e-2),
        ("blocks.2.linear_attn.in_proj_qkv.weight", 6.212072566581603e-4, 3.7137901067918824e-4),
        ("blocks.2.linear_attn.in_proj_z.weight", 3.2177912021173023e-4, -2.2560911145130813e-4),
        ("blocks.2.linear_attn.in_proj_b.weight", 2.083340928121916e-6, -1.8769134476070981e-6),
        ("blocks.2.linear_attn.in_proj_a.weight", 7.942194560868316e-8, 4.1057687607181856e-8),
        ("blocks.2.linear_attn.conv1d.weight", 5.300671520756056e-3, -1.6823163362573723e-3),
        ("blocks.2.linear_attn.A_log", 1.658259099702571e-6, 3.025441586146371e-8),
        ("blocks.2.linear_attn.dt_bias", 1.423058756610659e-6, 2.653596808954717e-8),
        ("blocks.2.linear_attn.norm.weight", 4.418827991226217e-5, -6.259880819925456e-6),
        ("blocks.2.linear_attn.out_proj.weight", 4.005228041505678e-4, -4.5984088621758845e-4),
        ("blocks.2.ln2.weight", 4.0902255026419866e-5, -1.33551263559184e-5),
        ("blocks.2.mlp.gate.weight", 2.8312184624785738e-5, 1.9452798209598776e-5),
        ("blocks.2.mlp.up.weight", 2.7404382716591786e-5, 4.7803697455068433e-5),
        ("blocks.2.mlp.down.weight", 2.6927293024128753e-5, -3.913255924387071e-6),
        ("blocks.3.ln1.weight", 1.177948477637191e0, -1.7808481440879405e0),
        ("blocks.3.self_attn.q_proj.weight", 5.5370193203615116e-2, -2.3255064937747316e-2),
        ("blocks.3.self_attn.k_proj.weight", 5.81381355611084e-2, -7.345714319129115e-3),
        ("blocks.3.self_attn.v_proj.weight", 1.3019821467612963e-1, -1.0385041617269053e-2),
        ("blocks.3.self_attn.q_norm.weight", 5.048940098965917e-3, 9.233453347405884e-3),
        ("blocks.3.self_attn.k_norm.weight", 4.717767085077523e-3, 7.499506176827708e-3),
        ("blocks.3.self_attn.o_proj.weight", 1.437617521901018e-1, -6.695692194989533e-2),
        ("blocks.3.ln2.weight", 4.67838942496567e-5, -1.9500545164419236e-5),
        ("blocks.3.mlp.gate.weight", 3.226056688973417e-5, -1.3278421588457101e-5),
        ("blocks.3.mlp.up.weight", 2.9602110329763367e-5, -5.03850179406351e-6),
        ("blocks.3.mlp.down.weight", 3.2809929862737614e-5, 4.5089096608885715e-6),
        ("norm.weight", 3.3049139017686385e-2, -5.632666114252061e-3),
        ("lm_head.weight", 3.6269299378323216e0, -5.526435726278578e0),
        ("mtp.pre_fc_norm_embedding.weight", 1.992124800997606e0, -6.421637907624245e-1),
        ("mtp.pre_fc_norm_hidden.weight", 1.8279134061447149e0, -1.3658996783196926e0),
        ("mtp.fc_e.weight", 2.263255167054154e0, 1.275965418793021e0),
        ("mtp.fc_h.weight", 2.2190956167582314e0, -5.274247614129308e-1),
        ("mtp.layers.0.ln1.weight", 3.047055698985596e0, -4.81825151713565e-1),
        ("mtp.layers.0.self_attn.q_proj.weight", 1.9649443699946847e-1, 2.5982372174130086e-1),
        ("mtp.layers.0.self_attn.k_proj.weight", 1.7727312236576973e-1, -2.2656210099739837e-1),
        ("mtp.layers.0.self_attn.v_proj.weight", 1.9833794818267222e-1, -4.489033082563765e-3),
        ("mtp.layers.0.self_attn.q_norm.weight", 1.4484192639299238e-2, 1.0306909643986728e-2),
        ("mtp.layers.0.self_attn.k_norm.weight", 1.5152211822671454e-2, 7.835492579033598e-4),
        ("mtp.layers.0.self_attn.o_proj.weight", 2.4596705214827108e-1, 1.716907987392915e-1),
        ("mtp.layers.0.ln2.weight", 1.0743356072601151e-4, 1.2767075190822652e-5),
        ("mtp.layers.0.mlp.gate.weight", 6.929098114524473e-5, -1.83420735474088e-5),
        ("mtp.layers.0.mlp.up.weight", 6.420370738630239e-5, 3.247982216419282e-5),
        ("mtp.layers.0.mlp.down.weight", 6.965289053409218e-5, -4.910364479537854e-5),
        ("mtp.norm.weight", 2.5808480186410146e-2, -1.0633382422383875e-2),
    ],
};

const SEGMENTED: Pins = Pins {
    bits: 0x67a917cad79a4516,
    tensors: &[
        ("loss", 3.351576566696167e0, 3.351576566696167e0),
        ("tok.weight", 2.755468700612319e0, -5.255226150911767e0),
        ("blocks.0.ln1.weight", 6.046387155757777e-3, -4.676545195252402e-3),
        ("blocks.0.linear_attn.in_proj_qkv.weight", 5.328038435141386e-4, 2.102342103186411e-4),
        ("blocks.0.linear_attn.in_proj_z.weight", 2.970058663499535e-4, -3.303323809250025e-4),
        ("blocks.0.linear_attn.in_proj_b.weight", 1.5201255850746825e-6, -3.827764434180536e-6),
        ("blocks.0.linear_attn.in_proj_a.weight", 1.0277735676690668e-7, 7.507354514522252e-9),
        ("blocks.0.linear_attn.conv1d.weight", 4.705201241946318e-3, 4.427277723266343e-3),
        ("blocks.0.linear_attn.A_log", 1.6952849520925842e-6, 1.8052763692821827e-6),
        ("blocks.0.linear_attn.dt_bias", 1.454506862883008e-6, 1.5487423290494462e-6),
        ("blocks.0.linear_attn.norm.weight", 2.7680904272770876e-5, -4.4224167709217e-5),
        ("blocks.0.linear_attn.out_proj.weight", 2.9631987477583805e-4, -6.619876344737818e-4),
        ("blocks.0.ln2.weight", 3.326926835430867e-5, 3.9000290854573905e-5),
        ("blocks.0.mlp.gate.weight", 2.476214114804617e-5, -7.099310257833308e-6),
        ("blocks.0.mlp.up.weight", 2.3607913829003143e-5, 1.9999982736502997e-5),
        ("blocks.0.mlp.down.weight", 2.470575340585714e-5, 1.2187261566404262e-5),
        ("blocks.1.ln1.weight", 4.862666797589514e-3, 4.014370975710335e-3),
        ("blocks.1.linear_attn.in_proj_qkv.weight", 4.683033736604125e-4, -3.351516912503544e-4),
        ("blocks.1.linear_attn.in_proj_z.weight", 2.7324868123372695e-4, 2.054543772887496e-4),
        ("blocks.1.linear_attn.in_proj_b.weight", 1.517043337521323e-6, -4.9761525067193446e-8),
        ("blocks.1.linear_attn.in_proj_a.weight", 5.5569938135483926e-8, 2.3608250297063073e-8),
        ("blocks.1.linear_attn.conv1d.weight", 3.690724904797648e-3, -2.3751800633817766e-3),
        ("blocks.1.linear_attn.A_log", 1.1630888547156202e-6, 8.337716934647688e-7),
        ("blocks.1.linear_attn.dt_bias", 9.982609715789034e-7, 7.162902448953901e-7),
        ("blocks.1.linear_attn.norm.weight", 2.7157902760577983e-5, -1.8123902066236042e-5),
        ("blocks.1.linear_attn.out_proj.weight", 2.875026942523647e-4, 1.342866701756762e-4),
        ("blocks.1.ln2.weight", 3.907349689087197e-5, -7.005554934380598e-6),
        ("blocks.1.mlp.gate.weight", 2.383442360089476e-5, 4.839516372472162e-5),
        ("blocks.1.mlp.up.weight", 2.3365207922720078e-5, -1.1567734549970416e-5),
        ("blocks.1.mlp.down.weight", 2.284529604626912e-5, -8.938835009797419e-6),
        ("blocks.2.ln1.weight", 5.3339146450692475e-3, 1.1521923665895883e-2),
        ("blocks.2.linear_attn.in_proj_qkv.weight", 5.618104329806744e-4, -3.8666119447580694e-4),
        ("blocks.2.linear_attn.in_proj_z.weight", 2.9305722474537053e-4, -1.0006834085579674e-4),
        ("blocks.2.linear_attn.in_proj_b.weight", 1.8657861419362965e-6, -1.426613861030268e-6),
        ("blocks.2.linear_attn.in_proj_a.weight", 8.639611444350038e-8, 7.606312761826266e-8),
        ("blocks.2.linear_attn.conv1d.weight", 4.848289563510735e-3, 2.9242382360052943e-3),
        ("blocks.2.linear_attn.A_log", 1.722771619322651e-6, 6.401584897730572e-7),
        ("blocks.2.linear_attn.dt_bias", 1.4782819909487125e-6, 5.499008324250099e-7),
        ("blocks.2.linear_attn.norm.weight", 3.918954864846876e-5, -2.282958490695819e-5),
        ("blocks.2.linear_attn.out_proj.weight", 3.5652708071122084e-4, -3.927110805115319e-4),
        ("blocks.2.ln2.weight", 3.1340977826499365e-5, 6.722021922200838e-6),
        ("blocks.2.mlp.gate.weight", 2.2216641637747422e-5, 5.942630360744605e-6),
        ("blocks.2.mlp.up.weight", 2.227947318652712e-5, 2.33413775858754e-5),
        ("blocks.2.mlp.down.weight", 2.116226462082406e-5, 2.051394674118523e-5),
        ("blocks.3.ln1.weight", 9.560586161455796e-1, -1.0913297886727378e0),
        ("blocks.3.self_attn.q_proj.weight", 4.903097497614173e-2, -8.018169728028657e-3),
        ("blocks.3.self_attn.k_proj.weight", 5.376809471675989e-2, -1.1595344578715583e-2),
        ("blocks.3.self_attn.v_proj.weight", 8.627182899646409e-2, 9.589648817936336e-3),
        ("blocks.3.self_attn.q_norm.weight", 4.709203022493622e-3, 7.581230142022832e-3),
        ("blocks.3.self_attn.k_norm.weight", 4.458819661557478e-3, 5.902603612412349e-3),
        ("blocks.3.self_attn.o_proj.weight", 9.970362548985727e-2, 1.998615141940263e-2),
        ("blocks.3.ln2.weight", 3.771896621899466e-5, -8.152859706456184e-6),
        ("blocks.3.mlp.gate.weight", 2.6421606410505242e-5, -7.199637314145302e-6),
        ("blocks.3.mlp.up.weight", 2.3852780699892684e-5, 7.182480922450843e-6),
        ("blocks.3.mlp.down.weight", 2.6412125888603128e-5, 2.2287841707768763e-6),
        ("norm.weight", 3.3049139692547316e-2, -5.6326722842641175e-3),
        ("lm_head.weight", 2.7435476103548613e0, -1.6190105420828331e0),
    ],
};

const LORA: Pins = Pins {
    bits: 0xca71a914c84e86cb,
    tensors: &[
        ("loss", 3.3502018451690674e0, 3.3502018451690674e0),
        ("blocks.0.linear_attn.in_proj_qkv.weight.lora_a", 2.931917118777571e-4, -7.675708181764662e-5),
        ("blocks.0.linear_attn.in_proj_qkv.weight.lora_b", 1.6104529703206923e-5, 3.5013759951477152e-6),
        ("blocks.0.linear_attn.in_proj_z.weight.lora_a", 2.1486405684008523e-4, 2.4178104006011836e-5),
        ("blocks.0.linear_attn.in_proj_z.weight.lora_b", 1.4538413373408517e-5, 6.8789748919328986e-6),
        ("blocks.0.linear_attn.in_proj_b.weight.lora_a", 1.1578761595335585e-6, -2.2820870114459435e-7),
        ("blocks.0.linear_attn.in_proj_b.weight.lora_b", 5.3968958898322266e-8, 2.0829349578477263e-8),
        ("blocks.0.linear_attn.in_proj_a.weight.lora_a", 3.8380346859646924e-8, -1.7752815298539837e-8),
        ("blocks.0.linear_attn.in_proj_a.weight.lora_b", 3.1585547608702702e-9, 2.4107616649476915e-9),
        ("blocks.0.linear_attn.out_proj.weight.lora_a", 1.7792896779122901e-4, -1.9900405676764876e-4),
        ("blocks.0.linear_attn.out_proj.weight.lora_b", 1.2330573526952454e-5, -1.5088624465420253e-5),
        ("blocks.0.mlp.gate.weight.lora_a", 1.9052324769312033e-5, 3.797090401563841e-5),
        ("blocks.0.mlp.gate.weight.lora_b", 1.3223342763473325e-6, -2.283103775480022e-6),
        ("blocks.0.mlp.up.weight.lora_a", 1.778833803169181e-5, 1.3955690511879837e-5),
        ("blocks.0.mlp.up.weight.lora_b", 1.2479746866665732e-6, -3.34750506647552e-7),
        ("blocks.0.mlp.down.weight.lora_a", 1.837098211574727e-5, -1.4926917124125083e-5),
        ("blocks.0.mlp.down.weight.lora_b", 1.146057782489275e-6, -3.83191621544654e-7),
        ("blocks.1.linear_attn.in_proj_qkv.weight.lora_a", 1.266245674471698e-4, 2.8222654932008595e-4),
        ("blocks.1.linear_attn.in_proj_qkv.weight.lora_b", 1.259835361673613e-5, 1.347477641278072e-5),
        ("blocks.1.linear_attn.in_proj_z.weight.lora_a", 1.0845387610216744e-4, 4.5161748197131146e-5),
        ("blocks.1.linear_attn.in_proj_z.weight.lora_b", 7.810906659377331e-6, -9.036177476051677e-6),
        ("blocks.1.linear_attn.in_proj_b.weight.lora_a", 5.686561992122618e-7, 4.0719411892320423e-7),
        ("blocks.1.linear_attn.in_proj_b.weight.lora_b", 2.4431210245260107e-8, 3.3479354288878937e-9),
        ("blocks.1.linear_attn.in_proj_a.weight.lora_a", 1.8021823397052945e-8, 9.289696755929427e-9),
        ("blocks.1.linear_attn.in_proj_a.weight.lora_b", 1.6586294169261954e-9, -9.727392502600907e-12),
        ("blocks.1.linear_attn.out_proj.weight.lora_a", 1.514970609559313e-4, 2.2190925257348226e-4),
        ("blocks.1.linear_attn.out_proj.weight.lora_b", 6.484678927192075e-6, -2.2521055704771697e-6),
        ("blocks.1.mlp.gate.weight.lora_a", 2.138110617563905e-5, -3.0364762515056043e-5),
        ("blocks.1.mlp.gate.weight.lora_b", 1.1711970721168567e-6, 1.5712214888052856e-6),
        ("blocks.1.mlp.up.weight.lora_a", 1.7789336071312433e-5, -3.632132178421621e-5),
        ("blocks.1.mlp.up.weight.lora_b", 1.4472597350680757e-6, -1.2168289142550082e-6),
        ("blocks.1.mlp.down.weight.lora_a", 2.1014258508139644e-5, -2.9818827965044647e-5),
        ("blocks.1.mlp.down.weight.lora_b", 1.5629443612776104e-6, -1.241894759917983e-6),
        ("blocks.2.linear_attn.in_proj_qkv.weight.lora_a", 2.343966852495095e-4, 2.0271614782885194e-4),
        ("blocks.2.linear_attn.in_proj_qkv.weight.lora_b", 1.530071978493751e-5, -7.5840490046386044e-6),
        ("blocks.2.linear_attn.in_proj_z.weight.lora_a", 1.1615841814331372e-4, 1.598779772749026e-5),
        ("blocks.2.linear_attn.in_proj_z.weight.lora_b", 8.433318444798634e-6, -5.8372278899376795e-6),
        ("blocks.2.linear_attn.in_proj_b.weight.lora_a", 5.370959726915171e-7, -4.972690536703128e-7),
        ("blocks.2.linear_attn.in_proj_b.weight.lora_b", 3.474323291663449e-8, 3.781032431593445e-8),
        ("blocks.2.linear_attn.in_proj_a.weight.lora_a", 2.3051970258255333e-8, 1.2917769504246224e-8),
        ("blocks.2.linear_attn.in_proj_a.weight.lora_b", 1.1592350265241755e-9, 6.162365999429209e-10),
        ("blocks.2.linear_attn.out_proj.weight.lora_a", 9.794197893274929e-5, 6.29621417118642e-5),
        ("blocks.2.linear_attn.out_proj.weight.lora_b", 8.410341408755402e-6, 8.917795929708205e-6),
        ("blocks.2.mlp.gate.weight.lora_a", 2.230315914507113e-5, -3.888273062813141e-5),
        ("blocks.2.mlp.gate.weight.lora_b", 1.3751612421720716e-6, 7.038040319429228e-7),
        ("blocks.2.mlp.up.weight.lora_a", 1.3479083972899148e-5, -1.0832555869200178e-5),
        ("blocks.2.mlp.up.weight.lora_b", 1.1884189731440172e-6, -1.5216296460202061e-6),
        ("blocks.2.mlp.down.weight.lora_a", 1.576685596837707e-5, 1.2586517761148386e-5),
        ("blocks.2.mlp.down.weight.lora_b", 1.4412615022202368e-6, -4.161871934860173e-7),
        ("blocks.3.self_attn.q_proj.weight.lora_a", 3.757310167197366e-2, 7.146562861998973e-2),
        ("blocks.3.self_attn.q_proj.weight.lora_b", 1.614928331287714e-3, 1.5153708699919832e-3),
        ("blocks.3.self_attn.k_proj.weight.lora_a", 2.5771050327400704e-2, 1.157540035819693e-2),
        ("blocks.3.self_attn.k_proj.weight.lora_b", 1.524802300746178e-3, -8.052903839370629e-4),
        ("blocks.3.self_attn.v_proj.weight.lora_a", 4.982217906724806e-2, -1.09114387378213e-2),
        ("blocks.3.self_attn.v_proj.weight.lora_b", 2.9885265404488415e-3, -1.159962161182193e-3),
        ("blocks.3.self_attn.o_proj.weight.lora_a", 7.346020596974005e-2, 8.245200192322955e-2),
        ("blocks.3.self_attn.o_proj.weight.lora_b", 4.120809755130508e-3, 3.0410936733460403e-4),
        ("blocks.3.mlp.gate.weight.lora_a", 1.60324693324487e-5, 2.3436673757259996e-7),
        ("blocks.3.mlp.gate.weight.lora_b", 1.429665805303523e-6, 5.502571585047633e-7),
        ("blocks.3.mlp.up.weight.lora_a", 2.0659894366615503e-5, 3.54218118814309e-6),
        ("blocks.3.mlp.up.weight.lora_b", 1.6932514108321951e-6, -2.537213297459928e-6),
        ("blocks.3.mlp.down.weight.lora_a", 1.816224189271192e-5, -2.8581972681962498e-6),
        ("blocks.3.mlp.down.weight.lora_b", 1.4185414305756675e-6, 6.679849572366336e-7),
    ],
};

const STREAMED_LORA_BITS: u64 = 0x4296842d3264ab70;

const INFERENCE: Pins = Pins {
    bits: 0xa197c992d38513da,
    tensors: &[
        ("logits_all", 1.9738351597802324e0, 1.6686015967279673e0),
        ("prefill_chunked", 9.763545471155455e0, -1.8578285875730217e1),
        ("step0", 9.75991547122001e0, 3.5343200685456395e0),
        ("step1", 9.764198623723194e0, 6.894530980847776e0),
    ],
};
