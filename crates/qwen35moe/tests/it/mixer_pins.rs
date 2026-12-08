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
//! (`brain_testutil::pinned`; `-- --param pins=exact` also requires every bit, on the host the digests were
//! recorded on). Every expert is routed (`top_k == n_experts`), so no routing decision can flip.

use std::collections::HashMap;

use brain_testutil::pinned::{assert_pinned, Pins};
use data::rng::Lcg;
use gpu_core::Gpu;
use qwen35moe::config::{lora_cfg, Qwen35Config};
use qwen35moe::model::{pipelines, Qwen35};

const T: u32 = 12;
/// Within this fraction of a tensor's pinned norm. Running the same arithmetic in another order (the layer-streamed
/// trainer against the resident one) moved no tensor by more than 7.2e-8 of its norm; a projection backward that
/// overwrites where it should accumulate, or reads the wrong weight, moves the shallowest layer's adapter gradients by
/// over 1e-5 of theirs.
const REL: f64 = 1e-6;

fn config() -> Qwen35Config {
    Qwen35Config { n_layers: 4, n_experts: 3, top_k: 3, ..Qwen35Config::tiny() }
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
    let mut w = qwen35moe::init::init_weights(cfg, 0x51ed);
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
    assert_pinned("qwen35moe full fine-tune", &gradients(config()), &FULL_FT, REL);
}

#[brain_testutil::test]
fn lora_gradients_stay_pinned() {
    assert_pinned("qwen35moe lora", &gradients(Qwen35Config { lora: Some(lora_cfg(3, 6.0)), ..config() }), &LORA, REL);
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
    assert_pinned("qwen35moe inference", &got, &INFERENCE, REL);
}

const FULL_FT: Pins = Pins {
    bits: 0x8dece9ec04a6ef31,
    tensors: &[
        ("loss", 3.375164747238159e0, 3.375164747238159e0),
        ("tok.weight", 1.4899390577055411e0, -1.911605317669455e0),
        ("blocks.0.ln1.weight", 2.6395876778904396e-3, 1.4555198285961524e-3),
        ("blocks.0.linear_attn.in_proj_qkv.weight", 1.845252466762294e-4, -6.639809718178569e-5),
        ("blocks.0.linear_attn.in_proj_z.weight", 8.344536815622477e-5, -1.345544423614342e-4),
        ("blocks.0.linear_attn.in_proj_b.weight", 7.010482684729038e-7, 5.549127414239408e-7),
        ("blocks.0.linear_attn.in_proj_a.weight", 2.731554270948684e-8, -3.8882353933789027e-11),
        ("blocks.0.linear_attn.conv1d.weight", 3.309909544748784e-3, 2.664209333488543e-3),
        ("blocks.0.linear_attn.A_log", 1.0596713619563893e-6, 3.635243857047499e-7),
        ("blocks.0.linear_attn.dt_bias", 9.096053769099225e-7, 3.1129216182534947e-7),
        ("blocks.0.linear_attn.norm.weight", 1.2798939401236304e-5, 1.6562124983465765e-5),
        ("blocks.0.linear_attn.out_proj.weight", 6.149557205423641e-5, -3.1119824157599396e-5),
        ("blocks.0.ln2.weight", 1.2109784558641905e-6, 4.1494429048327675e-7),
        ("blocks.0.mlp.router.weight", 2.880862839464266e-10, 3.212714859093411e-10),
        ("blocks.0.mlp.experts.0.gate.weight", 3.315602751219789e-7, 2.1803180108234677e-7),
        ("blocks.0.mlp.experts.0.up.weight", 3.896490168675179e-7, -4.5572619568334805e-7),
        ("blocks.0.mlp.experts.0.down.weight", 3.284710480283047e-7, 1.0482293183455837e-7),
        ("blocks.0.mlp.experts.1.gate.weight", 3.0608570665786397e-7, 3.367600885971836e-7),
        ("blocks.0.mlp.experts.1.up.weight", 4.191183631344382e-7, -7.847263291949069e-8),
        ("blocks.0.mlp.experts.1.down.weight", 3.4824260292234023e-7, -6.529865752280539e-8),
        ("blocks.0.mlp.experts.2.gate.weight", 3.5777271950446754e-7, 2.680168616209233e-8),
        ("blocks.0.mlp.experts.2.up.weight", 3.1422164455548045e-7, -7.170109207754738e-9),
        ("blocks.0.mlp.experts.2.down.weight", 2.7906885818631e-7, 1.3215784937237185e-7),
        ("blocks.0.mlp.shared_expert.gate.weight", 4.115589969917893e-7, 3.9544135019276005e-7),
        ("blocks.0.mlp.shared_expert.up.weight", 3.445176065781116e-7, -8.202646653576728e-8),
        ("blocks.0.mlp.shared_expert.down.weight", 3.4582644101539586e-7, -2.5840493467210734e-8),
        ("blocks.0.mlp.shared_expert_gate.weight", 7.807012242671755e-11, 6.440196691367105e-11),
        ("blocks.1.ln1.weight", 2.576330171572908e-3, -1.3841068594047101e-3),
        ("blocks.1.linear_attn.in_proj_qkv.weight", 1.711927236999405e-4, -1.5691153652408474e-5),
        ("blocks.1.linear_attn.in_proj_z.weight", 8.258111995627823e-5, -4.068559685599382e-6),
        ("blocks.1.linear_attn.in_proj_b.weight", 4.350367883110132e-7, 2.4900724455295675e-7),
        ("blocks.1.linear_attn.in_proj_a.weight", 1.9237920054308918e-8, -1.74055542613398e-9),
        ("blocks.1.linear_attn.conv1d.weight", 2.4889690989301954e-3, 3.8649625739708426e-3),
        ("blocks.1.linear_attn.A_log", 6.262229360612283e-7, 3.2557072060512837e-7),
        ("blocks.1.linear_attn.dt_bias", 5.37988373172237e-7, 2.7888053111269073e-7),
        ("blocks.1.linear_attn.norm.weight", 3.5384768128043288e-6, -3.0928024443710456e-6),
        ("blocks.1.linear_attn.out_proj.weight", 5.8280265923680514e-5, -7.7460342938096e-5),
        ("blocks.1.ln2.weight", 1.0622638718069733e-6, 2.858155543350449e-7),
        ("blocks.1.mlp.router.weight", 3.365395047660878e-10, 6.150785414847648e-10),
        ("blocks.1.mlp.experts.0.gate.weight", 3.8660181957337965e-7, -1.8383673952571122e-7),
        ("blocks.1.mlp.experts.0.up.weight", 3.07655912098022e-7, -1.5665724489855037e-7),
        ("blocks.1.mlp.experts.0.down.weight", 3.688396886177667e-7, -3.942944581114549e-7),
        ("blocks.1.mlp.experts.1.gate.weight", 3.853316070943538e-7, -9.031943577764157e-8),
        ("blocks.1.mlp.experts.1.up.weight", 4.535329074663216e-7, -2.2728226396068196e-7),
        ("blocks.1.mlp.experts.1.down.weight", 3.653875150986991e-7, -2.5800445502266456e-7),
        ("blocks.1.mlp.experts.2.gate.weight", 3.928250804660602e-7, 6.25302710784148e-7),
        ("blocks.1.mlp.experts.2.up.weight", 3.528279130276792e-7, -1.47459619403989e-7),
        ("blocks.1.mlp.experts.2.down.weight", 2.5949579203328124e-7, -1.2585583611390838e-7),
        ("blocks.1.mlp.shared_expert.gate.weight", 4.340774368924483e-7, -2.402028814393886e-7),
        ("blocks.1.mlp.shared_expert.up.weight", 3.387374090650572e-7, -3.6243237400146455e-7),
        ("blocks.1.mlp.shared_expert.down.weight", 4.3271659717399064e-7, 2.360717230032172e-8),
        ("blocks.1.mlp.shared_expert_gate.weight", 1.1059783271537693e-10, 1.166176300491928e-10),
        ("blocks.2.ln1.weight", 2.456406363713812e-3, 2.3780264036759036e-3),
        ("blocks.2.linear_attn.in_proj_qkv.weight", 1.372976571592826e-4, -3.851763951734366e-5),
        ("blocks.2.linear_attn.in_proj_z.weight", 5.576422706944649e-5, 5.017249730343565e-6),
        ("blocks.2.linear_attn.in_proj_b.weight", 4.0412517377454166e-7, -4.931682215589261e-7),
        ("blocks.2.linear_attn.in_proj_a.weight", 1.257392656857404e-8, 1.8382881617753574e-9),
        ("blocks.2.linear_attn.conv1d.weight", 2.5715524484952344e-3, 5.754804122943824e-4),
        ("blocks.2.linear_attn.A_log", 6.348239350872691e-7, 6.631576692228691e-7),
        ("blocks.2.linear_attn.dt_bias", 5.449944326866162e-7, 5.694092406471896e-7),
        ("blocks.2.linear_attn.norm.weight", 8.211032019152181e-6, 8.94264837825176e-6),
        ("blocks.2.linear_attn.out_proj.weight", 4.2070161826167276e-5, 5.1191101835712516e-5),
        ("blocks.2.ln2.weight", 9.893916118472396e-7, 2.157936762614554e-8),
        ("blocks.2.mlp.router.weight", 1.770339920615046e-10, -9.083766291245743e-11),
        ("blocks.2.mlp.experts.0.gate.weight", 2.686868340640812e-7, -3.192692523273921e-7),
        ("blocks.2.mlp.experts.0.up.weight", 2.4755607685524195e-7, -1.73029900150945e-7),
        ("blocks.2.mlp.experts.0.down.weight", 3.1662149002814663e-7, -4.4578073069012625e-7),
        ("blocks.2.mlp.experts.1.gate.weight", 1.9429411054638428e-7, -3.5494288145535707e-7),
        ("blocks.2.mlp.experts.1.up.weight", 2.1462120681325249e-7, -9.687041980718791e-8),
        ("blocks.2.mlp.experts.1.down.weight", 2.494218184704952e-7, -2.3951738317706806e-7),
        ("blocks.2.mlp.experts.2.gate.weight", 2.9396084462811073e-7, -6.973684433392302e-8),
        ("blocks.2.mlp.experts.2.up.weight", 3.6238939297027393e-7, 3.7116374408674435e-7),
        ("blocks.2.mlp.experts.2.down.weight", 3.0936050942000675e-7, 1.862363216420526e-8),
        ("blocks.2.mlp.shared_expert.gate.weight", 2.7677862152237765e-7, -5.827275116193631e-7),
        ("blocks.2.mlp.shared_expert.up.weight", 3.56124973441839e-7, -5.516886525253062e-7),
        ("blocks.2.mlp.shared_expert.down.weight", 2.934274850792807e-7, 2.0043240278599939e-7),
        ("blocks.2.mlp.shared_expert_gate.weight", 5.738866479598046e-11, -2.079424089515558e-12),
        ("blocks.3.ln1.weight", 5.573459109387972e-1, -7.240820820443332e-1),
        ("blocks.3.self_attn.q_proj.weight", 1.5272916420943193e-2, -1.5772651948841254e-2),
        ("blocks.3.self_attn.k_proj.weight", 1.281600924151095e-2, -3.058023196444992e-5),
        ("blocks.3.self_attn.v_proj.weight", 1.795088310669246e-2, 2.112639544634476e-2),
        ("blocks.3.self_attn.q_norm.weight", 1.714290345153877e-3, -4.181734402664006e-5),
        ("blocks.3.self_attn.k_norm.weight", 1.7167531792245056e-3, -4.8420925850223284e-4),
        ("blocks.3.self_attn.o_proj.weight", 3.490343864532818e-2, 9.17648188988096e-3),
        ("blocks.3.ln2.weight", 1.1457100006529785e-6, 2.1422497642475946e-7),
        ("blocks.3.mlp.router.weight", 1.8611792723863507e-10, -1.4578053459960642e-10),
        ("blocks.3.mlp.experts.0.gate.weight", 3.438822933498327e-7, 8.289225211094431e-8),
        ("blocks.3.mlp.experts.0.up.weight", 2.8284490769393907e-7, 3.593830475113677e-7),
        ("blocks.3.mlp.experts.0.down.weight", 3.508788801667148e-7, -7.147300504217746e-7),
        ("blocks.3.mlp.experts.1.gate.weight", 3.449245042850541e-7, 2.277208713443845e-7),
        ("blocks.3.mlp.experts.1.up.weight", 3.0070586544096835e-7, 1.3447234286159682e-7),
        ("blocks.3.mlp.experts.1.down.weight", 2.734824456612603e-7, -4.752742152613898e-7),
        ("blocks.3.mlp.experts.2.gate.weight", 3.87817532175416e-7, 5.459814132087459e-7),
        ("blocks.3.mlp.experts.2.up.weight", 3.873225459686312e-7, -4.518016312906985e-7),
        ("blocks.3.mlp.experts.2.down.weight", 2.7956149918644024e-7, 1.293179637540387e-7),
        ("blocks.3.mlp.shared_expert.gate.weight", 3.1484217252612067e-7, -4.812027798528976e-7),
        ("blocks.3.mlp.shared_expert.up.weight", 3.384378058635102e-7, -4.332538645068773e-7),
        ("blocks.3.mlp.shared_expert.down.weight", 3.056606054164855e-7, 1.3761007044976736e-7),
        ("blocks.3.mlp.shared_expert_gate.weight", 9.492914777939279e-11, -1.265553897707725e-11),
        ("norm.weight", 1.8315560119013384e-2, -1.5502002628636546e-2),
        ("lm_head.weight", 1.382878527059216e0, -1.978791484143585e-1),
    ],
};

const LORA: Pins = Pins {
    bits: 0x2b5caa2c3b94073e,
    tensors: &[
        ("loss", 3.355489492416382e0, 3.355489492416382e0),
        ("blocks.0.linear_attn.in_proj_qkv.weight.lora_a", 7.962463290404389e-5, -4.6235829358920455e-5),
        ("blocks.0.linear_attn.in_proj_qkv.weight.lora_b", 8.351857887596489e-6, 1.4052555228349917e-6),
        ("blocks.0.linear_attn.in_proj_z.weight.lora_a", 6.165652217893775e-5, -5.5987972437776534e-5),
        ("blocks.0.linear_attn.in_proj_z.weight.lora_b", 1.0518245926643919e-5, 4.812348269211952e-6),
        ("blocks.0.linear_attn.in_proj_b.weight.lora_a", 2.9750082464087533e-7, 1.3270671073151163e-7),
        ("blocks.0.linear_attn.in_proj_b.weight.lora_b", 1.8195741468570655e-8, 4.6251092650217984e-8),
        ("blocks.0.linear_attn.in_proj_a.weight.lora_a", 1.663605484997645e-8, -4.717540556115063e-9),
        ("blocks.0.linear_attn.in_proj_a.weight.lora_b", 8.331967480558397e-10, -1.9440014095012392e-10),
        ("blocks.0.linear_attn.out_proj.weight.lora_a", 5.313678334948717e-5, -6.678096701762115e-5),
        ("blocks.0.linear_attn.out_proj.weight.lora_b", 2.684501886845359e-6, -3.761753403441759e-6),
        ("blocks.1.linear_attn.in_proj_qkv.weight.lora_a", 3.7284637184213925e-5, 1.962953920298105e-6),
        ("blocks.1.linear_attn.in_proj_qkv.weight.lora_b", 3.2461662227944267e-6, -3.885873636200188e-7),
        ("blocks.1.linear_attn.in_proj_z.weight.lora_a", 1.8898896429856016e-5, -6.244284815437595e-6),
        ("blocks.1.linear_attn.in_proj_z.weight.lora_b", 8.603382594194503e-7, -5.568755976348427e-7),
        ("blocks.1.linear_attn.in_proj_b.weight.lora_a", 8.752103522065448e-8, 4.6792840435738725e-8),
        ("blocks.1.linear_attn.in_proj_b.weight.lora_b", 9.086962768638948e-9, -3.8800378743264474e-9),
        ("blocks.1.linear_attn.in_proj_a.weight.lora_a", 2.763353559871847e-9, 3.426493064978553e-10),
        ("blocks.1.linear_attn.in_proj_a.weight.lora_b", 2.7369895175880035e-10, 4.1263393158082196e-10),
        ("blocks.1.linear_attn.out_proj.weight.lora_a", 1.3771046706230166e-5, -9.233719737267165e-6),
        ("blocks.1.linear_attn.out_proj.weight.lora_b", 1.2353851986783363e-6, -9.641612925825882e-7),
        ("blocks.2.linear_attn.in_proj_qkv.weight.lora_a", 8.815545739020507e-5, -2.7310359232757264e-5),
        ("blocks.2.linear_attn.in_proj_qkv.weight.lora_b", 6.388472264215352e-6, 6.652076184110456e-6),
        ("blocks.2.linear_attn.in_proj_z.weight.lora_a", 6.776400667841091e-5, -4.8382277725522727e-5),
        ("blocks.2.linear_attn.in_proj_z.weight.lora_b", 5.200402814261432e-6, 1.009845692756528e-5),
        ("blocks.2.linear_attn.in_proj_b.weight.lora_a", 1.9812746834528283e-7, -1.5975422361369507e-7),
        ("blocks.2.linear_attn.in_proj_b.weight.lora_b", 1.6528059681094554e-8, 4.452964608159249e-9),
        ("blocks.2.linear_attn.in_proj_a.weight.lora_a", 9.518804852498501e-9, -3.874816958612803e-9),
        ("blocks.2.linear_attn.in_proj_a.weight.lora_b", 7.386714760615839e-10, 3.053280232812039e-10),
        ("blocks.2.linear_attn.out_proj.weight.lora_a", 4.3217655037393674e-5, 4.723693589525624e-5),
        ("blocks.2.linear_attn.out_proj.weight.lora_b", 3.259732155015571e-6, 1.4639014822570573e-6),
        ("blocks.3.self_attn.q_proj.weight.lora_a", 5.603321902678103e-3, -3.13201588761558e-3),
        ("blocks.3.self_attn.q_proj.weight.lora_b", 3.885215586145841e-4, -4.2126965013722373e-4),
        ("blocks.3.self_attn.k_proj.weight.lora_a", 7.616186441967038e-3, -4.448848246738635e-3),
        ("blocks.3.self_attn.k_proj.weight.lora_b", 5.865498469538874e-4, 2.0285631774186186e-4),
        ("blocks.3.self_attn.v_proj.weight.lora_a", 8.338668198036822e-3, 2.830198873198242e-3),
        ("blocks.3.self_attn.v_proj.weight.lora_b", 5.943315783393245e-4, -4.2501686823470664e-4),
        ("blocks.3.self_attn.o_proj.weight.lora_a", 1.5612958894073796e-2, -1.11798541402095e-2),
        ("blocks.3.self_attn.o_proj.weight.lora_b", 1.341637512846251e-3, 5.413807894001366e-4),
    ],
};

const INFERENCE: Pins = Pins {
    bits: 0x45e69863622ee0b8,
    tensors: &[
        ("logits_all", 1.0528636372434472e0, 1.557300395797938e-1),
        ("prefill_chunked", 4.88515629504446e0, 4.509565711021423e0),
        ("step0", 4.873471825688954e0, 5.796138310804963e0),
        ("step1", 4.8788001372871825e0, 3.7423375993967056e-1),
    ],
};
