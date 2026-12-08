// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving restructuring of model families for its clients. If your
// team needs expertise in sharing code between sibling decoders without moving what either computes then you can
// procure our services by sending an email to info@swedishembedded.com.

//! What the decoder's family-shared helpers produce, pinned (`brain_testutil::pinned`), so code that moves them
//! between this crate, `qwen35` and `model` has to leave every one where it was: the parameter list, the fresh
//! init, the LoRA sites, the pipeline cost model, and a sampled generation at a fixed seed.

use brain_testutil::pinned::{assert_pinned, assert_text_pinned, Pins};
use data::rng::Rng;
use gpu_core::Gpu;
use model::adapter::sites::LoraSites;
use model::Shardable;
use qwen35moe::config::{lora_cfg, Qwen35Config};
use qwen35moe::model::{pipelines, Qwen35};

/// Both layer types, three experts and the shared expert, and LoRA on every target: every kind of tensor the
/// helpers name.
fn config() -> Qwen35Config {
    Qwen35Config { n_layers: 4, n_experts: 3, top_k: 3, lora: Some(lora_cfg(3, 6.0)), ..Qwen35Config::tiny() }
}

#[brain_testutil::test]
fn the_parameter_list_stays_pinned() {
    let lines: Vec<String> = config().param_list().into_iter().map(|(name, numel)| format!("{name} {numel}")).collect();
    assert_text_pinned("qwen35moe param_list", &lines, PARAM_LIST);
}

#[brain_testutil::test]
fn the_fresh_init_stays_pinned() {
    let cfg = config();
    // seed: frozen - the pins below were measured at this seed
    let init = qwen35moe::init::init_weights(&cfg, 0x1417);
    // seed: frozen - the pins below were measured at this seed
    let adapters = qwen35moe::init::init_lora_only(&cfg, 0x1418);
    let sorted = |m: std::collections::HashMap<String, Vec<f32>>, tag: &str| {
        let mut v: Vec<(String, Vec<f32>)> = m.into_iter().map(|(n, x)| (format!("{tag}{n}"), x)).collect();
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
    };
    let mut got = sorted(init, "");
    got.extend(sorted(adapters, "lora_only:"));
    assert_pinned("qwen35moe init", &got, &INIT, 1e-6);
}

#[brain_testutil::test]
fn the_lora_sites_stay_pinned() {
    let lines: Vec<String> = config().lora_sites().iter().map(|s| format!("{} {} {:?} {:?} {:?}", s.name, s.leaf, s.layer, s.spec, s.save_name)).collect();
    assert_text_pinned("qwen35moe lora_sites", &lines, LORA_SITES);
}

#[brain_testutil::test]
fn the_pipeline_cost_model_stays_pinned() {
    let c = <Qwen35 as Shardable>::shard_cost(&config(), 2, 12);
    let lines = vec![format!("{} {:e} {:e} {:e} {}", c.n_layers, c.per_layer, c.embed, c.head, c.boundary_words)];
    assert_text_pinned("qwen35moe shard_cost", &lines, SHARD_COST);
}

#[brain_testutil::test]
fn a_sampled_generation_stays_pinned() {
    let cfg = Qwen35Config { lora: None, ..config() };
    // seed: frozen - the pins below were measured at this init
    let m = Qwen35::new_on(Gpu::new_cpu(pipelines()), cfg.clone(), 1, 24, &qwen35moe::init::init_weights(&cfg, 0x5a3));
    // seed: frozen - the pinned tokens were drawn from this stream
    let mut rng = Rng::new(0x5a4);
    let mut lines = Vec::new();
    for (temperature, top_k, top_p) in [(0.0, 0, 1.0), (1.3, 0, 1.0), (1.3, 5, 1.0), (1.3, 0, 0.8), (0.9, 7, 0.9)] {
        let tokens = qwen35moe::sample::generate_kv(&m, &[1, 5, 9, 2], 10, temperature, top_k, top_p, &[], &mut rng);
        lines.push(format!("{temperature} {top_k} {top_p}: {tokens:?}"));
    }
    assert_text_pinned("qwen35moe generate_kv", &lines, GENERATE);
}

const PARAM_LIST: u64 = 0x3f3c423f6dfb43f0;
const LORA_SITES: u64 = 0x7510c6305a34355d;
const SHARD_COST: u64 = 0x888cdc9bfa9c9bb8;
const GENERATE: u64 = 0x880e04d76d6d2171;
// Measured norms: a two-element gain of ones has norm sqrt(2) exactly, which is not an approximated constant.
#[allow(clippy::approx_constant)]
const INIT: Pins = Pins {
    bits: 0x60b7fe9aadfab8d1,
    tensors: &[
        ("blocks.0.linear_attn.A_log", 3.8198078409835206e0, 8.11069130897522e-1),
        ("blocks.0.linear_attn.conv1d.weight", 1.4432254859783794e-1, 5.7440746830252465e-2),
        ("blocks.0.linear_attn.dt_bias", 2.449489742783178e0, 0e0),
        ("blocks.0.linear_attn.in_proj_a.weight", 1.41242459601905e-1, -9.563342621549964e-2),
        ("blocks.0.linear_attn.in_proj_a.weight.lora_a", 9.291611491948425e-2, 5.764597884262912e-2),
        ("blocks.0.linear_attn.in_proj_a.weight.lora_b", 0e0, 0e0),
        ("blocks.0.linear_attn.in_proj_b.weight", 1.4182645812468028e-1, 8.961240280768834e-3),
        ("blocks.0.linear_attn.in_proj_b.weight.lora_a", 9.688866644493571e-2, -7.891270285472274e-2),
        ("blocks.0.linear_attn.in_proj_b.weight.lora_b", 0e0, 0e0),
        ("blocks.0.linear_attn.in_proj_qkv.weight", 3.441947621720861e-1, -1.5971423091286852e-1),
        ("blocks.0.linear_attn.in_proj_qkv.weight.lora_a", 1.0456966606896961e-1, -3.853142180014402e-2),
        ("blocks.0.linear_attn.in_proj_qkv.weight.lora_b", 0e0, 0e0),
        ("blocks.0.linear_attn.in_proj_z.weight", 2.0094952823093015e-1, -2.0211168413879932e-2),
        ("blocks.0.linear_attn.in_proj_z.weight.lora_a", 1.0425271930356673e-1, 4.4750419685442466e-2),
        ("blocks.0.linear_attn.in_proj_z.weight.lora_b", 0e0, 0e0),
        ("blocks.0.linear_attn.norm.weight", 1.4142135623730951e0, 2e0),
        ("blocks.0.linear_attn.out_proj.weight", 2.0150787279434149e-1, -1.5176473271640134e-1),
        ("blocks.0.linear_attn.out_proj.weight.lora_a", 6.685069169432695e-2, 1.5587762231007218e-2),
        ("blocks.0.linear_attn.out_proj.weight.lora_b", 0e0, 0e0),
        ("blocks.0.ln1.weight", 5.804719281510984e-2, -3.703177277930081e-2),
        ("blocks.0.ln2.weight", 5.993621111960711e-2, -1.7256382503546774e-2),
        ("blocks.0.mlp.experts.0.down.weight", 1.8198084411931828e-1, 1.7596626312297303e-2),
        ("blocks.0.mlp.experts.0.gate.weight", 1.8391394935017205e-1, -1.4353953518730123e-1),
        ("blocks.0.mlp.experts.0.up.weight", 1.778509948995862e-1, 1.963297093152505e-1),
        ("blocks.0.mlp.experts.1.down.weight", 1.7317911642389536e-1, 5.904190604996984e-2),
        ("blocks.0.mlp.experts.1.gate.weight", 1.873872969696571e-1, -2.0552036412118468e-1),
        ("blocks.0.mlp.experts.1.up.weight", 1.824139250437214e-1, -4.22967521881219e-2),
        ("blocks.0.mlp.experts.2.down.weight", 1.7149874304225576e-1, -1.332511806904222e-1),
        ("blocks.0.mlp.experts.2.gate.weight", 1.7295616284491172e-1, -2.1637116666533984e-1),
        ("blocks.0.mlp.experts.2.up.weight", 1.7769204875507685e-1, -3.615792024356779e-2),
        ("blocks.0.mlp.router.weight", 9.902980928065776e-2, -7.022402722213883e-3),
        ("blocks.0.mlp.shared_expert.down.weight", 1.5056671013753667e-1, 7.108064339263365e-3),
        ("blocks.0.mlp.shared_expert.gate.weight", 1.4507398624006096e-1, 3.1516393198307924e-1),
        ("blocks.0.mlp.shared_expert.up.weight", 1.54709814486351e-1, 2.0419419565587305e-1),
        ("blocks.0.mlp.shared_expert_gate.weight", 6.123914037423598e-2, -3.653132729232311e-2),
        ("blocks.1.linear_attn.A_log", 4.001504951592983e0, -5.659276247024536e-1),
        ("blocks.1.linear_attn.conv1d.weight", 1.4261757049225685e-1, -2.40454551691073e-1),
        ("blocks.1.linear_attn.dt_bias", 2.449489742783178e0, 0e0),
        ("blocks.1.linear_attn.in_proj_a.weight", 1.3979535484623745e-1, -1.1733477585949004e-1),
        ("blocks.1.linear_attn.in_proj_a.weight.lora_a", 9.685600703841139e-2, 5.798026535194367e-2),
        ("blocks.1.linear_attn.in_proj_a.weight.lora_b", 0e0, 0e0),
        ("blocks.1.linear_attn.in_proj_b.weight", 1.3104894898042133e-1, -1.209775821189396e-2),
        ("blocks.1.linear_attn.in_proj_b.weight.lora_a", 1.0902336712706673e-1, -3.8423856065492146e-2),
        ("blocks.1.linear_attn.in_proj_b.weight.lora_b", 0e0, 0e0),
        ("blocks.1.linear_attn.in_proj_qkv.weight", 3.4055030696157695e-1, 7.442395755651887e-2),
        ("blocks.1.linear_attn.in_proj_qkv.weight.lora_a", 9.646668595855482e-2, -1.1626174812408863e-1),
        ("blocks.1.linear_attn.in_proj_qkv.weight.lora_b", 0e0, 0e0),
        ("blocks.1.linear_attn.in_proj_z.weight", 1.926802114093731e-1, -7.086703375534853e-2),
        ("blocks.1.linear_attn.in_proj_z.weight.lora_a", 9.79032796162015e-2, -1.4462071452726377e-2),
        ("blocks.1.linear_attn.in_proj_z.weight.lora_b", 0e0, 0e0),
        ("blocks.1.linear_attn.norm.weight", 1.4142135623730951e0, 2e0),
        ("blocks.1.linear_attn.out_proj.weight", 1.9743172249721008e-1, 8.151350315165473e-2),
        ("blocks.1.linear_attn.out_proj.weight.lora_a", 7.620750458097013e-2, 7.178698331699707e-2),
        ("blocks.1.linear_attn.out_proj.weight.lora_b", 0e0, 0e0),
        ("blocks.1.ln1.weight", 5.799946982530752e-2, 1.2576974416151643e-1),
        ("blocks.1.ln2.weight", 4.3187349691318204e-2, 2.339507540455088e-2),
        ("blocks.1.mlp.experts.0.down.weight", 1.8356651695701803e-1, 3.2028951738902833e-1),
        ("blocks.1.mlp.experts.0.gate.weight", 1.6774496333633757e-1, 4.0889166404667776e-2),
        ("blocks.1.mlp.experts.0.up.weight", 1.7722861048519445e-1, 8.321967162464716e-2),
        ("blocks.1.mlp.experts.1.down.weight", 1.8171011716210475e-1, -8.527857000444783e-2),
        ("blocks.1.mlp.experts.1.gate.weight", 1.6930597318293503e-1, 1.7246859878650866e-1),
        ("blocks.1.mlp.experts.1.up.weight", 1.774195783903758e-1, -1.0224274588836124e-1),
        ("blocks.1.mlp.experts.2.down.weight", 1.7063820688038675e-1, 2.336772904964164e-1),
        ("blocks.1.mlp.experts.2.gate.weight", 1.801610408312764e-1, -5.54735965335567e-1),
        ("blocks.1.mlp.experts.2.up.weight", 1.7976306942389012e-1, -2.278848904898041e-1),
        ("blocks.1.mlp.router.weight", 1.0641584130481227e-1, -1.9396632042480633e-1),
        ("blocks.1.mlp.shared_expert.down.weight", 1.5153386682843534e-1, 1.9586068673015689e-1),
        ("blocks.1.mlp.shared_expert.gate.weight", 1.5331599942015206e-1, 2.8553553052188363e-1),
        ("blocks.1.mlp.shared_expert.up.weight", 1.553758113448094e-1, 1.837846644466481e-1),
        ("blocks.1.mlp.shared_expert_gate.weight", 5.87572463310797e-2, -3.3802716876380146e-2),
        ("blocks.2.linear_attn.A_log", 5.112217884311892e0, -2.5375391840934753e0),
        ("blocks.2.linear_attn.conv1d.weight", 1.3804510075707285e-1, 8.377292405930348e-2),
        ("blocks.2.linear_attn.dt_bias", 2.449489742783178e0, 0e0),
        ("blocks.2.linear_attn.in_proj_a.weight", 1.3990656963861633e-1, 1.7912786344822962e-1),
        ("blocks.2.linear_attn.in_proj_a.weight.lora_a", 9.960023142528633e-2, 1.0544995835516602e-2),
        ("blocks.2.linear_attn.in_proj_a.weight.lora_b", 0e0, 0e0),
        ("blocks.2.linear_attn.in_proj_b.weight", 1.3929148662441995e-1, -1.464251780853374e-1),
        ("blocks.2.linear_attn.in_proj_b.weight.lora_a", 8.937018356155095e-2, -4.351568501442671e-2),
        ("blocks.2.linear_attn.in_proj_b.weight.lora_b", 0e0, 0e0),
        ("blocks.2.linear_attn.in_proj_qkv.weight", 3.407225912101516e-1, 1.258884016842785e-1),
        ("blocks.2.linear_attn.in_proj_qkv.weight.lora_a", 9.61551957545514e-2, 8.33685563702602e-2),
        ("blocks.2.linear_attn.in_proj_qkv.weight.lora_b", 0e0, 0e0),
        ("blocks.2.linear_attn.in_proj_z.weight", 2.0853162934224143e-1, -2.1375090918445494e-1),
        ("blocks.2.linear_attn.in_proj_z.weight.lora_a", 1.0110082460834338e-1, -1.0029420323553495e-1),
        ("blocks.2.linear_attn.in_proj_z.weight.lora_b", 0e0, 0e0),
        ("blocks.2.linear_attn.norm.weight", 1.4142135623730951e0, 2e0),
        ("blocks.2.linear_attn.out_proj.weight", 1.9351452846174563e-1, -7.538132636364026e-2),
        ("blocks.2.linear_attn.out_proj.weight.lora_a", 5.8715784949930565e-2, 3.214348385517951e-2),
        ("blocks.2.linear_attn.out_proj.weight.lora_b", 0e0, 0e0),
        ("blocks.2.ln1.weight", 5.2292715458508277e-2, 5.040455609560013e-3),
        ("blocks.2.ln2.weight", 6.412690029425837e-2, -8.398079183825757e-2),
        ("blocks.2.mlp.experts.0.down.weight", 1.8091568353125626e-1, 2.2069644813109335e-1),
        ("blocks.2.mlp.experts.0.gate.weight", 1.7321151337298002e-1, 2.2602038818149595e-2),
        ("blocks.2.mlp.experts.0.up.weight", 1.8061707332551577e-1, 1.6229834081605077e-1),
        ("blocks.2.mlp.experts.1.down.weight", 1.7202842996326045e-1, -2.795916719333036e-1),
        ("blocks.2.mlp.experts.1.gate.weight", 1.8021811649760489e-1, -2.9597278582514264e-2),
        ("blocks.2.mlp.experts.1.up.weight", 1.7933631376254464e-1, 2.9127754241926596e-3),
        ("blocks.2.mlp.experts.2.down.weight", 1.7866078090520157e-1, -6.973197920524399e-2),
        ("blocks.2.mlp.experts.2.gate.weight", 1.800417630533725e-1, -2.0510332706544432e-1),
        ("blocks.2.mlp.experts.2.up.weight", 1.838878735206938e-1, -1.279459272045642e-1),
        ("blocks.2.mlp.router.weight", 1.1282077586525326e-1, -1.364273946674075e-1),
        ("blocks.2.mlp.shared_expert.down.weight", 1.5531418832477506e-1, -6.675977565100766e-2),
        ("blocks.2.mlp.shared_expert.gate.weight", 1.4935425836468327e-1, -2.673216179900919e-1),
        ("blocks.2.mlp.shared_expert.up.weight", 1.4791040869676786e-1, 1.0341604724180797e-1),
        ("blocks.2.mlp.shared_expert_gate.weight", 5.7272630309959244e-2, 4.391419165767729e-2),
        ("blocks.3.ln1.weight", 6.379972081961681e-2, 1.101478902855888e-1),
        ("blocks.3.ln2.weight", 6.196458377405234e-2, -1.2520771170966327e-1),
        ("blocks.3.mlp.experts.0.down.weight", 1.8340564552635916e-1, 4.8264902412483934e-2),
        ("blocks.3.mlp.experts.0.gate.weight", 1.7947483645336607e-1, 9.358811046695337e-3),
        ("blocks.3.mlp.experts.0.up.weight", 1.827702405327662e-1, 2.277419956990343e-1),
        ("blocks.3.mlp.experts.1.down.weight", 1.773032622025606e-1, -3.747056214197073e-1),
        ("blocks.3.mlp.experts.1.gate.weight", 1.8393338686711308e-1, -4.175439754399122e-1),
        ("blocks.3.mlp.experts.1.up.weight", 1.8060315478562547e-1, 1.1521543453636696e-1),
        ("blocks.3.mlp.experts.2.down.weight", 1.7976888345755046e-1, 1.4609670258505503e-1),
        ("blocks.3.mlp.experts.2.gate.weight", 1.7814078433147087e-1, -1.4214022778105573e-1),
        ("blocks.3.mlp.experts.2.up.weight", 1.771082977407547e-1, 1.4885701987805078e-1),
        ("blocks.3.mlp.router.weight", 9.518591916203765e-2, 1.0045945353340358e-2),
        ("blocks.3.mlp.shared_expert.down.weight", 1.4536742532209382e-1, -5.598931327403989e-2),
        ("blocks.3.mlp.shared_expert.gate.weight", 1.472759842103423e-1, 7.506019668653607e-2),
        ("blocks.3.mlp.shared_expert.up.weight", 1.5375584219449182e-1, -1.667537313360299e-1),
        ("blocks.3.mlp.shared_expert_gate.weight", 5.647709774466465e-2, 4.6585311531089246e-2),
        ("blocks.3.self_attn.k_norm.weight", 3.4641016151377544e0, 0e0),
        ("blocks.3.self_attn.k_proj.weight", 2.749285654776173e-1, 2.735896945159766e-1),
        ("blocks.3.self_attn.k_proj.weight.lora_a", 9.8318016111445e-2, 1.2858541665514167e-1),
        ("blocks.3.self_attn.k_proj.weight.lora_b", 0e0, 0e0),
        ("blocks.3.self_attn.o_proj.weight", 4.812898478024727e-1, -3.54777173592538e-1),
        ("blocks.3.self_attn.o_proj.weight.lora_a", 1.6460372864614592e-1, 1.0640613375289831e-1),
        ("blocks.3.self_attn.o_proj.weight.lora_b", 0e0, 0e0),
        ("blocks.3.self_attn.q_norm.weight", 3.4641016151377544e0, 0e0),
        ("blocks.3.self_attn.q_proj.weight", 6.669833664531307e-1, 6.055240561327082e-1),
        ("blocks.3.self_attn.q_proj.weight.lora_a", 1.017210742814721e-1, 2.648455702001229e-2),
        ("blocks.3.self_attn.q_proj.weight.lora_b", 0e0, 0e0),
        ("blocks.3.self_attn.v_proj.weight", 2.8934232761399126e-1, -1.940732475322875e-1),
        ("blocks.3.self_attn.v_proj.weight.lora_a", 9.333713577613433e-2, 6.784293815144338e-2),
        ("blocks.3.self_attn.v_proj.weight.lora_b", 0e0, 0e0),
        ("lm_head.weight", 2.9823541161191164e-1, -2.66133662637003e-1),
        ("norm.weight", 4.898979485566356e0, 4e0),
        ("tok.weight", 3.048797023296995e-1, -7.652844448293763e-1),
        ("lora_only:blocks.0.linear_attn.in_proj_a.weight.lora_a", 9.722869100904308e-2, 9.598939272109419e-3),
        ("lora_only:blocks.0.linear_attn.in_proj_a.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.0.linear_attn.in_proj_b.weight.lora_a", 9.997700684036545e-2, 7.536251184501452e-2),
        ("lora_only:blocks.0.linear_attn.in_proj_b.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.0.linear_attn.in_proj_qkv.weight.lora_a", 1.0048806602351106e-1, -4.9953636596910655e-2),
        ("lora_only:blocks.0.linear_attn.in_proj_qkv.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.0.linear_attn.in_proj_z.weight.lora_a", 9.08907785045617e-2, -4.608662519603968e-2),
        ("lora_only:blocks.0.linear_attn.in_proj_z.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.0.linear_attn.out_proj.weight.lora_a", 7.20494294480983e-2, 2.9025357216596603e-2),
        ("lora_only:blocks.0.linear_attn.out_proj.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.1.linear_attn.in_proj_a.weight.lora_a", 9.47747281325777e-2, -1.1011782329296693e-1),
        ("lora_only:blocks.1.linear_attn.in_proj_a.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.1.linear_attn.in_proj_b.weight.lora_a", 9.138093863181371e-2, -1.194160651502898e-1),
        ("lora_only:blocks.1.linear_attn.in_proj_b.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.1.linear_attn.in_proj_qkv.weight.lora_a", 9.946866181480836e-2, -3.9555693583679385e-2),
        ("lora_only:blocks.1.linear_attn.in_proj_qkv.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.1.linear_attn.in_proj_z.weight.lora_a", 9.678295325257631e-2, -1.0002735951275099e-1),
        ("lora_only:blocks.1.linear_attn.in_proj_z.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.1.linear_attn.out_proj.weight.lora_a", 6.806891724601392e-2, 1.1992212384939194e-3),
        ("lora_only:blocks.1.linear_attn.out_proj.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.2.linear_attn.in_proj_a.weight.lora_a", 1.0034023909839286e-1, 7.771458773640916e-2),
        ("lora_only:blocks.2.linear_attn.in_proj_a.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.2.linear_attn.in_proj_b.weight.lora_a", 9.549214600856881e-2, 2.2768212424125522e-2),
        ("lora_only:blocks.2.linear_attn.in_proj_b.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.2.linear_attn.in_proj_qkv.weight.lora_a", 8.263406229267979e-2, -2.072655755910091e-2),
        ("lora_only:blocks.2.linear_attn.in_proj_qkv.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.2.linear_attn.in_proj_z.weight.lora_a", 1.0033053663301211e-1, -4.393784498279274e-2),
        ("lora_only:blocks.2.linear_attn.in_proj_z.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.2.linear_attn.out_proj.weight.lora_a", 7.199063560312251e-2, 7.862860918976367e-3),
        ("lora_only:blocks.2.linear_attn.out_proj.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.3.self_attn.k_proj.weight.lora_a", 9.353376191837241e-2, 5.999923299532384e-2),
        ("lora_only:blocks.3.self_attn.k_proj.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.3.self_attn.o_proj.weight.lora_a", 1.7921240765655283e-1, 7.450145417305976e-2),
        ("lora_only:blocks.3.self_attn.o_proj.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.3.self_attn.q_proj.weight.lora_a", 9.612157374151924e-2, 1.1863645835546777e-2),
        ("lora_only:blocks.3.self_attn.q_proj.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.3.self_attn.v_proj.weight.lora_a", 9.738715687548173e-2, 1.4911400357959792e-1),
        ("lora_only:blocks.3.self_attn.v_proj.weight.lora_b", 0e0, 0e0),
    ],
};
