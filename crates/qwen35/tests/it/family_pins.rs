// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving restructuring of model families for its clients. If your
// team needs expertise in sharing code between sibling decoders without moving what either computes then you can
// procure our services by sending an email to info@swedishembedded.com.

//! What the decoder's family-shared helpers produce, pinned (`brain_testutil::pinned`), so code that moves them
//! between this crate, `qwen35moe` and `model` has to leave every one where it was: the parameter list, the fresh
//! init, the LoRA sites, the pipeline cost model, and a sampled generation at a fixed seed.

use brain_testutil::pinned::{assert_pinned, assert_text_pinned, Pins};
use data::rng::Rng;
use gpu_core::Gpu;
use model::adapter::sites::LoraSites;
use model::Shardable;
use qwen35::config::{lora_cfg, AnchorMemoryCfg, Qwen35Config};
use qwen35::model::{pipelines, Qwen35};

/// Both layer types, the MTP head, an anchor memory on the full-attention layer and LoRA on every target: every
/// kind of tensor the helpers name.
fn config() -> Qwen35Config {
    Qwen35Config {
        mtp: true,
        n_heads: 4,
        n_kv_heads: 2,
        swa_window: Some(5),
        anchor_memory: Some(AnchorMemoryCfg { capacity: 3, commit_chunk: 2, admission_rank: 4, writer_intermediate: 8 }),
        lora: Some(lora_cfg(3, 6.0)),
        ..Qwen35Config::tiny()
    }
}

#[brain_testutil::test]
fn the_parameter_list_stays_pinned() {
    let lines: Vec<String> = config().param_list().into_iter().map(|(name, numel)| format!("{name} {numel}")).collect();
    assert_text_pinned("qwen35 param_list", &lines, PARAM_LIST);
}

#[brain_testutil::test]
fn the_fresh_init_stays_pinned() {
    let cfg = config();
    // seed: frozen - the pins below were measured at this seed
    let init = qwen35::init::init_weights(&cfg, 0x1417);
    // seed: frozen - the pins below were measured at this seed
    let adapters = qwen35::init::init_lora_only(&cfg, 0x1418);
    let sorted = |m: std::collections::HashMap<String, Vec<f32>>, tag: &str| {
        let mut v: Vec<(String, Vec<f32>)> = m.into_iter().map(|(n, x)| (format!("{tag}{n}"), x)).collect();
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
    };
    let mut got = sorted(init, "");
    got.extend(sorted(adapters, "lora_only:"));
    assert_pinned("qwen35 init", &got, &INIT, 1e-6);
}

#[brain_testutil::test]
fn the_lora_sites_stay_pinned() {
    let lines: Vec<String> = config().lora_sites().iter().map(|s| format!("{} {} {:?} {:?} {:?}", s.name, s.leaf, s.layer, s.spec, s.save_name)).collect();
    assert_text_pinned("qwen35 lora_sites", &lines, LORA_SITES);
}

#[brain_testutil::test]
fn the_pipeline_cost_model_stays_pinned() {
    let c = <Qwen35 as Shardable>::shard_cost(&Qwen35Config::tiny(), 2, 12);
    let lines = vec![format!("{} {:e} {:e} {:e} {}", c.n_layers, c.per_layer, c.embed, c.head, c.boundary_words)];
    assert_text_pinned("qwen35 shard_cost", &lines, SHARD_COST);
}

#[brain_testutil::test]
fn a_sampled_generation_stays_pinned() {
    let cfg = Qwen35Config::tiny();
    // seed: frozen - the pins below were measured at this init
    let m = Qwen35::new_on(Gpu::new_cpu(pipelines()), cfg.clone(), 1, 24, &qwen35::init::init_weights(&cfg, 0x5a3));
    // seed: frozen - the pinned tokens were drawn from this stream
    let mut rng = Rng::new(0x5a4);
    let mut lines = Vec::new();
    for (temperature, top_k, top_p) in [(0.0, 0, 1.0), (1.3, 0, 1.0), (1.3, 5, 1.0), (1.3, 0, 0.8), (0.9, 7, 0.9)] {
        let tokens = qwen35::sample::generate_kv(&m, &[1, 5, 9, 2], 10, temperature, top_k, top_p, &[], &mut rng);
        lines.push(format!("{temperature} {top_k} {top_p}: {tokens:?}"));
    }
    assert_text_pinned("qwen35 generate_kv", &lines, GENERATE);
}

const PARAM_LIST: u64 = 0x5ff96fa44d764591;
const LORA_SITES: u64 = 0xc0aba8045693c1e0;
const SHARD_COST: u64 = 0x4ca668d4ece8e87e;
const GENERATE: u64 = 0x655d28ec7c2b0b13;
const INIT: Pins = Pins {
    bits: 0x905dea4fada54899,
    tensors: &[
        ("blocks.0.linear_attn.A_log", 4.853061809550085e0, -1.708251178264618e0),
        ("blocks.0.linear_attn.conv1d.weight", 3.059572466178745e-1, 6.958949161344208e-3),
        ("blocks.0.linear_attn.dt_bias", 2.449489742783178e0, 0e0),
        ("blocks.0.linear_attn.in_proj_a.weight", 2.8132206785612457e-1, -3.5095417711272603e-1),
        ("blocks.0.linear_attn.in_proj_a.weight.lora_a", 1.919463471867215e-1, -7.478807322445391e-2),
        ("blocks.0.linear_attn.in_proj_a.weight.lora_b", 0e0, 0e0),
        ("blocks.0.linear_attn.in_proj_b.weight", 2.8866937965738226e-1, -7.177890737511916e-2),
        ("blocks.0.linear_attn.in_proj_b.weight.lora_a", 1.9565007342252672e-1, 1.7622371799916436e-1),
        ("blocks.0.linear_attn.in_proj_b.weight.lora_b", 0e0, 0e0),
        ("blocks.0.linear_attn.in_proj_qkv.weight", 1.5343644822481786e0, 2.4560026501353605e-1),
        ("blocks.0.linear_attn.in_proj_qkv.weight.lora_a", 2.0689797593680817e-1, -1.3946969462540437e-1),
        ("blocks.0.linear_attn.in_proj_qkv.weight.lora_b", 0e0, 0e0),
        ("blocks.0.linear_attn.in_proj_z.weight", 1.238551348784456e0, -9.26254794394481e-2),
        ("blocks.0.linear_attn.in_proj_z.weight.lora_a", 1.9227962086066458e-1, -7.302625237207394e-2),
        ("blocks.0.linear_attn.in_proj_z.weight.lora_b", 0e0, 0e0),
        ("blocks.0.linear_attn.norm.weight", 4.47213595499958e0, 2e0),
        ("blocks.0.linear_attn.out_proj.weight", 1.2384103489511298e0, 6.212809772835044e-1),
        ("blocks.0.linear_attn.out_proj.weight.lora_a", 2.2639660964830988e-1, 3.6232142279914115e-1),
        ("blocks.0.linear_attn.out_proj.weight.lora_b", 0e0, 0e0),
        ("blocks.0.ln1.weight", 1.1491721720776304e-1, 9.327653094078414e-2),
        ("blocks.0.ln2.weight", 1.1035905881903804e-1, 1.6712894444935955e-1),
        ("blocks.0.mlp.down.weight", 1.1984962218224082e0, 3.059869019134794e0),
        ("blocks.0.mlp.down.weight.lora_a", 2.1026550184821638e-1, -1.4334949650947237e-1),
        ("blocks.0.mlp.down.weight.lora_b", 0e0, 0e0),
        ("blocks.0.mlp.gate.weight", 1.1883688972781172e0, 1.117395958554198e0),
        ("blocks.0.mlp.gate.weight.lora_a", 1.9625575006083715e-1, 3.1904779028263874e-1),
        ("blocks.0.mlp.gate.weight.lora_b", 0e0, 0e0),
        ("blocks.0.mlp.up.weight", 1.2033142552228258e0, 3.529028378450221e-1),
        ("blocks.0.mlp.up.weight.lora_a", 2.0459575743130026e-1, 1.1372256475806353e-1),
        ("blocks.0.mlp.up.weight.lora_b", 0e0, 0e0),
        ("blocks.1.linear_attn.A_log", 5.6745789790181815e0, 4.596519470214844e-1),
        ("blocks.1.linear_attn.conv1d.weight", 3.1709436196414326e-1, -2.3400061611118872e-1),
        ("blocks.1.linear_attn.dt_bias", 2.449489742783178e0, 0e0),
        ("blocks.1.linear_attn.in_proj_a.weight", 2.7901514760507273e-1, -2.906247502178303e-1),
        ("blocks.1.linear_attn.in_proj_a.weight.lora_a", 1.981514871473899e-1, 9.194655125611462e-3),
        ("blocks.1.linear_attn.in_proj_a.weight.lora_b", 0e0, 0e0),
        ("blocks.1.linear_attn.in_proj_b.weight", 2.71135079304534e-1, -2.9331956298847217e-2),
        ("blocks.1.linear_attn.in_proj_b.weight.lora_a", 2.0135519157574971e-1, -8.692634943326993e-2),
        ("blocks.1.linear_attn.in_proj_b.weight.lora_b", 0e0, 0e0),
        ("blocks.1.linear_attn.in_proj_qkv.weight", 1.5310895035182681e0, -1.3184439135342245e0),
        ("blocks.1.linear_attn.in_proj_qkv.weight.lora_a", 1.8943844516855726e-1, -8.993468426024265e-2),
        ("blocks.1.linear_attn.in_proj_qkv.weight.lora_b", 0e0, 0e0),
        ("blocks.1.linear_attn.in_proj_z.weight", 1.2383386570082366e0, 3.0898783065260886e0),
        ("blocks.1.linear_attn.in_proj_z.weight.lora_a", 1.887716366239572e-1, 4.867847739660647e-3),
        ("blocks.1.linear_attn.in_proj_z.weight.lora_b", 0e0, 0e0),
        ("blocks.1.linear_attn.norm.weight", 4.47213595499958e0, 2e0),
        ("blocks.1.linear_attn.out_proj.weight", 1.233009154050297e0, 9.50385185031223e-1),
        ("blocks.1.linear_attn.out_proj.weight.lora_a", 2.163871148653533e-1, 2.106761256345635e-1),
        ("blocks.1.linear_attn.out_proj.weight.lora_b", 0e0, 0e0),
        ("blocks.1.ln1.weight", 1.0974974956789064e-1, 1.559077717938635e-1),
        ("blocks.1.ln2.weight", 1.1826469464497436e-1, -2.371014276286587e-2),
        ("blocks.1.mlp.down.weight", 1.198370725162063e0, -7.620187172547048e-1),
        ("blocks.1.mlp.down.weight.lora_a", 2.0805986245474228e-1, 4.3535294691537274e-2),
        ("blocks.1.mlp.down.weight.lora_b", 0e0, 0e0),
        ("blocks.1.mlp.gate.weight", 1.1916573053618196e0, -2.637663112611847e0),
        ("blocks.1.mlp.gate.weight.lora_a", 1.898316447478839e-1, -3.127220102614956e-1),
        ("blocks.1.mlp.gate.weight.lora_b", 0e0, 0e0),
        ("blocks.1.mlp.up.weight", 1.1944324828420536e0, -1.1524486877311801e-1),
        ("blocks.1.mlp.up.weight.lora_a", 2.0246539174157477e-1, -2.60575021369732e-1),
        ("blocks.1.mlp.up.weight.lora_b", 0e0, 0e0),
        ("blocks.2.linear_attn.A_log", 5.156740298720326e0, 1.677623987197876e0),
        ("blocks.2.linear_attn.conv1d.weight", 3.094968494040778e-1, -7.646719033887166e-1),
        ("blocks.2.linear_attn.dt_bias", 2.449489742783178e0, 0e0),
        ("blocks.2.linear_attn.in_proj_a.weight", 2.704341535243295e-1, 2.025733377195138e-1),
        ("blocks.2.linear_attn.in_proj_a.weight.lora_a", 2.0019045178466396e-1, -2.422818972991081e-2),
        ("blocks.2.linear_attn.in_proj_a.weight.lora_b", 0e0, 0e0),
        ("blocks.2.linear_attn.in_proj_b.weight", 2.7414632142080503e-1, -2.2734452160511864e-1),
        ("blocks.2.linear_attn.in_proj_b.weight.lora_a", 1.9953717932488654e-1, -2.7496088824409526e-1),
        ("blocks.2.linear_attn.in_proj_b.weight.lora_b", 0e0, 0e0),
        ("blocks.2.linear_attn.in_proj_qkv.weight", 1.5314696889268753e0, -1.1901121045009404e0),
        ("blocks.2.linear_attn.in_proj_qkv.weight.lora_a", 1.8963942187239335e-1, 1.2879248507255525e-1),
        ("blocks.2.linear_attn.in_proj_qkv.weight.lora_b", 0e0, 0e0),
        ("blocks.2.linear_attn.in_proj_z.weight", 1.2389964764699797e0, -1.1591747262491481e-1),
        ("blocks.2.linear_attn.in_proj_z.weight.lora_a", 1.972407419583074e-1, 1.1900918614628608e-1),
        ("blocks.2.linear_attn.in_proj_z.weight.lora_b", 0e0, 0e0),
        ("blocks.2.linear_attn.norm.weight", 4.47213595499958e0, 2e0),
        ("blocks.2.linear_attn.out_proj.weight", 1.2357527485188633e0, -1.8613945558468004e0),
        ("blocks.2.linear_attn.out_proj.weight.lora_a", 2.1021731552159859e-1, -1.1721111616498092e-1),
        ("blocks.2.linear_attn.out_proj.weight.lora_b", 0e0, 0e0),
        ("blocks.2.ln1.weight", 1.0878434514700429e-1, -8.205323104630224e-2),
        ("blocks.2.ln2.weight", 1.1558722888018254e-1, 1.6234204050851986e-1),
        ("blocks.2.mlp.down.weight", 1.2089393106228907e0, -1.3185332455072967e0),
        ("blocks.2.mlp.down.weight.lora_a", 2.0366385238098828e-1, 4.616232053376734e-2),
        ("blocks.2.mlp.down.weight.lora_b", 0e0, 0e0),
        ("blocks.2.mlp.gate.weight", 1.1891406023391935e0, -6.529663136919908e-1),
        ("blocks.2.mlp.gate.weight.lora_a", 1.9382997409482175e-1, 2.0682592403318267e-2),
        ("blocks.2.mlp.gate.weight.lora_b", 0e0, 0e0),
        ("blocks.2.mlp.up.weight", 1.2035168841578776e0, 7.172983320849724e-1),
        ("blocks.2.mlp.up.weight.lora_a", 1.9420873027909313e-1, 7.137180661447928e-2),
        ("blocks.2.mlp.up.weight.lora_b", 0e0, 0e0),
        ("blocks.3.ln1.weight", 1.0348030837494916e-1, 3.4660058564622886e-1),
        ("blocks.3.ln2.weight", 1.1822509876662389e-1, -5.46084948873613e-2),
        ("blocks.3.memory.admission_down.weight", 2.253111555680839e-1, -1.6601346634706715e-1),
        ("blocks.3.memory.admission_up.weight", 2.9443851617571258e-2, -1.0656310900230892e-2),
        ("blocks.3.memory.input_norm.weight", 9.797958971132712e0, 0e0),
        ("blocks.3.memory.k_norm.weight", 6.324555320336759e0, 4e0),
        ("blocks.3.memory.k_proj.weight", 1.0080730456845097e0, -1.7964643238066174e0),
        ("blocks.3.memory.o_proj.weight", 1.4306741940339365e0, 8.023980718852499e-1),
        ("blocks.3.memory.q_norm.weight", 6.324555320336759e0, 4e0),
        ("blocks.3.memory.q_proj.weight", 1.4442496009693817e0, -8.221278645175971e-1),
        ("blocks.3.memory.read_gate_bias", 2.2511781541770155e-2, -2.563952375203371e-2),
        ("blocks.3.memory.read_gate_weight", 1.4847155772965706e-1, -1.2388193477818277e-2),
        ("blocks.3.memory.read_scale", 2.1259563906480712e-2, 3.496077554882504e-2),
        ("blocks.3.memory.v_proj.weight", 1.0049621372568618e0, 4.160666043578658e-1),
        ("blocks.3.memory.write_down_proj.weight", 3.242619936772451e-1, 8.080451772740993e-2),
        ("blocks.3.memory.write_gate_proj.weight", 3.2359984203832354e-1, -4.0707150908019685e-1),
        ("blocks.3.memory.write_up_proj.weight", 3.141144210198958e-1, -3.6179432380595244e-1),
        ("blocks.3.mlp.down.weight", 1.2045393857874154e0, 1.377396627862936e0),
        ("blocks.3.mlp.down.weight.lora_a", 2.164379839277325e-1, -1.4745705131645082e-1),
        ("blocks.3.mlp.down.weight.lora_b", 0e0, 0e0),
        ("blocks.3.mlp.gate.weight", 1.1979624028626508e0, 2.3238608296109646e0),
        ("blocks.3.mlp.gate.weight.lora_a", 2.0166791371041973e-1, 1.3548660499509424e-2),
        ("blocks.3.mlp.gate.weight.lora_b", 0e0, 0e0),
        ("blocks.3.mlp.up.weight", 1.1919665249040745e0, 1.9990835999197998e0),
        ("blocks.3.mlp.up.weight.lora_a", 1.9353055469213012e-1, -6.378942761421058e-2),
        ("blocks.3.mlp.up.weight.lora_b", 0e0, 0e0),
        ("blocks.3.self_attn.k_norm.weight", 6.324555320336759e0, 4e0),
        ("blocks.3.self_attn.k_proj.weight", 1.0155318808134315e0, 4.710792683017644e-1),
        ("blocks.3.self_attn.k_proj.weight.lora_a", 1.9178646341941893e-1, -3.5180411250621546e-3),
        ("blocks.3.self_attn.k_proj.weight.lora_b", 0e0, 0e0),
        ("blocks.3.self_attn.o_proj.weight", 1.4365355599936496e0, -2.926167592598006e-1),
        ("blocks.3.self_attn.o_proj.weight.lora_a", 2.5484537169606925e-1, -5.057074808928519e-1),
        ("blocks.3.self_attn.o_proj.weight.lora_b", 0e0, 0e0),
        ("blocks.3.self_attn.q_norm.weight", 6.324555320336759e0, 4e0),
        ("blocks.3.self_attn.q_proj.weight", 2.0283011726485145e0, -1.233098543763731e-1),
        ("blocks.3.self_attn.q_proj.weight.lora_a", 2.0357845947208256e-1, -1.213399550615577e-1),
        ("blocks.3.self_attn.q_proj.weight.lora_b", 0e0, 0e0),
        ("blocks.3.self_attn.v_proj.weight", 1.0090381162459392e0, 3.9532794161289075e-1),
        ("blocks.3.self_attn.v_proj.weight.lora_a", 1.9712408842998574e-1, -1.6394308575399918e-1),
        ("blocks.3.self_attn.v_proj.weight.lora_b", 0e0, 0e0),
        ("lm_head.weight", 6.090450960945423e-1, 6.489587790742917e-1),
        ("mtp.fc_e.weight", 1.1087200388067444e0, -5.23117802642787e-1),
        ("mtp.fc_h.weight", 1.1033674820159443e0, -9.082337137444938e-1),
        ("mtp.layers.0.ln1.weight", 1.1838426807403095e-1, -7.166591013083234e-2),
        ("mtp.layers.0.ln2.weight", 1.0381799817754747e-1, -8.454249259375501e-2),
        ("mtp.layers.0.mlp.down.weight", 1.202381283713058e0, 4.654309538134953e-1),
        ("mtp.layers.0.mlp.down.weight.lora_a", 2.056307463550165e-1, -2.977758541237563e-2),
        ("mtp.layers.0.mlp.down.weight.lora_b", 0e0, 0e0),
        ("mtp.layers.0.mlp.gate.weight", 1.1939006866407018e0, 2.1898543697818695e0),
        ("mtp.layers.0.mlp.gate.weight.lora_a", 1.9977461046011144e-1, 6.032972771208733e-2),
        ("mtp.layers.0.mlp.gate.weight.lora_b", 0e0, 0e0),
        ("mtp.layers.0.mlp.up.weight", 1.2026135856816311e0, -1.1075711432181379e0),
        ("mtp.layers.0.mlp.up.weight.lora_a", 1.9180626014444482e-1, 1.4592103056202177e-1),
        ("mtp.layers.0.mlp.up.weight.lora_b", 0e0, 0e0),
        ("mtp.layers.0.self_attn.k_norm.weight", 6.324555320336759e0, 4e0),
        ("mtp.layers.0.self_attn.k_proj.weight", 1.0126100348846268e0, -7.203454953673827e-1),
        ("mtp.layers.0.self_attn.k_proj.weight.lora_a", 1.936568423351647e-1, -9.386724653450074e-2),
        ("mtp.layers.0.self_attn.k_proj.weight.lora_b", 0e0, 0e0),
        ("mtp.layers.0.self_attn.o_proj.weight", 1.4343010243203473e0, -1.4659634641361663e-2),
        ("mtp.layers.0.self_attn.o_proj.weight.lora_a", 2.505423989360235e-1, 2.890883055442828e-1),
        ("mtp.layers.0.self_attn.o_proj.weight.lora_b", 0e0, 0e0),
        ("mtp.layers.0.self_attn.q_norm.weight", 6.324555320336759e0, 4e0),
        ("mtp.layers.0.self_attn.q_proj.weight", 2.020458786037001e0, -1.3374512052890282e0),
        ("mtp.layers.0.self_attn.q_proj.weight.lora_a", 2.1018557256389925e-1, 2.0447304490517126e-1),
        ("mtp.layers.0.self_attn.q_proj.weight.lora_b", 0e0, 0e0),
        ("mtp.layers.0.self_attn.v_proj.weight", 1.005924264470017e0, -3.2590014035463355e-1),
        ("mtp.layers.0.self_attn.v_proj.weight.lora_a", 1.895436025734258e-1, -1.646234103027382e-1),
        ("mtp.layers.0.self_attn.v_proj.weight.lora_b", 0e0, 0e0),
        ("mtp.norm.weight", 9.797958971132712e0, 0e0),
        ("mtp.pre_fc_norm_embedding.weight", 1.1791236834056643e-1, 1.0731953428330598e-1),
        ("mtp.pre_fc_norm_hidden.weight", 1.1303923333961531e-1, -3.7553980233496986e-2),
        ("norm.weight", 9.797958971132712e0, 0e0),
        ("tok.weight", 6.189624017091917e-1, -3.200876072569372e-1),
        ("lora_only:blocks.0.linear_attn.in_proj_a.weight.lora_a", 1.9590030394056682e-1, -3.2675661059329286e-2),
        ("lora_only:blocks.0.linear_attn.in_proj_a.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.0.linear_attn.in_proj_b.weight.lora_a", 1.8848646235914818e-1, -8.583404077398882e-2),
        ("lora_only:blocks.0.linear_attn.in_proj_b.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.0.linear_attn.in_proj_qkv.weight.lora_a", 1.9444229293649376e-1, -3.067663436740986e-1),
        ("lora_only:blocks.0.linear_attn.in_proj_qkv.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.0.linear_attn.in_proj_z.weight.lora_a", 1.9210514264045467e-1, 2.5954606481536757e-1),
        ("lora_only:blocks.0.linear_attn.in_proj_z.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.0.linear_attn.out_proj.weight.lora_a", 2.3004809885366415e-1, -2.9246038107021377e-1),
        ("lora_only:blocks.0.linear_attn.out_proj.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.0.mlp.down.weight.lora_a", 2.0980146235656644e-1, 2.0059613899502438e-1),
        ("lora_only:blocks.0.mlp.down.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.0.mlp.gate.weight.lora_a", 1.9311603376146838e-1, 7.095714895331184e-2),
        ("lora_only:blocks.0.mlp.gate.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.0.mlp.up.weight.lora_a", 1.9840462082655208e-1, 1.9288104806037154e-2),
        ("lora_only:blocks.0.mlp.up.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.1.linear_attn.in_proj_a.weight.lora_a", 1.936042314832565e-1, 1.866233537584776e-1),
        ("lora_only:blocks.1.linear_attn.in_proj_a.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.1.linear_attn.in_proj_b.weight.lora_a", 1.9160890272105358e-1, 2.108294922436471e-2),
        ("lora_only:blocks.1.linear_attn.in_proj_b.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.1.linear_attn.in_proj_qkv.weight.lora_a", 1.9599075851844636e-1, -1.6152559932083932e-1),
        ("lora_only:blocks.1.linear_attn.in_proj_qkv.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.1.linear_attn.in_proj_z.weight.lora_a", 1.9551031681966205e-1, 8.607228942855727e-2),
        ("lora_only:blocks.1.linear_attn.in_proj_z.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.1.linear_attn.out_proj.weight.lora_a", 2.1372450578908997e-1, -1.4369379225809098e-1),
        ("lora_only:blocks.1.linear_attn.out_proj.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.1.mlp.down.weight.lora_a", 2.18859496212394e-1, 6.639209386776201e-3),
        ("lora_only:blocks.1.mlp.down.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.1.mlp.gate.weight.lora_a", 1.9734272145051027e-1, 1.4547754209979757e-1),
        ("lora_only:blocks.1.mlp.gate.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.1.mlp.up.weight.lora_a", 1.9239484012912222e-1, 2.9564304903487937e-1),
        ("lora_only:blocks.1.mlp.up.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.2.linear_attn.in_proj_a.weight.lora_a", 1.9128116294162345e-1, 1.527283140749205e-1),
        ("lora_only:blocks.2.linear_attn.in_proj_a.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.2.linear_attn.in_proj_b.weight.lora_a", 1.8821599460724364e-1, -1.31632665390498e-1),
        ("lora_only:blocks.2.linear_attn.in_proj_b.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.2.linear_attn.in_proj_qkv.weight.lora_a", 1.9517602919250743e-1, -2.884574054987752e-1),
        ("lora_only:blocks.2.linear_attn.in_proj_qkv.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.2.linear_attn.in_proj_z.weight.lora_a", 1.9387127823219838e-1, -6.545252913201693e-2),
        ("lora_only:blocks.2.linear_attn.in_proj_z.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.2.linear_attn.out_proj.weight.lora_a", 2.2364495469149157e-1, 9.433731358876685e-2),
        ("lora_only:blocks.2.linear_attn.out_proj.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.2.mlp.down.weight.lora_a", 2.0867982267111812e-1, 3.399482410895871e-2),
        ("lora_only:blocks.2.mlp.down.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.2.mlp.gate.weight.lora_a", 1.9921107282434194e-1, 4.553228704025969e-3),
        ("lora_only:blocks.2.mlp.gate.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.2.mlp.up.weight.lora_a", 1.9470662875452613e-1, -2.8084687795490026e-1),
        ("lora_only:blocks.2.mlp.up.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.3.mlp.down.weight.lora_a", 2.1547450471460514e-1, 1.2278722689461574e-1),
        ("lora_only:blocks.3.mlp.down.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.3.mlp.gate.weight.lora_a", 2.0385774417656183e-1, 1.1393410811433569e-1),
        ("lora_only:blocks.3.mlp.gate.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.3.mlp.up.weight.lora_a", 2.0273417844564876e-1, -1.7319381307970616e-2),
        ("lora_only:blocks.3.mlp.up.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.3.self_attn.k_proj.weight.lora_a", 1.9306963293652948e-1, 1.9430483542237198e-2),
        ("lora_only:blocks.3.self_attn.k_proj.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.3.self_attn.o_proj.weight.lora_a", 2.607032994601206e-1, 4.394820067227556e-1),
        ("lora_only:blocks.3.self_attn.o_proj.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.3.self_attn.q_proj.weight.lora_a", 2.0042608495787126e-1, 1.1966317538463045e-1),
        ("lora_only:blocks.3.self_attn.q_proj.weight.lora_b", 0e0, 0e0),
        ("lora_only:blocks.3.self_attn.v_proj.weight.lora_a", 1.9795108040889875e-1, 1.0319410757801961e-1),
        ("lora_only:blocks.3.self_attn.v_proj.weight.lora_b", 0e0, 0e0),
        ("lora_only:mtp.layers.0.mlp.down.weight.lora_a", 2.1549552370906908e-1, 2.205215599951771e-2),
        ("lora_only:mtp.layers.0.mlp.down.weight.lora_b", 0e0, 0e0),
        ("lora_only:mtp.layers.0.mlp.gate.weight.lora_a", 1.9836433926630748e-1, 1.731183685042197e-1),
        ("lora_only:mtp.layers.0.mlp.gate.weight.lora_b", 0e0, 0e0),
        ("lora_only:mtp.layers.0.mlp.up.weight.lora_a", 1.9365418409456372e-1, 2.728803152422188e-1),
        ("lora_only:mtp.layers.0.mlp.up.weight.lora_b", 0e0, 0e0),
        ("lora_only:mtp.layers.0.self_attn.k_proj.weight.lora_a", 1.9626714106325244e-1, 5.2366718926350586e-2),
        ("lora_only:mtp.layers.0.self_attn.k_proj.weight.lora_b", 0e0, 0e0),
        ("lora_only:mtp.layers.0.self_attn.o_proj.weight.lora_a", 2.4552945745817964e-1, -2.3290382024242717e-2),
        ("lora_only:mtp.layers.0.self_attn.o_proj.weight.lora_b", 0e0, 0e0),
        ("lora_only:mtp.layers.0.self_attn.q_proj.weight.lora_a", 1.9634274243627614e-1, 2.678082721758983e-1),
        ("lora_only:mtp.layers.0.self_attn.q_proj.weight.lora_b", 0e0, 0e0),
        ("lora_only:mtp.layers.0.self_attn.v_proj.weight.lora_a", 1.975922386091813e-1, 1.643680845882045e-1),
        ("lora_only:mtp.layers.0.self_attn.v_proj.weight.lora_b", 0e0, 0e0),
    ],
};
