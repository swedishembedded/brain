// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The three parts of the LoRA gate for the video-only LTX DiT: **exact
//! no-op at init**, **measured descent**, and **fold-vs-apply
//! bit-equality**. Plus the base staying frozen and a save/load round trip.
//!
//! Bit-equality (not "close") is the right bar here because LTX fuses
//! nothing at this milestone: every adapter pair covers a whole `[out, in]`
//! tensor at offset 0, so `apply` (add into the host training weights) and
//! `fold_into_tensors` (add into the inference tensor map) perform the
//! identical additions in the identical order. Any difference at all would
//! mean the two walks disagree about which tensor is which - the defect
//! that trains `k` into `q` and still produces plausible output.

use std::collections::HashMap;

use ltxv::dit::dit_tensor_manifest;
use ltxv::lora::{LoraAdapter, HostLoraCfg};
use ltxv::modelgrad::{grads, make_flow_batch, Batch, Cfg, LatentGrid, ModelWeights};
use ltxv::LtxDitConfig;
use vae::blocks::Tensors;

fn tiny_ltx() -> LtxDitConfig {
    LtxDitConfig::tiny()
}

fn synthetic_weights(cfg: &LtxDitConfig) -> Tensors {
    let mut t: Tensors = HashMap::new();
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    for (name, shape) in dit_tensor_manifest(cfg) {
        let n: usize = shape.iter().product();
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            v.push(0.2 * (((state >> 33) as u32) as f32 / (1u64 << 31) as f32 - 0.5));
        }
        if name.contains("q_norm") || name.contains("k_norm") {
            for x in v.iter_mut() {
                *x += 1.0;
            }
        }
        t.insert(name, (shape, v));
    }
    t
}

fn fixed_batch(cfg: &Cfg) -> Batch<f32> {
    let x0: Vec<f32> = (0..cfg.t * cfg.in_channels).map(|i| ((i % 23) as f32 / 23.0 - 0.5) * 1.1).collect();
    let noise: Vec<f32> = (0..x0.len()).map(|i| ((i % 13) as f32 / 13.0 - 0.5) * 0.8).collect();
    let ctx: Vec<f32> = (0..cfg.context_len * cfg.dim).map(|i| ((i % 7) as f32 / 7.0 - 0.5) * 1.4).collect();
    make_flow_batch(cfg, &LatentGrid::line(cfg.t, 24.0), &x0, &ctx, 0.5, &noise, None)
}

#[brain_testutil::test]
fn lora_is_a_no_op_at_init_then_descends_with_the_base_frozen() {
    let cfg = Cfg::tiny();
    let ts = synthetic_weights(&tiny_ltx());
    let base = ModelWeights::from_tensors(&cfg, &ts).expect("host weights");
    let mut ad = LoraAdapter::new(&cfg, HostLoraCfg::new(4, 0)); // seed: fixed adapter init keeps the numeric checks reproducible

    // 1. exact no-op at init: B = 0, so W_eff is the base BIT for BIT.
    assert!(ad.apply(&base) == base, "a fresh adapter must not change a single weight");

    let b = fixed_batch(&cfg);
    let (l0, _) = grads(&cfg, &ad.apply(&base), &b);
    let mut last = l0;
    for step in 0..40 {
        let w_eff = ad.apply(&base);
        let (l, g) = grads(&cfg, &w_eff, &b);
        ad.step(&g, 3e-3);
        if step % 10 == 0 {
            println!("  lora step {step:>3}  loss {l:.6}");
        }
        last = l;
    }
    println!("lora: loss {l0:.6} -> {last:.6} over 40 steps (rank 4, lr 3e-3)");
    assert!(last < l0 * 0.9, "LoRA training must descend: {l0} -> {last}");

    // 2. the base is frozen: `apply` clones, so the original is untouched.
    let base_again = ModelWeights::from_tensors(&cfg, &ts).expect("host weights");
    assert!(base == base_again, "the base weights must not move during LoRA training");
}

#[brain_testutil::test]
fn folding_into_the_inference_tensors_equals_applying_to_the_training_weights() {
    let cfg = Cfg::tiny();
    let ltx_cfg = tiny_ltx();
    let ts = synthetic_weights(&ltx_cfg);
    let base = ModelWeights::from_tensors(&cfg, &ts).expect("host weights");

    // Train a few steps so B is non-zero - folding zeros would prove nothing.
    let mut ad = LoraAdapter::new(&cfg, HostLoraCfg::new(4, 0)); // seed: fixed adapter init keeps the numeric checks reproducible
    let b = fixed_batch(&cfg);
    for _ in 0..3 {
        let (_l, g) = grads(&cfg, &ad.apply(&base), &b);
        ad.step(&g, 5e-3);
    }

    let applied = ad.apply(&base);
    let mut folded_ts = ts.clone();
    ad.fold_into_tensors(&mut folded_ts).expect("fold");
    let folded = ModelWeights::from_tensors(&cfg, &folded_ts).expect("host weights");
    assert!(applied == folded, "fold-into-tensors and apply-to-weights must be bit-equal");
    assert!(applied != base, "3 LoRA steps must have moved the effective weights");

    // A missing base tensor is an error BY NAME, not a silent skip - and the
    // map comes back PRISTINE, not half folded.
    let mut broken = ts.clone();
    broken.remove("transformer_blocks.1.attn2.to_v.weight");
    let before = broken.clone();
    let e = ad.fold_into_tensors(&mut broken).expect_err("a missing tensor must fail");
    assert!(e.contains("transformer_blocks.1.attn2.to_v.weight"), "{e}");
    assert!(broken == before, "a rejected fold must leave every other tensor untouched");
}

#[brain_testutil::test]
fn an_adapter_round_trips_through_the_checkpoint_container() {
    let cfg = Cfg::tiny();
    let ts = synthetic_weights(&tiny_ltx());
    let base = ModelWeights::from_tensors(&cfg, &ts).expect("host weights");
    let mut ad = LoraAdapter::new(&cfg, HostLoraCfg::new(4, 0)); // seed: fixed adapter init keeps the numeric checks reproducible
    let b = fixed_batch(&cfg);
    for _ in 0..2 {
        let (_l, g) = grads(&cfg, &ad.apply(&base), &b);
        ad.step(&g, 5e-3);
    }
    let dir = std::env::temp_dir().join(format!("ltxv-lora-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("tmp dir");
    let path = dir.join("adapter.brain");
    let p = path.to_str().expect("utf-8 path");
    ltxv::lora::save_adapter(p, &ad).expect("save");
    let back = ltxv::lora::load_adapter(p, &cfg).expect("reload");
    assert_eq!(back.rank(), ad.rank());
    assert!(ad.apply(&base) == back.apply(&base), "a reloaded adapter must produce the same effective weights");
    let _ = std::fs::remove_dir_all(&dir);
}

/// What the adapter wrapper computes, pinned (`brain_testutil::pinned`; `-- --param pins=exact` requires every bit):
/// a fresh adapter's draw, two real training steps, the trained adapter folded into the inference tensors, and the
/// file-format contract - the exact bytes `save_adapter` writes for a fixed adapter and what `load_adapter` reads back.
#[brain_testutil::test]
fn the_adapter_init_training_fold_and_file_stay_pinned() {
    use brain_testutil::pinned::{assert_pinned, assert_tensors_pinned, concat_sorted, file_digest, lcg_fill};
    let cfg = Cfg::tiny();
    let ts = synthetic_weights(&tiny_ltx());
    let base = ModelWeights::from_tensors(&cfg, &ts).expect("host weights");
    let b = fixed_batch(&cfg);
    let mut ad = LoraAdapter::new(&cfg, HostLoraCfg::new(2, 7)); // seed: frozen - the pins below were measured at this seed
    assert_tensors_pinned("ltxv adapter init", &ad.to_tensors(), 0xc38785ee73f87eb5, &LIFE_INIT, 1e-6);
    for _ in 0..2 {
        let (_l, g) = grads(&cfg, &ad.apply(&base), &b);
        ad.step(&g, 5e-3);
    }
    assert_tensors_pinned("ltxv adapter trained", &ad.to_tensors(), 0xc38785ee73f87eb5, &LIFE_TRAINED, 1e-5);
    let mut folded = ts.clone();
    ad.fold_into_tensors(&mut folded).expect("fold");
    assert_pinned("ltxv adapter fold", &concat_sorted(&folded), &LIFE_FOLDED, 1e-5);

    let mut tensors = ad.to_tensors();
    let mut seed = 0x5EED;
    for (_, _, values) in tensors.iter_mut() {
        seed += 1;
        *values = lcg_fill(values.len(), seed);
    }
    let fixed = LoraAdapter::from_tensors(&cfg, HostLoraCfg::loaded(2, 3.0), &tensors.into_iter().map(|(n, shape, v)| (n, (shape, v))).collect()).expect("build");
    let file = brain_testutil::Scratch::file("ltxv-adapter-pins", "safetensors");
    ltxv::lora::save_adapter(file.as_str(), &fixed).expect("save");
    let bytes = file_digest(file.as_str());
    assert!(bytes == 0x21403de6e2550c8b, "save_adapter's bytes moved ({bytes:#018x}): files written before would no longer be the files written now");
    let loaded = ltxv::lora::load_adapter(file.as_str(), &cfg).expect("load");
    assert_tensors_pinned("ltxv adapter file", &loaded.to_tensors(), 0xc38785ee73f87eb5, &LIFE_FILE, 0.0);
}

const LIFE_INIT: brain_testutil::pinned::Pins = brain_testutil::pinned::Pins {
    bits: 0xc7530bf5fc2964bc,
    tensors: &[
        ("#0", 2.1894288062147002e-1, 1.517311309435172e-1),
        ("#1", 0e0, 0e0),
        ("#2", 2.2684715544104753e-1, -5.200151991994062e-1),
        ("#3", 0e0, 0e0),
        ("#4", 2.251998293905885e-1, -1.9851059651409741e-1),
        ("#5", 0e0, 0e0),
        ("#6", 2.30572373489048e-1, 7.257825238048099e-2),
        ("#7", 0e0, 0e0),
        ("#8", 2.3145526364621666e-1, 2.813652424811153e-1),
        ("#9", 0e0, 0e0),
        ("#10", 2.2886500498411216e-1, 3.629435283510247e-1),
        ("#11", 0e0, 0e0),
        ("#12", 2.462042996258728e-1, 1.2094854027964175e-2),
        ("#13", 0e0, 0e0),
        ("#14", 2.1495170702390373e-1, -2.71704122191295e-1),
        ("#15", 0e0, 0e0),
        ("#16", 2.270706299408265e-1, 5.226591341197491e-1),
        ("#17", 0e0, 0e0),
        ("#18", 4.3902783774717713e-1, 3.489176446128113e-1),
        ("#19", 0e0, 0e0),
        ("#20", 2.1815914782876258e-1, -2.8039401552814525e-1),
        ("#21", 0e0, 0e0),
        ("#22", 2.2466040690442282e-1, 6.825695772567997e-2),
        ("#23", 0e0, 0e0),
        ("#24", 2.3254749027922034e-1, -3.077754872647347e-1),
        ("#25", 0e0, 0e0),
        ("#26", 2.3733560687029553e-1, 1.8155835742072668e-1),
        ("#27", 0e0, 0e0),
        ("#28", 2.2241096523055973e-1, -4.314094976944034e-1),
        ("#29", 0e0, 0e0),
        ("#30", 2.0886234257207992e-1, 1.1293793774711958e-2),
        ("#31", 0e0, 0e0),
        ("#32", 2.1913176818864033e-1, 9.236283407153678e-2),
        ("#33", 0e0, 0e0),
        ("#34", 2.3532100595939404e-1, 8.908623053139308e-2),
        ("#35", 0e0, 0e0),
        ("#36", 1.9815378559066543e-1, -1.1386620957637206e-1),
        ("#37", 0e0, 0e0),
        ("#38", 4.656228677770606e-1, -7.105783895240165e-1),
        ("#39", 0e0, 0e0),
    ],
};
const LIFE_TRAINED: brain_testutil::pinned::Pins = brain_testutil::pinned::Pins {
    bits: 0x132753d921961615,
    tensors: &[
        ("#0", 2.3115893723870198e-1, 1.8887187272775918e-1),
        ("#1", 1.130628750905942e-1, 3.982573002576828e-2),
        ("#2", 2.3977180159694614e-1, -5.351641883607954e-1),
        ("#3", 1.1291913737778539e-1, 8.126796875149012e-2),
        ("#4", 2.360000008524457e-1, -1.912777847610414e-1),
        ("#5", 1.1271869901442509e-1, -2.152192648500204e-1),
        ("#6", 2.3814161618624347e-1, 1.4699150691740215e-1),
        ("#7", 1.1260945431777412e-1, 9.939835034310818e-2),
        ("#8", 2.3524572263075094e-1, 2.593009867705405e-1),
        ("#9", 1.1255185164378144e-1, 1.82402063626796e-1),
        ("#10", 2.3967200184726298e-1, 3.850378622300923e-1),
        ("#11", 1.1194028533893999e-1, -1.540465373545885e-2),
        ("#12", 2.5411455751021805e-1, 1.8980016466230154e-2),
        ("#13", 1.1286335159009199e-1, -8.062752988189459e-2),
        ("#14", 2.2206359119224592e-1, -2.9370919638313353e-1),
        ("#15", 1.1197317130353551e-1, -8.937651384621859e-2),
        ("#16", 2.4172545182774258e-1, 5.598996460903436e-1),
        ("#17", 2.2565455892872627e-1, -5.555716878734529e-2),
        ("#18", 4.58192093881943e-1, 3.6476359027437866e-1),
        ("#19", 1.1303990470378866e-1, 1.1990614794194698e-1),
        ("#20", 2.305294331063196e-1, -2.802443446125835e-1),
        ("#21", 1.1286580072188254e-1, 5.8908021077513695e-2),
        ("#22", 2.3939480453783596e-1, 9.815868129953742e-2),
        ("#23", 1.1280178603390426e-1, -1.1997361108660698e-1),
        ("#24", 2.3980754799591572e-1, -3.7863849429413676e-1),
        ("#25", 1.1307066111234804e-1, -8.034323435276747e-2),
        ("#26", 2.4619801304805547e-1, 1.4445104612968862e-1),
        ("#27", 1.1259378561795373e-1, -1.364103052765131e-1),
        ("#28", 2.3242682655074565e-1, -4.515475204680115e-1),
        ("#29", 1.128515028614255e-1, -1.1905521713197231e-1),
        ("#30", 2.2049990269798805e-1, -6.872402969747782e-3),
        ("#31", 1.1257487381830532e-1, 1.5974940545856953e-1),
        ("#32", 2.2848464782662173e-1, 1.2276891176588833e-1),
        ("#33", 1.1231000168483692e-1, -1.5005204640328884e-1),
        ("#34", 2.390357936161265e-1, 1.2015131441876292e-1),
        ("#35", 1.1165004774399853e-1, -1.5478058997541666e-1),
        ("#36", 2.0676908583756576e-1, -8.406473824288696e-2),
        ("#37", 2.2606151080374878e-1, 1.9891722407191992e-1),
        ("#38", 4.7682230904556067e-1, -6.150491099106148e-1),
        ("#39", 1.129611786150238e-1, -7.410310208797455e-4),
    ],
};
const LIFE_FOLDED: brain_testutil::pinned::Pins = brain_testutil::pinned::Pins {
    bits: 0x349d7348a012cbf4,
    tensors: &[
        ("68 tensors", 3.511936931154633e1, 1.1284003685371772e1),
    ],
};
const LIFE_FILE: brain_testutil::pinned::Pins = brain_testutil::pinned::Pins {
    bits: 0x643f031a180fb02a,
    tensors: &[
        ("#0", 3.1313501722674864e0, -1.7960070371627808e0),
        ("#1", 3.3022834511904695e0, 2.924787402153015e0),
        ("#2", 3.169108291610529e0, -4.354417562484741e0),
        ("#3", 3.2144502679244344e0, 5.366376996040344e0),
        ("#4", 3.4173959508871574e0, 1.0871717929840088e0),
        ("#5", 3.3042422007645404e0, 8.079671263694763e-1),
        ("#6", 3.2454609656744275e0, 2.528761565685272e0),
        ("#7", 3.034929067688305e0, 1.2495563626289368e0),
        ("#8", 3.389756815613236e0, -1.0296488404273987e0),
        ("#9", 3.518058695116123e0, 1.6911459565162659e0),
        ("#10", 3.239184590982471e0, 2.4119409322738647e0),
        ("#11", 3.3899452387982434e0, -8.672642707824707e-1),
        ("#12", 3.548163828700418e0, 4.8535303473472595e0),
        ("#13", 3.332998460541586e0, 7.574325323104858e0),
        ("#14", 3.378503610918515e0, 3.2951200008392334e0),
        ("#15", 3.1679448294282957e0, 1.0159148573875427e0),
        ("#16", 3.4396294689949385e0, -2.632904648780823e-1),
        ("#17", 6.589327440247244e0, -1.1772198617458344e1),
        ("#18", 6.710264546753383e0, -1.1839320957660675e1),
        ("#19", 3.4610603941707243e0, -4.100906491279602e0),
        ("#20", 3.2722013526764493e0, 3.619888663291931e0),
        ("#21", 3.175189596605869e0, 1.3406832218170166e0),
        ("#22", 3.3031678777630744e0, -9.385216236114502e-1),
        ("#23", 3.211563412826326e0, 7.822728157043457e-1),
        ("#24", 3.2102318910423713e0, -2.496931731700897e0),
        ("#25", 3.383569554195774e0, -3.7761374711990356e0),
        ("#26", 3.098644579321165e0, -4.0553425550460815e0),
        ("#27", 3.1816069738605033e0, 1.6654520630836487e0),
        ("#28", 3.405763974591831e0, 3.862471580505371e-1),
        ("#29", 3.302935175439577e0, 1.1070420145988464e0),
        ("#30", 3.3951442137596266e0, -1.721630096435547e-1),
        ("#31", 3.2347252606685855e0, 5.486314296722412e-1),
        ("#32", 3.0395936607510894e0, -2.730573534965515e0),
        ("#33", 3.2984466986360506e0, -9.778916835784912e-3),
        ("#34", 3.3761542608565587e0, 1.7110161185264587e0),
        ("#35", 3.139783993423776e0, 3.431810677051544e0),
        ("#36", 3.256021345585511e0, 2.152606189250946e0),
        ("#37", 6.754816427899809e0, -1.1463290452957153e-1),
        ("#38", 6.41427207596239e0, 4.818246304988861e0),
        ("#39", 3.195411597919404e0, -6.850101947784424e-1),
    ],
};
