// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! LoRA training mechanism: with the base **frozen**, training only the low-rank
//! adapters (A,B) via the gradchecked device trainer drives the flow-matching
//! loss down, and the adapter round-trips through save/load. Needs a GPU:
//! `-- --device gpu` (uses the real `DeviceTrainer` path, ModelGradsF32).

use std::collections::HashMap;

use s3dit::grad::Weights;
use s3dit::lora::{LoraAdapter, HostLoraCfg};
use s3dit::modelgrad::{Cfg, ModelWeights};
use s3dit::train::{Batch, DeviceTrainer};

fn rng(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f64 / (1u64 << 24) as f64 - 0.5) * 2.0
    }
}
fn vof(n: usize, r: &mut impl FnMut() -> f64, s: f64) -> Vec<f64> {
    (0..n).map(|_| r() * s).collect()
}
fn gain(n: usize, r: &mut impl FnMut() -> f64, s: f64) -> Vec<f64> {
    (0..n).map(|_| 1.0 + r() * s).collect()
}
fn cfg() -> Cfg {
    Cfg { dim: 16, nh: 2, n_layers: 2, n_refiner: 1, cap_feat_dim: 12, in_channels: 4, patch: 2, h: 4, w: 4, ncap: 3, t_scale: 1000.0 }
}
fn block_w(c: &Cfg, r: &mut impl FnMut() -> f64) -> Weights {
    let (dim, hd, hidden, cdim) = (c.dim, c.dim / c.nh, c.dim * 8 / 3, c.dim.min(256));
    Weights {
        wq: vof(dim * dim, r, 0.1), wk: vof(dim * dim, r, 0.1), wv: vof(dim * dim, r, 0.1), wo: vof(dim * dim, r, 0.1),
        w1: vof(hidden * dim, r, 0.1), w2: vof(dim * hidden, r, 0.1), w3: vof(hidden * dim, r, 0.1),
        nq: gain(hd, r, 0.05), nk: gain(hd, r, 0.05),
        an1: gain(dim, r, 0.05), an2: gain(dim, r, 0.05), fn1: gain(dim, r, 0.05), fn2: gain(dim, r, 0.05),
        adaln_w: vof(4 * dim * cdim, r, 0.05), adaln_b: vof(4 * dim, r, 0.05),
    }
}
fn init(c: &Cfg, r: &mut impl FnMut() -> f64) -> ModelWeights {
    let (dim, cdim, pd) = (c.dim, c.dim.min(256), c.patch_dim());
    ModelWeights {
        t0_w: vof(1024 * 256, r, 0.05), t0_b: vof(1024, r, 0.02), t2_w: vof(cdim * 1024, r, 0.05), t2_b: vof(cdim, r, 0.02),
        xemb_w: vof(dim * pd, r, 0.1), xemb_b: vof(dim, r, 0.02),
        capn_w: gain(c.cap_feat_dim, r, 0.05), cap1_w: vof(dim * c.cap_feat_dim, r, 0.1), cap1_b: vof(dim, r, 0.02),
        noise_ref: (0..c.n_refiner).map(|_| block_w(c, r)).collect(),
        ctx_ref: (0..c.n_refiner).map(|_| block_w(c, r)).collect(),
        main: (0..c.n_layers).map(|_| block_w(c, r)).collect(),
        fadaln_w: vof(dim * cdim, r, 0.05), fadaln_b: vof(dim, r, 0.02), flin_w: vof(pd * dim, r, 0.05), flin_b: vof(pd, r, 0.02),
    }
}
fn batch(c: &Cfg, r: &mut impl FnMut() -> f64) -> Batch {
    let half = (c.dim / c.nh) / 2;
    Batch {
        latent: vof(c.in_channels * c.h * c.w, r, 1.0),
        cap: vof(c.ncap * c.cap_feat_dim, r, 1.0),
        t: 0.3,
        img_cos: (0..c.n_img() * half).map(|i| (i as f64 * 0.2).cos()).collect(),
        img_sin: (0..c.n_img() * half).map(|i| (i as f64 * 0.2).sin()).collect(),
        cap_cos: (0..c.ncap * half).map(|i| (i as f64 * 0.2).cos()).collect(),
        cap_sin: (0..c.ncap * half).map(|i| (i as f64 * 0.2).sin()).collect(),
        target: vof(c.n_img() * c.patch_dim(), r, 1.0),
    }
}

#[brain_testutil::test]
fn lora_only_overfits_with_base_frozen() {
    if !brain_testutil::device::device().is_gpu() {
        brain_testutil::skip_unavailable("pass `-- --device gpu` (needs a GPU) for the LoRA training test");
        return;
    }
    let c = cfg();
    let mut r = rng(0x51a7);
    let base = init(&c, &mut r).to_f32(); // FROZEN — never mutated below
    let b = batch(&c, &mut r);
    let tr = DeviceTrainer::new(c);
    let lc = HostLoraCfg::new(8, 0); // seed: fixed adapter init keeps the numeric checks reproducible
    let mut ad = LoraAdapter::new(&c, lc);

    // B=0 at init → adapter is a no-op → same loss as the bare base.
    let (l_base, _) = tr.grads(&base, &b);
    let (l0, _) = tr.grads(&ad.apply(&base), &b);
    assert!((l_base - l0).abs() / l_base.max(1e-9) < 1e-6, "fresh adapter must be a no-op ({l_base} vs {l0})");

    let mut last = l0;
    let mut lmin = l0;
    let mut early = l0; // loss after the first 10 steps
    for i in 0..120 {
        let (loss, g) = tr.grads(&ad.apply(&base), &b);
        ad.step(&g, 0.03);
        lmin = lmin.min(loss);
        if i == 9 {
            early = loss;
        }
        last = loss;
    }
    // A rank-r adapter that only touches the `main` blocks' 7 linears (refiners /
    // embedders / adaLN / norms / final layer stay frozen) can't fully fit an
    // arbitrary target — it converges to a capacity floor and then jitters around
    // it. The mechanism is proven by a clear loss drop that then holds: gradients
    // flow through the weave into A,B and Adam updates them.
    eprintln!("LoRA-only overfit: loss {l0:.5} -> {last:.5} (min {lmin:.5}, {:.2}× lower)", l0 / lmin.max(1e-12));
    assert!(lmin < 0.75 * l0, "LoRA-only training barely moved the loss (min {lmin:.4} vs {l0:.4})");
    assert!(early < 0.9 * l0, "loss did not drop early ({early:.4} after 10 steps vs {l0:.4})");
    assert!(last < 0.85 * l0, "final loss did not hold near the floor ({last:.4} vs {l0:.4})");

    // Save/load round-trip: reloaded adapter reproduces the same effective weights.
    let tensors: HashMap<String, (Vec<usize>, Vec<f32>)> =
        ad.to_tensors().into_iter().map(|(n, s, d)| (n, (s, d))).collect();
    let re = LoraAdapter::from_tensors(&c, lc, &tensors).expect("reload");
    let (wa, wb) = (ad.apply(&base), re.apply(&base));
    let diff = wa.main[0].wq.iter().zip(&wb.main[0].wq).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(diff < 1e-6, "adapter save/load changed the weights (max diff {diff:.2e})");
    eprintln!("LoRA adapter save/load round-trips ({} tensors).", ad.to_tensors().len());
}

/// What the adapter wrapper computes, pinned (`brain_testutil::pinned`; `-- --param pins=exact` requires every bit):
/// a fresh adapter's draw, two steps on fixed gradients, the effective weights, and the file-format contract - the
/// exact bytes `finetune::save_adapter` writes for a fixed adapter and what reads back from them. Host-only: the
/// gradients are fixed values, not a device backward.
#[brain_testutil::test]
fn the_adapter_init_training_apply_and_file_stay_pinned() {
    use brain_testutil::pinned::{assert_pinned, assert_tensors_pinned, file_digest, lcg_fill};
    use s3dit::grad::GradsF32;
    use s3dit::modelgrad::ModelGradsF32;
    let c = cfg();
    let mut r = rng(0x51a7);
    let base = init(&c, &mut r).to_f32();
    let mut ad = LoraAdapter::new(&c, HostLoraCfg::new(2, 7)); // seed: frozen - the pins below were measured at this seed
    assert_tensors_pinned("s3dit adapter init", &ad.to_tensors(), 0xfc7aa41707a05197, &LIFE_INIT, 1e-6);
    for step in 0..2u64 {
        let w = ad.apply(&base);
        let block = |l: usize, b: &s3dit::grad::WeightsF32| {
            let fill = |v: &Vec<f32>, k: u64| lcg_fill(v.len(), 1000 * step + 10 * l as u64 + k);
            GradsF32 { wq: fill(&b.wq, 1), wk: fill(&b.wk, 2), wv: fill(&b.wv, 3), wo: fill(&b.wo, 4), w1: fill(&b.w1, 5), w2: fill(&b.w2, 6), w3: fill(&b.w3, 7), nq: vec![], nk: vec![], an1: vec![], an2: vec![], fn1: vec![], fn2: vec![], adaln_w: vec![], adaln_b: vec![], dx: vec![], dc: vec![] }
        };
        let g = ModelGradsF32 {
            t0_w: vec![], t0_b: vec![], t2_w: vec![], t2_b: vec![], xemb_w: vec![], xemb_b: vec![], capn_w: vec![], cap1_w: vec![], cap1_b: vec![],
            noise_ref: vec![], ctx_ref: vec![],
            main: w.main.iter().enumerate().map(|(l, b)| block(l, b)).collect(),
            fadaln_w: vec![], fadaln_b: vec![], flin_w: vec![], flin_b: vec![],
        };
        ad.step(&g, 5e-3);
    }
    assert_tensors_pinned("s3dit adapter trained", &ad.to_tensors(), 0xfc7aa41707a05197, &LIFE_TRAINED, 1e-5);
    let w = ad.apply(&base);
    let applied: Vec<f32> = w.main.iter().flat_map(|b| [&b.wq, &b.wk, &b.wv, &b.wo, &b.w1, &b.w2, &b.w3].into_iter().flatten().copied()).collect();
    assert_pinned("s3dit adapter apply", &[("main".to_string(), applied)], &LIFE_APPLIED, 1e-5);

    let mut tensors = ad.to_tensors();
    let mut seed = 0x5EED;
    for (_, _, values) in tensors.iter_mut() {
        seed += 1;
        *values = lcg_fill(values.len(), seed);
    }
    let file = brain_testutil::Scratch::file("s3dit-adapter-pins", "safetensors");
    s3dit::finetune::save_adapter(file.as_str(), &tensors, 2, 3.0).expect("save");
    let bytes = file_digest(file.as_str());
    assert!(bytes == 0xa29af3b965537e11, "save_adapter's bytes moved ({bytes:#018x}): files written before would no longer be the files written now");
    let f = model::adapter::pair_file::read(file.as_str(), "z-image-lora").expect("read");
    let loaded = LoraAdapter::from_tensors(&c, HostLoraCfg::loaded(f.rank, f.alpha), &f.map()).expect("load");
    assert_tensors_pinned("s3dit adapter file", &loaded.to_tensors(), 0xfc7aa41707a05197, &LIFE_FILE, 0.0);
}

const LIFE_INIT: brain_testutil::pinned::Pins = brain_testutil::pinned::Pins {
    bits: 0x39f3be31cbdbe6e4,
    tensors: &[
        ("#0", 9.31054932569538e-2, 1.5527010819641873e-1),
        ("#1", 0e0, 0e0),
        ("#2", 1.0860393440235067e-1, -7.134371947904583e-2),
        ("#3", 0e0, 0e0),
        ("#4", 9.988886775727775e-2, 2.3244797834195197e-2),
        ("#5", 0e0, 0e0),
        ("#6", 1.3226772709435072e-1, 4.007506067864597e-2),
        ("#7", 0e0, 0e0),
        ("#8", 1.2169584783377839e-1, -1.0595340329382452e-1),
        ("#9", 0e0, 0e0),
        ("#10", 1.7482341766693077e-1, 1.9568267030990683e-2),
        ("#11", 0e0, 0e0),
        ("#12", 1.1273044205202498e-1, 1.4790755120338872e-1),
        ("#13", 0e0, 0e0),
        ("#14", 1.1926193090697008e-1, 1.794947092421353e-1),
        ("#15", 0e0, 0e0),
        ("#16", 1.3194062983539617e-1, -9.495483215141576e-2),
        ("#17", 0e0, 0e0),
        ("#18", 9.912551921362663e-2, -1.870090791489929e-1),
        ("#19", 0e0, 0e0),
        ("#20", 8.388228074368693e-2, -9.151390637271106e-3),
        ("#21", 0e0, 0e0),
        ("#22", 1.3431156215759174e-1, -2.041951639112085e-1),
        ("#23", 0e0, 0e0),
        ("#24", 1.8959650341712425e-1, 5.618684200453572e-2),
        ("#25", 0e0, 0e0),
        ("#26", 1.0138817757491354e-1, 4.063648082956206e-2),
        ("#27", 0e0, 0e0),
    ],
};
const LIFE_TRAINED: brain_testutil::pinned::Pins = brain_testutil::pinned::Pins {
    bits: 0xda89378d06f5ee24,
    tensors: &[
        ("#0", 9.998232118961406e-2, 1.77593897562474e-1),
        ("#1", 4.5088078755928324e-2, 6.081765051931143e-2),
        ("#2", 1.1492778774357117e-1, -5.6460983701981604e-2),
        ("#3", 4.337540612672366e-2, -2.4450246011838317e-2),
        ("#4", 1.067795189042727e-1, 2.3244555573910475e-2),
        ("#5", 4.525856295447581e-2, 3.6274283891543746e-2),
        ("#6", 1.3071324086380945e-1, 1.0311195394024253e-2),
        ("#7", 4.1448637575822914e-2, 1.746002142317593e-2),
        ("#8", 1.20185023074034e-1, -1.2827714439481497e-1),
        ("#9", 6.655692958912927e-2, -6.781696109101176e-2),
        ("#10", 1.7922483064497008e-1, 1.2127033900469542e-2),
        ("#11", 4.552078896557484e-2, -2.1153434179723263e-2),
        ("#12", 1.1787896744189372e-1, 1.3302446343004704e-1),
        ("#13", 7.115503782779306e-2, -5.0121317617595196e-2),
        ("#14", 1.2262117581143156e-1, 1.7949573043733835e-1),
        ("#15", 4.251634186506986e-2, 3.6693711299449205e-2),
        ("#16", 1.3846168488758714e-1, -8.751377137377858e-2),
        ("#17", 4.788696470558115e-2, -1.147082052193582e-2),
        ("#18", 9.483765154971195e-2, -1.3491999660618603e-1),
        ("#19", 3.552706559210534e-2, -4.644917603582144e-2),
        ("#20", 7.664399552463604e-2, -2.4034430854953825e-2),
        ("#21", 4.0589528451862526e-2, 2.474214183166623e-3),
        ("#22", 1.3921146455335937e-1, -2.1907824836671352e-1),
        ("#23", 7.433711567558325e-2, -5.632578628137708e-3),
        ("#24", 1.9108856494938065e-1, 4.874706966802478e-2),
        ("#25", 4.2116123694565674e-2, -4.197418922558427e-3),
        ("#26", 1.0217151759521437e-1, 1.087142201140523e-2),
        ("#27", 6.93543145111334e-2, -8.630090416409075e-2),
    ],
};
const LIFE_APPLIED: brain_testutil::pinned::Pins = brain_testutil::pinned::Pins {
    bits: 0x3a539de6663e6a86,
    tensors: &[
        ("main", 4.49711544558548e0, -4.454445487384874e0),
    ],
};
const LIFE_FILE: brain_testutil::pinned::Pins = brain_testutil::pinned::Pins {
    bits: 0x40948a28043e246e,
    tensors: &[
        ("#0", 1.5384577091052976e0, -2.5460745692253113e0),
        ("#1", 1.6365623598406478e0, 1.979069709777832e0),
        ("#2", 1.6261217390399958e0, -4.957859516143799e-1),
        ("#3", 1.654992062328608e0, 1.029358446598053e0),
        ("#4", 1.8331327630090632e0, 2.554502546787262e0),
        ("#5", 1.5406528048236594e0, 1.0796471238136292e0),
        ("#6", 1.5200657702146618e0, 6.047912836074829e-1),
        ("#7", 1.600819754972991e0, 1.2993556261062622e-1),
        ("#8", 1.6262447468030967e0, -2.3449201583862305e0),
        ("#9", 2.975461720750187e0, -2.0053906440734863e0),
        ("#10", 2.5251167883485524e0, 1.1148958206176758e0),
        ("#11", 1.5151764639700902e0, -7.694870829582214e-1),
        ("#12", 1.7452744807284197e0, 1.7556570172309875e0),
        ("#13", 2.605017793537377e0, 9.475755095481873e0),
        ("#14", 1.778299679458337e0, 2.8059458136558533e0),
        ("#15", 1.6046206824690226e0, 2.331089973449707e0),
        ("#16", 1.7638575117790138e0, 1.8562344312667847e0),
        ("#17", 1.6699190359100475e0, 3.8137876987457275e-1),
        ("#18", 1.712739506482924e0, 9.065229892730713e-1),
        ("#19", 1.5955666211168293e0, -5.683327317237854e-1),
        ("#20", 1.5570408366607502e0, 9.568114280700684e-1),
        ("#21", 1.63243536248941e0, 3.4819559454917908e0),
        ("#22", 1.6545221857665642e0, -9.928995966911316e-1),
        ("#23", 2.6137005801905477e0, 1.6786189079284668e0),
        ("#24", 2.675494177950585e0, -2.0109421014785767e-1),
        ("#25", 1.836105032223096e0, 5.825331807136536e-1),
        ("#26", 1.5166875873954637e0, -8.923227190971375e-1),
        ("#27", 2.5148151139222636e0, -8.402353525161743e-1),
    ],
};
