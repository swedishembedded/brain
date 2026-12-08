// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! LoRA training mechanism for FLUX.2, tiny-config end-to-end on the host f32
//! trainer (no VAE/text-encoder — random latents + ctx): with the base
//! **frozen**, training only the low-rank A,B via the gradchecked
//! [`flux2::modelgrad::grads`] path drives the flow-matching loss down over a
//! fixed 2-sample synthetic batch; the adapter round-trips through
//! checkpoint save/load; and `fold_into_tensors` reproduces `apply` exactly
//! through the fused inference layout (proving the row/column offsets match
//! the build-time split) while changing the forward output. No GPU.

use flux2::lora::{load_adapter, save_adapter, LoraAdapter, HostLoraCfg};
use flux2::modelgrad::{forward, grads, init_model, make_flow_batch, Batch, Cfg, ModelWeights};

fn rng(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f64 / (1u64 << 24) as f64 - 0.5) * 2.0
    }
}

fn batch(c: &Cfg, sigma: f64, r: &mut impl FnMut() -> f64) -> Batch<f32> {
    let x0: Vec<f32> = (0..c.n_img() * c.in_channels).map(|_| r() as f32).collect();
    let ctx: Vec<f32> = (0..c.txt_len * c.context_in_dim).map(|_| r() as f32).collect();
    let noise: Vec<f32> = (0..x0.len()).map(|_| r() as f32).collect();
    make_flow_batch(c, &x0, &ctx, sigma, &noise)
}

/// The tiny [`flux2::Flux2Config`] whose manifest matches [`Cfg::tiny`]
/// (mlp_ratio 0.75 → mlp_hidden 12).
fn tiny_fc() -> flux2::Flux2Config {
    flux2::Flux2Config {
        in_channels: 4,
        context_in_dim: 6,
        hidden: 16,
        n_heads: 2,
        depth_double: 2,
        depth_single: 2,
        mlp_ratio: 0.75,
        axes_dim: [2, 2, 2, 2],
        txt_len: 3,
        ..flux2::Flux2Config::klein_4b()
    }
}

fn manifest_tensors(fc: &flux2::Flux2Config, seed: u64) -> flux2::Tensors {
    let mut r = rng(seed);
    let mut ts = flux2::Tensors::new();
    for (name, shape) in fc.tensor_manifest() {
        let n: usize = shape.iter().product();
        // qk-norm scales centred at 1, everything else small around 0
        let (base, scale) = if name.ends_with("norm.scale") { (1.0, 0.1) } else { (0.0, 0.2) };
        let data: Vec<f32> = (0..n).map(|_| (base + r() * scale) as f32).collect();
        ts.insert(name, (shape, data));
    }
    ts
}

#[brain_testutil::test]
fn lora_only_descends_with_base_frozen_and_roundtrips() {
    let c = Cfg::tiny();
    let base = init_model::<f32>(&c, 0x51a7); // FROZEN — never mutated below
    let mut r = rng(0xfeed_0001);
    let batches = [batch(&c, 0.35, &mut r), batch(&c, 0.7, &mut r)]; // fixed 2-sample set
    let lc = HostLoraCfg::new(4, 0); // seed: fixed adapter init keeps the numeric checks reproducible
    let mut ad = LoraAdapter::new(&c, lc);

    // B=0 at init → adapter is a no-op → same loss as the bare base.
    let (l_base, _) = grads(&c, &base, &batches[0]);
    let (l0, _) = grads(&c, &ad.apply(&base), &batches[0]);
    assert!(
        (l_base - l0).abs() / l_base.max(1e-9) < 1e-6,
        "fresh adapter must be a no-op ({l_base} vs {l0})"
    );

    // ~50 steps on the fixed pair; loss must clearly descend and hold.
    let mean0: f64 = batches.iter().map(|b| grads(&c, &ad.apply(&base), b).0).sum::<f64>() / 2.0;
    let mut last = mean0;
    let mut lmin = mean0;
    for i in 0..50 {
        let b = &batches[i % 2];
        let (_, g) = grads(&c, &ad.apply(&base), b);
        ad.step(&g, 0.02);
        let mean: f64 = batches.iter().map(|b| grads(&c, &ad.apply(&base), b).0).sum::<f64>() / 2.0;
        lmin = lmin.min(mean);
        last = mean;
    }
    eprintln!("FLUX.2 LoRA-only training: loss {mean0:.5} -> {last:.5} (min {lmin:.5})");
    assert!(lmin < 0.75 * mean0, "LoRA-only training barely moved the loss (min {lmin:.4} vs {mean0:.4})");
    assert!(last < 0.85 * mean0, "final loss did not hold near the floor ({last:.4} vs {mean0:.4})");

    // Save/load round-trip through the checkpoint container: reloaded adapter
    // reproduces the same effective weights.
    let path = std::env::temp_dir().join(format!("flux2_lora_test_{}.safetensors", std::process::id()));
    let path = path.to_str().unwrap().to_string();
    save_adapter(&path, &ad).expect("save");
    let re = load_adapter(&path, &c).expect("reload");
    std::fs::remove_file(&path).ok();
    assert_eq!(re.rank(), ad.rank());
    assert!((re.alpha() - ad.alpha()).abs() < 1e-6);
    let (wa, wb) = (ad.apply(&base), re.apply(&base));
    let diff = wa.dbl[0].img.wq.iter().zip(&wb.dbl[0].img.wq).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    let diff2 = wa.sgl[0].wo_b.iter().zip(&wb.sgl[0].wo_b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(diff.max(diff2) < 1e-7, "adapter save/load changed the weights (max diff {diff:.2e}/{diff2:.2e})");
    eprintln!("FLUX.2 LoRA adapter save/load round-trips ({} tensors).", ad.to_tensors().len());

    // fold_into_tensors: folding the trained adapter into the fused inference
    // tensors (a) changes the forward output and (b) matches `apply` exactly —
    // the fold's fused row/column offsets equal the build-time split.
    let fc = tiny_fc();
    let mut ts = manifest_tensors(&fc, 0xD00D);
    // `from_tensors` consumes the map, and this test needs `ts` again after
    // the fold, so the pre-fold extraction gets a copy (tiny config).
    let base_ts = ModelWeights::from_tensors(&c, &mut ts.clone()).unwrap();
    let b = &batches[0];
    let (out_before, _) = forward(&c, &base_ts, &b.inputs(), model::saved::SavedPolicy::Keep).unwrap();
    ad.fold_into_tensors(&mut ts).expect("fold");
    let folded = ModelWeights::from_tensors(&c, &mut ts).unwrap();
    let (out_after, _) = forward(&c, &folded, &b.inputs(), model::saved::SavedPolicy::Keep).unwrap();
    let max_change = out_before.iter().zip(&out_after).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_change > 1e-4, "folding a trained adapter did not change the forward output");
    let applied = ad.apply(&base_ts);
    let (out_applied, _) = forward(&c, &applied, &b.inputs(), model::saved::SavedPolicy::Keep).unwrap();
    let max_dev = out_applied.iter().zip(&out_after).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_dev < 1e-5, "fold_into_tensors diverges from apply (max dev {max_dev:.2e})");
    eprintln!("fold_into_tensors changes the forward (max Δ {max_change:.3e}) and matches apply (dev {max_dev:.1e}).");
}

/// `--lora-scale` must reach a **brain-native** adapter.
///
/// The CLI parses the flag into `AdapterSpec::scale` and the third-party
/// `.safetensors` branch honours it, but the brain-native branch used to fold
/// the adapter at whatever `alpha/r` the checkpoint header happened to carry
/// and drop the caller's strength silently. An identity or style adapter
/// trained on a handful of images is routinely too strong at its shipped
/// alpha, and dialling it down at inference is the only mitigation that does
/// not mean retraining - so a strength the model ignores is worse than no
/// strength at all.
///
/// The contract: folding at strength `s` moves every base weight exactly `s`
/// times as far as folding at `1.0`, `1.0` is unchanged from today, and `0`
/// reproduces the base bit-for-bit.
#[brain_testutil::test]
fn lora_strength_scales_a_brain_native_fold() {
    let c = Cfg::tiny();
    let fc = tiny_fc();
    let mut ad = LoraAdapter::new(&c, HostLoraCfg::new(4, 0)); // seed: fixed adapter init keeps the numeric checks reproducible
    // A fresh adapter is B=0, i.e. a no-op fold; train one step so the deltas
    // are non-zero and a scale has something to act on.
    let mut r = rng(0xBEEF);
    let b = batch(&c, 0.5, &mut r);
    let base = init_model::<f32>(&c, 0x51a7);
    let (_, g) = grads(&c, &ad.apply(&base), &b);
    ad.step(&g, 1e-1);

    let fold_at = |s: f32| {
        let mut ts = manifest_tensors(&fc, 0xD00D);
        ad.fold_into_tensors_at(&mut ts, s).expect("fold");
        ts
    };
    let key = "double_blocks.0.img_attn.qkv.weight";
    let base_ts = manifest_tensors(&fc, 0xD00D);
    let b0 = base_ts.get(key).unwrap().1.clone();
    let (one, half, zero) = (fold_at(1.0), fold_at(0.5), fold_at(0.0));

    let d1: Vec<f32> = one.get(key).unwrap().1.iter().zip(&b0).map(|(a, b)| a - b).collect();
    let dh: Vec<f32> = half.get(key).unwrap().1.iter().zip(&b0).map(|(a, b)| a - b).collect();
    let d0: Vec<f32> = zero.get(key).unwrap().1.iter().zip(&b0).map(|(a, b)| a - b).collect();

    let mag = d1.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(mag > 1e-6, "the trained adapter must move the base at strength 1.0 (max |delta| {mag:.2e})");
    let dev = dh.iter().zip(&d1).map(|(h, o)| (h - 0.5 * o).abs()).fold(0.0f32, f32::max);
    assert!(dev < 1e-6 * mag.max(1.0), "strength 0.5 must halve the delta (max dev {dev:.2e})");
    let z = d0.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert_eq!(z, 0.0, "strength 0 must reproduce the base exactly");
}

/// What the adapter wrapper computes, pinned (`brain_testutil::pinned`; `-- --param pins=exact` requires every bit):
/// a fresh adapter's draw, two real training steps, the trained adapter folded into the inference tensors, and the
/// file-format contract - the exact bytes `save_adapter` writes for a fixed adapter and what `load_adapter` reads back.
#[brain_testutil::test]
fn the_adapter_init_training_fold_and_file_stay_pinned() {
    use brain_testutil::pinned::{assert_pinned, assert_tensors_pinned, concat_sorted, file_digest, lcg_fill};
    let cfg = Cfg::tiny();
    let base = init_model::<f32>(&cfg, 0x51a7);
    let mut r = rng(0xBEEF);
    let b = batch(&cfg, 0.5, &mut r);
    let mut ad = LoraAdapter::new(&cfg, HostLoraCfg::new(2, 7)); // seed: frozen - the pins below were measured at this seed
    assert_tensors_pinned("flux2 adapter init", &ad.to_tensors(), 0x68ef1fa875e15a21, &LIFE_INIT, 1e-6);
    for _ in 0..2 {
        let (_l, g) = grads(&cfg, &ad.apply(&base), &b);
        ad.step(&g, 5e-3);
    }
    assert_tensors_pinned("flux2 adapter trained", &ad.to_tensors(), 0x68ef1fa875e15a21, &LIFE_TRAINED, 1e-5);
    let mut folded = manifest_tensors(&tiny_fc(), 0xD00D);
    ad.fold_into_tensors(&mut folded).expect("fold");
    assert_pinned("flux2 adapter fold", &concat_sorted(&folded), &LIFE_FOLDED, 1e-5);

    let mut tensors = ad.to_tensors();
    let mut seed = 0x5EED;
    for (_, _, values) in tensors.iter_mut() {
        seed += 1;
        *values = lcg_fill(values.len(), seed);
    }
    let fixed = LoraAdapter::from_tensors(&cfg, HostLoraCfg::loaded(2, 3.0), &tensors.into_iter().map(|(n, _, v)| (n, v)).collect()).expect("build");
    let file = brain_testutil::Scratch::file("flux2-adapter-pins", "safetensors");
    save_adapter(file.as_str(), &fixed).expect("save");
    let bytes = file_digest(file.as_str());
    assert!(bytes == 0x5aff2a4c31f52821, "save_adapter's bytes moved ({bytes:#018x}): files written before would no longer be the files written now");
    let loaded = load_adapter(file.as_str(), &cfg).expect("load");
    assert_tensors_pinned("flux2 adapter file", &loaded.to_tensors(), 0x68ef1fa875e15a21, &LIFE_FILE, 0.0);
}

const LIFE_INIT: brain_testutil::pinned::Pins = brain_testutil::pinned::Pins {
    bits: 0xcf65fd0b23372da1,
    tensors: &[
        ("#0", 6.122077403036481e-2, 7.291362204705365e-2),
        ("#1", 0e0, 0e0),
        ("#2", 6.513930576215739e-2, 6.534397079303744e-2),
        ("#3", 0e0, 0e0),
        ("#4", 7.001518868250453e-2, -1.2406057270709425e-1),
        ("#5", 0e0, 0e0),
        ("#6", 6.68201453752783e-2, -7.716045511187986e-4),
        ("#7", 0e0, 0e0),
        ("#8", 5.797459009087766e-2, -9.768429939867929e-3),
        ("#9", 0e0, 0e0),
        ("#10", 7.085864359224017e-2, -1.0004903038498014e-1),
        ("#11", 0e0, 0e0),
        ("#12", 4.797905746726376e-2, 2.6136507989576785e-2),
        ("#13", 0e0, 0e0),
        ("#14", 6.63773582974916e-2, 9.580348123563454e-2),
        ("#15", 0e0, 0e0),
        ("#16", 6.095997785371348e-2, 1.5056381758768111e-2),
        ("#17", 0e0, 0e0),
        ("#18", 7.371210768344484e-2, -1.920268643880263e-2),
        ("#19", 0e0, 0e0),
        ("#20", 6.826746308686651e-2, -8.401205949485302e-2),
        ("#21", 0e0, 0e0),
        ("#22", 6.606330800134004e-2, 1.5874139704101253e-1),
        ("#23", 0e0, 0e0),
        ("#24", 5.575627340915738e-2, -7.096129929414019e-2),
        ("#25", 0e0, 0e0),
        ("#26", 5.393668315285004e-2, 2.114253133186139e-2),
        ("#27", 0e0, 0e0),
        ("#28", 6.931358705662863e-2, -1.5880902064964175e-2),
        ("#29", 0e0, 0e0),
        ("#30", 7.068172564108773e-2, -1.3704047491773963e-1),
        ("#31", 0e0, 0e0),
        ("#32", 6.493740484302536e-2, 1.8120741755410563e-2),
        ("#33", 0e0, 0e0),
        ("#34", 6.456421410272499e-2, 6.042941380292177e-2),
        ("#35", 0e0, 0e0),
        ("#36", 6.6332903003291e-2, -6.058555067284033e-2),
        ("#37", 0e0, 0e0),
        ("#38", 6.090573376303241e-2, 3.0616584495874122e-2),
        ("#39", 0e0, 0e0),
        ("#40", 4.399948592897181e-2, -9.184271024423651e-3),
        ("#41", 0e0, 0e0),
        ("#42", 6.419990102477946e-2, -6.428121530188946e-2),
        ("#43", 0e0, 0e0),
        ("#44", 6.298498456716513e-2, -8.39432671200484e-2),
        ("#45", 0e0, 0e0),
        ("#46", 5.8642716656507e-2, 4.532473374274559e-2),
        ("#47", 0e0, 0e0),
        ("#48", 7.638392484059678e-2, 3.1733347539557144e-2),
        ("#49", 0e0, 0e0),
        ("#50", 7.069483012772754e-2, -3.940205494291149e-2),
        ("#51", 0e0, 0e0),
        ("#52", 6.926451502288385e-2, 4.487378057092428e-3),
        ("#53", 0e0, 0e0),
        ("#54", 4.9551378626941374e-2, -3.7238461925880983e-2),
        ("#55", 0e0, 0e0),
        ("#56", 6.768488353088299e-2, 1.689819227613043e-2),
        ("#57", 0e0, 0e0),
        ("#58", 6.484526106312917e-2, 1.547537926599034e-1),
        ("#59", 0e0, 0e0),
        ("#60", 7.311147378352599e-2, -5.416117480490357e-2),
        ("#61", 0e0, 0e0),
        ("#62", 7.197136092196117e-2, -3.8734173474949785e-2),
        ("#63", 0e0, 0e0),
        ("#64", 7.16688191870303e-2, -1.718053278455045e-2),
        ("#65", 0e0, 0e0),
        ("#66", 6.392227923351558e-2, 1.7539734457386658e-2),
        ("#67", 0e0, 0e0),
        ("#68", 5.300060301493991e-2, -1.1077525446307845e-1),
        ("#69", 0e0, 0e0),
        ("#70", 6.668764679592916e-2, 2.011899101853487e-2),
        ("#71", 0e0, 0e0),
        ("#72", 7.212910958706756e-2, -1.6588415950536728e-2),
        ("#73", 0e0, 0e0),
        ("#74", 7.160564079842535e-2, -1.7122062185080722e-2),
        ("#75", 0e0, 0e0),
        ("#76", 6.855149604311478e-2, 6.388641009107232e-2),
        ("#77", 0e0, 0e0),
        ("#78", 6.458937354216025e-2, -2.6033446425572038e-2),
        ("#79", 0e0, 0e0),
        ("#80", 6.561042125583244e-2, 7.055067592773412e-3),
        ("#81", 0e0, 0e0),
        ("#82", 4.95398767436838e-2, 2.2196042293217033e-2),
        ("#83", 0e0, 0e0),
    ],
};
const LIFE_TRAINED: brain_testutil::pinned::Pins = brain_testutil::pinned::Pins {
    bits: 0x246b855eb4f9573d,
    tensors: &[
        ("#0", 6.680217100366362e-2, 8.032961515709758e-2),
        ("#1", 5.584101499558782e-2, 3.897598199546337e-2),
        ("#2", 7.057501102146553e-2, 7.933369372040033e-2),
        ("#3", 5.608868760782913e-2, -4.418371245265007e-4),
        ("#4", 7.599955476440362e-2, -1.389440398197621e-1),
        ("#5", 5.637268548945376e-2, 4.835054278373718e-4),
        ("#6", 6.959931622323207e-2, -1.5597249381244183e-2),
        ("#7", 5.594263537403584e-2, 1.6691715456545353e-2),
        ("#8", 6.666894130066824e-2, -9.98160638846457e-3),
        ("#9", 4.8605602948907756e-2, -3.966732509434223e-2),
        ("#10", 7.706496714664494e-2, -1.00257235346362e-1),
        ("#11", 4.862698153949628e-2, -2.100770827382803e-2),
        ("#12", 5.468630033546635e-2, 5.576672195456922e-2),
        ("#13", 5.634350055280804e-2, 7.944563217461109e-2),
        ("#14", 7.126593647906251e-2, 1.1905324144754559e-1),
        ("#15", 3.633342678673383e-2, 9.283415303798392e-3),
        ("#16", 6.77525634893102e-2, 2.997019561007619e-2),
        ("#17", 5.542044848030348e-2, -3.922039270401001e-2),
        ("#18", 7.979421791490325e-2, -3.408380062319338e-2),
        ("#19", 5.6391632340933556e-2, 4.0131024084985256e-2),
        ("#20", 7.303509109720752e-2, -1.046266594203189e-1),
        ("#21", 3.242128415432899e-2, 4.81431811422226e-2),
        ("#22", 7.203939296596978e-2, 1.754518352681771e-1),
        ("#23", 3.271675908475012e-2, -3.473734486033209e-2),
        ("#24", 5.778771745939319e-2, -7.663352496456355e-2),
        ("#25", 2.5083507740845837e-2, 4.421816309331916e-2),
        ("#26", 5.655834042335794e-2, 1.0465085884789005e-2),
        ("#27", 2.786710512028485e-2, 4.877500134170987e-2),
        ("#28", 7.690978115099069e-2, -1.5857467893511057e-2),
        ("#29", 5.648284846405025e-2, 1.7597805708646774e-4),
        ("#30", 7.740273386374036e-2, -1.3717095425818115e-1),
        ("#31", 5.5637469687862616e-2, -9.559536911547184e-2),
        ("#32", 7.061104528875406e-2, 3.302357322536409e-2),
        ("#33", 5.6344304999036476e-2, -3.909771889448166e-2),
        ("#34", 7.171969840349805e-2, 6.043798988685012e-2),
        ("#35", 5.643912364119722e-2, -4.2485352605581284e-4),
        ("#36", 7.37439432861155e-2, -7.503970304969698e-2),
        ("#37", 4.869032533426958e-2, 5.946432985365391e-2),
        ("#38", 6.841388479902738e-2, 3.823258192278445e-2),
        ("#39", 4.865089086208317e-2, -9.219059720635414e-4),
        ("#40", 5.082134030535717e-2, -2.386669535189867e-2),
        ("#41", 5.4643272648486535e-2, -9.023159928619862e-2),
        ("#42", 6.545872155850309e-2, -6.1163650098023936e-2),
        ("#43", 2.0222892307480325e-2, 2.644660719897729e-2),
        ("#44", 7.298273630553033e-2, -1.433176463469863e-1),
        ("#45", 5.64425927699034e-2, -2.013958804309368e-2),
        ("#46", 6.661312230452744e-2, 4.528826312161982e-2),
        ("#47", 5.642429073826851e-2, 9.963756985962391e-2),
        ("#48", 7.969949800265906e-2, 3.026755026075989e-2),
        ("#49", 2.7258074981855316e-2, 5.772067731595598e-2),
        ("#50", 7.101105928168315e-2, -3.95894730463624e-2),
        ("#51", 1.0944524867632874e-2, -1.0853523213882e-2),
        ("#52", 7.109092164023029e-2, 7.15811806730926e-3),
        ("#53", 2.0774208956723644e-2, -2.6117438629626122e-2),
        ("#54", 5.178860679215328e-2, -4.480071028228849e-2),
        ("#55", 2.27598557834364e-2, 1.3366176099225413e-2),
        ("#56", 7.707677779213264e-2, 3.1735898461192846e-2),
        ("#57", 5.6445395972075624e-2, -5.979083105921745e-2),
        ("#58", 7.000134541372297e-2, 1.3247106759808958e-1),
        ("#59", 5.57003539600194e-2, 4.329577274620533e-2),
        ("#60", 8.039382351144561e-2, -3.928019921295345e-2),
        ("#61", 5.6506987113129105e-2, 1.9464734941720963e-4),
        ("#62", 7.12189954505699e-2, -8.935773512348533e-3),
        ("#63", 4.674835362714085e-2, -1.1791193450335413e-2),
        ("#64", 7.430494842222218e-2, -1.708622882142663e-2),
        ("#65", 4.845218868485285e-2, 7.927631493657827e-2),
        ("#66", 7.042412800644128e-2, 1.7551767639815807e-2),
        ("#67", 5.613282094585328e-2, 1.538364216685295e-3),
        ("#68", 6.250774425644644e-2, -1.1837157560512424e-1),
        ("#69", 5.3162887789936775e-2, -2.6906820479780436e-2),
        ("#70", 7.406616555806389e-2, 2.001292514614761e-2),
        ("#71", 5.63619720059022e-2, -6.038638111203909e-2),
        ("#72", 7.915102672977029e-2, -4.604950314387679e-2),
        ("#73", 5.6107147502125976e-2, 1.7266366630792618e-3),
        ("#74", 8.105191705582761e-2, -2.4578664917498827e-2),
        ("#75", 5.652043364702681e-2, -1.9788462668657303e-2),
        ("#76", 7.050476511272476e-2, 3.570970892906189e-2),
        ("#77", 4.7955996775714584e-2, 4.0445514023303986e-2),
        ("#78", 7.137132439823256e-2, -4.1015959810465574e-2),
        ("#79", 4.856922773003587e-2, 1.9947059452533722e-2),
        ("#80", 6.964930942903891e-2, 3.6823514848947525e-2),
        ("#81", 5.647708267784124e-2, 2.9230210930109024e-4),
        ("#82", 5.6546698930077584e-2, 4.578612162731588e-2),
        ("#83", 5.352768868750676e-2, -4.914665431715548e-2),
    ],
};
const LIFE_FOLDED: brain_testutil::pinned::Pins = brain_testutil::pinned::Pins {
    bits: 0x29059f7e58bf2e81,
    tensors: &[
        ("41 tensors", 1.856430323734582e1, 5.589218790696577e0),
    ],
};
const LIFE_FILE: brain_testutil::pinned::Pins = brain_testutil::pinned::Pins {
    bits: 0xd7e10c5f3cf529f0,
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
        ("#9", 1.4984539570979216e0, -4.230189323425293e-1),
        ("#10", 1.4956452167319154e0, 1.7053686380386353e0),
        ("#11", 1.3932542674665227e0, -7.634145617485046e-1),
        ("#12", 1.5819454423067203e0, 1.0663874745368958e0),
        ("#13", 1.8523645467481196e0, 5.280801475048065e0),
        ("#14", 1.778299679458337e0, 2.8059458136558533e0),
        ("#15", 1.6046206824690226e0, 2.331089973449707e0),
        ("#16", 1.7638575117790138e0, 1.8562344312667847e0),
        ("#17", 1.6699190359100475e0, 3.8137876987457275e-1),
        ("#18", 1.712739506482924e0, 9.065229892730713e-1),
        ("#19", 1.5955666211168293e0, -5.683327317237854e-1),
        ("#20", 1.5570408366607502e0, 9.568114280700684e-1),
        ("#21", 1.63243536248941e0, 3.4819559454917908e0),
        ("#22", 1.6545221857665642e0, -9.928995966911316e-1),
        ("#23", 1.459282143229407e0, 1.942114233970642e-1),
        ("#24", 1.419106685922014e0, 1.057388961315155e0),
        ("#25", 1.6119773472353036e0, -1.4618408679962158e-1),
        ("#26", 1.3418122568589645e0, -1.316382110118866e0),
        ("#27", 1.6559497733963844e0, -1.3671783804893494e0),
        ("#28", 1.6948610384840501e0, 1.1579658389091492e0),
        ("#29", 1.5356759671600184e0, -2.316889703273773e0),
        ("#30", 1.6024896862425981e0, 2.0825475454330444e-1),
        ("#31", 1.7742633839526696e0, 2.7333988547325134e0),
        ("#32", 1.5903750714051577e0, -7.414566278457642e-1),
        ("#33", 1.5548418666679322e0, -2.163124680519104e-1),
        ("#34", 1.8237200813490255e0, 1.3088319301605225e0),
        ("#35", 1.7006361714939693e0, -1.6602396965026855e-1),
        ("#36", 1.4408482126556383e0, -6.408793926239014e-1),
        ("#37", 1.5922347422293655e0, -2.1885581016540527e0),
        ("#38", 1.6874453189948972e0, 1.4094091057777405e0),
        ("#39", 1.3614511297497849e0, 4.710460901260376e-1),
        ("#40", 1.4852736178858061e0, -6.991515159606934e-1),
        ("#41", 1.5265728133182495e0, 9.848421812057495e-1),
        ("#42", 1.3794669055647468e0, -1.4900137782096863e0),
        ("#43", 1.615798067129114e0, 4.035130739212036e0),
        ("#44", 1.3192303366558824e0, -4.397251605987549e-1),
        ("#45", 1.5633286796364152e0, 8.541929721832275e-2),
        ("#46", 1.7629473399087727e0, 6.105634570121765e-1),
        ("#47", 1.4765893836645838e0, 1.3570791482925415e-1),
        ("#48", 1.6878742396242856e0, 6.608522534370422e-1),
        ("#49", 1.7505535111414263e0, -8.140034675598145e-1),
        ("#50", 1.572573233324029e0, 7.111405730247498e-1),
        ("#51", 1.1764266683010431e0, -1.571327805519104e0),
        ("#52", 1.7653174256377773e0, -2.3857086896896362e-1),
        ("#53", 1.2843639822170672e0, -1.9117233157157898e0),
        ("#54", 1.2395607642290745e0, -1.0819210410118103e0),
        ("#55", 1.5270354582016927e0, 1.3368622660636902e0),
        ("#56", 1.6155444162543e0, -1.3799351453781128e-1),
        ("#57", 1.83172501252637e0, 1.387151062488556e0),
        ("#58", 1.6668521844758797e0, -8.770489692687988e-2),
        ("#59", 1.5975597804001824e0, -5.625604391098022e-1),
        ("#60", 1.5552777767382833e0, 9.625836610794067e-1),
        ("#61", 1.6344834419774292e0, -1.5122717022895813e0),
        ("#62", 1.813377368541108e0, 3.0128725171089172e0),
        ("#63", 1.3912520551258598e0, -6.13701581954956e-1),
        ("#64", 1.42502016598978e0, -1.936838984489441e0),
        ("#65", 1.5098649590715958e0, 2.045902669429779e0),
        ("#66", 1.580080958817969e0, 1.1344963312149048e-1),
        ("#67", 1.8037677596060202e0, 6.385939121246338e-1),
        ("#68", 1.3971926833839097e0, 5.353090763092041e-1),
        ("#69", 1.7819000998386043e0, -2.311117470264435e0),
        ("#70", 1.5319035861621775e0, -7.85973072052002e-1),
        ("#71", 1.5259208395928283e0, -1.2608287930488586e0),
        ("#72", 1.6819665499891066e0, -7.356846332550049e-1),
        ("#73", 1.6310066967400698e0, -2.1054017543792725e-1),
        ("#74", 1.6266570390467534e0, -6.853959560394287e-1),
        ("#75", 1.4637676922212193e0, 8.397483825683594e-1),
        ("#76", 1.6941456300842526e0, -6.35107159614563e-1),
        ("#77", 1.383205045030472e0, 2.0035288333892822e0),
        ("#78", 1.5739161036774592e0, 4.1518133878707886e-1),
        ("#79", 1.5206048904163199e0, -2.336867034435272e0),
        ("#80", 1.7214233043576543e0, -5.34529983997345e-1),
        ("#81", 1.649878367796835e0, -2.009385645389557e0),
        ("#82", 1.5197675969652422e0, -8.474603295326233e-1),
        ("#83", 1.7884494134003552e0, 4.090285301208496e-2),
    ],
};
