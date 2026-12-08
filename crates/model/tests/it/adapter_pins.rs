// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving consolidation of fine-tuning runtimes for its clients. If
// your team needs expertise in sharing adapter mechanics across model families without moving a single weight
// then you can procure our services by sending an email to info@swedishembedded.com.

//! What the host-side adapter arithmetic and the adapter file readers produce, pinned (`brain_testutil::pinned`;
//! `-- --param pins=exact` also requires every bit), so code that moves the low-rank and Kronecker deltas, the
//! gradient projection or a reader between `model::lora` and `model::adapter` has to leave every output where it
//! was.
//!
//! The file-format contract (a file written before a change reads and folds identically after it) is held by two
//! pins over the same files: the exact bytes the writers put on disk ([`FILE_BYTES`]) and what the readers make of
//! those bytes. Tensor files are never committed, so the fixtures are written into a scratch directory each run.

use std::collections::HashMap;

use brain_testutil::pinned::{assert_pinned, Pins};
use checkpoint::st::{Adapter, ModelCard};
use model::adapter::delta::low_rank;
use model::adapter::device::param_name;
use model::adapter::file::{fold_adapter_into, read_adapter, AdapterFile};
use model::adapter::kind::{lokr_factors, DORA_A, DORA_B, DORA_M, IA3_D, LOKR_W1, LOKR_W2, LORA_A, LORA_B};
use model::lora::{read_external_adapter, ExternalDelta, ExternalPair, Factor, Lokr, Pair};

/// `n` values in `[-1, 1)` from a fixed LCG, the same on every host.
fn data(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// Every base weight the device fixtures adapt, its leaf and `(out, in)`: two linears of different shapes.
const DEVICE_BASES: [(&str, &str, usize, usize); 2] = [("blocks.0.attn.wq.weight", "wq", 6, 4), ("blocks.0.mlp.up.weight", "up", 8, 6)];

fn device_base() -> HashMap<String, Vec<f32>> {
    DEVICE_BASES.iter().enumerate().map(|(i, (name, _, out, inn))| (name.to_string(), data(out * inn, 100 + i as u64))).collect()
}

type Tensors = Vec<(String, Vec<u64>, Vec<f32>)>;

/// One device adapter file of `kind` (rank 2, alpha 3) as `save_lora_with_lineage` lays it out: the card, the
/// config's ranks, targets, site dimensions and leaves, and the kind's tensors.
fn write_device(path: &str, kind: &str, tensors: Tensors) {
    let mut card = ModelCard::new("fixture-adapter", "fixture");
    card.variant_of = Some("fixture-base".into());
    let targets: Vec<String> = DEVICE_BASES.iter().map(|b| b.1.to_string()).collect();
    card.adapter = Some(Adapter { kind: kind.into(), rank: Some(2), base: Some("fixture-base".into()), alpha: Some(3.0), targets: Some(targets.clone()), dataset_id: None, per_target: None, modules_to_save: None });
    let sites: serde_json::Map<String, serde_json::Value> = DEVICE_BASES.iter().map(|(n, _, o, i)| (n.to_string(), serde_json::json!([o, i]))).collect();
    let leaves: serde_json::Map<String, serde_json::Value> = DEVICE_BASES.iter().map(|(n, l, _, _)| (n.to_string(), serde_json::json!(l))).collect();
    let config = serde_json::json!({"rank": 2, "alpha": 3.0, "targets": targets, "sites": sites, "leaves": leaves});
    checkpoint::st::save_safetensors(path, &tensors, &config, Some(&card)).expect("write a device adapter fixture");
}

/// The fixture files, written into `dir`: one device adapter of every kind and a third-party LoRA + LoKr file.
fn write_fixtures(dir: &str) {
    let (mut lora, mut dora, mut ia3, mut lokr) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (i, (n, _, o, inn)) in DEVICE_BASES.iter().enumerate() {
        let (o64, i64, s) = (*o as u64, *inn as u64, 10 * i as u64);
        lora.push((param_name(n, LORA_A), vec![2, i64], data(2 * inn, s + 1)));
        lora.push((param_name(n, LORA_B), vec![o64, 2], data(o * 2, s + 2)));
        dora.push((param_name(n, DORA_A), vec![2, i64], data(2 * inn, s + 3)));
        dora.push((param_name(n, DORA_B), vec![o64, 2], data(o * 2, s + 4)));
        dora.push((param_name(n, DORA_M), vec![o64], data(*o, s + 5)));
        ia3.push((param_name(n, IA3_D), vec![o64], data(*o, s + 6)));
        let (a, c, b, d) = lokr_factors(*o, *inn);
        lokr.push((param_name(n, LOKR_W1), vec![a as u64, b as u64], data(a * b, s + 7)));
        lokr.push((param_name(n, LOKR_W2), vec![c as u64, d as u64], data(c * d, s + 8)));
    }
    for (kind, tensors) in [("lora", lora), ("dora", dora), ("ia3", ia3), ("lokr", lokr)] {
        write_device(&format!("{dir}/device_{kind}.safetensors"), kind, tensors);
    }
    // ComfyUI/LyCORIS spellings: a LoRA with its own alpha, a LoKr whose second factor is stored low-rank.
    let (q, k) = ("diffusion_model.blocks.0.q", "diffusion_model.blocks.0.k");
    let external: Tensors = vec![
        (format!("{q}.lora_down.weight"), vec![3, 5], data(15, 50)),
        (format!("{q}.lora_up.weight"), vec![4, 3], data(12, 51)),
        (format!("{q}.alpha"), vec![1], vec![1.5]),
        (format!("{k}.lokr_w1"), vec![2, 3], data(6, 52)),
        (format!("{k}.lokr_w2_a"), vec![3, 2], data(6, 53)),
        (format!("{k}.lokr_w2_b"), vec![2, 2], data(4, 54)),
        (format!("{k}.alpha"), vec![1], vec![4.0]),
    ];
    checkpoint::st::save_safetensors(&format!("{dir}/external_lora_lokr.safetensors"), &external, &serde_json::json!({}), None).expect("write the third-party fixture");
}

/// FNV-1a over a file's bytes.
fn file_bytes_digest(path: &str) -> u64 {
    std::fs::read(path).expect("read a fixture").iter().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3))
}

/// The bytes every fixture file was first written as.
const FILE_BYTES: [(&str, u64); 5] = [
    ("device_lora.safetensors", 0x66cc_5b5b_6b7c_5c9f),
    ("device_dora.safetensors", 0x769c_f2e2_4c6d_39b8),
    ("device_ia3.safetensors", 0xbd48_d982_f987_5f5d),
    ("device_lokr.safetensors", 0x031e_4e63_9dd1_547c),
    ("external_lora_lokr.safetensors", 0x9df1_d2dd_a811_f9d3),
];

/// The fixtures, written and checked byte for byte; the scratch directory goes when the guard drops.
fn fixtures() -> brain_testutil::Scratch {
    let dir = brain_testutil::Scratch::dir("brain-adapter-pins");
    let d = dir.path().to_str().expect("utf-8 path").to_string();
    write_fixtures(&d);
    for (name, want) in FILE_BYTES {
        let got = file_bytes_digest(&format!("{d}/{name}"));
        assert_eq!(got, want, "{name}: the writer's bytes moved ({got:#018x}, pinned {want:#018x}): files written before would no longer be the files written now");
    }
    dir
}

fn sorted(m: HashMap<String, Vec<f32>>, tag: &str) -> Vec<(String, Vec<f32>)> {
    let mut v: Vec<(String, Vec<f32>)> = m.into_iter().map(|(n, x)| (format!("{tag}{n}"), x)).collect();
    v.sort_by(|a, b| a.0.cmp(&b.0));
    v
}

#[brain_testutil::test]
fn the_host_deltas_and_projection_stay_pinned() {
    let (out, inn, r) = (6, 5, 3);
    let pair = Pair::from_ab(out, inn, r, data(r * inn, 1), data(out * r, 2));
    let mut got = Vec::new();

    // A fused-tensor fold: rows 2.. of a [10, 8] buffer, columns 1..6.
    let mut fused = data(10 * 8, 3);
    pair.delta_strided(0.7, &mut fused, 2, 8, 1);
    got.push(("pair.delta_strided".to_string(), fused));

    let dw = data(out * inn, 4);
    let (da, db) = pair.project(&dw, 0.35);
    got.push(("pair.project.da".to_string(), da));
    got.push(("pair.project.db".to_string(), db));

    let mut w = data(out * inn, 5);
    low_rank(&mut w, &pair.a, &pair.b, r, 1.3);
    got.push(("device.fold_delta".to_string(), w));

    // A third-party LoKr target: W1 [2, 3] kron W2 [3, 2] over a [6, 6] weight.
    let lokr = ExternalPair {
        base_key: "x.weight".into(),
        stem: "x".into(),
        out: 6,
        inn: 6,
        r: 0,
        alpha_mult: 0.5,
        delta: ExternalDelta::Lokr(Lokr { w1: Factor { rows: 2, cols: 3, data: data(6, 6) }, w2: Factor { rows: 3, cols: 2, data: data(6, 7) } }),
    };
    let mut w = data(36, 8);
    lokr.add_delta(0.9, &mut w);
    got.push(("external.lokr.add_delta".to_string(), w));

    let lora = ExternalPair { base_key: "y.weight".into(), stem: "y".into(), out, inn, r, alpha_mult: 0.25, delta: ExternalDelta::Lora { r, a: pair.a.clone(), b: pair.b.clone() } };
    let mut w = data(out * inn, 9);
    lora.add_delta(1.1, &mut w);
    got.push(("external.lora.add_delta".to_string(), w));

    assert_pinned("host adapter deltas", &got, &HOST_DELTAS, 1e-6);
}

#[brain_testutil::test]
fn device_adapter_files_read_and_fold_as_pinned() {
    let dir = fixtures();
    let fixture = |name: &str| format!("{}/{name}", dir.path().display());
    let mut got = Vec::new();

    // The LoRA reader every serving path takes, and its fold.
    let lora = read_adapter(&fixture("device_lora.safetensors")).expect("read the LoRA fixture");
    assert_eq!((lora.rank, lora.alpha), (2, 3.0));
    for site in &lora.sites {
        got.push((format!("read_adapter:{}.a", site.base), site.a.clone()));
        got.push((format!("read_adapter:{}.b", site.base), site.b.clone()));
    }
    let mut base = device_base();
    assert_eq!(fold_adapter_into(&mut base, &fixture("device_lora.safetensors")).expect("fold the LoRA fixture"), (2, 3.0));
    got.extend(sorted(base, "fold_adapter_into:"));

    // The kind-general reader over every kind.
    for kind in ["lora", "dora", "ia3", "lokr"] {
        let file = AdapterFile::read(&fixture(&format!("device_{kind}.safetensors"))).unwrap_or_else(|e| panic!("read the {kind} fixture: {e}"));
        assert_eq!(file.kind.name(), kind);
        let mut base = device_base();
        file.fold_into(&mut base).unwrap_or_else(|e| panic!("fold the {kind} fixture: {e}"));
        got.extend(sorted(base, &format!("AdapterFile[{kind}]:")));
    }

    assert_pinned("device adapter files", &got, &DEVICE_FILES, 1e-6);
}

#[brain_testutil::test]
fn a_third_party_adapter_file_reads_and_folds_as_pinned() {
    let dir = fixtures();
    let fixture = |name: &str| format!("{}/{name}", dir.path().display());
    let pairs = read_external_adapter(&fixture("external_lora_lokr.safetensors")).expect("read the third-party fixture");
    let mut got = Vec::new();
    for p in &pairs {
        let mut w = data(p.out * p.inn, 200);
        p.add_delta(0.8, &mut w);
        got.push((format!("{}:{}:{}", p.family(), p.base_key, p.alpha_mult), w));
    }
    assert_pinned("third-party adapter file", &got, &EXTERNAL_FILE, 1e-6);
}

/// `fold_adapter_into` adds exactly `(alpha / rank) B A` to the targeted weight and leaves every other tensor of
/// the base bit-identical; a target the base lacks is refused by name with the base untouched (the wrong base
/// checkpoint would otherwise serve a model that looks adapted but is not).
#[brain_testutil::test]
fn a_device_fold_adds_exactly_scale_b_a_and_refuses_a_missing_target() {
    let dir = brain_testutil::Scratch::dir("brain-adapter-fold-spec");
    let (out, inn, r) = (4usize, 3usize, 2usize);
    let a = vec![1.0, 2.0, -1.0, 0.5, -0.5, 2.0];
    let b = vec![1.0, 0.0, 0.0, 1.0, 2.0, -1.0, -3.0, 0.5];
    let (alpha, scale) = (4.0f32, 2.0f32);
    let leaf = "blocks.0.mlp.gate.weight";
    let mut card = ModelCard::new("test-adapter", "fixture");
    card.adapter = Some(Adapter { kind: "lora".into(), rank: Some(r as u32), base: None, alpha: Some(alpha), targets: Some(vec!["gate".into()]), dataset_id: None, per_target: None, modules_to_save: None });
    let path = format!("{}/adapter.safetensors", dir.path().display());
    let tensors = vec![(param_name(leaf, LORA_A), vec![(r * inn) as u64], a.clone()), (param_name(leaf, LORA_B), vec![(out * r) as u64], b.clone())];
    checkpoint::st::save_safetensors(&path, &tensors, &serde_json::json!({}), Some(&card)).expect("write the adapter");

    let target: Vec<f32> = (0..out * inn).map(|i| i as f32 * 0.1).collect();
    let other = vec![1.0, 2.0, 3.0, 4.0];
    let mut base: HashMap<String, Vec<f32>> = [(leaf.to_string(), target.clone()), ("blocks.0.other.weight".to_string(), other.clone())].into_iter().collect();
    assert_eq!(fold_adapter_into(&mut base, &path).expect("fold"), (r as u32, alpha));
    let mut want = target;
    for o in 0..out {
        for i in 0..inn {
            want[o * inn + i] += scale * (0..r).map(|k| b[o * r + k] * a[k * inn + i]).sum::<f32>();
        }
    }
    for (g, e) in base[leaf].iter().zip(&want) {
        assert!((g - e).abs() < 1e-6, "folded {:?}, want {want:?}", base[leaf]);
    }
    assert_eq!(base["blocks.0.other.weight"], other, "a tensor the adapter does not target is untouched");

    let mut short: HashMap<String, Vec<f32>> = [("blocks.0.other.weight".to_string(), other)].into_iter().collect();
    let err = fold_adapter_into(&mut short, &path).expect_err("a target the base lacks is refused").to_string();
    assert!(err.contains("base has no weight named"), "{err}");
    assert_eq!(short.len(), 1, "a refused fold leaves the base untouched");
}

const HOST_DELTAS: Pins = Pins {
    bits: 0x7920c4b441a73b4b,
    tensors: &[
        ("pair.delta_strided", 5.448549262882833e0, 5.7696583941578865e0),
        ("pair.project.da", 9.155721219352796e-1, 1.4194203577935696e0),
        ("pair.project.db", 1.116845236118048e0, 1.188832107000053e0),
        ("device.fold_delta", 3.2183535048312235e0, -1.3466805890202522e0),
        ("external.lokr.add_delta", 3.0981262783946493e0, 3.0532421246170998e0),
        ("external.lora.add_delta", 3.6106734128083473e0, -1.1865612864494324e-1),
    ],
};
const DEVICE_FILES: Pins = Pins {
    bits: 0x18731554905dc9a7,
    tensors: &[
        ("read_adapter:blocks.0.attn.wq.weight.a", 1.7029158583341149e0, 2.4915409088134766e-1),
        ("read_adapter:blocks.0.attn.wq.weight.b", 1.7557450845002625e0, -1.7877578735351563e-1),
        ("read_adapter:blocks.0.mlp.up.weight.a", 2.0852022970344715e0, -3.2245969772338867e-1),
        ("read_adapter:blocks.0.mlp.up.weight.b", 1.9767206084255515e0, 1.1220955848693848e-1),
        ("fold_adapter_into:blocks.0.attn.wq.weight", 5.012553790950203e0, -7.800704538822174e-1),
        ("fold_adapter_into:blocks.0.mlp.up.weight", 5.360809163348477e0, -6.845359675586224e0),
        ("AdapterFile[lora]:blocks.0.attn.wq.weight", 5.012553790950203e0, -7.800704538822174e-1),
        ("AdapterFile[lora]:blocks.0.mlp.up.weight", 5.360809163348477e0, -6.845359675586224e0),
        ("AdapterFile[dora]:blocks.0.attn.wq.weight", 3.8573972502850493e0, 1.727256890386343e0),
        ("AdapterFile[dora]:blocks.0.mlp.up.weight", 4.5052506170924564e0, 9.764466454391368e0),
        ("AdapterFile[ia3]:blocks.0.attn.wq.weight", 3.8883535021431532e0, -1.3766907089739107e0),
        ("AdapterFile[ia3]:blocks.0.mlp.up.weight", 4.397635776460829e0, 4.9139148741960526e-1),
        ("AdapterFile[lokr]:blocks.0.attn.wq.weight", 4.230617784687533e0, -3.94166736677289e0),
        ("AdapterFile[lokr]:blocks.0.mlp.up.weight", 4.377763692790584e0, 3.504745401442051e0),
    ],
};
const EXTERNAL_FILE: Pins = Pins {
    bits: 0x8444dc6bc1dd9118,
    tensors: &[
        ("lokr:blocks.0.k.weight:2", 5.172004047631369e0, 7.035995490849018e0),
        ("lora:blocks.0.q.weight:0.5", 2.726760428924965e0, 2.6205773167312145e0),
    ],
};
