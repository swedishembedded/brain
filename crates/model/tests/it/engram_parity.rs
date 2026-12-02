// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements reference-parity gates for conditional-memory layers for its clients. If your team
// needs expertise in proving a hashed n-gram memory computes what its reference computes then you can procure our
// services by sending an email to info@swedishembedded.com.

//! `model::engram` and `data::engram_vocab` against DeepSeek-V4.1 Flash's reference (`inference/engram.py`,
//! `model.py` `Engram`), from `tools/goldens/deepseek41_dump_reference.py`'s dump.
//!
//! - **Real config, exact integers.** The compressed vocabulary derived from the released `tokenizer.json` is the
//!   reference's own map (99,092 classes; the sha256 the committed `tools/goldens/deepseek41_engram_constants.json`
//!   records, and element by element against the dumped map); the bucket primes are the committed ones; and the hash
//!   ids of a real prompt (with a dead span, across a prefill/decode split) equal `NgramHashState`'s, every one of the
//!   24 x 2 ids per position (they exceed f32's 2^24, so the golden is JSON).
//! - **Tiny config.** Layer 1's hash ids (its multipliers are the real layer 1's: same seed, same bound) over the text
//!   and image runs equal the reference's; for both memory layers and every phase, the decoded fp8 rows equal the
//!   reference's lookup bit for bit, the `wkv` projection of the gathered rows is within the binary32 bound of
//!   `sum |e w|`, and the gated write replayed from the reference's stream and key/value gives its dot, gate and output
//!   within the bound of the dot's own sum (propagated through the gate), a shut gate on every image-span token.

use std::collections::HashMap;

use brain_testutil::rounding::{agreement_bound, U};
use checkpoint::mmap::MmapSafetensors;
use model::engram::{consecutive_primes, engram_gate_fwd, EngramGateShape, EngramIds, Fp8RowTable, NgramHashLayout, NgramHistory, RowLookup, ENGRAM_KERNELS};
use model::postable::{DeviceTaps, PosTableKernels};
use serde::Deserialize;

const DUMPER: &str = "tools/goldens/deepseek41_dump_reference.py";

const PIPES: &[(&str, &str)] = &[
    ("matmul", kernels::MATMUL),
    ("rows_gather_weighted", kernels::ROWS_GATHER_WEIGHTED),
    ("rows_gather_weighted_bwd", kernels::ROWS_GATHER_WEIGHTED_BWD),
    ("engram_gate", kernels::ENGRAM_GATE),
    ("engram_gate_bwd_rows", kernels::ENGRAM_GATE_BWD_ROWS),
    ("engram_gate_bwd_cols", kernels::ENGRAM_GATE_BWD_COLS),
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)] // provenance fields, parsed so an unknown field fails loudly
struct Constants {
    _about: String,
    checkpoint: String,
    revision: String,
    upstream_license: String,
    multiplier_rule: String,
    multiplier_bound: i64,
    numpy_version: String,
    hash_rule: String,
    engram_vocab_size: u64,
    engram_compressed_vocab_size: u32,
    engram_pad_id: usize,
    pad_compressed_id: i64,
    token_map_sha256_le_i32: String,
    max_ngram_size: usize,
    n_heads: usize,
    head_dim: usize,
    layers: Vec<ConstLayer>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ConstLayer {
    layer_id: u32,
    multipliers: Vec<i64>,
    primes: Vec<Vec<i64>>,
    offsets: Vec<i64>,
    num_embeddings: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct HashGolden {
    tokens: Vec<u32>,
    engram_mask: Vec<bool>,
    prefill: usize,
    hash_ids: Vec<Vec<Vec<i64>>>,
    note: String,
}

/// The committed constants (tracked with the dumper, not a fixture).
fn constants() -> Constants {
    let path = std::path::PathBuf::from(brain_testutil::repo_path("tools/goldens/deepseek41_engram_constants.json"));
    serde_json::from_slice(&std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn golden_dir() -> Option<std::path::PathBuf> {
    let dir = brain_testutil::testdata_path("golden/deepseek41");
    let src = brain_testutil::golden::Source::open(&dir, DUMPER)?;
    src.require(&[("dim", 64), ("engram_head_dim", 32), ("n_layers", 9)]).then_some(dir)
}

fn read(path: &std::path::Path) -> HashMap<String, Vec<f32>> {
    checkpoint::safetensors::read(&path.to_string_lossy()).unwrap_or_else(|e| panic!("{e}")).into_iter().map(|t| (t.name, t.data)).collect()
}

fn vocab(dir: &std::path::Path) -> data::engram_vocab::CompressedVocab {
    let json = std::fs::read_to_string(dir.join("tiny/hf-fp32/tokenizer.json")).expect("the released tokenizer.json beside the tiny checkpoint");
    data::engram_vocab::compressed_vocab(&json).expect("compressed vocabulary")
}

fn sha256_le_i32(v: &[u32]) -> String {
    use sha2::Digest;
    let bytes: Vec<u8> = v.iter().flat_map(|&x| (x as i32).to_le_bytes()).collect();
    hex::encode(sha2::Sha256::digest(&bytes))
}

#[brain_testutil::test]
fn the_real_configs_vocabulary_primes_and_hash_ids_are_the_references_exactly() {
    let c = constants();
    // primes and offsets: the rule, against the committed values
    let primes = consecutive_primes(c.layers.len(), c.max_ngram_size, c.n_heads, c.engram_vocab_size);
    for (l, layer) in c.layers.iter().enumerate() {
        assert_eq!(primes[l], layer.primes, "layer {} primes", layer.layer_id);
    }
    let layout = NgramHashLayout::new(c.max_ngram_size, c.n_heads, c.pad_compressed_id, &c.layers.iter().map(|l| l.multipliers.clone()).collect::<Vec<_>>(), &primes).expect("layout");
    for (got, want) in layout.layers.iter().zip(&c.layers) {
        assert_eq!(got.offsets, want.offsets);
        assert_eq!(got.table_rows(), want.num_embeddings);
    }
    assert_eq!(c.head_dim, 256);

    let Some(dir) = golden_dir() else { return };
    let v = vocab(&dir);
    assert_eq!(v.classes, c.engram_compressed_vocab_size, "compressed classes");
    assert_eq!(v.map[c.engram_pad_id] as i64, c.pad_compressed_id, "the pad token's class");
    let dumped: Vec<u32> = read(&dir.join("engram_real/token_map.safetensors"))["token_map"].iter().map(|&x| x as u32).collect();
    let first_diff = v.map.iter().zip(&dumped).position(|(a, b)| a != b);
    assert_eq!((v.map.len(), first_diff), (dumped.len(), None), "derived map vs the reference's (first differing token id)");
    assert_eq!(sha256_le_i32(&v.map), c.token_map_sha256_le_i32, "the derived map's sha256 vs the committed one");

    let h: HashGolden = serde_json::from_slice(&std::fs::read(dir.join("engram_real/hash_golden.json")).expect("hash golden")).expect("hash golden json");
    let cids: Vec<Option<i64>> = h.tokens.iter().zip(&h.engram_mask).map(|(&t, &live)| live.then_some(v.map[t as usize] as i64)).collect();
    let mut hist = NgramHistory::new();
    let mut got = hist.hash(&layout, &cids[..h.prefill]);
    for c1 in &cids[h.prefill..] {
        got.extend(hist.hash(&layout, std::slice::from_ref(c1)));
    }
    let want: Vec<i64> = h.hash_ids.iter().flatten().flatten().copied().collect();
    assert_eq!(want.len(), h.tokens.len() * 2 * 24);
    assert!(want.iter().any(|&x| x > 1 << 24), "the real ids exceed f32's exact range");
    assert_eq!(got, want, "real-config hash ids");
    eprintln!("real config: {} classes, {} positions x 48 hash ids exact", v.classes, h.tokens.len());
}

/// The phases of a run and their token-tap prefix, in order.
fn phases(vl: bool) -> Vec<String> {
    if vl {
        std::iter::once("vl.prefill".to_string()).chain((0..3).map(|k| format!("vl.decode.{k}"))).collect()
    } else {
        std::iter::once("prefill".to_string()).chain((0..6).map(|k| format!("decode.{k}"))).collect()
    }
}

struct Worst(&'static str, f64);

impl Worst {
    fn see(&mut self, got: f32, want: f32, bound: f64, at: &dyn Fn() -> String) {
        let bound = bound + 4.0 * U * f64::from(want.abs()) + f64::MIN_POSITIVE;
        let r = f64::from((got - want).abs()) / bound;
        assert!(r <= 1.0, "{}: {got} vs reference {want} (bound {bound:.3e}) at {}", self.0, at());
        self.1 = self.1.max(r);
    }
}

#[brain_testutil::test]
fn the_tiny_memory_layers_replay_the_reference() {
    let Some(dir) = golden_dir() else { return };
    let c = constants();
    let v = vocab(&dir);
    let weights = read(&dir.join("tiny/hf-fp32/model.safetensors"));
    let enc = MmapSafetensors::open(dir.join("tiny/hf-encoded/model.safetensors")).expect("encoded tiny checkpoint");
    let (copies, dim, hd, cols) = (4usize, 64usize, 32usize, 6usize);
    // Layer 1's multipliers are the real layer 1's (numpy default_rng(10007 * 1), the same compressed-vocab bound);
    // the tiny primes follow the rule above the tiny vocabulary of 1000.
    let tiny_primes = consecutive_primes(2, 4, 2, 1000);
    let layer1 = NgramHashLayout::new(4, 2, v.map[2] as i64, &[c.layers[0].multipliers.clone()], &tiny_primes[..1]).expect("layout");

    let g = gpu_core::testgpu::dev(PIPES);
    assert!(ENGRAM_KERNELS.iter().all(|k| PIPES.contains(k)), "PIPES registers model::engram::ENGRAM_KERNELS");
    let ids = EngramIds::by_name(&g).expect("engram kernels");
    let taps_k = PosTableKernels::by_name(&g).expect("gather kernels");
    let mm = g.kernel_index("matmul").expect("matmul");

    let (mut rows_exact, mut hashed, mut shut) = (0usize, 0usize, 0usize);
    let mut worst = [Worst("wkv projection", 0.0), Worst("dot", 0.0), Worst("gate", 0.0), Worst("output", 0.0)];
    for vl in [false, true] {
        let taps = read(&dir.join(if vl { "fp32/vl.safetensors" } else { "fp32/text.safetensors" }));
        let t = |k: &str| taps.get(k).unwrap_or_else(|| panic!("golden has no tap {k}; re-run {DUMPER}")).as_slice();
        let types: Vec<f32> = if vl { t("vl.prefill/token_types").to_vec() } else { Vec::new() };
        let mut hist = NgramHistory::new();
        let mut pos = 0usize;
        for phase in phases(vl) {
            let tokens = t(&format!("{phase}/tokens"));
            let n = tokens.len();
            let live: Vec<bool> = (pos..pos + n).map(|p| types.get(p).is_none_or(|&ty| ty < 0.0)).collect();
            pos += n;
            // hashing, layer 1
            let cids: Vec<Option<i64>> = tokens.iter().zip(&live).map(|(&tk, &l)| l.then_some(v.map[tk as usize] as i64)).collect();
            let got = hist.hash(&layer1, &cids);
            let want = t(&format!("{phase}/engram_hash.out"));
            for p in 0..n {
                for k in 0..cols {
                    assert_eq!(got[p * cols + k] as f32, want[(p * 2) * cols + k], "{phase} position {p} layer 1 column {k}");
                }
            }
            hashed += n;

            for layer in [1usize, 4] {
                let lt = |s: &str| t(&format!("{phase}/layers.{layer}.engram.{s}"));
                let hash: Vec<i64> = lt("hash_ids").iter().map(|&x| x as i64).collect();
                // rows: decoded from the stored fp8 table, only those touched
                let name = format!("layers.{layer}.engram.embed");
                let wshape = enc.shape(&format!("{name}.weight")).expect("table").to_vec();
                let wbytes = enc.raw_range(&format!("{name}.weight"), 0..wshape[0] * wshape[1]).expect("table bytes");
                let sbytes = enc.raw_range(&format!("{name}.scale"), 0..wshape[0] * wshape[1] / 32).expect("scale bytes");
                let table = Fp8RowTable::new(wbytes, sbytes, wshape[0] as u64, wshape[1], 32).expect("fp8 table");
                let lk = RowLookup::gather(&table, &hash).expect("lookup");
                let embed = lt("embed.out");
                for (i, &r) in lk.plan.idx.iter().enumerate() {
                    let (got, want) = (&lk.values[r as usize * hd..(r as usize + 1) * hd], &embed[i * hd..(i + 1) * hd]);
                    assert!(got.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()), "{phase} layer {layer} lookup {i}: decoded row differs");
                }
                rows_exact += lk.plan.idx.len();
                // gather on the device and project
                let wkv = weights[&format!("layers.{layer}.engram.wkv.weight")].as_slice();
                let kvw = (copies + 1) * dim;
                let dtaps = DeviceTaps::upload(&g, &lk.plan, lk.rows.len() as u32).expect("plan");
                let (rows_b, e, wkv_b, kv) = (g.storage_init("rows", &lk.values), g.storage((n * cols * hd) as u64), g.storage_init("wkv", wkv), g.storage((n * kvw) as u64));
                g.submit(&[], &[dtaps.gather_step(&g, &taps_k, &rows_b, &e, hd as u32), g.step(mm, &[&e, &wkv_b, &kv], &[n as u32, (cols * hd) as u32, kvw as u32], (n * kvw) as u32)]);
                let kv_h = g.read(&kv, n * kvw);
                let want_kv = lt("wkv.out");
                for p in 0..n {
                    for o in 0..kvw {
                        let s: f64 = (0..cols * hd).map(|i| (f64::from(embed[p * cols * hd + i]) * f64::from(wkv[o * cols * hd + i])).abs()).sum();
                        worst[0].see(kv_h[p * kvw + o], want_kv[p * kvw + o], agreement_bound(cols * hd, s), &|| format!("{phase} layer {layer} pos {p} out {o}"));
                    }
                }
                // the gated write, replayed from the reference's stream and projection
                let (x, key, value) = (lt("in.x"), lt("key"), lt("value"));
                assert_eq!(&want_kv[..copies * dim], &key[..copies * dim], "key is the projection's first copies * dim");
                let w: Vec<f32> = weights[&format!("layers.{layer}.engram.q_weight")].iter().zip(&weights[&format!("layers.{layer}.engram.k_weight")]).map(|(a, b)| a * b).collect();
                let mask: Vec<f32> = live.iter().map(|&l| l as u8 as f32).collect();
                let shape = EngramGateShape::new(n as u32, copies as u32, dim as u32, 1e-20, 1e-6);
                let (xb, kvb, wb, mb) = (g.storage_init("x", x), g.storage_init("kv", want_kv), g.storage_init("w", &w), g.storage_init("mask", &mask));
                let (y, stat) = (g.storage((n * copies * dim) as u64), g.storage((n * copies * 2) as u64));
                g.submit(&[], &[engram_gate_fwd(&g, &ids, &shape, &xb, &kvb, &wb, &mb, &y, &stat)]);
                let (y_h, stat_h) = (g.read(&y, n * copies * dim), g.read(&stat, n * copies * 2));
                let (dot_w, gate_w, out_w) = (lt("dot"), lt("gate"), lt("out"));
                for p in 0..n {
                    for k in 0..copies {
                        let i = p * copies + k;
                        let xs = &x[i * dim..(i + 1) * dim];
                        let ks = &key[i * dim..(i + 1) * dim];
                        let (mut sxx, mut skk, mut sabs) = (0f64, 0f64, 0f64);
                        for d in 0..dim {
                            let (xv, kv_, wv) = (f64::from(xs[d]), f64::from(ks[d]), f64::from(w[k * dim + d]));
                            sxx += xv * xv;
                            skk += kv_ * kv_;
                            sabs += (xv * wv * kv_).abs();
                        }
                        let r = ((sxx / dim as f64 + 1e-20) * (skk / dim as f64 + 1e-20)).sqrt().recip() * f64::from(shape.scale);
                        let dot = f64::from(dot_w[i]);
                        // the raw sum's bound times the normaliser, plus the normaliser's own relative error
                        let dot_bound = agreement_bound(dim + 8, sabs) * r + dot.abs() * agreement_bound(dim + 8, 1.0);
                        worst[1].see(stat_h[i * 2], dot_w[i], dot_bound, &|| format!("{phase} layer {layer} pos {p} copy {k}"));
                        let gv = f64::from(gate_w[i]);
                        let slope = if dot.abs() > 1e-6 { gv * (1.0 - gv) / (2.0 * dot.abs().sqrt()) } else { 0.0 };
                        let gate_bound = if live[p] { slope * dot_bound + 8.0 * U } else { 0.0 };
                        worst[2].see(stat_h[i * 2 + 1], gate_w[i], gate_bound, &|| format!("{phase} layer {layer} pos {p} copy {k}"));
                        if !live[p] {
                            assert_eq!(stat_h[i * 2 + 1], 0.0, "{phase} layer {layer} pos {p}: a dead token's gate is shut");
                            shut += 1;
                        }
                        for d in 0..dim {
                            let vb = f64::from(value[p * dim + d]).abs();
                            worst[3].see(y_h[i * dim + d], out_w[i * dim + d], vb * gate_bound + 2.0 * U * (f64::from(xs[d]).abs() + gv * vb), &|| format!("{phase} layer {layer} pos {p} copy {k} dim {d}"));
                        }
                    }
                }
            }
        }
    }
    assert!(shut > 0, "the image run must shut the gate on its image span");
    eprintln!("tiny: {hashed} positions' layer-1 hash ids exact; {rows_exact} decoded rows bit-exact; {shut} shut gates");
    for w in &worst {
        eprintln!("{}: worst error/bound {:.3}", w.0, w.1);
    }
}
