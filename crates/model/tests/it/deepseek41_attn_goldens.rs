// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: the shared attention-family operations reproduce DeepSeek V4.1 Flash's reference
//! (`tools/goldens/deepseek41_dump_reference.py`, the checkpoint's own `inference/` code on a tiny configuration) by
//! replaying each operation's recorded inputs and comparing to its recorded outputs, over every backbone layer (all
//! three compress ratios, both RoPE tables), the prefill and every teacher-forced decode step, in the text and the
//! vision-language scenario, in both numerics (`fp32/`: activation quantizers off; `quant/`: every fake-quant on):
//!
//! | operation | replay | tolerance (max abs error / max abs reference) |
//! |---|---|---|
//! | partial interleaved RoPE, YaRN table | `wq_b.out` -> `sparse_attn.q`, `kv_norm.out` -> `fq8_3d.in` | 1e-6: the same f32 angles, cos/sin to an ulp |
//! | inverse RoPE | `sparse_attn.out` -> `fq8_4d.in` | 1e-6 |
//! | window index lists | -> `window_idx` | exact |
//! | sparse attention with sink (exact) | `sparse_attn.{q,kv,idx}` -> `.out` | 1e-5: the reference sums with one global max, this per 64-block |
//! | the same, bf16 probabilities | | 2^-7: p rounded to bf16 (2^-9 relative each) and the output to bf16 |
//! | E4M3 pow2/32 fake-quant (floor 1e-4) | `fq8_{3d,4d}.in` -> `.out` | exact |
//! | E2M1 UE8M0/32 (indexer q, k) | `indexer.fq4_{q,k}.in` -> `.out` | exact |
//! | E2M1 E4M3/16 (compressed KV) | `fq4_e4m3_16.in` -> `.out` | exact |
//! | grouped output projection | `fq8_4d.in` -> `wo_b.in`, `wo_b.out` | 1e-5: k-reduction order |
//! | compressor (ratio 1, 2, carried state) | `attn_norm.out` -> `compressor.out` | 1e-5: projection reduction order |
//! | compressed RoPE at `j * ratio` | `compressor.out` -> `fq4_e4m3_16.in` | 1e-6 |
//!
//! The device kernels replay the same taps where they are device math (RoPE, attention, pooling, fake-quant).
//! The goldens are not committed: `make testdata/fetch` links them from `$BRAIN_GOLDEN_MIRROR/deepseek41`; absent,
//! the test skips by name.

use std::collections::HashMap;

use checkpoint::safetensors::StTensor;
use model::act_quant::{fake_quant_step, FakeQuant};
use model::grouped_oproj::{grouped_oproj_host, OprojShape};
use model::kv_compress::{compressed_positions, gated_pool_step, CompressorState};
use model::rope_table::{inv_freq_table, rope_pairs_at_step, DeviceRope, PairWindow, RopeTable};
use model::sparse_attn_sink::{sparse_attn_sink_host, sparse_attn_sink_step, window_indices, Numerics, SparseShape};

const DUMPER: &str = "tools/goldens/deepseek41_dump_reference.py";

const KS: [(&str, &str); 4] = [
    model::act_quant::KERNELS[0],
    model::kv_compress::KERNELS[0],
    model::rope_table::PAIRS_AT_KERNELS[0],
    model::sparse_attn_sink::KERNELS[0],
];

type Taps = HashMap<String, StTensor>;

struct Golden {
    cfg: serde_json::Value,
    weights: Taps,
    /// `(mode, scenario, taps)`: modes `fp32` and `quant`, scenarios `text` and `vl`.
    runs: Vec<(&'static str, &'static str, Taps)>,
}

fn open() -> Option<Golden> {
    let dir = brain_testutil::testdata_path("golden/deepseek41");
    // Prints the provenance of the dump (no checkpoint to pair: the dump writes its own tiny weights).
    brain_testutil::golden::Source::open(&dir, DUMPER)?;
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).ok()?).ok()?;
    let weights_path = dir.join("tiny/hf-fp32/model.safetensors");
    if !weights_path.exists() {
        brain_testutil::skip(&format!("{}: absent (run {DUMPER})", weights_path.display()));
        return None;
    }
    let mut runs = Vec::new();
    for mode in ["fp32", "quant"] {
        for scenario in ["text", "vl"] {
            let p = dir.join(format!("{mode}/{scenario}.safetensors"));
            if !p.exists() {
                brain_testutil::skip(&format!("{}: absent (run {DUMPER})", p.display()));
                return None;
            }
            runs.push((mode, scenario, brain_testutil::parity::load(&p)));
        }
    }
    Some(Golden { cfg: manifest["tiny_config"].clone(), weights: brain_testutil::parity::load(&weights_path), runs })
}

impl Golden {
    fn u(&self, k: &str) -> u32 {
        self.cfg[k].as_u64().unwrap_or_else(|| panic!("tiny_config.{k}")) as u32
    }
    fn f(&self, k: &str) -> f32 {
        self.cfg[k].as_f64().unwrap_or_else(|| panic!("tiny_config.{k}")) as f32
    }
    fn ratio(&self, layer: u32) -> u32 {
        self.cfg["compress_ratios"][layer as usize].as_u64().unwrap() as u32
    }
    fn w(&self, name: &str) -> &[f32] {
        &self.weights.get(name).unwrap_or_else(|| panic!("weight {name}")).data
    }
    /// The layer's RoPE table (`model.py:681-697`): ratio > 0 takes `compress_rope_theta` with YaRN, ratio 0 the
    /// plain `rope_theta`; YaRN's attention factor is never applied.
    fn table(&self, layer: u32) -> RopeTable {
        let rd = self.u("rope_head_dim");
        let inv = if self.ratio(layer) > 0 {
            let yarn = model::yarn::YarnConfig {
                factor: self.f("rope_factor"),
                original_max_position_embeddings: self.u("original_seq_len"),
                beta_fast: self.f("beta_fast"),
                beta_slow: self.f("beta_slow"),
                attention_factor: None,
            };
            model::yarn::scaled_inv_freq(rd, self.f("compress_rope_theta"), &yarn).0
        } else {
            model::rope_scaling::base_inv_freq(rd, self.f("rope_theta"))
        };
        inv_freq_table(&inv, self.u("max_seq_len") as usize)
    }
}

/// The backbone attention phases of one run, in execution order, with each phase's first position.
fn phases(taps: &Taps, scenario: &str) -> Vec<(String, u32)> {
    let pre = if scenario == "vl" { "vl.prefill" } else { "prefill" };
    let s = taps[&format!("{pre}/layers.0.attn.wq_b.out")].shape[1] as u32;
    let mut out = vec![(pre.to_string(), 0)];
    for k in 0.. {
        let ph = if scenario == "vl" { format!("vl.decode.{k}") } else { format!("decode.{k}") };
        if !taps.contains_key(&format!("{ph}/layers.0.attn.wq_b.out")) {
            break;
        }
        out.push((ph, s + k));
    }
    out
}

fn tap<'a>(taps: &'a Taps, phase: &str, layer: u32, what: &str) -> Option<&'a StTensor> {
    taps.get(&format!("{phase}/layers.{layer}.attn.{what}"))
}

/// Worst `max |got - want| / max |want|` seen per check, for the report and the assertion.
#[derive(Default)]
struct Worst(HashMap<&'static str, (f32, String)>);

impl Worst {
    fn add(&mut self, check: &'static str, label: String, got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len(), "{check} {label}: length");
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(f32::MIN_POSITIVE);
        let e = got.iter().zip(want).fold(0.0f32, |m, (g, w)| m.max((g - w).abs())) / scale;
        let slot = self.0.entry(check).or_insert((0.0, String::new()));
        if e.is_nan() || e > slot.0 || slot.1.is_empty() {
            *slot = (e, label);
        }
    }
    fn assert(&self, check: &'static str, tol: f32) {
        let (e, label) = self.0.get(check).unwrap_or_else(|| panic!("{check}: nothing compared"));
        println!("  {check:<28} worst {e:.3e} at {label} (tolerance {tol:.0e})");
        assert!(*e <= tol, "{check}: {e:e} > {tol:e} at {label}");
    }
}

fn rotated(w: PairWindow, x: &[f32], pos: &[u32], table: &RopeTable, inverse: bool) -> Vec<f32> {
    let mut y = x.to_vec();
    w.apply_host(&mut y, pos, table, inverse);
    y
}

#[brain_testutil::test]
fn the_attention_ops_replay_the_reference_taps() {
    let Some(gold) = open() else { return };
    let g = gpu_core::testgpu::dev(&KS);
    let k_rope = g.kernel_index("rope_pairs_at").unwrap();
    let k_attn = g.kernel_index("sparse_attn_sink").unwrap();
    let k_pool = g.kernel_index("gated_pool").unwrap();
    let (heads, hd, rd) = (gold.u("n_heads"), gold.u("head_dim"), gold.u("rope_head_dim"));
    let (window, layers, eps) = (gold.u("window_size"), gold.u("n_layers"), gold.f("norm_eps"));
    let (groups, rank, dim) = (gold.u("o_groups"), gold.u("o_lora_rank"), gold.u("dim"));
    let qw = PairWindow::tail(heads, hd, rd);
    let kw = PairWindow::tail(1, hd, rd);
    let oproj = OprojShape { groups, group_in: heads * hd / groups, rank, out_dim: dim };
    let mut worst = Worst::default();
    let mut exact: HashMap<&'static str, usize> = HashMap::new();
    for (mode, scenario, taps) in &gold.runs {
        let quant = (*mode == "quant").then_some(FakeQuant::DEEPSEEK_E4M3);
        for layer in 0..layers {
            let table = gold.table(layer);
            let rope = DeviceRope::upload(&g, &table);
            let ratio = gold.ratio(layer);
            let src = format!("layers.{layer}.attn");
            let has_compressor = gold.weights.contains_key(&format!("{src}.compressor.wkv.weight"));
            let mut state = (has_compressor && ratio > 1).then(|| CompressorState::new(ratio as usize, hd as usize));
            let mut latents_so_far = 0u32;
            for (phase, start) in phases(taps, scenario) {
                let at = |what: &str| tap(taps, &phase, layer, what).unwrap_or_else(|| panic!("{mode}/{scenario} {phase} layer {layer}: no tap {what}"));
                let label = format!("{mode}/{scenario} {phase} layer {layer}");
                let rows = at("wq_b.out").shape[1] as u32;
                let pos: Vec<u32> = (start..start + rows).collect();

                // Partial interleaved RoPE (host and device) on the query and the window KV.
                let q = rotated(qw, &at("wq_b.out").data, &pos, &table, false);
                worst.add("rope q", label.clone(), &q, &at("sparse_attn.q").data);
                let kv = rotated(kw, &at("kv_norm.out").data, &pos, &table, false);
                worst.add("rope kv", label.clone(), &kv, &at("fq8_3d.in").data);
                let (buf, pb) = (g.storage_init("q", &at("wq_b.out").data), g.storage(rows as u64));
                g.write(&pb, &pos);
                g.submit(&[], &[rope_pairs_at_step(&g, k_rope, &buf, &pb, &rope, rows, qw, false)]);
                worst.add("rope q (device)", label.clone(), &g.read(&buf, q.len()), &at("sparse_attn.q").data);

                // Inverse RoPE on the attention output.
                let o = rotated(qw, &at("sparse_attn.out").data, &pos, &table, true);
                worst.add("inverse rope", label.clone(), &o, &at("fq8_4d.in").data);
                let ob = g.storage_init("o", &at("sparse_attn.out").data);
                g.submit(&[], &[rope_pairs_at_step(&g, k_rope, &ob, &pb, &rope, rows, qw, true)]);
                worst.add("inverse rope (device)", label.clone(), &g.read(&ob, o.len()), &at("fq8_4d.in").data);

                // The window index lists.
                let wi = at("window_idx");
                let want: Vec<i32> = wi.data.iter().map(|v| *v as i32).collect();
                assert_eq!(window_indices(window, rows, start), want, "{label}: window_idx");
                *exact.entry("window idx").or_default() += 1;

                // Sparse attention with sink.
                let (sq, skv, sidx) = (at("sparse_attn.q"), at("sparse_attn.kv"), at("sparse_attn.idx"));
                let shape = SparseShape { rows, heads, head_dim: hd, topk: sidx.shape[2] as u32, kv_rows: skv.shape[1] as u32 };
                let idx: Vec<i32> = sidx.data.iter().map(|v| *v as i32).collect();
                let sink = gold.w(&format!("{src}.attn_sink"));
                let scale = (hd as f32).powf(-0.5);
                let want = &at("sparse_attn.out").data;
                worst.add("sparse attn", label.clone(), &sparse_attn_sink_host(&sq.data, &skv.data, sink, &idx, shape, scale, Numerics::Exact), want);
                worst.add("sparse attn bf16 probs", label.clone(), &sparse_attn_sink_host(&sq.data, &skv.data, sink, &idx, shape, scale, Numerics::Bf16Probs), want);
                let (qb, kvb, sb) = (g.storage_init("q", &sq.data), g.storage_init("kv", &skv.data), g.storage_init("sink", sink));
                let ib = g.storage(idx.len().max(1) as u64);
                g.write(&ib, &idx.iter().map(|&i| i as u32).collect::<Vec<_>>());
                let out = g.storage(want.len() as u64);
                g.submit(&[], &[sparse_attn_sink_step(&g, k_attn, &qb, &kvb, &sb, &ib, &out, shape, scale, Numerics::Exact).unwrap()]);
                worst.add("sparse attn (device)", label.clone(), &g.read(&out, want.len()), want);

                // The fake-quants, where this run applies them.
                if quant.is_some() {
                    let mut fqs = vec![("fq8_3d", FakeQuant::DEEPSEEK_E4M3), ("fq8_4d", FakeQuant::DEEPSEEK_E4M3)];
                    if tap(taps, &phase, layer, "fq4_e4m3_16.in").is_some() {
                        fqs.push(("fq4_e4m3_16", FakeQuant::E2m1E4m3x16));
                    }
                    if tap(taps, &phase, layer, "indexer.fq4_q.in").is_some() {
                        fqs.push(("indexer.fq4_q", FakeQuant::E2m1Ue8m0x32));
                    }
                    if tap(taps, &phase, layer, "indexer.fq4_k.in").is_some() {
                        fqs.push(("indexer.fq4_k", FakeQuant::E2m1Ue8m0x32));
                    }
                    for (name, fq) in fqs {
                        let (i, o) = (at(&format!("{name}.in")), at(&format!("{name}.out")));
                        let k = *i.shape.last().unwrap();
                        assert_eq!(fq.host(&i.data, k), o.data, "{label}: {name} (host)");
                        let (xb, ob) = (g.storage_init("x", &i.data), g.storage(i.data.len() as u64));
                        g.submit(&[], &[fake_quant_step(&g, fq, &xb, &ob, (i.data.len() / k) as u32, k as u32).unwrap()]);
                        assert_eq!(g.read(&ob, i.data.len()), o.data, "{label}: {name} (device)");
                        *exact.entry(name).or_default() += 1;
                    }
                }

                // Grouped low-rank output projection.
                let w_a = gold.w(&format!("{src}.wo_a.weight"));
                let w_b = gold.w(&format!("{src}.wo_b.weight"));
                let (r, y) = grouped_oproj_host(&at("fq8_4d.in").data, rows as usize, w_a, w_b, oproj, quant);
                worst.add("oproj wo_b.in", label.clone(), &r, &at("wo_b.in").data);
                worst.add("oproj wo_b.out", label.clone(), &y, &at("wo_b.out").data);

                // The compressor, its carried state, and the compressed RoPE.
                if !has_compressor {
                    continue;
                }
                let a = &taps[&format!("{phase}/layers.{layer}.attn_norm.out")].data;
                let wkv = gold.w(&format!("{src}.compressor.wkv.weight"));
                let norm = gold.w(&format!("{src}.compressor.norm.weight"));
                let kvp = model::hostmath::linear_rows(a, wkv, rows as usize, dim as usize, hd as usize);
                let pooled = match state.as_mut() {
                    None => Some(kvp),
                    Some(st) => {
                        let gate = model::hostmath::linear_rows(a, gold.w(&format!("{src}.compressor.wgate.weight")), rows as usize, dim as usize, hd as usize);
                        if start == 0 {
                            let p = st.prefill(&kvp, &gate);
                            let groups = rows / ratio;
                            let (kb, gb, pb2) = (g.storage_init("kv", &kvp[..(groups * ratio * hd) as usize]), g.storage_init("g", &gate[..(groups * ratio * hd) as usize]), g.storage((groups * hd) as u64));
                            g.submit(&[], &[gated_pool_step(&g, k_pool, &kb, &gb, &pb2, groups, ratio, hd)]);
                            worst.add("gated pool (device)", label.clone(), &g.read(&pb2, p.len()), &p);
                            Some(p)
                        } else {
                            st.decode(start, &kvp, &gate)
                        }
                    }
                };
                let produced = tap(taps, &phase, layer, "compressor.out");
                let Some(pooled) = pooled else {
                    assert!(produced.is_none(), "{label}: the reference emitted a latent this step did not");
                    continue;
                };
                let n = (pooled.len() / hd as usize) as u32;
                if n == 0 {
                    continue;
                }
                let c = model::hostmath::rmsnorm_rows(&pooled, norm, n as usize, hd as usize, eps);
                let want = produced.unwrap_or_else(|| panic!("{label}: no compressor.out for {n} latents"));
                worst.add("compressor", label.clone(), &c, &want.data);
                let cpos = compressed_positions(latents_so_far, n, ratio);
                latents_so_far += n;
                let cr = rotated(kw, &want.data, &cpos, &table, false);
                worst.add("compressed rope", label.clone(), &cr, &at("fq4_e4m3_16.in").data);
            }
        }
    }
    println!("deepseek41 attention ops vs {DUMPER}:");
    worst.assert("rope q", 1e-6);
    worst.assert("rope q (device)", 1e-6);
    worst.assert("rope kv", 1e-6);
    worst.assert("inverse rope", 1e-6);
    worst.assert("inverse rope (device)", 1e-6);
    worst.assert("sparse attn", 1e-5);
    worst.assert("sparse attn (device)", 1e-5);
    worst.assert("sparse attn bf16 probs", 2f32.powi(-7));
    worst.assert("oproj wo_b.in", 1e-5);
    worst.assert("oproj wo_b.out", 1e-5);
    worst.assert("compressor", 1e-5);
    worst.assert("gated pool (device)", 1e-6);
    worst.assert("compressed rope", 1e-6);
    let mut names: Vec<_> = exact.into_iter().collect();
    names.sort();
    for (name, n) in &names {
        println!("  {name:<28} exact in {n} replays");
    }
    for need in ["window idx", "fq8_3d", "fq8_4d", "fq4_e4m3_16", "indexer.fq4_q", "indexer.fq4_k"] {
        assert!(names.iter().any(|(n, c)| *n == need && *c > 0), "{need}: nothing compared");
    }
}
