// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: on the RELEASE's weights, the first layers of the text forward reproduce the reference
//! (`tools/goldens/deepseek41_dump_reference_real.py`: the checkpoint's own `inference/` modules over the same first
//! layers, fp32 activations, weights read per tensor) for every stage tap of every layer, in both runs (fp32
//! activations, and every reference fake-quant on), from token ids: the prefill of the text scenario, then each
//! teacher-forced decode step. The truncated stack's final collapse, norm and head run on the last layer's output on
//! both sides, so its logits and greedy token are compared too.
//!
//! The model is opened, never loaded whole: the shards are mapped, the layers' dense weights decoded when first used,
//! routed experts decoded and uploaded only when the router selects them, Engram rows gathered from the map. The
//! test prints the load and run time, the peak host resident set and the peak device memory.
//!
//! Tolerance. The weights are the stored fp8/fp4/bf16 values decoded exactly on both sides, the activations are f32 on
//! both sides; what differs is f32 reduction order (GEMMs over up to 32,768 inputs, the reference's blocked fp8/fp4
//! GEMM stand-in against brain's host and device GEMMs), compounded through the layers. Each tap is held to
//! `max |got - want| <= tol * max(1, max |want|)`: `TOL_FP32` in the fp32 run. In the quant run an activation that
//! lands within that rounding of an e4m3/e2m1 code boundary takes the neighbouring code on one side (one code step,
//! up to 1/8 of the value, at a single element), which the following GEMM spreads at about one code step of one
//! input's contribution; `TOL_QUANT` bounds that, at bf16 resolution (2^-8), the precision the reference keeps its
//! activations in on the GPU. Expert selections, index lists, candidate masks and hash ids are compared exactly; the
//! smallest router margin (the gap between the last selected and the first unselected biased score) is printed, and
//! named with the row when a selection differs.

use std::path::Path;
use std::time::Instant;

use deepseek41::forward::{Model, Numerics, KERNELS};
use deepseek41::weights::Weights;
use deepseek41::Deepseek41Config;

use crate::fixture::RELEASE;
use crate::forward::{family, sorted_gate, Report};

const DUMPER: &str = "tools/goldens/deepseek41_dump_reference_real.py";
const TOL_FP32: f32 = 1e-3;
const TOL_QUANT: f32 = 1.0 / 256.0;

/// The gap between the `k`-th and `k+1`-th largest of `row`.
fn margin(row: &[f32], k: usize) -> f32 {
    let mut v = row.to_vec();
    v.sort_by(|a, b| b.total_cmp(a));
    v[k - 1] - v[k]
}

#[test]
fn the_first_layers_of_the_release_reproduce_the_reference_on_real_weights() {
    let ckpt = brain_testutil::model_dir(RELEASE).unwrap_or_default();
    if !Path::new(&ckpt).join("model.safetensors.index.json").is_file() {
        brain_testutil::skip(&format!("{RELEASE} is not in the model store (no {ckpt}/model.safetensors.index.json); `brain pull {RELEASE}` fetches it"));
        return;
    }
    let ckpt = Path::new(&ckpt);
    let dir = brain_testutil::testdata_path("golden/deepseek41-real");
    let Some(src) = brain_testutil::golden::Source::open(&dir, DUMPER) else { return };
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    let layers = manifest["layers"].as_u64().expect("manifest: layers") as usize;
    let cfg = Deepseek41Config::from_dir(ckpt).unwrap_or_else(|e| panic!("{e}"));
    if !src.require(&[("dim", i64::from(cfg.dim)), ("n_layers", layers as i64), ("n_routed_experts", i64::from(cfg.experts))]) {
        return;
    }
    let vocab = data::engram_vocab::compressed_vocab(&std::fs::read_to_string(ckpt.join("tokenizer.json")).expect("tokenizer.json")).expect("compressed vocabulary");
    let g = gpu_core::testgpu::dev(KERNELS);
    let k = cfg.top_k as usize;
    for (mode, numerics, tol) in [("fp32", Numerics::Fp32, TOL_FP32), ("quant", Numerics::Quant, TOL_QUANT)] {
        let path = dir.join(format!("{mode}/text.safetensors"));
        if !path.is_file() {
            brain_testutil::skip(&format!("{}: absent (run {DUMPER})", path.display()));
            continue;
        }
        let taps = brain_testutil::parity::load(&path);
        brain_testutil::reset_peak_rss();
        g.reset_memory_peak();
        let rss0 = brain_testutil::rss_bytes();
        let t0 = Instant::now();
        let w = Weights::open(ckpt, &cfg).unwrap_or_else(|e| panic!("{e}"));
        let model = Model::new(&g, cfg.clone(), w, vocab.map.clone(), numerics, layers).unwrap_or_else(|e| panic!("{e}"));
        let t_open = t0.elapsed().as_secs_f64();
        let mut cache = model.cache();
        let mut report = Report::new(tol);
        let mut phases = vec!["prefill".to_string()];
        phases.extend((0..).map(|k| format!("decode.{k}")).take_while(|p| taps.contains_key(&format!("{p}/tokens"))));
        let (mut min_margin, mut min_at) = (f32::INFINITY, String::new());
        let mut times = Vec::new();
        for phase in &phases {
            let tokens: Vec<u32> = taps[&format!("{phase}/tokens")].data.iter().map(|&v| v as u32).collect();
            let mut got: Vec<(String, Vec<f32>)> = Vec::new();
            let t1 = Instant::now();
            let logits = model.forward(&mut cache, &tokens, &mut |name, v| got.push((name.to_string(), v.to_vec()))).unwrap_or_else(|e| panic!("{mode} {phase}: {e}"));
            times.push((phase.clone(), t1.elapsed().as_secs_f64()));
            for (name, v) in &got {
                let key = format!("{phase}/{name}");
                if let Some(base) = name.strip_suffix(".gate.indices_sorted") {
                    // the router's margins, from the reference's own biased scores
                    let bs = &taps[&format!("{phase}/{base}.gate.biased_scores")];
                    let ne = *bs.shape.last().unwrap();
                    let want = sorted_gate(&taps, &format!("{phase}/{base}.gate")).unwrap().0;
                    for (r, row) in bs.data.chunks(ne).enumerate() {
                        let m = margin(row, k);
                        if m < min_margin {
                            (min_margin, min_at) = (m, format!("{phase}/{base} row {r}"));
                        }
                        if v.get(r * k..(r + 1) * k) != want.get(r * k..(r + 1) * k) {
                            report.failures.push(format!("{phase}/{name}: row {r} selects {:?}, the reference {:?} (margin {m:.3e})", &v[r * k..(r + 1) * k], &want[r * k..(r + 1) * k]));
                        }
                    }
                }
                let want = if let Some(base) = name.strip_suffix(".indices_sorted") {
                    sorted_gate(&taps, &format!("{phase}/{base}")).map(|p| p.0)
                } else if let Some(base) = name.strip_suffix(".weights_sorted") {
                    sorted_gate(&taps, &format!("{phase}/{base}")).map(|p| p.1)
                } else {
                    taps.get(&key).map(|t| t.data.clone())
                };
                if let Some(want) = want {
                    report.see(phase, name, v, &want);
                }
            }
            let want_logits = &taps[&format!("{phase}/logits")].data;
            let arg = model::hostmath::argmax_row(&logits) as usize;
            let want_id = taps[&format!("{phase}/output_ids")].data[0] as usize;
            if arg != want_id {
                report.failures.push(format!("{phase}: greedy token {arg}, the reference {want_id} (its top-2 logit margin {:.3e})", margin(want_logits, 1)));
            }
        }
        let rss_peak = brain_testutil::peak_rss_bytes();
        let dev = g.memory_usage();
        let gib = |b: u64| b as f64 / f64::from(1u32 << 30);
        println!("{mode}: {layers} layers, {} taps compared over {} phases", report.compared, phases.len());
        println!("  {mode}: open + wire {t_open:.1} s; forward {:?} s", times.iter().map(|(p, t)| format!("{p} {t:.1}")).collect::<Vec<_>>());
        println!(
            "  {mode}: host peak RSS {:.1} GiB (start {:.1} GiB, decoded weights kept {:.1} GiB); device peak live {}",
            gib(rss_peak),
            gib(rss0),
            gib(model.w.kept_bytes()),
            dev.map_or("not accounted".to_string(), |u| format!("{:.2} GiB", gib(u.peak_live)))
        );
        println!("  {mode}: smallest router margin {min_margin:.3e} at {min_at}");
        for ((fam, kind), (e, at)) in &report.worst {
            println!("  {mode} {kind:<7} {fam:<44} worst {e:.3e} at {at}");
        }
        println!("  {mode}: first tap over {tol:e} per phase: {:?}", report.first);
        let compared: std::collections::BTreeSet<String> = report.worst.keys().map(|k| k.0.clone()).collect();
        let missing: std::collections::BTreeSet<String> = taps.keys().filter(|k| k.starts_with("prefill/") || k.starts_with("decode.")).map(|k| family(k.split_once('/').unwrap().1)).filter(|f| !compared.contains(f)).collect();
        println!("  {mode}: golden tap families not compared: {missing:?}");
        assert!(report.failures.is_empty(), "{mode}: {} taps over tolerance {tol:e}, first: {:?}", report.failures.len(), &report.failures[..report.failures.len().min(12)]);
    }
}
