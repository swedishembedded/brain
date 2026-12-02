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
//! Tolerance, fp32 run. The weights are the stored fp8/fp4/bf16 values decoded exactly on both sides and the
//! activations are f32 on both sides; what differs is f32 reduction order (GEMMs over up to 32,768 inputs, the
//! reference's blocked fp8/fp4 GEMM stand-in against brain's host and device GEMMs), compounded through the layers.
//! Every non-exact tap is held to `max |got - want| <= TOL_FP32 * max(1, max |want|)`; router choices, index lists,
//! candidate masks, hash ids and the greedy token exactly.
//!
//! Tolerance, quant run. Every activation passes e4m3 (1x32) or e2m1 quantizers; an input within the f32 reduction
//! noise of a rounding midpoint takes the neighbouring code on one side (up to 1/8 of the element in e4m3, 1/3 of a
//! block's maximum in e2m1), and a router row whose margin is that small may pick another expert. A single
//! flip is far larger than the f32 noise that causes it, so the quant run is measured against the reference's own
//! sensitivity: the same dump with its embedding output moved by up to 32 f32 ulps (`perturbed/`, the dumper's
//! `--perturb-ulps 32`, noise the size of brain's own deviation in the fp32 run; at 1 ulp nothing flips) deviates from
//! itself as brain does (21 of 100 router rows with another expert set on both sides; logits cosine 0.984 against
//! brain's 0.986). So the quant run is held to that envelope: per tap family,
//! the worst error and `1 - cosine` at most `ENVELOPE_FACTOR` times the perturbed reference's (floors `TOL_FP32` and
//! 1e-6), router rows with another expert set at most `ENVELOPE_FACTOR` times the perturbed reference's (each printed
//! with the reference's margin), routing weights compared where the same experts were chosen, index lists, masks and
//! hash ids exactly, and a different greedy token only where the reference's top-2 margin is within twice the logits'
//! deviation. Without the perturbed goldens the quant run's continuous taps are reported, not gated (a visible skip).

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use checkpoint::safetensors::StTensor;
use deepseek41::forward::{Model, Numerics, KERNELS};
use deepseek41::weights::Weights;
use deepseek41::Deepseek41Config;

use crate::fixture::RELEASE;
use crate::forward::{family, sorted_gate, Report};

const DUMPER: &str = "tools/goldens/deepseek41_dump_reference_real.py";
/// fp32 run: every non-exact tap, `max |got - want| / max(1, max |want|)`.
const TOL_FP32: f32 = 1e-3;
/// quant run: how far past the reference's own perturbed envelope brain may be, per tap family (max error, 1 - cosine)
/// and in router rows with another expert set. The envelope is one sample of a chaotic process, so a family's figure
/// varies between samples; the observed worst ratio is 2.1 (`layers.3.hc_attn.comb`, 1 - cosine), the median about 1.
const ENVELOPE_FACTOR: f64 = 4.0;

/// The gap between the `k`-th and `k+1`-th largest of `row`.
fn margin(row: &[f32], k: usize) -> f32 {
    let mut v = row.to_vec();
    v.sort_by(|a, b| b.total_cmp(a));
    v[k - 1] - v[k]
}

/// The golden value of tap `name` in `phase`: the router's choices ordered by expert as the forward reports them.
fn want_of(taps: &HashMap<String, StTensor>, phase: &str, name: &str) -> Option<Vec<f32>> {
    if let Some(base) = name.strip_suffix(".indices_sorted") {
        sorted_gate(taps, &format!("{phase}/{base}")).map(|p| p.0)
    } else if let Some(base) = name.strip_suffix(".weights_sorted") {
        sorted_gate(taps, &format!("{phase}/{base}")).map(|p| p.1)
    } else {
        taps.get(&format!("{phase}/{name}")).map(|t| t.data.clone())
    }
}

/// Router rows (of `k`) that differ between `got` and `want`; the routing weights of those rows are replaced by the
/// reference's in `got_w`, so the weights compare only where the same experts were chosen.
fn router_rows(got: &[f32], want: &[f32], got_w: &mut [f32], want_w: &[f32], k: usize) -> Vec<usize> {
    let rows: Vec<usize> = (0..want.len() / k).filter(|&r| got.get(r * k..(r + 1) * k) != want.get(r * k..(r + 1) * k)).collect();
    for &r in &rows {
        got_w[r * k..(r + 1) * k].copy_from_slice(&want_w[r * k..(r + 1) * k]);
    }
    rows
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
    for (mode, numerics) in [("fp32", Numerics::Fp32), ("quant", Numerics::Quant)] {
        let path = dir.join(format!("{mode}/text.safetensors"));
        if !path.is_file() {
            brain_testutil::skip(&format!("{}: absent (run {DUMPER})", path.display()));
            continue;
        }
        let taps = brain_testutil::parity::load(&path);
        // the reference against itself with its embedding moved by one f32 ulp (`--perturb-ulps 1`), when recorded
        let perturbed_path = dir.join(format!("perturbed/{mode}/text.safetensors"));
        let perturbed = perturbed_path.is_file().then(|| brain_testutil::parity::load(&perturbed_path));
        let quant = numerics == Numerics::Quant;
        let mut report = Report::new(if quant { f32::INFINITY } else { TOL_FP32 });
        let mut envelope = Report::new(f32::INFINITY);
        let (mut router_total, mut router_diff, mut envelope_router_diff) = (0usize, Vec::new(), 0usize);

        brain_testutil::reset_peak_rss();
        g.reset_memory_peak();
        let rss0 = brain_testutil::rss_bytes();
        let t0 = Instant::now();
        let w = Weights::open(ckpt, &cfg).unwrap_or_else(|e| panic!("{e}"));
        let model = Model::new(&g, cfg.clone(), w, vocab.map.clone(), numerics, layers).unwrap_or_else(|e| panic!("{e}"));
        let t_open = t0.elapsed().as_secs_f64();
        let mut cache = model.cache();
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
            let by_name: HashMap<&str, &Vec<f32>> = got.iter().map(|(n, v)| (n.as_str(), v)).collect();
            for (name, v) in &got {
                let Some(want) = want_of(&taps, phase, name) else { continue };
                let mut v = v.clone();
                if let Some(base) = name.strip_suffix(".gate.weights_sorted") {
                    // compared where the same experts were chosen; the choices themselves below
                    let (gi, wi) = (by_name[format!("{base}.gate.indices_sorted").as_str()], want_of(&taps, phase, &format!("{base}.gate.indices_sorted")).unwrap());
                    let diff = router_rows(gi, &wi, &mut v, &want, k);
                    router_total += wi.len() / k;
                    let bs = &taps[&format!("{phase}/{base}.gate.biased_scores")];
                    let ne = *bs.shape.last().unwrap();
                    for (r, row) in bs.data.chunks(ne).enumerate() {
                        let m = margin(row, k);
                        if m < min_margin {
                            (min_margin, min_at) = (m, format!("{phase}/{base} row {r}"));
                        }
                        if diff.contains(&r) {
                            router_diff.push(format!("{phase}/{base} row {r}: {:?} vs the reference's {:?}, its margin {m:.3e}", &gi[r * k..(r + 1) * k], &wi[r * k..(r + 1) * k]));
                        }
                    }
                    if let Some(re) = &perturbed {
                        let (ri, mut rw) = (want_of(re, phase, &format!("{base}.gate.indices_sorted")).unwrap(), want_of(re, phase, name).unwrap());
                        envelope_router_diff += router_rows(&ri, &wi, &mut rw, &want, k).len();
                        envelope.see(phase, name, &rw, &want);
                    }
                    report.see(phase, name, &v, &want);
                    continue;
                }
                if name.ends_with(".gate.indices_sorted") {
                    continue; // counted with the weights above
                }
                report.see(phase, name, &v, &want);
                if let Some(rv) = perturbed.as_ref().and_then(|re| want_of(re, phase, name)) {
                    envelope.see(phase, name, &rv, &want);
                }
            }
            let want_logits = &taps[&format!("{phase}/logits")].data;
            let arg = model::hostmath::argmax_row(&logits) as usize;
            let want_id = taps[&format!("{phase}/output_ids")].data[0] as usize;
            let m = margin(want_logits, 1);
            let dev = logits.iter().zip(want_logits).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            if arg != want_id {
                // a flip is accepted in the quant run only where the logits' own deviation explains it
                let msg = format!("{phase}: greedy token {arg}, the reference {want_id} (its top-2 margin {m:.3e}, max |dlogit| {dev:.3e})");
                println!("  {mode}: {msg}");
                if !quant || m > 2.0 * dev {
                    report.failures.push(msg);
                }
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
        println!(
            "  {mode}: router rows with another expert set: {} of {router_total} (the reference against itself perturbed: {})",
            router_diff.len(),
            if perturbed.is_some() { envelope_router_diff.to_string() } else { "not recorded".into() }
        );
        for d in &router_diff {
            println!("    {d}");
        }
        for (key, (e, at)) in &report.worst {
            let (c, _) = report.cos.get(key).cloned().unwrap_or((1.0, String::new()));
            let env = match (envelope.worst.get(key), envelope.cos.get(key)) {
                (Some((ee, _)), Some((ec, _))) => format!(" | reference perturbed: {ee:.3e}, cos {ec:.7}"),
                (Some((ee, _)), None) => format!(" | reference perturbed: {ee:.3e}"),
                _ => String::new(),
            };
            println!("  {mode} {:<7} {:<44} worst {e:.3e} cos {c:.7} at {at}{env}", key.1, key.0);
        }
        let compared: std::collections::BTreeSet<String> = report.worst.keys().map(|k| k.0.clone()).collect();
        let missing: std::collections::BTreeSet<String> = taps.keys().filter(|k| k.starts_with("prefill/") || k.starts_with("decode.")).map(|k| family(k.split_once('/').unwrap().1)).filter(|f| !compared.contains(f)).collect();
        println!("  {mode}: golden tap families not compared: {missing:?}");
        if quant {
            if perturbed.is_none() {
                brain_testutil::skip(&format!("{}: absent, so the quant run's continuous taps and router rows are not gated (run {DUMPER} --perturb-ulps 32 --out <dir>/perturbed)", perturbed_path.display()));
            } else {
                assert!(router_diff.len() as f64 <= ENVELOPE_FACTOR * envelope_router_diff.max(1) as f64, "{mode}: {} of {router_total} router rows differ, the perturbed reference {envelope_router_diff}", router_diff.len());
                for (key, (e, at)) in &report.worst {
                    let Some((ee, _)) = envelope.worst.get(key) else { continue };
                    let ee = *ee;
                    let (c, ec) = (report.cos.get(key).map_or(1.0, |v| v.0), envelope.cos.get(key).map_or(1.0, |v| v.0));
                    if f64::from(*e) > ENVELOPE_FACTOR * f64::from(ee).max(f64::from(TOL_FP32)) || 1.0 - c > ENVELOPE_FACTOR * (1.0 - ec).max(1e-6) {
                        report.failures.push(format!("{at}: worst {e:.3e} cos {c:.7}, past {ENVELOPE_FACTOR} x the perturbed reference's {ee:.3e} cos {ec:.7}"));
                    }
                }
            }
        } else {
            assert!(router_diff.is_empty(), "{mode}: router rows differ: {router_diff:?}");
        }
        assert!(report.failures.is_empty(), "{mode}: {} failures, first: {:?}", report.failures.len(), &report.failures[..report.failures.len().min(12)]);
    }
}
