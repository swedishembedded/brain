// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Spec: the assembled text forward reproduces the reference end to end on the tiny configuration
//! (`tools/goldens/deepseek41_dump_reference.py`: the checkpoint's own `inference/` code, fp32 activations), from token
//! ids: the prefill of the text scenario's prompt, then every teacher-forced decode step, comparing the logits and
//! every stage tap the reference recorded that the forward produces (hyper-connection mixers and collapses, attention
//! projections, RoPE, window and compressed KV, the indexer's scores, candidates and lists, the sparse attention, the
//! output projection, the router, the MoE and shared expert outputs, Engram, the final norm), in both runs: fp32
//! activations, and every reference fake-quant on.
//!
//! Loading first: the tiny `hf-encoded` checkpoint (fp8 tiles, fp4 experts, fp8 Engram rows, BF16, F32 under the
//! release's names) goes through the manifest and decodes bit-equal to the dumper's own f32 dequantization
//! (`hf-fp32`).
//!
//! Tolerance. Nothing is replayed: each phase runs from token ids and the caches the forward itself built, so
//! differences are f32 reduction order compounded over nine layers and up to seven phases. Each tap is held to
//! `max |got - want| <= TOL * max(1, max |want|)` with `TOL = 1e-4` (observed worst per family is printed; the op-level
//! replays in `crates/model/tests/it` bound each op at 1e-5 or below). Index lists, candidate masks, hash ids and
//! selected experts are compared exactly. In the quant run a fake-quant input that lands on a rounding boundary would
//! flip a code and show as a jump; none does on this scenario (observed worst below 1e-6 there too).

use std::collections::{BTreeMap, HashMap};

use checkpoint::safetensors::StTensor;
use deepseek41::forward::{kernels, BatchSeq, Model, Numerics};
use deepseek41::weights::Weights;
use deepseek41::Deepseek41Config;

pub(crate) const DUMPER: &str = "tools/goldens/deepseek41_dump_reference.py";
const TOL: f32 = 1e-4;

/// Taps compared exactly (integers carried as f32).
pub(crate) const EXACT: [&str; 13] = [
    "window_idx",
    "compress_idx",
    "sparse_attn.idx",
    "indexer.topk_idx",
    "indexer.candidates",
    "indexer.candidates_in",
    "hash_ids",
    "hash_ids.hi",
    "hash_ids.lo",
    "engram_hash.out",
    "engram_hash.out.hi",
    "engram_hash.out.lo",
    "gate.indices_sorted",
];

pub(crate) fn family(name: &str) -> String {
    let mut out = String::new();
    for part in name.split('.') {
        if !out.is_empty() {
            out.push('.');
        }
        out.push_str(if part.chars().all(|c| c.is_ascii_digit()) { "N" } else { part });
    }
    out
}

/// The reference's `gate.indices`/`gate.weights` per row, ordered by expert index (the forward reports the dense
/// gate's nonzeros in that order).
pub(crate) fn sorted_gate(taps: &HashMap<String, StTensor>, key: &str) -> Option<(Vec<f32>, Vec<f32>)> {
    let (i, w) = (taps.get(&format!("{key}.indices"))?, taps.get(&format!("{key}.weights"))?);
    let k = *i.shape.last().unwrap();
    let (mut si, mut sw) = (Vec::new(), Vec::new());
    for (ri, rw) in i.data.chunks(k).zip(w.data.chunks(k)) {
        let mut v: Vec<(f32, f32)> = ri.iter().copied().zip(rw.iter().copied()).collect();
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
        si.extend(v.iter().map(|p| p.0));
        sw.extend(v.iter().map(|p| p.1));
    }
    Some((si, sw))
}

/// The tiny `config.json` through the strict parser, minus the one key the dumper adds to mark it as not the release
/// (`_tiny_note`), which the parser rightly refuses.
pub(crate) fn tiny_config(dir: &std::path::Path) -> Deepseek41Config {
    let text = std::fs::read_to_string(dir.join("config.json")).expect("tiny config.json");
    let mut v: serde_json::Value = serde_json::from_str(&text).expect("tiny config.json is JSON");
    v.as_object_mut().expect("an object").remove("_tiny_note").expect("the dumper's marker");
    Deepseek41Config::from_json(&v.to_string()).unwrap_or_else(|e| panic!("tiny config: {e}"))
}

/// Per-tap comparison against the goldens, by tap family and phase kind.
pub(crate) struct Report {
    tol: f32,
    /// The smallest cosine similarity a non-exact tap may have (0 when only `tol` gates).
    pub min_cos: f64,
    /// `(family, phase kind)` -> smallest cosine similarity and where.
    pub cos: BTreeMap<(String, &'static str), (f64, String)>,
    /// `(family, phase kind)` -> worst relative error and where.
    pub worst: BTreeMap<(String, &'static str), (f32, String)>,
    pub compared: usize,
    pub failures: Vec<String>,
    /// The first tap of each phase, in execution order, over the tolerance: where a divergence starts.
    pub first: Vec<String>,
}

impl Report {
    pub fn new(tol: f32) -> Report {
        Report { tol, min_cos: 0.0, cos: BTreeMap::new(), worst: BTreeMap::new(), compared: 0, failures: Vec::new(), first: Vec::new() }
    }

    pub fn see(&mut self, phase: &str, name: &str, got: &[f32], want: &[f32]) {
        let kind = if phase == "prefill" { "prefill" } else { "decode" };
        let fam = family(name);
        let exact = EXACT.iter().any(|e| name.ends_with(e));
        let err = if got.len() != want.len() {
            f32::INFINITY
        } else if exact {
            if got == want { 0.0 } else { f32::INFINITY }
        } else {
            let scale = want.iter().fold(1f32, |m, v| m.max(v.abs()));
            got.iter().zip(want).fold(0f32, |m, (a, b)| if a.is_infinite() && a == b { m } else { m.max((a - b).abs()) }) / scale
        };
        self.compared += 1;
        if !exact && got.len() == want.len() {
            let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
            for (a, b) in got.iter().zip(want).filter(|(a, b)| a.is_finite() && b.is_finite()) {
                (ab, aa, bb) = (ab + f64::from(*a) * f64::from(*b), aa + f64::from(*a).powi(2), bb + f64::from(*b).powi(2));
            }
            let c = if aa == 0.0 && bb == 0.0 { 1.0 } else { ab / (aa.sqrt() * bb.sqrt()).max(1e-300) };
            let slot = self.cos.entry((fam.clone(), kind)).or_insert((2.0, String::new()));
            if c < slot.0 {
                *slot = (c, format!("{phase}/{name}"));
            }
            if c < self.min_cos {
                self.failures.push(format!("{phase}/{name}: cosine {c:.6} below {}", self.min_cos));
            }
        }
        let slot = self.worst.entry((fam, kind)).or_insert((0.0, String::new()));
        if err > slot.0 || err.is_nan() || slot.1.is_empty() {
            *slot = (err, format!("{phase}/{name}"));
        }
        let over = err.is_nan() || err > self.tol || (exact && err > 0.0);
        if over && !self.first.iter().any(|f| f.starts_with(&format!("{phase}/"))) {
            self.first.push(format!("{phase}/{name}: {err:.3e}"));
        }
        if over {
            let detail = if got.len() == want.len() && !exact {
                let scale = want.iter().fold(1f32, |m, v| m.max(v.abs()));
                let over = got.iter().zip(want).filter(|(a, b)| (*a - *b).abs() > self.tol * scale).count();
                let (i, _) = got.iter().zip(want).map(|(a, b)| (a - b).abs()).enumerate().fold((0, -1f32), |m, (i, e)| if e > m.1 { (i, e) } else { m });
                format!("{over} of {} elements over; worst at {i}: got {} want {}", got.len(), got[i], want[i])
            } else {
                format!("lengths {} / {}", got.len(), want.len())
            };
            self.failures.push(format!("{phase}/{name}: {err:.3e} ({detail})"));
        }
    }
}

#[brain_testutil::test]
fn the_tiny_text_forward_reproduces_the_reference_goldens() {
    let dir = brain_testutil::testdata_path("golden/deepseek41");
    let Some(src) = brain_testutil::golden::Source::open(&dir, DUMPER) else { return };
    if !src.require(&[("dim", 64), ("n_layers", 9)]) {
        return;
    }
    let enc_dir = dir.join("tiny/hf-encoded");
    let cfg = tiny_config(&enc_dir);
    let w = Weights::load(&enc_dir, &cfg).unwrap_or_else(|e| panic!("tiny checkpoint: {e}"));
    let reference = brain_testutil::parity::load(&dir.join("tiny/hf-fp32/model.safetensors"));
    assert_eq!(w.names().count(), reference.len(), "decoded parameters vs the dumper's f32 checkpoint");
    for (name, t) in &reference {
        let got = w.get(name).unwrap_or_else(|e| panic!("{e}"));
        assert!(got.iter().zip(&t.data).all(|(a, b)| a.to_bits() == b.to_bits()) && got.len() == t.data.len(), "{name}: decoded through the manifest differs from the dumper's dequantization");
    }
    println!("loaded {} parameters through the manifest, bit-equal to hf-fp32", reference.len());
    let vocab = data::engram_vocab::compressed_vocab(&std::fs::read_to_string(enc_dir.join("tokenizer.json")).expect("tokenizer.json")).expect("compressed vocabulary");

    let g = gpu_core::testgpu::dev(kernels());
    for (mode, numerics) in [("fp32", Numerics::Fp32), ("quant", Numerics::Quant)] {
        let taps = brain_testutil::parity::load(&dir.join(format!("{mode}/text.safetensors")));
        let model = Model::new(&g, tiny_config(&enc_dir), Weights::load(&enc_dir, &cfg).unwrap(), vocab.map.clone(), numerics, cfg.n_layers as usize).unwrap_or_else(|e| panic!("{e}"));
        let mut cache = model.cache(64);
        let mut report = Report::new(TOL);
        let mut phases = vec!["prefill".to_string()];
        phases.extend((0..).map(|k| format!("decode.{k}")).take_while(|p| taps.contains_key(&format!("{p}/tokens"))));
        assert!(phases.len() > 1, "{mode}: no decode steps recorded");
        for phase in &phases {
            let tokens: Vec<u32> = taps[&format!("{phase}/tokens")].data.iter().map(|&v| v as u32).collect();
            let mut got: Vec<(String, Vec<f32>)> = Vec::new();
            let logits = model.forward(&mut cache, &tokens, Some(&mut |name: &str, v: &[f32]| got.push((name.to_string(), v.to_vec())))).unwrap_or_else(|e| panic!("{mode} {phase}: {e}"));
            assert_eq!(logits.len(), cfg.vocab as usize);
            for (name, v) in &got {
                let key = format!("{phase}/{name}");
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
            // the greedy token agrees with the reference's
            let arg = model::hostmath::argmax_row(&logits) as usize;
            let want_id = taps[&format!("{phase}/output_ids")].data[0] as usize;
            assert_eq!(arg, want_id, "{mode} {phase}: greedy token");
        }
        println!("{mode}: {} taps compared over {} phases", report.compared, phases.len());
        for ((fam, kind), (e, at)) in &report.worst {
            println!("  {mode} {kind:<7} {fam:<44} worst {e:.3e} at {at}");
        }
        println!("  {mode}: first tap over {TOL:e} per phase: {:?}", report.first);
        assert!(report.failures.is_empty(), "{mode}: {} taps over tolerance {TOL:e}, first: {:?}", report.failures.len(), &report.failures[..report.failures.len().min(12)]);
        // every golden tap family of the text backbone the forward is meant to produce was compared
        let compared: std::collections::BTreeSet<String> = report.worst.keys().map(|k| k.0.clone()).collect();
        let missing: std::collections::BTreeSet<String> = taps.keys().filter(|k| k.starts_with("prefill/") || k.starts_with("decode.")).map(|k| family(k.split_once('/').unwrap().1)).filter(|f| !compared.contains(f)).collect();
        println!("  {mode}: golden tap families not compared: {missing:?}");
    }
}

/// Spec: a batched call is the single-sequence calls side by side. Three sequences of different prompt lengths (the
/// scenario's prompt, a prefix of it, the prompt without its first token) run alone and then together through
/// `Model::forward_batch`: one call prefills two of them, the next decodes those two while the third prefills (a prefill
/// and decode steps in one call, at ragged positions), then every call decodes all three. Each sequence's logits in
/// the batch match its own run's at every call within the single-run envelope (`TOL` relative to the logits' scale):
/// the batch only changes how many rows each product runs over, so its products may take another route and sum in
/// another order.
#[brain_testutil::test]
fn a_batch_of_sequences_matches_each_sequence_run_alone() {
    let dir = brain_testutil::testdata_path("golden/deepseek41");
    let Some(src) = brain_testutil::golden::Source::open(&dir, DUMPER) else { return };
    if !src.require(&[("dim", 64), ("n_layers", 9)]) {
        return;
    }
    let enc_dir = dir.join("tiny/hf-encoded");
    let cfg = tiny_config(&enc_dir);
    let vocab = data::engram_vocab::compressed_vocab(&std::fs::read_to_string(enc_dir.join("tokenizer.json")).expect("tokenizer.json")).expect("compressed vocabulary");
    let taps = brain_testutil::parity::load(&dir.join("fp32/text.safetensors"));
    let ids = |key: &str| -> Vec<u32> { taps[key].data.iter().map(|&v| v as u32).collect() };
    let prompt = ids("prefill/tokens");
    let next: Vec<u32> = (0..).map(|k| format!("decode.{k}/tokens")).take_while(|k| taps.contains_key(k)).flat_map(|k| ids(&k)).collect();
    assert!(prompt.len() >= 4 && next.len() >= 3, "the scenario has a prompt of {} and {} decode tokens", prompt.len(), next.len());
    let prompts = [prompt.clone(), prompt[..prompt.len() - 2].to_vec(), prompt[1..].to_vec()];
    // per call, which sequences take part (the third joins at the second call) and the tokens each brings
    let calls = next.len() + 1;
    let joins = [0usize, 0, 1];
    let tokens_at = |q: usize, call: usize| -> Option<Vec<u32>> {
        match call.checked_sub(joins[q]) {
            None => None,
            Some(0) => Some(prompts[q].clone()),
            Some(k) => next.get(k - 1).map(|&t| vec![t]),
        }
    };
    let g = gpu_core::testgpu::dev(kernels());
    for (mode, numerics) in [("fp32", Numerics::Fp32), ("quant", Numerics::Quant)] {
        let model = Model::new(&g, tiny_config(&enc_dir), Weights::load(&enc_dir, &cfg).unwrap(), vocab.map.clone(), numerics, cfg.n_layers as usize).unwrap_or_else(|e| panic!("{e}"));
        // each sequence alone: logits per call it takes part in
        let mut alone: Vec<Vec<Option<Vec<f32>>>> = Vec::new();
        for q in 0..prompts.len() {
            let mut cache = model.cache(64);
            alone.push((0..calls).map(|call| tokens_at(q, call).map(|t| model.forward(&mut cache, &t, None).unwrap_or_else(|e| panic!("{mode} alone {q} call {call}: {e}")))).collect());
        }
        let mut caches: Vec<_> = (0..prompts.len()).map(|_| model.cache(64)).collect();
        let mut worst = 0f32;
        for call in 0..calls {
            let toks: Vec<(usize, Vec<u32>)> = (0..prompts.len()).filter_map(|q| tokens_at(q, call).map(|t| (q, t))).collect();
            let mut seqs: Vec<BatchSeq> = Vec::new();
            for (q, cache) in caches.iter_mut().enumerate() {
                if let Some((_, t)) = toks.iter().find(|(tq, _)| *tq == q) {
                    seqs.push(BatchSeq { cache, tokens: t });
                }
            }
            let got = model.forward_batch(&mut seqs, None).unwrap_or_else(|e| panic!("{mode} batch call {call}: {e}"));
            assert_eq!(got.len(), toks.len());
            for ((q, _), logits) in toks.iter().zip(&got) {
                let want = alone[*q].get(call).and_then(Option::as_ref).expect("the sequence took part alone too");
                let scale = want.iter().fold(1f32, |m, v| m.max(v.abs()));
                let err = logits.iter().zip(want).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale;
                worst = worst.max(err);
                assert!(err <= TOL, "{mode} call {call} sequence {q}: batched logits differ from its own run by {err:.3e} (> {TOL:e})");
            }
        }
        println!("{mode}: {calls} batched calls of up to {} sequences, worst logits deviation from the single runs {worst:.3e}", prompts.len());
    }
}
