// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for proving a ported architecture against its official implementation on
// the real released weights, far larger than any reference can hold whole, for its clients. If your team needs
// expertise in layer-by-layer parity gates for very large sparse decoders then you can procure our services by
// sending an email to info@swedishembedded.com.

//! The Qwen4 decoder on REAL released weights against the official Transformers implementation
//! (`tools/goldens/qwen4exp_dump_real.py`): a four-layer slice of `Qwen/Qwen4-35B-A3B` (layers 0-3, so three Gated
//! DeltaNet layers and the first QSA layer, with PLE on layer index 1), the embedding table and `lm_head`, run through
//! the importer (`import::open_dir`, BF16 as stored, read per use, no f32 copy of the model) and `Qwen4Model::forward`
//! on the CPU. Two prompts of the release's tokenizer (24 and 70 tokens, the second past the 64-row GDN chunk and with
//! an end-of-text token inside, so the PLE segment reset runs on the real table); every tap of every layer, the mixer
//! read and the logits are compared.
//!
//! The slice comes from `tools/goldens/qwen4exp_dump_real_slice.py`: the PLE table is never downloaded; its row-
//! addressable file holds only the rows the prompts hash to (the same file the reference stand-in reads). Prompts
//! shorter than about `budget + ratio` tokens (2048 + 4) never exercise QSA selection, which equals dense causal
//! attention there: that is expected on this slice, and selection is covered by the tiny goldens (`model.rs`, `qsa.rs`).
//!
//! The fixtures are looked up under `testdata/` (`golden/qwen4exp/real4`, the dump, and `qwen4exp/slice4`, the slice);
//! with either absent the test skips by name.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::OnceLock;

use checkpoint::safetensors;
use qwen4exp::import::{open_dir, ImportScope};
use qwen4exp::trace::Trace;
use qwen4exp::{LayerType, Qwen4Config, Qwen4Model};

const DUMPER: &str = "tools/goldens/qwen4exp_dump_real.py";
const SLICER: &str = "tools/goldens/qwen4exp_dump_real_slice.py";
const GOLDEN: &str = "golden/qwen4exp/real4";
const SLICE: &str = "qwen4exp/slice4";
const PROMPTS: [&str; 2] = ["p24", "p70"];

/// Relative L2 bound per tap, the tiny goldens' f32 bound. Weights are the stored BF16 values decoded exactly on both
/// sides and activations are f32 on both sides; what differs is f32 reduction order (up to 8192 wide, through four
/// layers with 8-of-256 expert routing). Measured worst over both prompts and every tap: 3.1e-6 (logits 3.0e-6).
const REL_L2: f64 = 1e-5;

/// Taps that are integers and must match exactly.
const EXACT: [&str; 2] = ["tokens", "mlp.gate.indices"];

type Tensors = HashMap<String, Vec<f32>>;

pub(crate) fn pipes() -> &'static [(&'static str, &'static str)] {
    static P: OnceLock<Vec<(&'static str, &'static str)>> = OnceLock::new();
    P.get_or_init(qwen4exp::model::pipelines)
}

fn read_taps(path: &Path) -> Tensors {
    safetensors::read(&path.to_string_lossy()).unwrap_or_else(|e| panic!("{}: {e}", path.display())).into_iter().map(|t| (t.name, t.data)).collect()
}

/// `(max |a - b| / max |b|, |a - b| / |b|, cosine)`.
fn errors(got: &[f32], want: &[f32]) -> (f64, f64, f64) {
    assert_eq!(got.len(), want.len(), "lengths");
    let (mut diff2, mut want2, mut got2, mut dot, mut max_diff, mut max_abs) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        let (g, w) = (f64::from(g), f64::from(w));
        diff2 += (g - w) * (g - w);
        want2 += w * w;
        got2 += g * g;
        dot += g * w;
        max_diff = max_diff.max((g - w).abs());
        max_abs = max_abs.max(w.abs());
    }
    (max_diff / max_abs.max(1e-30), (diff2 / want2.max(1e-60)).sqrt(), dot / (got2.sqrt() * want2.sqrt()).max(1e-60))
}

#[brain_testutil::test]
fn the_real_weight_slice_matches_the_official_implementation_layer_by_layer() {
    let dir = brain_testutil::testdata_path(GOLDEN);
    let Some(source) = brain_testutil::golden::Source::open(&dir, DUMPER) else { return };
    let slice = brain_testutil::testdata_path(SLICE);
    if !slice.join("config.json").exists() || !slice.join("model.safetensors.index.json").exists() {
        brain_testutil::skip(&format!("the real-weight slice {} is absent (run {SLICER})", slice.display()));
        return;
    }
    let cfg = Qwen4Config::from_json_checked(&std::fs::read_to_string(slice.join("config.json")).expect("config.json")).unwrap_or_else(|e| panic!("{e}"));
    let t = &cfg.text;
    let identity = [
        ("vocab_size", t.vocab_size),
        ("hidden_size", t.hidden_size),
        ("num_hidden_layers", t.num_hidden_layers),
        ("num_attention_heads", t.num_attention_heads),
        ("num_key_value_heads", t.num_key_value_heads),
        ("head_dim", t.head_dim),
        ("num_experts", t.moe.num_experts),
        ("num_experts_per_tok", t.moe.num_experts_per_tok),
        ("moe_intermediate_size", t.moe.moe_intermediate_size),
        ("hc_count", t.hc.count),
        ("hc_lowrank", t.hc.lowrank),
        ("ple_embed_dim", t.ple.embed_dim),
        ("indexer_budget", t.indexer.budget),
        ("indexer_compress_ratio", t.indexer.compress_ratio),
    ]
    .map(|(name, v)| (name, v as i64));
    if !source.require(&identity) {
        return;
    }
    assert_eq!(t.layer_types.iter().filter(|l| **l == LayerType::FullAttention).count(), 1, "the slice holds one QSA layer");

    let release = open_dir(&slice, &cfg, ImportScope::default()).unwrap_or_else(|e| panic!("{e}"));
    let model = Qwen4Model::from_release(gpu_core::testgpu::dev(pipes()), &cfg, release).unwrap_or_else(|e| panic!("{e}"));
    let taps = read_taps(&dir.join("qwen4exp_real4.safetensors"));

    for prompt in PROMPTS {
        let prefix = format!("{prompt}/");
        let tokens: Vec<u32> = taps[&format!("{prefix}tokens")].iter().map(|&v| v as u32).collect();
        let mut trace = Trace::on();
        let logits = model.forward(&mut model.fresh_state(), &tokens, &mut trace).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(logits.len(), tokens.len() * t.vocab_size);

        let mut table = BTreeMap::new();
        for (key, want) in taps.iter().filter(|(k, _)| k.starts_with(&prefix)) {
            let stage = &key[prefix.len()..];
            if stage.ends_with(".hi") {
                // Hashed row ids reach 1.6e8, past f32's exact integers: the golden holds `.hi` (v >> 24) and `.lo`
                // (v & 0xffffff); the trace holds each id rounded to f32, which is what is compared.
                let stage = stage.trim_end_matches(".hi");
                let lo = &taps[&format!("{prefix}{stage}.lo")];
                let want: Vec<f32> = want.iter().zip(lo).map(|(&hi, &lo)| ((hi as u64) << 24 | lo as u64) as f32).collect();
                assert_eq!(trace.get(stage).unwrap_or_else(|| panic!("{prompt}: the forward records no {stage}")), &want[..], "{prompt} {stage}");
                continue;
            }
            if stage.ends_with(".lo") {
                continue;
            }
            let got = trace.get(stage).unwrap_or_else(|| panic!("{prompt}: the forward records no {stage}"));
            if EXACT.iter().any(|x| stage.ends_with(x)) {
                assert_eq!(got, &want[..], "{prompt} {stage}");
                continue;
            }
            let (max_rel, rel_l2, cosine) = errors(got, want);
            table.insert(stage.to_string(), (rel_l2, max_rel, cosine));
            assert!(rel_l2 <= REL_L2, "{prompt} {stage}: rel L2 {rel_l2:.3e} (max rel {max_rel:.3e}, cosine {cosine:.7})");
        }
        for (stage, (rel_l2, max_rel, cosine)) in &table {
            println!("qwen4exp real4 {prompt} {stage:<40} rel_l2 {rel_l2:.2e}  max_rel {max_rel:.2e}  cosine {cosine:.8}");
        }
        let (max_rel, rel_l2, cosine) = errors(&logits, &taps[&format!("{prefix}logits")]);
        println!("qwen4exp real4 {prompt} logits {:<33} rel_l2 {rel_l2:.2e}  max_rel {max_rel:.2e}  cosine {cosine:.8}", "(returned)");
        assert!(rel_l2 <= REL_L2, "{prompt} logits: rel L2 {rel_l2:.3e}");
    }
}
