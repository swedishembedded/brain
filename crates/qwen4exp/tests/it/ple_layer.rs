// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for proving a ported architecture against its reference stage by stage for
// its clients. If your team needs expertise in parity gates for hashed N-gram memories then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The PLE layer (`qwen4exp::ple_layer`) against the reference taps of the tiny golden
//! (`tools/goldens/qwen4exp_dump_reference.py`): the hashed row ids exactly, and the gathered rows, key and value, gate,
//! the convolution branch and the layer's contribution in binary32, for the prefill chunk and for the two single-token
//! decode steps after it (the first of which is the end-of-sequence token, the second the token after it), including
//! the state each leaves (the convolution window and the cached context ids).

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::OnceLock;

use brain_testutil::parity::Report;
use checkpoint::safetensors;
use gpu_core::Gpu;
use qwen4exp::config::TextConfig;
use qwen4exp::ple_layer::{self, NgramRows, PleLayer, PleOutput, PleState, PleWeights, ReleaseRows};
use qwen4exp::Qwen4Config;

use crate::support::{tiny_config, value, Release, TempDir};

const DUMPER: &str = "tools/goldens/qwen4exp_dump_reference.py";
const GOLDEN: &str = "golden/qwen4exp/tiny";
/// The decoder layer the golden's PLE sits on (`ple_layer_ids: [2]`, one-indexed).
const LAYER: usize = 1;
/// Both sides compute in binary32; the reference recomposes the same stages to about 1e-7.
const MAX_REL: f64 = 1e-5;
const COSINE_FLOOR: f64 = 0.999_999;

fn pipes() -> &'static [(&'static str, &'static str)] {
    static P: OnceLock<Vec<(&'static str, &'static str)>> = OnceLock::new();
    P.get_or_init(ple_layer::pipelines)
}

fn read(path: &std::path::Path) -> HashMap<String, Vec<f32>> {
    safetensors::read(&path.to_string_lossy()).unwrap_or_else(|e| panic!("{e}")).into_iter().map(|t| (t.name, t.data)).collect()
}

/// The tiny golden's PLE layer: its weights and table straight from the F32 reference checkpoint.
struct Golden {
    text: TextConfig,
    layer: PleLayer,
    table: ShardedTable,
    taps: HashMap<String, Vec<f32>>,
    eos: u32,
}

/// The N-gram table as the checkpoint stores it: equal shards, row addressable.
struct ShardedTable {
    shard_rows: usize,
    row_len: usize,
    shards: Vec<Vec<f32>>,
    requested: Cell<usize>,
}

impl NgramRows for ShardedTable {
    fn rows(&self, rows: &[u64]) -> Result<Vec<f32>, String> {
        self.requested.set(self.requested.get() + rows.len());
        let mut out = Vec::with_capacity(rows.len() * self.row_len);
        for &r in rows {
            let (shard, at) = (r as usize / self.shard_rows, r as usize % self.shard_rows);
            let shard = self.shards.get(shard).ok_or_else(|| format!("row {r} is outside the table"))?;
            out.extend_from_slice(&shard[at * self.row_len..][..self.row_len]);
        }
        Ok(out)
    }
}

fn golden() -> Option<Golden> {
    let dir = brain_testutil::testdata_path(GOLDEN);
    let src = brain_testutil::golden::Source::open(&dir, DUMPER)?;
    let text = Qwen4Config::from_json_checked(&std::fs::read_to_string(dir.join("checkpoint/config.json")).expect("config.json")).unwrap_or_else(|e| panic!("{e}")).text;
    let identity = [("hidden_size", text.hidden_size), ("hc_count", text.hc.count), ("ple_embed_dim", text.ple.embed_dim), ("heads_per_ngram", text.ple.heads_per_ngram), ("ngram_vocab_size_base", text.ple.ngram_vocab_size_base), ("vocab_size", text.vocab_size)];
    if !src.require(&identity.map(|(k, v)| (k, v as i64))) {
        return None;
    }
    let weights = read(&dir.join("checkpoint/model.safetensors"));
    let prefix = format!("model.language_model.layers.{LAYER}.ple");
    let tensor = |leaf: &str| weights.get(&format!("{prefix}.{leaf}")).unwrap_or_else(|| panic!("checkpoint has no {prefix}.{leaf}")).clone();
    let gain = |leaf: &str| tensor(leaf).iter().map(|w| 1.0 + w).collect::<Vec<f32>>();
    let layer_weights = PleWeights {
        key_proj: tensor("key_proj.weight"),
        value_proj: tensor("value_proj.weight"),
        norm_key: gain("norm_key.weight"),
        norm_query: gain("norm_query.weight"),
        norm_conv: gain("norm_conv.weight"),
        conv: tensor("conv1d.weight"),
    };
    let heads = (text.ple.ngram_size - 1) * text.ple.heads_per_ngram;
    let row_len = text.ple.embed_dim / heads;
    let shards: Vec<Vec<f32>> = (0..text.ple.split_ngram_parts).map(|i| tensor(&format!("ple_embedding.ngram_embedding.shard_{i}.weight"))).collect();
    let table = ShardedTable { shard_rows: shards[0].len() / row_len, row_len, shards, requested: Cell::new(0) };
    let layer = PleLayer::new(&text, 0, layer_weights).unwrap_or_else(|e| panic!("{e}"));
    let eos = text.eos_token_id as u32;
    Some(Golden { text, layer, table, taps: read(&dir.join("qwen4exp_tiny_r2.safetensors")), eos })
}

fn gpu() -> Gpu {
    gpu_core::testgpu::dev(pipes())
}

impl Golden {
    fn tap(&self, name: &str) -> &[f32] {
        self.taps.get(name).unwrap_or_else(|| panic!("golden has no tap {name}; re-run {DUMPER}"))
    }

    fn ints(&self, name: &str) -> Vec<i64> {
        self.tap(name).iter().map(|&v| v as i64).collect()
    }

    /// One call of the layer on `phase` (`prefill`, `decode.0`, ...), compared with that phase's taps.
    fn step(&self, g: &Gpu, state: &mut PleState, phase: &str, report: &mut Report) -> PleOutput {
        let tokens: Vec<u32> = self.tap(&format!("{phase}/tokens")).iter().map(|&t| t as u32).collect();
        let hidden = self.tap(&format!("{phase}/layers.{LAYER}.in"));
        let out = self.layer.forward(g, &self.table, state, &tokens, hidden).unwrap_or_else(|e| panic!("{e}"));
        let tap = |leaf: &str| format!("{phase}/layers.{LAYER}.ple.{leaf}");

        assert_eq!(out.ids, self.ints(&tap("hashed_ids")), "{phase}: hashed ids");
        let stages: [(&str, &[f32]); 8] = [
            ("rows", &out.rows),
            ("key_proj.out", &out.key),
            ("value_proj.out", &out.value),
            ("gate", &out.gate),
            ("norm_conv.out", &out.normed),
            ("conv.out", &out.branch),
            ("out", &out.contribution),
            ("embedding.out", &out.rows),
        ];
        for (leaf, got) in stages {
            let want = self.tap(&tap(leaf));
            report.check(&format!("{phase} {leaf}"), got, want);
            let scale = want.iter().fold(0f32, |m, w| m.max(w.abs())).max(1e-30);
            let worst = got.iter().zip(want).fold(0f32, |m, (g, w)| m.max((g - w).abs())) / scale;
            assert!(f64::from(worst) <= MAX_REL, "{phase} {leaf}: max relative error {worst:e}");
        }
        out
    }

    /// The state the reference's cache holds after `phase`.
    fn check_state(&self, state: &PleState, phase: &str) {
        let window = self.tap(&format!("state.{phase}/layers.{LAYER}.conv.1"));
        assert_eq!(state.window().len(), window.len());
        let worst = state.window().iter().zip(window).fold(0f32, |m, (g, w)| m.max((g - w).abs()));
        assert!(worst <= 1e-6, "{phase}: conv window differs by {worst:e}");
        let context = self.tap(&format!("state.{phase}/layers.{LAYER}.conv.2")).iter().map(|&v| v as i64).collect::<Vec<_>>();
        assert_eq!(self.layer.context(state), context, "{phase}: cached context ids");
    }
}

#[brain_testutil::test]
fn the_ple_layer_matches_the_reference_for_prefill_and_both_decode_steps() {
    let Some(golden) = golden() else { return };
    let g = gpu();
    let mut state = golden.layer.fresh_state();
    let mut report = Report::wide(COSINE_FLOOR, 28);

    let prefill = golden.step(&g, &mut state, "prefill", &mut report);
    golden.check_state(&state, "prefill");
    // The golden has to exercise what the hash is for: end-of-sequence inside the prompt, and a decode step that is
    // end-of-sequence itself followed by one that must not look back past it.
    assert!(golden.tap("prefill/tokens").iter().filter(|&&t| t as u32 == golden.eos).count() >= 2, "the prompt has no end-of-sequence token");
    assert_eq!(golden.tap("decode.0/tokens"), [golden.eos as f32], "the first decode token is end-of-sequence");
    golden.step(&g, &mut state, "decode.0", &mut report);
    golden.check_state(&state, "decode.0");
    golden.step(&g, &mut state, "decode.1", &mut report);
    golden.check_state(&state, "decode.1");

    // Only the rows asked for were read: `heads` per token, never the table.
    let tokens = prefill.ids.len() / 8 + 2;
    assert_eq!(golden.table.requested.get(), tokens * 8);
    let (name, cosine, max_abs) = report.worst().clone();
    println!("worst stage {name}: cosine {cosine:.10}, max_abs {max_abs:.3e}");
    assert!(cosine >= COSINE_FLOOR, "{name}: cosine {cosine}");
}

/// Prefill in chunks of any size, and token by token, leaves the layer where one whole prefill does.
#[brain_testutil::test]
fn chunked_calls_equal_one_prefill() {
    let Some(golden) = golden() else { return };
    let g = gpu();
    let tokens: Vec<u32> = golden.tap("prefill/tokens").iter().map(|&t| t as u32).collect();
    let hidden = golden.tap(&format!("prefill/layers.{LAYER}.in"));
    let c = golden.text.hc.count * golden.text.hidden_size;
    let whole = golden.layer.forward(&g, &golden.table, &mut golden.layer.fresh_state(), &tokens, hidden).unwrap();

    for chunks in [vec![1usize; tokens.len()], vec![5, 1, 60], vec![33, 33]] {
        let mut state = golden.layer.fresh_state();
        let (mut at, mut contribution) = (0, Vec::new());
        for len in chunks {
            let out = golden.layer.forward(&g, &golden.table, &mut state, &tokens[at..at + len], &hidden[at * c..(at + len) * c]).unwrap();
            contribution.extend(out.contribution);
            at += len;
        }
        let worst = contribution.iter().zip(&whole.contribution).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst <= 1e-5, "chunked contribution differs by {worst:e}");
        golden.check_state(&state, "prefill");
    }
}

/// The importer's side: the layer's tensors and table rows come out of an opened release and run end to end.
#[brain_testutil::test]
fn a_layer_loaded_from_a_release_reads_its_tensors_and_table_rows() {
    let release = Release::new(qwen4exp::manifest::Layout::Bf16);
    let dir = TempDir::new("ple-layer");
    release.write(dir.path());
    let config = tiny_config();
    let source = qwen4exp::import::open_dir(dir.path(), &config, qwen4exp::import::ImportScope::default()).unwrap_or_else(|e| panic!("{e}"));

    let weights = PleWeights::from_source(&source, 1).unwrap_or_else(|e| panic!("{e}"));
    let stored = "model.language_model.layers.1.ple.key_proj.weight";
    assert_eq!(weights.key_proj, (0..weights.key_proj.len() as u64).map(|i| value(stored, i)).collect::<Vec<_>>());
    let gain = "model.language_model.layers.1.ple.norm_conv.weight";
    assert_eq!(weights.norm_conv, (0..weights.norm_conv.len() as u64).map(|i| 1.0 + value(gain, i)).collect::<Vec<_>>(), "gains are served as applied (1 + w)");

    let layer = PleLayer::new(&config.text, 0, weights).unwrap_or_else(|e| panic!("{e}"));
    let table = ReleaseRows { source: &source, layer: 1 };
    let g = gpu();
    let (tokens, c) = ([3u32, 17, 17, 40], config.text.hc.count * config.text.hidden_size);
    let hidden: Vec<f32> = (0..tokens.len() * c).map(|i| ((i * 7 % 23) as f32 - 11.0) / 8.0).collect();
    let out = layer.forward(&g, &table, &mut layer.fresh_state(), &tokens, &hidden).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(out.contribution.len(), hidden.len());
    assert!(out.contribution.iter().all(|v| v.is_finite()) && out.contribution.iter().any(|v| *v != 0.0));
    let first_row = source.ple_rows(1, &[out.ids[0] as u64]).unwrap();
    assert_eq!(&out.rows[..first_row.len()], &first_row[..], "the gathered rows are the release's rows");
}
