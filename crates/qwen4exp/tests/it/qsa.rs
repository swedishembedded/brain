// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for proving a ported sparse attention against its reference token by
// token for its clients. If your team needs expertise in parity gates for budgeted attention and its caches then you
// can procure our services by sending an email to info@swedishembedded.com.

//! `model::qsa` against the reference taps of the tiny golden (`tools/goldens/qwen4exp_dump_reference.py`), for both
//! QSA settings (ratio 2 budget 8, ratio 4 budget 12, so most rows select): every QSA layer's projections, indexer
//! scores, selected token sets (exact), attention output, gated output and `o_proj` output over the 66-token prefill
//! and the two cached decode steps, and the cache after each phase (rotated keys, values, pooled keys of the complete
//! groups, the open group's raw keys and rotary row).
//!
//! The reference returns each selection in descending-score order with `-1` padding; the port lists groups
//! ascending, so the sets are compared. The dumper asserts every selection has a top-k boundary with a margin (no
//! tie decides membership), so the port's tie rule cannot change a set here.

use std::collections::HashMap;

use checkpoint::safetensors;
use model::hostmath::linear_rows;
use model::qsa::{QsaCache, QsaNorms, QsaRows, QsaShape};
use qwen4exp::{LayerType, Qwen4Config};

const GOLDEN: &str = "golden/qwen4exp/tiny";
/// The goldens are f32 and the reference self-checks to about 1e-6.
const MAX_REL: f64 = 1e-5;

type Tensors = HashMap<String, Vec<f32>>;

fn load(rel: &str) -> Tensors {
    let path = brain_testutil::testdata(&format!("{GOLDEN}/{rel}"));
    safetensors::read(&path).unwrap_or_else(|e| panic!("{e}")).into_iter().map(|t| (t.name, t.data)).collect()
}

/// `max |a - b| / max |b|`: the reference's own `max_rel`.
fn max_rel(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len(), "lengths");
    let scale = want.iter().fold(0.0f64, |m, &w| m.max(f64::from(w).abs())).max(1e-30);
    got.iter().zip(want).fold(0.0f64, |m, (&g, &w)| m.max(f64::from(g - w).abs())) / scale
}

/// Worst relative error per stage over phases and layers.
#[derive(Default)]
struct Worst(HashMap<String, (f64, usize)>);

impl Worst {
    fn note(&mut self, stage: &str, got: &[f32], want: &[f32]) {
        let e = self.0.entry(stage.to_string()).or_default();
        e.0 = e.0.max(max_rel(got, want));
        e.1 += 1;
    }

    fn check(&self, case: &str, stages: usize) {
        for (stage, (err, count)) in &self.0 {
            eprintln!("qsa {case} {stage}: max rel {err:.3e} over {count} tensors");
            assert!(*err < MAX_REL, "{case} {stage}: max rel {err:.3e}");
        }
        assert_eq!(self.0.len(), stages, "{case}: every stage was compared");
    }
}

fn config(dir: &str) -> Qwen4Config {
    let text = std::fs::read_to_string(brain_testutil::testdata(&format!("{GOLDEN}/{dir}/config.json"))).unwrap();
    Qwen4Config::from_json_checked(&text).unwrap_or_else(|e| panic!("{e}"))
}

fn shape(cfg: &Qwen4Config) -> QsaShape {
    let t = &cfg.text;
    QsaShape {
        heads: t.num_attention_heads,
        kv_heads: t.num_key_value_heads,
        head_dim: t.head_dim,
        rope_half: t.rotary_dim() / 2,
        index_heads: t.indexer.n_heads,
        index_head_dim: t.indexer.head_dim,
        ratio: t.indexer.compress_ratio,
        budget: t.indexer.budget,
        eps: t.rms_norm_eps as f32,
    }
}

/// `[1, heads, T, d]` as `[T, heads * d]`.
fn token_major(x: &[f32], heads: usize, d: usize) -> Vec<f32> {
    let t = x.len() / (heads * d);
    (0..t).flat_map(|p| (0..heads).flat_map(move |h| &x[(h * t + p) * d..(h * t + p + 1) * d])).copied().collect()
}

/// One QSA layer's weights in the release naming.
struct Layer {
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    index_qk_proj: Vec<f32>,
    gains: [Vec<f32>; 4],
}

impl Layer {
    fn load(weights: &Tensors, i: usize) -> Layer {
        let get = |leaf: &str| weights.get(&format!("model.language_model.layers.{i}.self_attn.{leaf}.weight")).unwrap_or_else(|| panic!("layer {i}: {leaf}")).clone();
        Layer {
            q_proj: get("q_proj"),
            k_proj: get("k_proj"),
            v_proj: get("v_proj"),
            o_proj: get("o_proj"),
            index_qk_proj: get("indexer.index_qk_proj"),
            gains: [get("q_norm"), get("k_norm"), get("indexer.q_layernorm"), get("indexer.k_layernorm")],
        }
    }

    fn norms(&self) -> QsaNorms<'_> {
        QsaNorms { q_norm: &self.gains[0], k_norm: &self.gains[1], index_q_norm: &self.gains[2], index_k_norm: &self.gains[3] }
    }
}

fn run_case(case: &str, checkpoint: &str) {
    if !brain_testutil::testdata_path(&format!("{GOLDEN}/manifest.json")).exists() {
        brain_testutil::skip("qwen4exp tiny goldens absent; run tools/goldens/qwen4exp_dump_reference.py or make testdata/fetch");
        return;
    }
    let cfg = config(checkpoint);
    let sh = shape(&cfg);
    let (taps, weights) = (load(&format!("qwen4exp_tiny_{case}.safetensors")), load(&format!("{checkpoint}/model.safetensors")));
    let hidden = cfg.text.hidden_size;
    let total = taps["full/tokens"].len();
    let rope = model::rope_table::half_split_table(2 * sh.rope_half, cfg.text.rope.theta as f32, total);
    let mut worst = Worst::default();
    let (mut selecting, mut self_excluded) = (0, 0);
    for i in cfg.text.layer_indices(LayerType::FullAttention) {
        let layer = Layer::load(&weights, i);
        let mut cache = QsaCache::new();
        for phase in ["prefill", "decode.0", "decode.1"] {
            let tap = |k: &str| taps.get(&format!("{phase}/layers.{i}.{k}")).unwrap_or_else(|| panic!("tap {phase}/layers.{i}.{k}"));
            let x = tap("attn_hyper_connection.read");
            let rows = x.len() / hidden;
            let start = cache.len();
            let q_full = linear_rows(x, &layer.q_proj, rows, hidden, sh.q_full_dim());
            let k = linear_rows(x, &layer.k_proj, rows, hidden, sh.kv_dim());
            let v = linear_rows(x, &layer.v_proj, rows, hidden, sh.kv_dim());
            let index_qk = linear_rows(x, &layer.index_qk_proj, rows, hidden, sh.index_qk_dim());
            worst.note("q_proj", &q_full, tap("self_attn.q_proj.out"));
            worst.note("index_qk_proj", &index_qk, tap("self_attn.indexer.index_qk_proj.out"));
            let half = sh.rope_half;
            let (cos, sin) = (&rope.cos[start * half..(start + rows) * half], &rope.sin[start * half..(start + rows) * half]);
            let step = cache.extend(&sh, &layer.norms(), &QsaRows { q_full: &q_full, k: &k, v: &v, index_qk: &index_qk, cos, sin }, rows).unwrap();

            // Scores and selections, row by row, against the groups complete at the row.
            let iq = QsaCache::index_queries(&sh, &layer.norms(), &index_qk, cos, sin, rows);
            let (golden_scores, golden_ids) = (tap("self_attn.indexer.scores"), tap("self_attn.indexer.indices"));
            let (ncols, width) = (golden_scores.len() / rows, golden_ids.len() / rows);
            let iq_row = sh.index_heads * sh.index_head_dim;
            for r in 0..rows {
                let pos = start + r;
                let scores = cache.index_scores(&sh, &iq[r * iq_row..(r + 1) * iq_row], pos);
                worst.note("index_scores", &scores, &golden_scores[r * ncols..r * ncols + scores.len()]);
                let mut want: Vec<i32> = golden_ids[r * width..(r + 1) * width].iter().filter(|&&v| v >= 0.0).map(|&v| v as i32).collect();
                want.sort_unstable();
                let mut got = step.selection.row(r).to_vec();
                got.sort_unstable();
                assert_eq!(got, want, "{case} {phase} layer {i} row {r} (position {pos}): selected tokens");
                selecting += usize::from(scores.len() > sh.group_budget());
                self_excluded += usize::from(!got.contains(&(pos as i32)));
            }

            // The attention output before the gate, from the reference's own probabilities over the cached values.
            let probs = tap("self_attn.probs");
            let kv_len = cache.len();
            let (hd, group) = (sh.head_dim, sh.heads / sh.kv_heads);
            let values = cache.values();
            let mut attn = vec![0f32; rows * sh.out_dim()];
            for r in 0..rows {
                for h in 0..sh.heads {
                    let p = &probs[(h * rows + r) * kv_len..(h * rows + r + 1) * kv_len];
                    let out = &mut attn[(r * sh.heads + h) * hd..(r * sh.heads + h + 1) * hd];
                    for (j, &w) in p.iter().enumerate() {
                        let v = &values[j * sh.kv_dim() + (h / group) * hd..][..hd];
                        out.iter_mut().zip(v).for_each(|(o, v)| *o += w * v);
                    }
                }
            }
            worst.note("attention", &step.attn, &attn);
            worst.note("gated", &step.gated, tap("self_attn.o_proj.in"));
            worst.note("o_proj", &linear_rows(&step.gated, &layer.o_proj, rows, sh.out_dim(), hidden), tap("self_attn.o_proj.out"));

            // The cache after the phase.
            let state = |k: &str| taps.get(&format!("state.{phase}/layers.{i}.{k}")).unwrap_or_else(|| panic!("state.{phase}/layers.{i}.{k}"));
            worst.note("cache_keys", cache.keys(), &token_major(state("keys"), sh.kv_heads, hd));
            worst.note("cache_values", cache.values(), &token_major(state("values"), sh.kv_heads, hd));
            let pooled = cache.pooled_keys();
            assert_eq!(pooled.len(), kv_len / sh.ratio * sh.index_head_dim, "{case} {phase}: complete groups only");
            worst.note("cache_pooled", pooled, &state("compressed")[..pooled.len()]);
            let tail = state("tail");
            let tail_row = sh.index_head_dim + 4 * half;
            let open_rows = kv_len % sh.ratio;
            let open: Vec<f32> = tail.chunks_exact(tail_row).take(open_rows).flat_map(|t| &t[..sh.index_head_dim]).copied().collect();
            worst.note("cache_open_keys", cache.open_keys(), &open);
            assert!(tail.chunks_exact(tail_row).skip(open_rows).all(|t| t.iter().all(|&v| v == 0.0)), "{case} {phase}: the tail is zero past the open group");
            if open_rows > 0 {
                let rot = &tail[sh.index_head_dim..tail_row];
                let want: Vec<f32> = rot[..half].iter().chain(&rot[2 * half..3 * half]).copied().collect();
                worst.note("cache_open_rope", cache.open_rope(), &want);
            }
        }
    }
    worst.check(case, 11);
    eprintln!("qsa {case}: {selecting} selecting rows, {self_excluded} rows outside their own selection");
    let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(brain_testutil::testdata(&format!("{GOLDEN}/manifest.json"))).unwrap()).unwrap();
    let counted = &manifest["cases"][case];
    assert_eq!((selecting as u64, self_excluded as u64), (counted["selecting_rows"].as_u64().unwrap(), counted["self_excluded"].as_u64().unwrap()), "{case}: the reference's own counts");
    assert!(selecting > 0 && self_excluded > 0, "{case}: selection is exercised");
}

#[brain_testutil::test]
fn ratio_two_matches_the_reference_prefill_decode_and_cache() {
    run_case("r2", "checkpoint");
}

#[brain_testutil::test]
fn ratio_four_matches_the_reference_prefill_decode_and_cache() {
    run_case("r4", "checkpoint-r4");
}
