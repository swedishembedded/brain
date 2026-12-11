// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for proving a ported architecture against its reference stage by stage and
// layer by layer for its clients. If your team needs expertise in parity gates for hybrid sparse decoders then you can
// procure our services by sending an email to info@swedishembedded.com.

//! The composed Qwen4 decoder (`qwen4exp::Qwen4Model`) against the tiny reference goldens
//! (`tools/goldens/qwen4exp_dump_reference.py`), for both QSA settings (ratio 2 budget 8, ratio 4 budget 12): every
//! recorded stage of every layer, each layer's output, the final mixer read and the logits of the 66-token prefill and
//! of the two cached decode steps after it, and the state after each phase (GDN recurrent state and convolution window,
//! QSA cache, PLE convolution window and cached context). The weights come from the golden's F32 checkpoint through
//! the manifest's canonical names, the importer's convention.
//!
//! Stages the reference taps that the port never materialises are listed in [`UNOBSERVED`] with the stage that pins
//! them; every other tap must be compared.

use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

use checkpoint::safetensors;
use gpu_core::Gpu;
use qwen4exp::config::TextConfig;
use qwen4exp::import::ImportScope;
use qwen4exp::manifest::{Layout, Manifest, Origin, Trainability};
use qwen4exp::trace::Trace;
use qwen4exp::weights::Weights;
use qwen4exp::{LayerType, Qwen4Config, Qwen4Model, Qwen4State};

use crate::support::{tiny_config, Release, TempDir};

const DUMPER: &str = "tools/goldens/qwen4exp_dump_reference.py";
const GOLDEN: &str = "golden/qwen4exp/tiny";
/// Relative L2 bound for f32 CPU parity (porting rules): the reference self-checks its recompositions to about 1e-6.
const REL_L2: f64 = 1e-5;
const PHASES: [&str; 3] = ["prefill", "decode.0", "decode.1"];

/// Tap suffixes the port does not materialise, each pinned by a later stage it compares.
const UNOBSERVED: [&str; 12] = [
    "linear_attn.conv.out",           // inside the device mixer; pinned by norm.out and the convolution window
    "linear_attn.core.out",           // inside the device mixer; pinned by norm.out
    "linear_attn.core.state",         // the same tensor as state.<phase>/recurrent, compared there
    "self_attn.q_norm.out",           // inside model::qsa; pinned by o_proj.in (QSA's own test compares it)
    "self_attn.k_norm.out",           // rotated into the cache keys, compared there
    "self_attn.probs",                // inside model::qsa; pinned by o_proj.in
    "self_attn.indexer.q_layernorm.out",
    "self_attn.indexer.k_layernorm.out", // the pooled keys, compared as the cache's compressed rows
    "self_attn.indexer.scores",       // QSA's own test compares them; the selection pins o_proj.in
    "self_attn.indexer.indices",
    "ple.norm_key.out",               // folded into the gate kernel; pinned by ple.gate
    "ple.norm_query.out",
];

/// Taps that are integers and must match exactly.
const EXACT: [&str; 3] = ["ple.hashed_ids", "mlp.gate.indices", "tokens"];

pub(crate) type Tensors = HashMap<String, Vec<f32>>;

fn load(rel: &str) -> Tensors {
    let path = brain_testutil::testdata(&format!("{GOLDEN}/{rel}"));
    safetensors::read(&path).unwrap_or_else(|e| panic!("{e}")).into_iter().map(|t| (t.name, t.data)).collect()
}

/// The golden's F32 checkpoint served under canonical names, as the importer serves a release.
pub(crate) struct GoldenWeights {
    pub(crate) stored: Tensors,
    pub(crate) manifest: Manifest,
}

impl GoldenWeights {
    fn entry(&self, name: &str) -> Result<&qwen4exp::manifest::Entry, String> {
        self.manifest.entry(name).ok_or_else(|| format!("{name} is not a canonical tensor"))
    }

    fn stored(&self, name: &str) -> Result<&[f32], String> {
        self.stored.get(name).map(Vec::as_slice).ok_or_else(|| format!("checkpoint has no {name}"))
    }
}

impl Weights for GoldenWeights {
    fn numel(&self, name: &str) -> Result<u64, String> {
        Ok(self.entry(name)?.numel())
    }

    fn read(&self, name: &str, start: u64, len: u64) -> Result<Vec<f32>, String> {
        let e = self.entry(name)?;
        let (data, base) = match &e.origin {
            Origin::Stored(s) => (self.stored(s)?, 0),
            Origin::Slice { stored, elems } => (self.stored(stored)?, elems.start),
            Origin::Buffer { .. } => return Err(format!("{name} is an integer buffer")),
        };
        let range = (base + start) as usize..(base + start + len) as usize;
        let values = data.get(range).ok_or_else(|| format!("{name}: {start}+{len} is out of range"))?;
        let add = if e.zero_centered { 1.0 } else { 0.0 };
        Ok(values.iter().map(|v| v + add).collect())
    }

    fn ple_rows(&self, layer: usize, rows: &[u64]) -> Result<Vec<f32>, String> {
        let prefix = format!("blocks.{layer}.ple.ngram_embedding.shard_");
        let shards: Vec<_> = self.manifest.entries().iter().filter(|e| e.trainability == Trainability::Table && e.canonical.starts_with(&prefix)).collect();
        let (shard_rows, row_len) = (shards[0].shape[0], shards[0].shape[1]);
        let mut out = Vec::new();
        for &r in rows {
            let shard = shards.get((r / shard_rows) as usize).ok_or_else(|| format!("row {r} is outside the table"))?;
            out.extend(self.read(&shard.canonical, r % shard_rows * row_len, row_len)?);
        }
        Ok(out)
    }
}

fn pipes() -> &'static [(&'static str, &'static str)] {
    static P: OnceLock<Vec<(&'static str, &'static str)>> = OnceLock::new();
    P.get_or_init(qwen4exp::model::pipelines)
}

fn gpu() -> Gpu {
    gpu_core::testgpu::dev(pipes())
}

/// One QSA setting of the golden: its model and taps.
struct Case {
    name: &'static str,
    model: Qwen4Model<GoldenWeights>,
    taps: Tensors,
}

fn case(name: &'static str, checkpoint: &str) -> Option<Case> {
    let dir = brain_testutil::testdata_path(GOLDEN);
    brain_testutil::golden::Source::open(&dir, DUMPER)?;
    let cfg = Qwen4Config::from_json_checked(&std::fs::read_to_string(dir.join(format!("{checkpoint}/config.json"))).expect("config.json")).unwrap_or_else(|e| panic!("{e}"));
    let manifest = Manifest::from_config(&cfg, Layout::Bf16).unwrap();
    let weights = GoldenWeights { stored: load(&format!("{checkpoint}/model.safetensors")), manifest };
    let model = Qwen4Model::new(gpu(), cfg.text, weights).unwrap_or_else(|e| panic!("{e}"));
    Some(Case { name, model, taps: load(&format!("qwen4exp_tiny_{name}.safetensors")) })
}

/// `max |a - b| / max |b|` and `|a - b| / |b|`.
pub(crate) fn errors(got: &[f32], want: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), want.len(), "lengths");
    let (mut diff2, mut norm2, mut max_diff, mut max_abs) = (0f64, 0f64, 0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        let d = f64::from(g) - f64::from(w);
        diff2 += d * d;
        norm2 += f64::from(w) * f64::from(w);
        max_diff = max_diff.max(d.abs());
        max_abs = max_abs.max(f64::from(w).abs());
    }
    (max_diff / max_abs.max(1e-30), (diff2 / norm2.max(1e-60)).sqrt())
}

/// The stage class of a tap: its name with the layer index replaced by the layer's mixer kind.
fn class(text: &TextConfig, name: &str) -> String {
    let Some(rest) = name.strip_prefix("layers.") else { return name.to_string() };
    let (index, stage) = rest.split_once('.').unwrap();
    let kind = match text.layer_types[index.parse::<usize>().unwrap()] {
        LayerType::LinearAttention => "gdn",
        LayerType::FullAttention => "qsa",
    };
    format!("{kind} {stage}")
}

/// Worst errors per stage class.
#[derive(Default)]
struct Table(BTreeMap<String, (f64, f64, usize)>);

impl Table {
    fn note(&mut self, class: String, got: &[f32], want: &[f32]) -> (f64, f64) {
        let (max_rel, rel_l2) = errors(got, want);
        let e = self.0.entry(class).or_default();
        e.0 = e.0.max(max_rel);
        e.1 = e.1.max(rel_l2);
        e.2 += 1;
        (max_rel, rel_l2)
    }

    fn print(&self, case: &str) {
        for (class, (max_rel, rel_l2, n)) in &self.0 {
            println!("qwen4exp {case} {class:<48} rel_l2 {rel_l2:.2e}  max_rel {max_rel:.2e}  ({n})");
        }
    }
}

/// `[1, heads, T, d]` as `[T, heads * d]`.
fn token_major(x: &[f32], heads: usize, d: usize) -> Vec<f32> {
    let t = x.len() / (heads * d);
    (0..t).flat_map(|p| (0..heads).flat_map(move |h| &x[(h * t + p) * d..(h * t + p + 1) * d])).copied().collect()
}

impl Case {
    fn tap(&self, name: &str) -> &[f32] {
        self.taps.get(name).unwrap_or_else(|| panic!("golden has no tap {name}; re-run {DUMPER}"))
    }

    fn tokens(&self, phase: &str) -> Vec<u32> {
        self.tap(&format!("{phase}/tokens")).iter().map(|&t| t as u32).collect()
    }

    /// One phase through the model, every tap of the phase compared.
    fn phase(&self, state: &mut Qwen4State, phase: &str, table: &mut Table) {
        let mut trace = Trace::on();
        self.model.forward(state, &self.tokens(phase), &mut trace).unwrap_or_else(|e| panic!("{e}"));
        let text = self.model.text();
        let prefix = format!("{phase}/");
        let mut compared = 0;
        for (key, want) in self.taps.iter().filter(|(k, _)| k.starts_with(&prefix)) {
            let stage = &key[prefix.len()..];
            if UNOBSERVED.iter().any(|u| stage.ends_with(u)) {
                continue;
            }
            let got = trace.get(stage).unwrap_or_else(|| panic!("{}: the forward records no {stage}", self.name));
            if EXACT.iter().any(|x| stage.ends_with(x)) {
                assert_eq!(got, &want[..], "{} {phase} {stage}", self.name);
                continue;
            }
            let (max_rel, rel_l2) = table.note(class(text, stage), got, want);
            assert!(rel_l2 <= REL_L2, "{} {phase} {stage}: rel L2 {rel_l2:.3e} (max rel {max_rel:.3e})", self.name);
            compared += 1;
        }
        assert!(compared > 100, "{} {phase}: only {compared} stages compared", self.name);
    }

    /// The state after `phase` against the reference cache.
    fn state(&self, state: &Qwen4State, phase: &str, table: &mut Table) {
        let text = self.model.text();
        let snap = |layer: usize, what: &str| self.tap(&format!("state.{phase}/layers.{layer}.{what}"));
        for layer in 0..text.num_hidden_layers {
            match text.layer_types[layer] {
                LayerType::LinearAttention => {
                    let (recurrent, window) = self.model.gdn_state(state, layer).unwrap();
                    table.note("state gdn recurrent".into(), &recurrent, snap(layer, "recurrent"));
                    // The reference keeps the last `kernel` inputs per channel, the port the `kernel - 1` the next step reads.
                    let kernel = text.gdn.conv_kernel_dim;
                    let want: Vec<f32> = snap(layer, "conv.0").chunks_exact(kernel).flat_map(|c| &c[1..]).copied().collect();
                    table.note("state gdn conv window".into(), &window, &want);
                }
                LayerType::FullAttention => {
                    let cache = state.layer(layer).qsa().unwrap();
                    let (kv, hd, ratio, id) = (text.num_key_value_heads, text.head_dim, text.indexer.compress_ratio, text.indexer.head_dim);
                    table.note("state qsa keys".into(), cache.keys(), &token_major(snap(layer, "keys"), kv, hd));
                    table.note("state qsa values".into(), cache.values(), &token_major(snap(layer, "values"), kv, hd));
                    let pooled = cache.pooled_keys();
                    assert_eq!(pooled.len(), cache.len() / ratio * id, "complete groups only");
                    table.note("state qsa pooled keys".into(), pooled, &snap(layer, "compressed")[..pooled.len()]);
                    let tail_row = id + 2 * text.rotary_dim();
                    let open: Vec<f32> = snap(layer, "tail").chunks_exact(tail_row).take(cache.len() % ratio).flat_map(|t| &t[..id]).copied().collect();
                    assert_eq!(cache.open_keys().len(), open.len());
                    if !open.is_empty() {
                        table.note("state qsa open keys".into(), cache.open_keys(), &open);
                    }
                }
            }
            if let Some(ple) = state.layer(layer).ple() {
                table.note("state ple conv window".into(), ple.window(), snap(layer, "conv.1"));
                let context: Vec<i64> = snap(layer, "conv.2").iter().map(|&v| v as i64).collect();
                assert_eq!(ple.context(text.ple.ngram_size, text.eos_token_id as i64), context, "{} {phase}: PLE context", self.name);
            }
        }
        for (class, (_, rel_l2, _)) in table.0.iter().filter(|(c, _)| c.starts_with("state ")) {
            assert!(*rel_l2 <= REL_L2, "{} {phase} {class}: rel L2 {rel_l2:.3e}", self.name);
        }
    }

    /// Prefill then both decode steps, every stage and the state after each.
    fn run(&self) {
        let mut state = self.model.fresh_state();
        let mut table = Table::default();
        for phase in PHASES {
            self.phase(&mut state, phase, &mut table);
            self.state(&state, phase, &mut table);
        }
        assert_eq!(state.len(), self.tap("full/tokens").len());
        table.print(self.name);
    }

    /// All prompt and decode tokens, in phase order.
    fn all_tokens(&self) -> Vec<u32> {
        PHASES.iter().flat_map(|p| self.tokens(p)).collect()
    }
}

#[brain_testutil::test]
fn ratio_two_matches_the_reference_stage_by_stage_through_prefill_and_decode() {
    let Some(case) = case("r2", "checkpoint") else { return };
    case.run();
}

#[brain_testutil::test]
fn ratio_four_matches_the_reference_stage_by_stage_through_prefill_and_decode() {
    let Some(case) = case("r4", "checkpoint-r4") else { return };
    case.run();
}

/// The same tokens through a fresh state give the same bits.
#[brain_testutil::test]
fn the_forward_is_deterministic() {
    let Some(case) = case("r2", "checkpoint") else { return };
    let run = || {
        let mut state = case.model.fresh_state();
        PHASES.iter().flat_map(|p| case.model.forward(&mut state, &case.tokens(p), &mut Trace::off()).unwrap()).map(f32::to_bits).collect::<Vec<_>>()
    };
    assert_eq!(run(), run(), "two runs differ");
}

/// Token by token from an empty state gives the logits of one whole prefill, and both the reference's uncached
/// forward over all 68 tokens.
#[brain_testutil::test]
fn token_by_token_equals_one_prefill_and_the_uncached_reference() {
    let Some(case) = case("r4", "checkpoint-r4") else { return };
    let tokens = case.all_tokens();
    let whole = case.model.forward(&mut case.model.fresh_state(), &tokens, &mut Trace::off()).unwrap();
    let mut state = case.model.fresh_state();
    let stepped: Vec<f32> = tokens.iter().flat_map(|&t| case.model.forward(&mut state, &[t], &mut Trace::off()).unwrap()).collect();
    let (max_rel, rel_l2) = errors(&stepped, &whole);
    println!("token by token vs one prefill: rel_l2 {rel_l2:.2e} max_rel {max_rel:.2e}");
    assert!(rel_l2 <= REL_L2, "token by token vs one prefill: rel L2 {rel_l2:.3e}");
    let (max_rel, rel_l2) = errors(&whole, case.tap("full/logits"));
    println!("one prefill vs the uncached reference: rel_l2 {rel_l2:.2e} max_rel {max_rel:.2e}");
    assert!(rel_l2 <= REL_L2, "prefill vs the uncached reference: rel L2 {rel_l2:.3e}");
}

/// A release opened by the importer runs: weights in their stored encoding, read per use.
// hf-fixture: qwen4exp
#[brain_testutil::test]
fn a_model_over_an_imported_release_runs_prefill_and_decode() {
    let release = Release::new(Layout::Bf16);
    let dir = TempDir::new("model");
    release.write(dir.path());
    let config = tiny_config();
    let source = qwen4exp::import::open_dir(dir.path(), &config, ImportScope::default()).unwrap_or_else(|e| panic!("{e}"));
    let model = Qwen4Model::from_release(gpu(), &config, source).unwrap_or_else(|e| panic!("{e}"));
    let mut state = model.fresh_state();
    let vocab = config.text.vocab_size;
    let prefill = model.forward(&mut state, &[3, 17, 17, 40, 5], &mut Trace::off()).unwrap_or_else(|e| panic!("{e}"));
    let step = model.forward(&mut state, &[9], &mut Trace::off()).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!((prefill.len(), step.len(), state.len()), (5 * vocab, vocab, 6));
    assert!(model.forward(&mut state, &[vocab as u32], &mut Trace::off()).is_err(), "a token outside the vocabulary is refused");
}
