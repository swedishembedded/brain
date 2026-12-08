// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Held-out chat-sample scoring: teacher-forced masked loss + token
//! accuracy over [`data::chat::ChatSample`], for a base checkpoint alone or
//! with a named LoRA adapter folded in. This is Gate B of the Definition of
//! Done's "a way to validate that model has learned ideas from the
//! dataset" -- unlike `crates/qwen3/tests/it/lora_learning_gate.rs` (Gate A,
//! synthetic, no checkpoint needed), this runs against a REAL base
//! checkpoint and a REAL bench-exported dataset, so it lives behind
//! `brain qwen3 eval` rather than as an always-on test.
//!
//! Loss/accuracy are computed ONLY over positions the sample itself marks
//! trainable (`ChatSample::encode`'s mask) -- prompt/context tokens the
//! model was never asked to predict never count, matching exactly what
//! `qwen3::finetune::finetune` supervises during training.
//!
//! [`preference_margins`] is the preference-pair counterpart: how much more a
//! policy prefers each pair's chosen turn over its rejected one than a
//! reference does, over the same supervised positions.

use std::path::Path;

use data::chat::{ChatSample, RenderOpts};
use data::chat_template::ChatTemplate;
use data::preference::EncodedTurn;
use data::qwen_tokenizer::QwenBpe;

use crate::config::QwenConfig;
use crate::model::{Qwen, IGNORE};
use gpu_core::select::Dtype;

/// Aggregate score over a held-out set: `loss` is mean per-token
/// cross-entropy (NaN if every sample was skipped), `token_accuracy` is the
/// fraction of trainable positions where greedy argmax matched the true
/// next token (`None` when no position was scored - unmeasured, not 0), `samples`/`skipped` account for every input sample so a
/// caller can tell "scored 0 out of 0" from "scored 0 out of 40".
#[derive(Debug, Clone, Copy)]
pub struct ChatScore {
    pub loss: f32,
    pub token_accuracy: Option<f64>,
    pub positions: usize,
    pub samples: usize,
    pub skipped: usize,
}

/// The scored model's configuration and its tensors under brain's names, read one at a time from whatever
/// `weights` is on disk (a brain checkpoint, a GGUF or a `transformers` directory), with `adapter`'s LoRA delta
/// folded into each targeted linear as it is read: the same zero-inference-overhead fold a resident serves a named
/// adapter with, and no whole-model host map. A folded model has no separate adapter parameters (`cfg.lora` is `None`).
pub(crate) fn scored_source(weights: &str, adapter: Option<&str>) -> (QwenConfig, Box<dyn checkpoint::TensorSource>) {
    let (mut cfg, src) = crate::open_checkpoint(weights).unwrap_or_else(|e| panic!("{e}"));
    let Some(a) = adapter else { return (cfg, src) };
    let folded = model::adapter::file::FoldedSource::open(src, a).expect("fold adapter into base tensors");
    cfg.lora = None;
    (cfg, Box::new(folded))
}

/// Build a servable [`Qwen`] from `weights`, optionally folding a LoRA
/// `adapter` (an adapter-only safetensors file, `model::adapter::file::save_model_adapter`'s
/// output) into the base tensors first -- the same zero-inference-overhead
/// path a resident uses to serve a named adapter, so scoring an adapter
/// exercises exactly what serving it would do. `dt` is the weight STORAGE
/// tier both builds use; an fp32 master copy is kept nowhere when `dt`
/// differs, so base and adapter scores must pass the SAME tier or the
/// comparison crosses tiers.
fn load_scored_model(weights: &str, adapter: Option<&str>, t: u32, dt: Dtype) -> Qwen {
    let (mut cfg, src) = scored_source(weights, adapter);
    if adapter.is_some() {
        // Folded: the delta is already baked into the base tensors, so this Qwen has no separate lora_a/lora_b
        // params to build.
        cfg.block_size = t;
    }
    // Score on an INFERENCE build: the trainable constructor holds grad + optimizer buffers on top of the fp32
    // master copy that no scorer ever steps - about 7x the weights' device memory for zero benefit, and an OOM on
    // any card too small for a training build.
    let shard = crate::Shard::whole(cfg.n_layers as usize);
    Qwen::new_shard_dt(cfg, 1, t, &*src, shard, dt)
}

fn argmax(s: &[f32]) -> u32 {
    let mut bi = 0usize;
    for i in 1..s.len() {
        if s[i] > s[bi] {
            bi = i;
        }
    }
    bi as u32
}

/// Score `weights` (optionally with `adapter` folded in) against `samples`,
/// teacher-forced: for each sample's `(ids, mask)`, position `i` predicts
/// `ids[i+1]` from context `ids[..=i]`, counted only where `mask[i+1]` is
/// `true` -- the exact convention `data::loader::TokenDataset` uses during
/// training (`mask[start+1+t]` gates `y[t] = data[start+1+t]`), so this
/// scores exactly what training supervised, nothing else. A sample that
/// fails to encode (see `ChatSample::encode`'s prefix-stability doc) or
/// whose length exceeds `block` is skipped, not silently dropped from the
/// count -- see [`ChatScore::skipped`].
pub fn score_chat(weights: &str, adapter: Option<&str>, tok: &QwenBpe, tmpl: &ChatTemplate, samples: &[ChatSample], block: u32) -> ChatScore {
    score_chat_dt(weights, adapter, tok, tmpl, samples, block, Dtype::F32)
}

/// [`score_chat`] at an explicit weight STORAGE tier. Comparing a base
/// score against a tuned score is only meaningful at ONE tier: both builds
/// must land on the same tier or the numbers cross precisions. The tier the
/// linears actually landed on (a device without an f16 path demotes the
/// request) is reported, never silently swallowed.
pub fn score_chat_dt(weights: &str, adapter: Option<&str>, tok: &QwenBpe, tmpl: &ChatTemplate, samples: &[ChatSample], block: u32, dt: Dtype) -> ChatScore {
    score_chat_rendered(weights, adapter, tok, tmpl, samples, block, dt, RenderOpts::default())
}

/// [`score_chat_dt`] rendering the samples as `render` says: a run that trained
/// with [`RenderOpts::keep_reasoning`] is scored the way it trained.
#[allow(clippy::too_many_arguments)]
pub fn score_chat_rendered(weights: &str, adapter: Option<&str>, tok: &QwenBpe, tmpl: &ChatTemplate, samples: &[ChatSample], block: u32, dt: Dtype, render: RenderOpts) -> ChatScore {
    let model = load_reporting_tier(weights, adapter, block, dt);
    score_loaded(&model, tok, tmpl, samples, render, &mut || true).expect("a scoring nobody stops finishes")
}

/// The chat samples a scorer runs and the tokenizer and template that render them.
#[derive(Clone, Copy)]
pub struct ScoredSet<'a> {
    pub tok: &'a QwenBpe,
    pub tmpl: &'a ChatTemplate,
    pub samples: &'a [ChatSample],
}

/// [`score_chat`] that asks `keep_going` before each sample; `None` means it said no.
pub fn score_chat_while(weights: &str, adapter: Option<&str>, set: &ScoredSet<'_>, block: u32, keep_going: &mut dyn FnMut() -> bool) -> Option<ChatScore> {
    let model = load_reporting_tier(weights, adapter, block, Dtype::F32);
    score_loaded(&model, set.tok, set.tmpl, set.samples, RenderOpts::default(), keep_going)
}

/// [`load_scored_model`], saying which weight tier the linears landed on.
fn load_reporting_tier(weights: &str, adapter: Option<&str>, block: u32, dt: Dtype) -> Qwen {
    let model = load_scored_model(weights, adapter, block, dt);
    eprintln!(
        "eval: weight tier requested {dt:?}, linears landed {:?}",
        model.linear_dtype()
    );
    model
}

/// [`score_chat_rendered`]'s loop over an already built `model`, asking `keep_going` before each sample.
fn score_loaded(model: &Qwen, tok: &QwenBpe, tmpl: &ChatTemplate, samples: &[ChatSample], render: RenderOpts, keep_going: &mut dyn FnMut() -> bool) -> Option<ChatScore> {
    let cap = model.ctx_len();

    let mut total_nll = 0.0f64;
    let mut positions = 0usize;
    let mut correct = 0usize;
    let mut skipped = 0usize;

    for (i, s) in samples.iter().enumerate() {
        if !keep_going() {
            return None;
        }
        // A template-encoding failure is a data/config problem, not a
        // too-long sample -- surfaced loudly (the CLI half of this fix
        // already reports them), never silently folded into `skipped`.
        let (ids, mask) = match s.encode_with(tok, tmpl, render) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("eval: sample {i}: chat-template encode failed ({e}); skipping");
                skipped += 1;
                continue;
            }
        };
        if ids.len() < 2 || ids.len() > cap {
            skipped += 1;
            continue;
        }
        // Position `i` predicts `ids[i + 1]`, scored where training supervises it; the loss and the model's own
        // pick are reduced on the device, so a long record costs two numbers a position on the host, not its logits.
        let targets: Vec<u32> = (0..ids.len()).map(|i| if i + 1 < ids.len() && mask[i + 1] { ids[i + 1] } else { IGNORE }).collect();
        let (nll, picked) = model.score_positions(&ids, &targets);
        for ((&target, &loss), &pick) in targets.iter().zip(&nll).zip(&picked) {
            if target == IGNORE {
                continue;
            }
            total_nll += loss as f64;
            positions += 1;
            if pick == target {
                correct += 1;
            }
        }
    }

    Some(ChatScore {
        loss: if positions > 0 { (total_nll / positions as f64) as f32 } else { f32::NAN },
        token_accuracy: (positions > 0).then(|| correct as f64 / positions as f64),
        positions,
        samples: samples.len() - skipped,
        skipped,
    })
}

pub use model::finetune::PreferenceMargins;

/// Score preference pairs: each candidate's sequence log-probability (summed
/// over exactly the tokens its mask supervises, the positions DPO training
/// sums) under the policy - `weights` with `policy_adapter` folded in - and
/// under the reference - `weights` with `reference_adapter` folded in, or the
/// base alone - and each pair's margin between them. The two models are
/// built one after the other on the same inference path serving uses, never
/// both at once. A pair with a candidate longer than `block` is skipped and
/// counted. The models hold the base at `base`, the tier the run trained it at (an adapter is folded into the base
/// tensors first, so a half tier rounds the folded sum once): scoring a bf16 run at f32 reads every linear at
/// several times the cost of the run's own forwards.
pub fn preference_margins(weights: &str, reference_adapter: Option<&str>, policy_adapter: Option<&str>, pairs: &[(EncodedTurn, EncodedTurn)], block: u32, base: Dtype) -> PreferenceMargins {
    let fits = |t: &EncodedTurn| t.ids.len() >= 2 && t.ids.len() <= block as usize;
    let scored: Vec<&(EncodedTurn, EncodedTurn)> = pairs.iter().filter(|(c, r)| fits(c) && fits(r)).collect();
    let sequence_logprobs = |adapter: Option<&str>| -> Vec<(f64, f64)> {
        // A half tier is what the run trained over; the others (a quantized base) are scored at f32, as before.
        let tier = if base == Dtype::BF16 { base } else { Dtype::F32 };
        let model = load_scored_model(weights, adapter, block, tier);
        scored.iter().map(|(c, r)| (supervised_logprob(&model, c), supervised_logprob(&model, r))).collect()
    };
    let reference = sequence_logprobs(reference_adapter);
    let policy = sequence_logprobs(policy_adapter);
    let margins = policy.iter().zip(&reference).map(|((pc, pr), (rc, rr))| (pc - rc) - (pr - rr)).collect();
    PreferenceMargins { margins, skipped: pairs.len() - scored.len() }
}

/// `model`'s log-probability of the supervised tokens of one rendered
/// sequence, teacher-forced: position `i` predicts `ids[i + 1]`, counted
/// where `mask[i + 1]`.
fn supervised_logprob(model: &Qwen, turn: &EncodedTurn) -> f64 {
    let targets: Vec<u32> = (0..turn.ids.len()).map(|i| if i + 1 < turn.ids.len() && turn.mask[i + 1] { turn.ids[i + 1] } else { IGNORE }).collect();
    let (nll, _) = model.score_positions(&turn.ids, &targets);
    -nll.iter().map(|&l| l as f64).sum::<f64>()
}

/// Which KV representation [`score_chat_paged`] scores through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvMode {
    /// The uncalibrated legacy path's own representation — fp32 KV, no
    /// quantization. The gate: `score_chat_paged` at `Fp32` must match
    /// [`score_chat`]'s loss (same math, different engine), or the paged
    /// backend itself is wrong, independent of any int8 question.
    Fp32,
    /// int8 KV, online per-token absmax scales (today's serving default's
    /// candidate — see `crates/qwen3/src/serve.rs`'s `kv_int8`).
    Int8,
    /// int8 KV with a calibrated clip ceiling loaded from `kv_calib.json`
    /// beside `weights` (`model::kvcalib::KvCalib::from_model_dir`). Falls
    /// back to plain `Int8` (uncalibrated) with a printed warning if no
    /// matching calibration file is found — never a hard failure.
    Int8Calib,
}

impl KvMode {
    pub fn parse(s: &str) -> Result<KvMode, String> {
        match s {
            "fp32" => Ok(KvMode::Fp32),
            "int8" => Ok(KvMode::Int8),
            "int8-calib" => Ok(KvMode::Int8Calib),
            other => Err(format!("unknown --kv mode {other:?} (want fp32 | int8 | int8-calib)")),
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            KvMode::Fp32 => "fp32",
            KvMode::Int8 => "int8",
            KvMode::Int8Calib => "int8-calib",
        }
    }
}

/// Like [`score_chat`], but scores through the paged serving engine
/// (`crate::serve::Engine`) at a chosen [`KvMode`] instead of the legacy
/// single-sequence `Qwen` — the actual engine `brain serve` runs, so this is
/// the number that can honestly justify (or not) changing what KV
/// representation it defaults to. Same convention as `score_chat`: loss and
/// accuracy count only positions `ChatSample::encode`'s mask marks
/// trainable.
///
/// Each sample gets a fresh `BlockTable`, scored with NO prefix-cache reuse
/// (`Engine::score_positions`) and released before the next sample — held-out
/// samples are independent, so there is nothing to share between them and
/// nothing for prefix reuse to change about the measurement.
pub fn score_chat_paged(weights: &str, adapter: Option<&str>, tok: &QwenBpe, tmpl: &ChatTemplate, samples: &[ChatSample], block: u32, kv: KvMode) -> ChatScore {
    score_chat_paged_while(weights, adapter, &ScoredSet { tok, tmpl, samples }, block, kv, &mut || true).expect("a scoring nobody stops finishes")
}

/// [`score_chat_paged`] that asks `keep_going` before each sample; `None` means it said no.
pub fn score_chat_paged_while(weights: &str, adapter: Option<&str>, set: &ScoredSet<'_>, block: u32, kv: KvMode, keep_going: &mut dyn FnMut() -> bool) -> Option<ChatScore> {
    let ScoredSet { tok, tmpl, samples } = *set;
    let (cfg, src) = scored_source(weights, adapter);
    let block_size = 16u32;
    let max_blocks_per_seq = block.div_ceil(block_size).max(1);
    let num_blocks = max_blocks_per_seq + 1; // one sequence in flight at a time
    let kv_int8 = kv != KvMode::Fp32;
    let mut eng = crate::serve::Engine::from_source_tier(cfg.clone(), &*src, block_size, num_blocks, 1, max_blocks_per_seq, block.max(1), kv_int8, Dtype::F32);
    if kv == KvMode::Int8Calib {
        let dir = Path::new(weights).parent().unwrap_or_else(|| Path::new("."));
        let calib = model::kvcalib::KvCalib::from_model_dir(dir, cfg.n_layers as usize, cfg.n_kv_heads as usize, cfg.head_dim as usize);
        if calib.is_none() {
            eprintln!("qwen eval kv int8-calib: no kv_calib.json found beside {weights} (or its shape didn't match); scoring uncalibrated int8 instead");
        }
        eng.set_kv_calib(calib);
    }

    let d = cfg.d_model as usize;
    let mut total_nll = 0.0f64;
    let mut positions = 0usize;
    let mut correct = 0usize;
    let mut skipped = 0usize;

    for (i, s) in samples.iter().enumerate() {
        if !keep_going() {
            return None;
        }
        // Same loud surfacing as `score_chat` -- see the comment there.
        let (ids, mask) = match s.encode(tok, tmpl) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("eval: sample {i}: chat-template encode failed ({e}); skipping");
                skipped += 1;
                continue;
            }
        };
        if ids.len() < 2 || ids.len() as u32 > block {
            skipped += 1;
            continue;
        }
        let mut table = model::paged::BlockTable::new();
        let hidden = eng.score_positions(&mut table, &ids);
        eng.release_table(&mut table);
        for i in 0..ids.len() - 1 {
            if !mask[i + 1] {
                continue;
            }
            let target = ids[i + 1] as usize;
            let row = &hidden[i * d..(i + 1) * d];
            let logits = eng.logits(row);
            let log_prob = model::logprobs::row_logprob(&logits, target);
            total_nll -= log_prob as f64;
            positions += 1;
            if argmax(&logits) as usize == target {
                correct += 1;
            }
        }
    }

    Some(ChatScore {
        loss: if positions > 0 { (total_nll / positions as f64) as f32 } else { f32::NAN },
        token_accuracy: (positions > 0).then(|| correct as f64 / positions as f64),
        positions,
        samples: samples.len() - skipped,
        skipped,
    })
}

#[cfg(test)]
mod paged_scoring_tests {
    use super::*;

    /// GATE: `score_chat_paged` at `KvMode::Fp32` must match `score_chat`'s
    /// loss on the SAME checkpoint + samples — same math (teacher-forced
    /// cross-entropy over the trainable positions), two independently
    /// scheduled compute paths (the legacy single-sequence `Qwen` vs. the
    /// paged `Engine`'s chunked prefill). A real mismatch here means the
    /// paged scoring backend is wrong, independent of any int8 question.
    ///
    /// Needs the real Qwen3-0.6B tokenizer + chat template from the model
    /// store (its sibling `tokenizer_config.json` supplies the template);
    /// self-skips loudly when they are not there. The
    /// checkpoint's vocab matches the real tokenizer's full range so the
    /// rendered special tokens (`<|im_start|>` etc.) never index outside the
    /// embedding table (the exact class of bug root-caused as a CPU-backend
    /// JIT dispatch segfault in `decode_steps`).
    #[test]
    fn paged_fp32_scoring_matches_the_legacy_backend() {
        let Some(tok_path) = brain_testutil::model_dir("Qwen/Qwen3-0.6B").map(|d| format!("{d}/tokenizer.json")).filter(|p| std::path::Path::new(p).is_file()) else {
            brain_testutil::skip("pull Qwen/Qwen3-0.6B into the model store to run this test");
            return;
        };
        let tok = QwenBpe::from_file(&tok_path).expect("load the Qwen3-0.6B tokenizer");
        let base_dir = Path::new(&tok_path).parent().expect("tokenizer path has a parent dir");
        let tmpl = match ChatTemplate::from_model_dir(base_dir) {
            Ok(t) => t,
            Err(e) => {
                brain_testutil::skip(&format!("no chat template beside the tokenizer ({base_dir:?}): {e}"));
                return;
            }
        };

        let cfg = QwenConfig { vocab: 151936, ..QwenConfig::tiny() };
        let init = crate::init::init_weights(&cfg, 13);
        let tensors: Vec<(String, Vec<u64>, Vec<f32>)> = cfg
            .param_list()
            .into_iter()
            .map(|(name, n)| (name.clone(), vec![n as u64], init.get(&name).unwrap_or_else(|| panic!("init missing {name}")).clone()))
            .collect();
        let dir = std::env::temp_dir().join(format!("qwen-eval-paged-gate-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let weights_path = dir.join("tiny.safetensors");
        checkpoint::save(weights_path.to_str().unwrap(), cfg.to_json(), &tensors);

        let jsonl = dir.join("samples.jsonl");
        std::fs::write(
            &jsonl,
            concat!(
                r#"{"messages":[{"role":"user","content":"1+1=","train":false},{"role":"assistant","content":"2","train":true}]}"#, "\n",
                r#"{"messages":[{"role":"user","content":"Name a color.","train":false},{"role":"assistant","content":"Blue is a color.","train":true}]}"#, "\n",
            ),
        )
        .unwrap();
        let samples = ChatSample::from_jsonl(&jsonl).expect("parse synthetic samples");
        assert!(!samples.is_empty());

        let legacy = score_chat(weights_path.to_str().unwrap(), None, &tok, &tmpl, &samples, 128);
        let paged = score_chat_paged(weights_path.to_str().unwrap(), None, &tok, &tmpl, &samples, 128, KvMode::Fp32);

        assert_eq!(legacy.samples, paged.samples, "same samples must score, same samples must skip");
        assert_eq!(legacy.positions, paged.positions, "same positions must count");
        // Not bit-exact: independently scheduled chunked-vs-whole-sequence
        // compute rounds differently (the same tolerance/reasoning
        // `random_shared_prefixes_stay_exact` in serve.rs documents for the
        // identical class of comparison).
        assert!(
            (legacy.loss - paged.loss).abs() < 1e-3,
            "paged fp32 loss {} vs legacy loss {} diverges more than rounding should allow",
            paged.loss,
            legacy.loss
        );
        assert_eq!(
            legacy.token_accuracy, paged.token_accuracy,
            "token accuracy is a discrete count over the same positions -- it must match EXACTLY"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    /// `KvMode::parse` must accept exactly the three documented spellings and
    /// reject anything else with a message naming the bad value.
    #[test]
    fn kv_mode_parses_the_three_documented_spellings_and_rejects_others() {
        assert_eq!(KvMode::parse("fp32"), Ok(KvMode::Fp32));
        assert_eq!(KvMode::parse("int8"), Ok(KvMode::Int8));
        assert_eq!(KvMode::parse("int8-calib"), Ok(KvMode::Int8Calib));
        let err = KvMode::parse("bogus").unwrap_err();
        assert!(err.contains("bogus"));
    }
}
