// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for fine-tuning new model architectures with evidence that training works
// for its clients. If your team needs expertise in LoRA and full fine-tuning of sparse hybrid decoders then you can
// procure our services by sending an email to info@swedishembedded.com.

//! `qwen4exp::train` on the tiny reference checkpoint (`tools/goldens/qwen4exp_dump_reference.py`, ratio 2: six
//! layers, four GDN and two QSA layers whose indexer selects past ten tokens, a PLE layer, eight experts top-2 and the
//! shared expert):
//!
//! - the trainer's forward is the serving forward (`Qwen4Model`, the parity-proven one) on the same weights;
//! - its backward matches `f64` finite differences for every parameter of the real configuration (the synthetic one is
//!   `crates/gradcheck`'s);
//! - LoRA starts as an exact no-op, trains only its factors and overfits one sequence and a batch; folded into the
//!   base it is served by the serving forward as trained, and its exported tensors read back to the same adapter;
//! - a full fine-tune overfits a batch with the indexer and the PLE tables frozen.
//!
//! The serving forward runs its kernels on the test device (`-- --device gpuN --backend cuda` puts them on a card); the
//! trainer is host math and the same everywhere.

use std::collections::{BTreeSet, HashMap};

use checkpoint::safetensors;
use data::rng::Lcg;
use model::lora::HostLoraCfg;
use qwen4exp::manifest::{Layout, Manifest, Origin, Trainability};
use qwen4exp::trace::Trace;
use qwen4exp::train::{self, Adapter, Example, FullConfig, FullTrainer, LoraTargets, LoraTrainer, Net, Params, ServedWeights};
use qwen4exp::weights::Weights;
use qwen4exp::{Qwen4Config, Qwen4Model};

const DUMPER: &str = "tools/goldens/qwen4exp_dump_reference.py";
const GOLDEN: &str = "golden/qwen4exp/tiny";
/// The overfit target: the mean next-token cross-entropy of the memorised sequences.
pub(crate) const OVERFIT: f64 = 1e-3;

/// The tiny release's PLE table shards, served row by row (the trainer never reads them whole).
pub(crate) struct Table {
    shards: HashMap<String, Vec<f32>>,
    shard_rows: u64,
    row_len: u64,
}

impl Weights for Table {
    fn numel(&self, name: &str) -> Result<u64, String> {
        Err(format!("{name}: the table serves rows only"))
    }

    fn read(&self, name: &str, _: u64, _: u64) -> Result<Vec<f32>, String> {
        Err(format!("{name}: the table serves rows only"))
    }

    fn ple_rows(&self, layer: usize, rows: &[u64]) -> Result<Vec<f32>, String> {
        let mut out = Vec::new();
        for &r in rows {
            let shard = self.shards.get(&format!("blocks.{layer}.ple.ngram_embedding.shard_{}.weight", r / self.shard_rows)).ok_or_else(|| format!("row {r} is outside the table"))?;
            out.extend_from_slice(&shard[((r % self.shard_rows) * self.row_len) as usize..][..self.row_len as usize]);
        }
        Ok(out)
    }
}

pub(crate) struct Tiny {
    pub(crate) cfg: Qwen4Config,
    pub(crate) params: Params<f32>,
    pub(crate) table: Table,
}

/// The tiny checkpoint as the trainer's parameters (stored convention) and its table, `None` when it is not fetched.
pub(crate) fn tiny() -> Option<Tiny> {
    let dir = brain_testutil::testdata_path(GOLDEN);
    brain_testutil::golden::Source::open(&dir, DUMPER)?;
    let cfg = Qwen4Config::from_json_checked(&std::fs::read_to_string(dir.join("checkpoint/config.json")).unwrap()).unwrap_or_else(|e| panic!("{e}"));
    let stored: HashMap<String, Vec<f32>> = safetensors::read(&dir.join("checkpoint/model.safetensors").to_string_lossy()).unwrap().into_iter().map(|t| (t.name, t.data)).collect();
    let manifest = Manifest::from_config(&cfg, Layout::Bf16).unwrap();
    let mut canonical = HashMap::new();
    let mut table = Table { shards: HashMap::new(), shard_rows: 0, row_len: 0 };
    for e in manifest.entries() {
        let values = match &e.origin {
            Origin::Stored(s) => match stored.get(s) {
                Some(v) => v.clone(),
                None => continue,
            },
            Origin::Slice { stored: s, elems } => stored[s][elems.start as usize..elems.end as usize].to_vec(),
            Origin::Buffer { .. } => continue,
        };
        if e.trainability == Trainability::Table {
            (table.shard_rows, table.row_len) = (e.shape[0], e.shape[1]);
            table.shards.insert(e.canonical.clone(), values);
        } else {
            canonical.insert(e.canonical.clone(), values);
        }
    }
    let params = Params::new(train::params::held_params(&cfg).unwrap().into_iter().map(|(n, _, _)| (n.clone(), canonical.remove(&n).unwrap_or_else(|| panic!("checkpoint has no {n}")))).collect());
    Some(Tiny { cfg, params, table })
}

/// `n` random tokens of the tiny vocabulary (the end-of-sequence id included now and then).
pub(crate) fn sequence(rng: &mut Lcg, n: usize, vocab: usize) -> Vec<u32> {
    (0..n).map(|_| rng.next_u32() % vocab as u32).collect()
}

pub(crate) fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    let (d, w) = got.iter().zip(want).fold((0f64, 0f64), |(d, w), (&a, &b)| (d + (f64::from(a) - f64::from(b)).powi(2), w + f64::from(b).powi(2)));
    (d / w).sqrt()
}

/// The serving forward's logits of `tokens` over `weights`.
fn served_logits(cfg: &Qwen4Config, weights: ServedWeights, tokens: &[u32]) -> Vec<f32> {
    static PIPES: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();
    let gpu = gpu_core::testgpu::dev(PIPES.get_or_init(qwen4exp::model::pipelines));
    let model = Qwen4Model::new(gpu, cfg.text.clone(), weights).unwrap_or_else(|e| panic!("{e}"));
    model.forward(&mut model.fresh_state(), tokens, &mut Trace::off()).unwrap_or_else(|e| panic!("{e}"))
}

#[brain_testutil::test]
fn the_trainer_runs_the_serving_forward() {
    let Some(t) = tiny() else { return };
    let tokens = sequence(&mut Lcg::new(1), 40, t.cfg.text.vocab_size);
    let want = served_logits(&t.cfg, ServedWeights::new(&t.cfg, &t.params, &t.table).unwrap(), &tokens);
    let got = Net::new(&t.cfg.text, &t.params, None, &t.table).logits(&tokens).unwrap();
    let err = rel_l2(&got, &want);
    println!("trainer vs serving forward, 40 tokens: rel L2 {err:.2e}");
    assert!(err < 1e-5, "the trainer's logits differ from the serving forward's: rel L2 {err:.3e}");
}

#[brain_testutil::test]
fn the_tiny_checkpoint_backward_matches_finite_differences() {
    let Some(t) = tiny() else { return };
    let params = t.params.cast::<f64>();
    let tokens = sequence(&mut Lcg::new(2), 14, t.cfg.text.vocab_size);
    let batch = [Example::new(tokens)];
    let all: BTreeSet<String> = params.names().map(str::to_string).collect();
    let net = Net::new(&t.cfg.text, &params, None, &t.table);
    let r = net.step(&batch, &all, None, model::saved::SavedPolicy::Keep).unwrap();
    let mut rng = Lcg::new(3);
    let (mut worst, mut checked) = (0f64, 0);
    for (name, g) in r.grads.iter() {
        let dir: Vec<f64> = (0..g.len()).map(|_| if rng.unit() < 0.5 { -1.0 } else { 1.0 }).collect();
        let analytic: f64 = g.iter().zip(&dir).map(|(a, b)| a * b).sum();
        let eps = 1e-5;
        let at = |s: f64| {
            let mut p = params.clone();
            p.get_mut(name).unwrap().iter_mut().zip(&dir).for_each(|(w, d)| *w += s * d);
            Net::new(&t.cfg.text, &p, None, &t.table).loss(&batch, Some(&r.routes)).unwrap()
        };
        let numeric = (at(eps) - at(-eps)) / (2.0 * eps);
        let rel = (analytic - numeric).abs() / analytic.abs().max(numeric.abs()).max(1e-6);
        assert!(rel < 1e-5 || (analytic - numeric).abs() < 1e-9, "{name}: analytic {analytic:e}, numeric {numeric:e}, rel {rel:.2e}");
        worst = worst.max(rel);
        checked += 1;
    }
    println!("tiny checkpoint f64 gradcheck: {checked} tensors, worst rel {worst:.2e}");
}

/// Trains `trainer` on `batch` until the loss is under [`OVERFIT`] or `max_steps` pass; returns the losses.
pub(crate) fn overfit(mut step: impl FnMut() -> f64, max_steps: usize) -> Vec<f64> {
    let mut losses = Vec::new();
    while losses.len() < max_steps {
        let l = step();
        losses.push(l);
        if l < OVERFIT {
            break;
        }
    }
    losses
}

pub(crate) fn report(what: &str, losses: &[f64]) {
    let at = |i: usize| losses.get(i).copied().unwrap_or(f64::NAN);
    println!("{what}: loss {:.4} -> step 25 {:.4} -> step 100 {:.4} -> {:.2e} after {} steps", at(0), at(25), at(100), losses.last().unwrap(), losses.len());
}

/// Every site, the head included: the final gated-residual read is RMS-normalised, so its magnitude is bounded and a
/// frozen random head cannot separate one token's logit from the rest by the margin a near-zero loss needs.
fn lora_targets() -> LoraTargets {
    LoraTargets { experts: true, head: true }
}

fn lora_cfg() -> HostLoraCfg {
    HostLoraCfg { rank: 8, alpha: 16.0, seed: 5 }
}

/// A LoRA run on `batch`: starts as an exact no-op, never moves the base, overfits within `max_steps`.
fn lora_overfits(batch: &[Example], max_steps: usize, what: &str) {
    let Some(t) = tiny() else { return };
    let base_before = t.params.clone();
    let adapter = Adapter::new(&t.cfg.text, lora_targets(), lora_cfg());
    let base_loss = Net::new(&t.cfg.text, &t.params, None, &t.table).loss(batch, None).unwrap();
    let mut trainer = LoraTrainer::new(&t.cfg.text, &t.params, &t.table, adapter, 8e-3);
    assert_eq!(trainer.loss(batch).unwrap(), base_loss, "a fresh adapter (B = 0) is an exact no-op");
    let losses = overfit(|| trainer.step(batch).unwrap(), max_steps);
    report(what, &losses);
    assert!(*losses.last().unwrap() < OVERFIT, "{what}: loss {:.3e} after {} steps", losses.last().unwrap(), losses.len());

    assert_eq!(t.params, base_before, "the base never moves");
    let effective = trainer.adapter.effective(&t.params).unwrap();
    let sites = trainer.adapter.site_names();
    assert!(sites.iter().any(|s| s.contains(".mlp.experts.")) && sites.iter().any(|s| s.contains("self_attn.q_proj")) && sites.iter().any(|s| s.contains("linear_attn.out_proj")));
    for (name, w) in effective.iter() {
        assert!(sites.contains(name), "{name}: only the sites carry an effective weight");
        if !name.contains(".mlp.experts.") {
            assert_ne!(w, t.params.get(name).unwrap(), "{name}: every dense site trained");
        }
    }
}

#[brain_testutil::test]
fn lora_overfits_one_sequence_over_a_frozen_base() {
    let vocab = 512;
    lora_overfits(&[Example::new(sequence(&mut Lcg::new(10), 24, vocab))], 300, "lora, one sequence");
}

#[brain_testutil::test]
fn lora_overfits_a_batch_over_a_frozen_base() {
    let mut rng = Lcg::new(11);
    let batch: Vec<Example> = (0..4).map(|_| Example::new(sequence(&mut rng, 20, 512))).collect();
    lora_overfits(&batch, 400, "lora, batch of 4");
}

#[brain_testutil::test]
fn a_folded_adapter_is_served_as_trained_and_its_tensors_read_back() {
    let Some(t) = tiny() else { return };
    let batch = [Example::new(sequence(&mut Lcg::new(12), 16, t.cfg.text.vocab_size))];
    let mut trainer = LoraTrainer::new(&t.cfg.text, &t.params, &t.table, Adapter::new(&t.cfg.text, LoraTargets { experts: true, head: true }, lora_cfg()), 2e-2);
    for _ in 0..20 {
        trainer.step(&batch).unwrap();
    }
    let effective = trainer.adapter.effective(&t.params).unwrap();
    let trained = Net::new(&t.cfg.text, &t.params, Some(&effective), &t.table).logits(&batch[0].tokens).unwrap();

    let merged = trainer.adapter.fold(&t.params, 1.0).unwrap();
    let served = served_logits(&t.cfg, ServedWeights::new(&t.cfg, &merged, &t.table).unwrap(), &batch[0].tokens);
    let err = rel_l2(&served, &trained);
    println!("folded adapter served vs trained: rel L2 {err:.2e}");
    assert!(err < 1e-5, "the served fold differs from the trained adapter: rel L2 {err:.3e}");

    let tensors = trainer.adapter.to_tensors();
    assert!(tensors.iter().all(|(n, _, _)| n.ends_with(".lora_a") || n.ends_with(".lora_b")));
    assert!(tensors.iter().any(|(n, _, _)| n == "blocks.3.self_attn.q_proj.lora_a"), "named by model::adapter after the base stem");
    let map: HashMap<String, (Vec<usize>, Vec<f32>)> = tensors.into_iter().map(|(n, s, v)| (n, (s, v))).collect();
    let back = Adapter::from_tensors(&t.cfg.text, LoraTargets { experts: true, head: true }, lora_cfg(), &map).unwrap();
    assert_eq!(back.effective(&t.params).unwrap(), effective, "an exported adapter reads back to the same weights");
}

#[brain_testutil::test]
fn a_full_fine_tune_overfits_a_batch_with_the_indexer_and_tables_frozen() {
    let Some(t) = tiny() else { return };
    let mut rng = Lcg::new(13);
    let batch: Vec<Example> = (0..4).map(|_| Example::new(sequence(&mut rng, 20, t.cfg.text.vocab_size))).collect();
    let before = t.params.clone();
    let mut trainer = FullTrainer::new(&t.cfg, t.params.clone(), &t.table, FullConfig::new(4e-3)).unwrap();
    let trainable = trainer.trainable().clone();
    assert!(trainable.iter().all(|n| !n.contains(".indexer.") && !n.contains(".ple.")), "indexer and PLE stay frozen by default");
    assert!(trainable.contains("blocks.0.mlp.router.weight") && trainable.contains("tok.weight") && trainable.contains("blocks.0.linear_attn.A_log"));
    let losses = overfit(|| trainer.step(&batch).unwrap(), 300);
    report("full fine-tune, batch of 4", &losses);
    assert!(*losses.last().unwrap() < OVERFIT, "full fine-tune: loss {:.3e} after {} steps", losses.last().unwrap(), losses.len());
    for (name, w) in trainer.params.iter() {
        let moved = w != before.get(name).unwrap();
        assert_eq!(moved, trainable.contains(name), "{name}: moved {moved}, trainable {}", trainable.contains(name));
    }
}
