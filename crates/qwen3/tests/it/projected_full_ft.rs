// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements memory-bounded full-weight training of language models on small accelerators for
// its clients. If your team needs expertise in low-rank gradient formation and projected optimizer updates, then
// you can procure our services by sending an email to info@swedishembedded.com.

//! A full fine-tune of a tiny random Qwen3 whose linears form their weight gradient in a low-rank basis fitted to the
//! model's own activations (`train_precision` `weights=bf16,projected=RANK,refresh=STEPS`):
//!
//! * the seven linears of a layer hold `[rows, rank]` gradients, the projections that read one activation share one
//!   basis (q, k, v; gate, up), and the embedding table and the norms stay dense;
//! * at a rank that spans every input width the projected gradient is the dense gradient in the basis's coordinates;
//! * the basis is refit at the configured interval, carrying each weight's first moment, and the retained momentum is
//!   reported;
//! * a run stopped and resumed (on a refit step and between two) ends bit for bit where the uninterrupted run ends;
//! * what cannot be honoured is refused before the model is built, naming it.

use std::path::{Path, PathBuf};

use data::binio::{self, Meta};
use model::memplan::Capacity;
use model::projgrad::{Basis, GradientProjection};
use model::{Model, TrainPrecision};
use qwen3::model::FullFtBuild;
use qwen3::{Qwen, QwenConfig, ResidentPlan};

const VOCAB: u32 = 24;
const PROMPT: [u32; 3] = [2, 5, 8];
const TARGET: u32 = 15;
/// The seed of the run: the basis fit is keyed by it.
const RUN_SEED: u64 = 5;

fn tmp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("brain-qwen3-projected-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_dataset(dir: &Path) {
    let mut tokens = Vec::new();
    let mut mask = Vec::new();
    for _ in 0..200 {
        tokens.extend_from_slice(&PROMPT);
        tokens.push(TARGET);
        mask.extend_from_slice(&[false, false, false, true]);
    }
    binio::write_u32_bin(&dir.join("train.u32.bin"), &tokens).unwrap();
    binio::write_mask_bin(&dir.join("train.mask.bin"), &mask).unwrap();
    binio::write_u32_bin(&dir.join("val.u32.bin"), &[]).unwrap();
    binio::write_mask_bin(&dir.join("val.mask.bin"), &[]).unwrap();
    std::fs::write(dir.join("meta.json"), Meta::vocab_only(VOCAB as usize)).unwrap();
}

/// Widths 16 (model, key/value), 32 (query, feed-forward): every contraction width of the seven linears is one of them.
fn cfg() -> QwenConfig {
    QwenConfig { vocab: VOCAB, block_size: 16, n_layers: 2, max_position_embeddings: 16, ..QwenConfig::tiny() }
}

fn opts(steps: u32, batch: u32) -> model::FitOpts {
    model::FitOpts { steps, batch_size: batch, block_size: 16, lr: 1e-2, min_lr: 1e-3, warmup: 2, decay_iters: steps, weight_decay: 0.0, grad_clip: 1.0, eval_interval: 0, eval_batches: 0, seed: RUN_SEED, ..Default::default() }
}

fn objective<M: Model>(dir: &Path, opts: &model::FitOpts) -> impl model::Objective<M> {
    let (train, val, bcfg, _, itos) = model::load_dataset_with_itos(dir, opts).unwrap();
    model::causal_lm::<M>(train, val, bcfg, itos)
}

fn full_build(spec: &str) -> Result<FullFtBuild, String> {
    let precision = TrainPrecision::parse(spec)?;
    let cfg = precision.resident_config(Some(RUN_SEED))?.ok_or("the spec names no resident weights")?;
    let plan = ResidentPlan { cfg, capacity: Capacity { device_bytes: 1 << 30, host_bytes: 1 << 30 }, others: Vec::new() };
    Ok(FullFtBuild { precision, offload: false, resident: Some(plan) })
}

fn build(spec: &str, batch: u32) -> Result<Qwen, String> {
    let cfg = cfg();
    let init = qwen3::init_weights(&cfg, 7);
    Qwen::new_full(cfg, batch, 16, &init, gpu_core::provider::library::GemmPrecision::Fp32Reference, &full_build(spec)?)
}

fn linears(m: &Qwen) -> Vec<(String, Vec<f32>)> {
    let mut names: Vec<String> = m.param_names().into_iter().filter(|n| n.starts_with("blocks.") && n.ends_with(".weight") && !n.contains("norm") && !n.contains("ln")).collect();
    names.sort();
    names.into_iter().map(|n| (n.clone(), m.read_weight(&n))).collect()
}

fn batch_of(rows: u32) -> (Vec<u32>, Vec<u32>) {
    let x: Vec<u32> = (0..rows * 16).map(|i| (i * 7 + 3) % VOCAB).collect();
    let y: Vec<u32> = x.iter().map(|t| (t + 1) % VOCAB).collect();
    (x, y)
}

fn one_backward(m: &Qwen, rows: u32) {
    let (x, y) = batch_of(rows);
    m.set_batch(&x, &y);
    m.zero_grads();
    Model::forward(m);
    Model::backward(m);
    m.gpu.flush();
}

/// Spec: the seven linears of a layer hold `[rows, rank]` gradients where a dense build holds `[rows, width]`; q, k and
/// v share one basis and gate and up another, the output and down projections have their own; the embedding table
/// (tied to the head) keeps its dense gradient.
#[brain_testutil::test]
fn the_linears_hold_rank_gradients_and_inputs_read_together_share_a_basis() {
    let m = build("weights=bf16,projected=4", 2).unwrap();
    one_backward(&m, 2);
    let c = cfg();
    let (d, hq, ff) = (c.d_model as usize, c.q_dim() as usize, c.d_ff as usize);
    for l in 0..c.n_layers {
        for (leaf, rows, width) in [("attn.wq", hq, d), ("attn.wk", c.kv_dim() as usize, d), ("attn.wv", c.kv_dim() as usize, d), ("attn.wo", d, hq), ("mlp.gate", ff, d), ("mlp.up", ff, d), ("mlp.down", d, ff)] {
            let name = format!("blocks.{l}.{leaf}.weight");
            assert_eq!(Model::read_grad(&m, &name).len(), rows * 4, "{name}: S is [rows, rank]");
            let basis: Basis = m.projection_basis(&name).unwrap_or_else(|| panic!("{name} has a basis"));
            assert_eq!((basis.rank(), basis.width()), (4, width), "{name}");
        }
    }
    assert_eq!(Model::read_grad(&m, "tok.weight").len(), VOCAB as usize * c.d_model as usize, "the embedding stays dense");

    let groups: std::collections::BTreeMap<String, usize> = m.projection_summary().into_iter().map(|t| (t.name, t.basis_group)).collect();
    for l in 0..c.n_layers {
        let g = |leaf: &str| groups[&format!("blocks.{l}.{leaf}.weight")];
        assert!(g("attn.wq") == g("attn.wk") && g("attn.wk") == g("attn.wv"), "layer {l}: q, k, v read one activation");
        assert!(g("mlp.gate") == g("mlp.up"), "layer {l}: gate and up read one activation");
        let distinct: std::collections::BTreeSet<usize> = ["attn.wq", "attn.wo", "mlp.gate", "mlp.down"].iter().map(|leaf| g(leaf)).collect();
        assert_eq!(distinct.len(), 4, "layer {l}: four inputs, four bases");
    }
    assert!(groups.len() == 7 * c.n_layers as usize && groups.values().all(|g| *g < groups.len()));
}

/// Spec: with a rank no smaller than any input width, the basis spans the input and the projected gradient is the
/// dense gradient in its coordinates: `S Q^T` equals what a dense build computes for the same batch.
#[brain_testutil::test]
fn at_a_rank_that_spans_every_input_the_projected_gradient_is_the_dense_gradient() {
    // 64 rows: a basis of rank 32 over a width of 32 wants at least twice as many rows as columns.
    let (dense, projected) = (build("weights=bf16", 4).unwrap(), build("weights=bf16,projected=32", 4).unwrap());
    one_backward(&dense, 4);
    one_backward(&projected, 4);
    let c = cfg();
    for l in 0..c.n_layers {
        for leaf in ["attn.wq", "attn.wk", "attn.wv", "attn.wo", "mlp.gate", "mlp.up", "mlp.down"] {
            let name = format!("blocks.{l}.{leaf}.weight");
            let g = Model::read_grad(&dense, &name);
            let s = Model::read_grad(&projected, &name);
            let basis = projected.projection_basis(&name).unwrap();
            let (rank, width) = (basis.rank(), basis.width());
            assert_eq!(rank, width, "{name}: the rank is capped at the width it contracts over");
            let rows = g.len() / width;
            let largest = g.iter().fold(0f32, |a, &b| a.max(b.abs()));
            assert!(largest > 0.0, "{name}: the dense backward produced a gradient");
            let off = (0..g.len()).map(|p| ((0..rank).map(|j| s[(p / width) * rank + j] * basis.rows()[j * width + p % width]).sum::<f32>() - g[p]).abs()).fold(0f32, f32::max);
            assert!(off < 1e-3 * largest, "{name} ({rows} rows): S Q^T is {off:e} from the dense gradient (largest {largest:e})");
        }
    }
}

/// Spec: the basis is refit every `refresh` optimizer steps (not at step 0, where it is first fitted), each refit
/// carries the first moments of the weights that read it and reports the fraction of their norm that survived.
#[brain_testutil::test]
fn the_basis_is_refit_at_the_configured_interval_and_carries_the_momentum() {
    let scratch = tmp("refresh");
    write_dataset(&scratch);
    let opts = opts(5, 1);
    let m = build("weights=bf16,projected=4,refresh=2", 1).unwrap();
    // One micro-batch of 16 rows: the fit wants twice as many rows as the 8 columns of rank 4 and oversample 4.
    let (_, trained) = model::fit_controlled(m, objective::<Qwen>(&scratch, &opts), &opts, None, model::FitControl::default()).unwrap();
    let refreshes = trained.projection_refreshes();
    let steps: std::collections::BTreeSet<u32> = refreshes.iter().map(|r| r.step).collect();
    assert_eq!(steps, [2, 4].into_iter().collect(), "refit after 2 and after 4 optimizer steps: {refreshes:?}");
    assert_eq!(refreshes.len(), 2 * 4 * cfg().n_layers as usize, "every basis of every layer is refit each time");
    assert!(refreshes.iter().all(|r| r.retained_momentum.is_finite() && (0.0..=1.0 + 1e-6).contains(&r.retained_momentum)), "{refreshes:?}");
    assert!(refreshes.iter().any(|r| r.retained_momentum > 0.0), "the first refit kept some of the momentum the steps built up");
    std::fs::remove_dir_all(&scratch).unwrap();
}

/// Spec: a run stopped at a step boundary and resumed from its state file in a fresh model ends exactly where the
/// uninterrupted run ends, whether the stop falls between two refits (3) or on the step a refit is due (4): the
/// bases, the moments and the schedule come back.
#[brain_testutil::test]
fn a_resumed_projected_run_ends_exactly_where_the_uninterrupted_run_does() {
    let scratch = tmp("resume");
    write_dataset(&scratch);
    let opts = opts(7, 1);
    let spec = "weights=bf16,projected=4,refresh=2";
    let identity = serde_json::json!({"test": "projected-resume"});
    let (straight_report, straight) = model::fit_controlled(build(spec, 1).unwrap(), objective::<Qwen>(&scratch, &opts), &opts, None, model::FitControl::default()).unwrap();
    for stop in [3u32, 4] {
        let state = scratch.join(format!("stop{stop}.state"));
        let mut stop_here = |s: &model::StepReport| s.step < stop;
        let control = model::FitControl { on_step: Some(&mut stop_here), state: Some(&state), state_every: 0, identity: identity.clone(), snapshots: None, publish: None, grad_sync: None, reshard: None };
        let (first, _) = model::fit_controlled(build(spec, 1).unwrap(), objective::<Qwen>(&scratch, &opts), &opts, None, control).unwrap();
        assert!(first.interrupted && state.is_file(), "stopped at step {stop} with a state file");

        let control = model::FitControl { state: Some(&state), identity: identity.clone(), ..Default::default() };
        let (second, resumed) = model::fit_controlled(build(spec, 1).unwrap(), objective::<Qwen>(&scratch, &opts), &opts, None, control).unwrap();
        assert_eq!(second.resumed_at, Some(stop));
        assert_eq!(second.final_loss.unwrap().to_bits(), straight_report.final_loss.unwrap().to_bits(), "stop {stop}: the last step's loss is identical");
        for ((name, a), (_, b)) in linears(&straight).iter().zip(linears(&resumed)) {
            assert_eq!(a, &b, "stop {stop}: master of {name}");
        }
        let kept: Vec<_> = resumed.projection_summary().into_iter().map(|t| t.basis_group).collect();
        let want: Vec<_> = straight.projection_summary().into_iter().map(|t| t.basis_group).collect();
        assert_eq!(kept, want, "stop {stop}: bases restored as separate copies are shared again");
    }
    std::fs::remove_dir_all(&scratch).unwrap();
}

/// Spec: a request the build cannot honour is refused before anything is allocated, naming it: too few rows to fit
/// the basis from, a run with no seed to key the fit by, and a layer-streamed build, which forms no projected gradient.
#[brain_testutil::test]
fn what_a_projected_build_cannot_honour_is_refused_by_name() {
    let e = build("weights=bf16,projected=16", 1).err().expect("refused");
    assert!(e.contains("rows") && e.contains("16"), "{e}");

    let cfg = cfg();
    let init = qwen3::init_weights(&cfg, 7);
    let mut unseeded = full_build("weights=bf16,projected=4").unwrap();
    unseeded.resident.as_mut().unwrap().cfg.seed = None;
    let e = Qwen::new_full(cfg.clone(), 2, 16, &init, gpu_core::provider::library::GemmPrecision::Fp32Reference, &unseeded).err().expect("refused");
    assert!(e.contains("seed"), "{e}");

    let e = build("weights=bf16,window=1,projected=4", 2).err().expect("refused");
    assert!(e.contains("window") && e.contains("projected"), "{e}");
}

/// Spec: the refresh interval a run gets when it names none keeps most of the first moments: refitting every
/// `DEFAULT_REFRESH_EVERY` steps moves the momentum into the new bases with at least 0.9 of its norm retained on
/// average (the measurement the default was chosen from: the largest interval of 1, 2, 4, 8, 16 and 32 that does).
#[brain_testutil::test]
fn the_default_refresh_interval_keeps_most_of_the_momentum() {
    let scratch = tmp("default-interval");
    write_dataset(&scratch);
    let opts = opts(3 * GradientProjection::DEFAULT_REFRESH_EVERY + 1, 2);
    let m = build("weights=bf16,projected=8", 2).unwrap();
    let (_, trained) = model::fit_controlled(m, objective::<Qwen>(&scratch, &opts), &opts, None, model::FitControl::default()).unwrap();
    let refreshes = trained.projection_refreshes();
    assert_eq!(refreshes.len(), 3 * 4 * cfg().n_layers as usize);
    let mean = refreshes.iter().map(|r| r.retained_momentum).sum::<f64>() / refreshes.len() as f64;
    println!("{} refits every {} steps, mean retained momentum {mean:.3}", refreshes.len(), GradientProjection::DEFAULT_REFRESH_EVERY);
    assert!(mean >= 0.9, "{mean}");
    std::fs::remove_dir_all(&scratch).unwrap();
}
