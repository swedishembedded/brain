// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for fine-tuning and editing new model architectures through one served
// training stack for its clients. If your team needs expertise in adapter training, checkpoint delivery and direct
// edits of sparse hybrid decoders then you can procure our services by sending an email to info@swedishembedded.com.

//! Qwen4 through the registered trainer (`qwen4exp::train::finetune::Qwen4Trainer`, `model::finetune::ChatTrainer`) on
//! the tiny reference checkpoint written as a BF16 release, the way a served training job and the SDK run it:
//!
//! - a LoRA run of the generic fit loop on a prepared, loss-masked dataset lowers the loss of a fixed batch;
//! - the saved adapter, read back and folded into the base, is the trained model; exported as a release with the
//!   adapter folded in it opens as a base and serves the trained function within the BF16 rounding of the release;
//! - a run stopped at a step boundary and resumed from its state ends on the adapter of the run that was not stopped,
//!   bit for bit;
//! - a direct edit through the trainer's LoRA build (the SDK's and the served `edit` job's path) raises its target;
//! - a full fine-tune of the generic fit loop lowers the loss, and the file it saves, exported as a release, opens as a
//!   base and serves the trained function within the BF16 rounding of the release.

use std::path::{Path, PathBuf};

use gpu_core::select::Dtype;
use model::finetune::{AdapterLineage, CausalLmFit, ChatTrainer, LoraRequest, ModelFit};
use model::lora::HostLoraCfg;
use model::ops::TierPolicy;
use model::{Batch, FitControl, FitOpts, FitReport, Model, IGNORE};
use modelopt::edit::batch::Shape;
use modelopt::edit::{Association, EditRequest, Kind, MomentSource, Probe, Settings};
use qwen4exp::train::finetune::{open_base, read_adapter, Qwen4Train, Qwen4Trainer};
use qwen4exp::Qwen4Config;

const GOLDEN: &str = "golden/qwen4exp/tiny";
const DUMPER: &str = "tools/goldens/qwen4exp_dump_reference.py";
/// Tokens a training record holds; its second half is the supervised reply.
const SEQ: usize = 16;
const RANK: u32 = 4;
const ALPHA: f32 = 8.0;

struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!("qwen4exp-finetune-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The tiny reference checkpoint as the release stores it (BF16 where the release is BF16) in `dir`, `None` when the
/// goldens are not fetched.
fn tiny_release(dir: &Path) -> Option<Qwen4Config> {
    let golden = brain_testutil::testdata_path(GOLDEN);
    brain_testutil::golden::Source::open(&golden, DUMPER)?;
    qwen4exp::train::export::encode_release(&golden.join("checkpoint"), dir).unwrap_or_else(|e| panic!("{e}"));
    Some(Qwen4Config::from_json_checked(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap())
}

/// `n` records of [`SEQ`] tokens of `vocab`, drawn from `seed`.
fn records(seed: u64, n: usize, vocab: usize) -> Vec<Vec<u32>> {
    let mut rng = data::rng::Lcg::new(seed);
    (0..n).map(|_| (0..SEQ).map(|_| rng.next_u32() % vocab as u32).collect()).collect()
}

/// A prepared dataset of `rows` (the prompt half masked, the reply half supervised) as both splits.
fn prepare(dir: &Path, rows: &[Vec<u32>], vocab: usize) {
    std::fs::create_dir_all(dir).unwrap();
    let mut split = data::chat::EncodedSplit::default();
    for ids in rows {
        let mask: Vec<bool> = (0..ids.len()).map(|p| p >= ids.len() / 2).collect();
        split.push(ids, &mask);
    }
    data::chat::write_split(dir, "train", &split).unwrap();
    data::chat::write_split(dir, "val", &split).unwrap();
    std::fs::write(dir.join("meta.json"), data::binio::Meta::vocab_only(vocab)).unwrap();
}

/// The loss of `rows` as one batch on `m` (built for that many rows of [`SEQ`]), over the reply half as the dataset
/// masks it.
fn loss_of(m: &impl Model, rows: &[Vec<u32>]) -> f32 {
    let tokens: Vec<u32> = rows.concat();
    let targets: Vec<u32> = rows.iter().flat_map(|ids| (0..SEQ).map(|p| if p + 1 < SEQ && p + 1 >= SEQ / 2 { ids[p + 1] } else { IGNORE })).collect();
    m.set_batch(Batch::Lm { tokens: &tokens, targets: &targets });
    m.forward()
}

/// Hands the built model back untrained.
struct Build;

impl ModelFit for Build {
    fn fit<M: Model>(&mut self, model: M) -> std::io::Result<(FitReport, M)> {
        Ok((FitReport { initial_loss: 0.0, final_loss: None, steps_completed: 0, resumed_at: None, interrupted: false, evaluations: Vec::new(), kept_best: None, stopped_early: false, applied_steps: 0 }, model))
    }
}

fn opts(steps: u32, seed: u64) -> FitOpts {
    FitOpts { steps, batch_size: 2, block_size: SEQ as u32, lr: 1e-2, min_lr: 1e-2, warmup: 0, eval_interval: 0, eval_batches: 0, seed, ..FitOpts::default() }
}

fn lora(policy: &TierPolicy) -> LoraRequest<'_> {
    LoraRequest { rank: RANK, alpha: ALPHA, continue_from: None, base: policy, modules_to_save: &[] }
}

/// A LoRA run of `steps` through the registered trainer, stopping after `stop_at` steps when given, its state in
/// `state`.
fn lora_run(release: &Path, prepared: &Path, steps: u32, seed: u64, state: Option<&Path>, stop_at: Option<u32>) -> (FitReport, Qwen4Train<'static>) {
    let policy = TierPolicy::uniform(Dtype::F32);
    let mut stop = |r: &model::StepReport| stop_at.is_none_or(|s| r.step < s);
    let control = FitControl { on_step: Some(&mut stop), state, ..FitControl::default() };
    let o = opts(steps, seed);
    let mut fit = CausalLmFit { dir: prepared, opts: &o, out: None, control: Some(control) };
    Qwen4Trainer::train_lora(release, &lora(&policy), &o, &mut fit).unwrap_or_else(|e| panic!("{e}"))
}

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    let (d, w) = got.iter().zip(want).fold((0f64, 0f64), |(d, w), (&a, &b)| (d + (f64::from(a) - f64::from(b)).powi(2), w + f64::from(b).powi(2)));
    (d / w).sqrt()
}

#[brain_testutil::test]
fn a_lora_run_lowers_the_loss_and_its_adapter_folds_into_a_release_that_serves_it() {
    let dir = Scratch::new("lora");
    let release = dir.0.join("release");
    std::fs::create_dir_all(&release).unwrap();
    let Some(cfg) = tiny_release(&release) else { return };
    let vocab = cfg.text.vocab_size;
    let rows = records(data::rng::random_seed(), 2, vocab);
    let prepared = dir.0.join("prepared");
    prepare(&prepared, &rows, vocab);
    let seed = data::rng::random_seed();
    let (report, trained) = lora_run(&release, &prepared, 30, seed, None, None);
    assert_eq!(report.steps_completed, 30);
    let policy = TierPolicy::uniform(Dtype::F32);
    let (_, base) = Qwen4Trainer::train_lora(&release, &lora(&policy), &opts(1, seed), &mut Build).unwrap();
    let (before, after) = (loss_of(&base, &rows), loss_of(&trained, &rows));
    println!("fixed batch loss: {before:.4} -> {after:.4}");
    assert!(after < 0.8 * before, "the LoRA run lowers the fixed batch's loss: {before} -> {after}");

    // the saved adapter, folded into the base, is the trained model
    let adapter = dir.0.join("adapter.safetensors");
    let lineage = AdapterLineage { card_id: "test/qwen4exp-adapter", base_id: "test/qwen4exp-tiny", dataset_id: None, provenance: None };
    Qwen4Trainer::save_adapter(&trained, &adapter, &lineage).unwrap();
    let probe = &rows[0];
    let want = trained.logits_all(probe).unwrap();
    let (read, _) = read_adapter(&cfg.text, &adapter, HostLoraCfg { rank: RANK as usize, alpha: ALPHA, seed }).unwrap();
    let folded = read.fold(&trained.params(), 1.0).unwrap();
    let table = open_base(&release, SEQ as u32).unwrap().2;
    let full = Qwen4Train::full(trained.train_config().clone(), folded, table, 1, Default::default()).unwrap();
    let err = rel_l2(&full.logits_all(probe).unwrap(), &want);
    println!("folded adapter vs trained: rel L2 {err:.2e}");
    assert!(err < 1e-5, "the folded adapter serves the trained function: rel L2 {err:.3e}");

    // exported as a release with the adapter folded in, it opens as a base again
    let exported = dir.0.join("exported");
    Qwen4Trainer::export_checkpoint(&release, &release, &exported, Some(&adapter), &mut || true).unwrap_or_else(|e| panic!("{e}"));
    let (ecfg, eparams, etable) = open_base(&exported, SEQ as u32).unwrap_or_else(|e| panic!("{e}"));
    let reopened = Qwen4Train::full(ecfg, eparams, etable, 1, Default::default()).unwrap();
    let err = rel_l2(&reopened.logits_all(probe).unwrap(), &want);
    println!("exported release vs trained: rel L2 {err:.2e}");
    assert!(err < 2e-2, "the exported release serves the trained function within its BF16 rounding: rel L2 {err:.3e}");
    let mut stops = 0;
    let stopped = Qwen4Trainer::export_checkpoint(&release, &release, &dir.0.join("stopped"), Some(&adapter), &mut || {
        stops += 1;
        stops < 2
    });
    assert_eq!(stopped.unwrap_err(), capability::failure::CANCELLED);
    assert!(!dir.0.join("stopped").exists(), "a stopped export leaves nothing behind");
}

#[brain_testutil::test]
fn a_stopped_lora_run_resumes_to_the_adapter_of_the_run_that_was_not_stopped() {
    let dir = Scratch::new("resume");
    let release = dir.0.join("release");
    std::fs::create_dir_all(&release).unwrap();
    let Some(cfg) = tiny_release(&release) else { return };
    let rows = records(data::rng::random_seed(), 4, cfg.text.vocab_size);
    let prepared = dir.0.join("prepared");
    prepare(&prepared, &rows, cfg.text.vocab_size);
    let seed = data::rng::random_seed();
    let (_, whole) = lora_run(&release, &prepared, 6, seed, None, None);
    let state = dir.0.join("state.safetensors");
    let (first, _) = lora_run(&release, &prepared, 6, seed, Some(&state), Some(3));
    assert!(first.interrupted && first.steps_completed == 3, "{first:?}");
    let (second, resumed) = lora_run(&release, &prepared, 6, seed, Some(&state), None);
    assert_eq!((second.resumed_at, second.steps_completed), (Some(3), 6), "{second:?}");
    let bits = |m: &Qwen4Train<'static>| m.adapter_tensors().unwrap().into_iter().map(|(n, _, v)| (n, v.iter().map(|x| x.to_bits()).collect::<Vec<_>>())).collect::<Vec<_>>();
    assert!(bits(&resumed) == bits(&whole), "the resumed run ends on the uninterrupted run's adapter");
}

#[brain_testutil::test]
fn an_edit_through_the_trainers_lora_build_raises_its_target() {
    let dir = Scratch::new("edit");
    let release = dir.0.join("release");
    std::fs::create_dir_all(&release).unwrap();
    let Some(cfg) = tiny_release(&release) else { return };
    let vocab = cfg.text.vocab_size;
    const BLOCK: usize = 16;
    let (prompt, control) = (vec![5u32, 9, 14, 3, 21, 8], vec![17u32, 2, 25, 11, 6]);
    // the prompt's second most likely next token, on the base
    let policy = TierPolicy::uniform(Dtype::F32);
    let edit_opts = FitOpts { batch_size: 4, block_size: BLOCK as u32, ..FitOpts::default() };
    let (_, base) = Qwen4Trainer::train_lora(&release, &LoraRequest { rank: 1, alpha: 1.0, ..lora(&policy) }, &edit_opts, &mut Build).unwrap();
    let ranked = |ids: &[u32]| -> Vec<u32> {
        let logits = base.logits_all(ids).unwrap();
        let last = &logits[(ids.len() - 1) * vocab..ids.len() * vocab];
        let mut order: Vec<u32> = (0..vocab as u32).collect();
        order.sort_by(|&a, &b| last[b as usize].total_cmp(&last[a as usize]));
        order
    };
    let (target, control_target) = (ranked(&prompt)[1], ranked(&control)[0]);
    let assoc = Association {
        id: "a".into(),
        kind: Kind::Insert,
        prompt,
        subject_last: 3,
        target: vec![target],
        phrasings: Vec::new(),
        paraphrases: Vec::new(),
        neighbourhood: vec![Probe { prompt: control, target: vec![control_target] }],
        recovery: Vec::new(),
        keep: Vec::new(),
    };
    let preserved = records(data::rng::random_seed(), 12, vocab);
    let settings = Settings { layers: vec![1, 2], target_steps: 80, target_lr: 8.0, target_decay: 0.0, ..Settings::default() };
    let request = EditRequest { associations: std::slice::from_ref(&assoc), settings: &settings, shape: Shape { rows: 4, block: BLOCK }, preserved: &preserved, moments: None, source: MomentSource { weights: "tiny".into(), text: "random".into() } };
    // what the SDK's editor and the served `edit` job run: the trainer's rank-1 LoRA build with the edit as its fit
    let mut fit = modelopt::EditFit { request, on_progress: &mut |_| {}, edited: None, peak_bytes: None };
    Qwen4Trainer::train_lora(&release, &LoraRequest { rank: 1, alpha: 1.0, ..lora(&policy) }, &edit_opts, &mut fit).unwrap_or_else(|e| panic!("{e}"));
    let edited = fit.edited.expect("the edit ran");
    let a = &edited.report.associations[0];
    println!("target {} -> {}, control {} -> {}", a.before.target.logprob, a.after.target.logprob, a.before.neighbourhood[0].logprob, a.after.neighbourhood[0].logprob);
    assert!(a.after.target.logprob > a.before.target.logprob + 0.5, "the target's log-probability {} -> {}", a.before.target.logprob, a.after.target.logprob);
}

#[brain_testutil::test]
fn a_full_fine_tune_lowers_the_loss_and_is_exported_as_a_release_that_serves_it() {
    let dir = Scratch::new("full");
    let release = dir.0.join("release");
    std::fs::create_dir_all(&release).unwrap();
    let Some(cfg) = tiny_release(&release) else { return };
    let rows = records(data::rng::random_seed(), 2, cfg.text.vocab_size);
    let prepared = dir.0.join("prepared");
    prepare(&prepared, &rows, cfg.text.vocab_size);
    let o = FitOpts { lr: 2e-3, min_lr: 2e-3, ..opts(20, data::rng::random_seed()) };
    let trained_file = dir.0.join("trained.safetensors");
    let mut fit = CausalLmFit { dir: &prepared, opts: &o, out: Some(&trained_file), control: Some(FitControl::default()) };
    let (report, trained) = model::finetune::fit_full_with::<Qwen4Trainer>(&release, &o, model::finetune::OptimizerState::Device, &trained_file, &mut fit).unwrap_or_else(|e| panic!("{e}"));
    let (_, base) = Qwen4Trainer::train_full(&release, &o, model::finetune::OptimizerState::Device, &mut Build).unwrap();
    let (before, after) = (loss_of(&base, &rows), loss_of(&trained, &rows));
    println!("full fine-tune, fixed batch loss: {before:.4} -> {after:.4} ({} steps)", report.steps_completed);
    assert!(after < 0.8 * before, "the full fine-tune lowers the fixed batch's loss: {before} -> {after}");

    let exported = dir.0.join("exported");
    Qwen4Trainer::export_checkpoint(&trained_file, &release, &exported, None, &mut || true).unwrap_or_else(|e| panic!("{e}"));
    let (ecfg, eparams, etable) = open_base(&exported, SEQ as u32).unwrap_or_else(|e| panic!("{e}"));
    let reopened = Qwen4Train::full(ecfg, eparams, etable, 1, Default::default()).unwrap();
    let probe = &rows[0];
    let err = rel_l2(&reopened.logits_all(probe).unwrap(), &trained.logits_all(probe).unwrap());
    println!("exported release vs trained: rel L2 {err:.2e}");
    assert!(err < 2e-2, "the exported release serves the trained function within its BF16 rounding: rel L2 {err:.3e}");
}
