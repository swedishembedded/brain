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
//!
//! Each run trains where the registered trainer places it: on the device the test selects when it runs the device
//! trainer's kernels (`-- --device gpuN --backend cuda`), on the host otherwise, and the tests check that placement.
//! On a device, two more hold the device build to the host's:
//!
//! - through the generic model interface (separate forward and backward, two micro-batches accumulated under one loss
//!   denominator, per-position weights), the device's loss, per-token log-probabilities and every trained tensor's
//!   gradient equal the host's, for LoRA and for a full fine-tune, and so does the loss after one AdamW step;
//! - two LoRA steps of the registered trainer's fit loop on the device end on the host run's adapter.
//!
//! And without a device, from the real release's configuration and encodings (no download): the planner's LoRA
//! training plan of the release on a 24 GB card, its base held as stored and streamed one layer at a time.

use std::path::{Path, PathBuf};
use std::rc::Rc;

use gpu_core::select::Dtype;
use model::finetune::{AdapterLineage, CausalLmFit, ChatTrainer, LoraRequest, ModelFit};
use model::lora::HostLoraCfg;
use model::ops::TierPolicy;
use model::{Batch, FitControl, FitOpts, FitReport, Model, IGNORE};
use modelopt::edit::batch::Shape;
use modelopt::edit::{Association, EditRequest, Kind, MomentSource, Probe, Settings};
use qwen4exp::train::finetune::{open_base, read_adapter, Qwen4Train, Qwen4Trainer, TrainConfig};
use qwen4exp::train::{Adapter, LoraTargets};
use qwen4exp::Qwen4Config;

const GOLDEN: &str = "golden/qwen4exp/tiny";
const DUMPER: &str = "tools/goldens/qwen4exp_dump_reference.py";
/// Tokens a training record holds; its second half is the supervised reply.
const SEQ: usize = 16;
const RANK: u32 = 4;
const ALPHA: f32 = 8.0;

pub(crate) struct Scratch(pub(crate) PathBuf);

impl Scratch {
    pub(crate) fn new(tag: &str) -> Scratch {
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
pub(crate) struct Build;

impl ModelFit for Build {
    fn fit<M: Model>(&mut self, model: M) -> std::io::Result<(FitReport, M)> {
        Ok((FitReport { utility: Vec::new(), probes: Vec::new(), emulated_gemm: None, initial_loss: 0.0, final_loss: None, steps_completed: 0, resumed_at: None, interrupted: false, evaluations: Vec::new(), kept_best: None, stopped_early: false, applied_steps: 0, exposure: None, ledger: Default::default(), optimizer_groups: None }, model))
    }
}

fn opts(steps: u32, seed: u64) -> FitOpts {
    FitOpts { steps, batch_size: 2, block_size: SEQ as u32, lr: 1e-2, min_lr: 1e-2, warmup: 0, eval_interval: 0, eval_batches: 0, seed, ..FitOpts::default() }
}

fn lora(policy: &TierPolicy) -> LoraRequest<'_> {
    LoraRequest { rank: RANK, alpha: ALPHA, continue_from: None, base: policy, modules_to_save: &[] }
}

/// [`opts`] with a gradient clip below every step's gradient norm: each update then depends on the norm reduced over
/// every trained tensor.
fn clipped(steps: u32, seed: u64) -> FitOpts {
    FitOpts { grad_clip: 1e-6, ..opts(steps, seed) }
}

/// A LoRA run of `o` through the registered trainer, stopping after `stop_at` steps when given, its state in `state`.
fn lora_run(release: &Path, prepared: &Path, o: &FitOpts, state: Option<&Path>, stop_at: Option<u32>) -> (FitReport, Qwen4Train<'static>) {
    let policy = TierPolicy::uniform(Dtype::F32);
    let mut stop = |r: &model::StepReport| stop_at.is_none_or(|s| r.step < s);
    let control = FitControl { on_step: Some(&mut stop), state, ..FitControl::default() };
    let mut fit = CausalLmFit { dir: prepared, opts: o, out: None, control: Some(control) };
    Qwen4Trainer::train_lora(release, &lora(&policy), o, &mut fit).unwrap_or_else(|e| panic!("{e}"))
}

/// A full fine-tune of `o` through the registered trainer (device optimizer state), stopping after `stop_at` steps
/// when given, its state in `state` and its model in `out`.
fn full_run(release: &Path, prepared: &Path, o: &FitOpts, out: &Path, state: Option<&Path>, stop_at: Option<u32>) -> (FitReport, Qwen4Train<'static>) {
    let mut stop = |r: &model::StepReport| stop_at.is_none_or(|s| r.step < s);
    let control = FitControl { on_step: Some(&mut stop), state, ..FitControl::default() };
    let mut fit = CausalLmFit { dir: prepared, opts: o, out: Some(out), control: Some(control) };
    model::finetune::fit_full_with::<Qwen4Trainer>(release, o, model::finetune::OptimizerState::Device, out, &mut fit).unwrap_or_else(|e| panic!("{e}"))
}

fn pipes() -> &'static [(&'static str, &'static str)] {
    static PIPES: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();
    PIPES.get_or_init(qwen4exp::train::device::pipelines)
}

/// The test's device when it runs the device trainer's kernels (QSA's sparse attention needs workgroup reductions).
fn trainer_device() -> Option<gpu_core::Gpu> {
    let g = gpu_core::testgpu::dev(pipes());
    g.caps().workgroup_reductions.then_some(g)
}

/// A run trains on the selected device when that runs the trainer's kernels, else on the host.
fn assert_placed(m: &Qwen4Train<'_>) {
    assert_eq!(m.is_on_device(), trainer_device().is_some(), "the run trains where the registered trainer places it");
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
    let (report, trained) = lora_run(&release, &prepared, &opts(30, seed), None, None);
    assert_eq!(report.steps_completed, 30);
    assert_placed(&trained);
    let policy = TierPolicy::uniform(Dtype::F32);
    let (_, base) = Qwen4Trainer::train_lora(&release, &lora(&policy), &opts(1, seed), &mut Build).unwrap();
    let (before, after) = (loss_of(&base, &rows), loss_of(&trained, &rows));
    println!("fixed batch loss: {before:.4} -> {after:.4}");
    assert!(after < 0.8 * before, "the LoRA run lowers the fixed batch's loss: {before} -> {after}");

    // the saved adapter, folded into the base, is the trained model
    let adapter = dir.0.join("adapter.safetensors");
    let lineage = AdapterLineage { card_id: "test/qwen4exp-adapter", base_id: "test/qwen4exp-tiny", dataset_id: None, provenance: None };
    Qwen4Trainer::save_adapter(&trained, &adapter, &lineage).unwrap();
    assert!(!trained.is_on_device() || !trained.base_decoded_on_host(), "saving the adapter of a run over a stored base decodes no base on the host");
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

/// A run stopped after three of six clipped steps and continued from its saved state ends where the run that was not
/// stopped ends, bit for bit, wherever the registered trainer places it (the device or the host).
#[brain_testutil::test]
fn a_stopped_lora_run_resumes_to_the_adapter_of_the_run_that_was_not_stopped() {
    let dir = Scratch::new("resume");
    let release = dir.0.join("release");
    std::fs::create_dir_all(&release).unwrap();
    let Some(cfg) = tiny_release(&release) else { return };
    let rows = records(data::rng::random_seed(), 4, cfg.text.vocab_size);
    let prepared = dir.0.join("prepared");
    prepare(&prepared, &rows, cfg.text.vocab_size);
    let o = clipped(6, data::rng::random_seed());
    let (_, whole) = lora_run(&release, &prepared, &o, None, None);
    let state = dir.0.join("state.safetensors");
    let (first, _) = lora_run(&release, &prepared, &o, Some(&state), Some(3));
    assert!(first.interrupted && first.steps_completed == 3, "{first:?}");
    let (second, resumed) = lora_run(&release, &prepared, &o, Some(&state), None);
    assert_placed(&resumed);
    assert!(!resumed.is_on_device() || !resumed.base_decoded_on_host(), "restoring the adapter of a run over a stored base decodes no base on the host");
    assert_eq!((second.resumed_at, second.steps_completed), (Some(3), 6), "{second:?}");
    let bits = |m: &Qwen4Train<'static>| m.adapter_tensors().unwrap().into_iter().map(|(n, _, v)| (n, v.iter().map(|x| x.to_bits()).collect::<Vec<_>>())).collect::<Vec<_>>();
    assert!(bits(&resumed) == bits(&whole), "the resumed run ends on the uninterrupted run's adapter");
}

/// [`a_stopped_lora_run_resumes_to_the_adapter_of_the_run_that_was_not_stopped`] for a full fine-tune: the continued
/// run's every parameter equals the uninterrupted run's bit for bit.
#[brain_testutil::test]
fn a_stopped_full_fine_tune_resumes_to_the_parameters_of_the_run_that_was_not_stopped() {
    let dir = Scratch::new("full-resume");
    let release = dir.0.join("release");
    std::fs::create_dir_all(&release).unwrap();
    let Some(cfg) = tiny_release(&release) else { return };
    let rows = records(data::rng::random_seed(), 4, cfg.text.vocab_size);
    let prepared = dir.0.join("prepared");
    prepare(&prepared, &rows, cfg.text.vocab_size);
    let o = FitOpts { lr: 2e-3, min_lr: 2e-3, ..clipped(4, data::rng::random_seed()) };
    let (_, whole) = full_run(&release, &prepared, &o, &dir.0.join("whole.safetensors"), None, None);
    let (state, out) = (dir.0.join("state.safetensors"), dir.0.join("resumed.safetensors"));
    let (first, _) = full_run(&release, &prepared, &o, &out, Some(&state), Some(2));
    assert!(first.interrupted && first.steps_completed == 2, "{first:?}");
    let (second, resumed) = full_run(&release, &prepared, &o, &out, Some(&state), None);
    assert_placed(&resumed);
    assert_eq!((second.resumed_at, second.steps_completed), (Some(2), 4), "{second:?}");
    let bits = |m: &Qwen4Train<'static>| m.served_params().unwrap().iter().map(|(n, v)| (n.to_string(), v.iter().map(|x| x.to_bits()).collect::<Vec<_>>())).collect::<Vec<_>>();
    let (got, want) = (bits(&resumed), bits(&whole));
    for ((name, a), (_, b)) in got.iter().zip(&want) {
        assert!(a == b, "the resumed run's {name} differs from the uninterrupted run's");
    }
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
    let gains: Vec<Option<f64>> = edited.report.sites.iter().flat_map(|s| s.solves.iter().map(|v| v.write_gain)).collect();
    assert!(gains.iter().all(|g| g.is_some_and(|g| g > 0.0 && g.is_finite())), "every solve over the hyper-connected streams states its write gain: {gains:?}");
}

/// The change an edit writes into each edited linear, `B A` (`[out, in]`) of its factors.
fn written_change(edited: &modelopt::edit::Edited) -> Vec<(String, Vec<f32>)> {
    let r = edited.rank;
    edited
        .factors
        .iter()
        .map(|(name, a, b)| {
            let (inn, out) = (a.len() / r, b.len() / r);
            (name.clone(), (0..out).flat_map(|o| (0..inn).map(move |i| (o, i))).map(|(o, i)| (0..r).map(|k| b[o * r + k] * a[k * inn + i]).sum()).collect())
        })
        .collect()
}

/// An edit over the base held as the release stores it and streamed one layer at a time on the device (its captures
/// the device's forward, its target search the device's forward and a backward that stops at the overridden boundary,
/// its write an f32 difference beside the stored linear) writes the change the host editor writes over the decoded base,
/// and decodes no base on the host.
#[brain_testutil::test]
fn an_edit_over_the_stored_base_streamed_on_the_device_writes_the_host_editors_change() {
    let Some(gpu) = trainer_device() else {
        brain_testutil::skip_unavailable("the stored-base edit runs the device trainer's kernels (QSA needs workgroup reductions)");
        return;
    };
    let dir = Scratch::new("edit-stored");
    let release = dir.0.join("release");
    std::fs::create_dir_all(&release).unwrap();
    let Some(cfg) = tiny_release(&release) else { return };
    const BLOCK: usize = 16;
    const ROWS: usize = 4;
    let (mut train_cfg, table) = qwen4exp::train::finetune::open_release(&release, BLOCK as u32).unwrap();
    train_cfg.lora = Some(model::adapter::device::LoraCfg::new(1, 1.0, Vec::new()));
    let adapter = || Adapter::new(&cfg.text, LoraTargets::default(), HostLoraCfg { rank: 1, alpha: 1.0, seed: 7 });
    let assoc = Association {
        id: "a".into(),
        kind: Kind::Insert,
        prompt: vec![5, 9, 14, 3, 21, 8],
        subject_last: 3,
        target: vec![40],
        phrasings: Vec::new(),
        paraphrases: Vec::new(),
        neighbourhood: vec![Probe { prompt: vec![17, 2, 25, 11, 6], target: vec![30] }],
        recovery: Vec::new(),
        keep: Vec::new(),
    };
    let preserved = records(11, 12, cfg.text.vocab_size);
    // a fixed number of search steps on both (no margin is reached), so both solve from the same search
    let settings = Settings { layers: vec![1, 2], target_steps: 12, target_lr: 8.0, target_decay: 0.0, target_margin: 1.0, ..Settings::default() };
    let request = || EditRequest { associations: std::slice::from_ref(&assoc), settings: &settings, shape: Shape { rows: ROWS, block: BLOCK }, preserved: &preserved, moments: None, source: MomentSource { weights: "tiny".into(), text: "random".into() } };
    let params = qwen4exp::train::load(&cfg, &*table).unwrap();
    let mut host = Qwen4Train::lora(train_cfg.clone(), params, Rc::clone(&table), ROWS, adapter()).unwrap();
    let on_host = modelopt::edit::edit(&mut host, &request(), &mut |_| {}).unwrap_or_else(|e| panic!("{e}"));
    let mut stored = Qwen4Train::lora_stored(train_cfg, Rc::clone(&table), ROWS, adapter(), gpu, qwen4exp::train::device::BaseResidency::Streamed).unwrap();
    stored.set_saved_policy(model::saved::SavedPolicy::Recompute).unwrap();
    let on_device = modelopt::edit::edit(&mut stored, &request(), &mut |_| {}).unwrap_or_else(|e| panic!("{e}"));
    assert!(!stored.base_decoded_on_host(), "the stored-base edit decodes no base on the host");
    let (h, d) = (&on_host.report.associations[0], &on_device.report.associations[0]);
    println!(
        "stored-base edit ({}): target {:.4} -> {:.4} on the host, {:.4} -> {:.4} on the device; control {:.4} -> {:.4} / {:.4} -> {:.4}",
        gpu_core::backend_name(),
        h.before.target.logprob,
        h.after.target.logprob,
        d.before.target.logprob,
        d.after.target.logprob,
        h.before.neighbourhood[0].logprob,
        h.after.neighbourhood[0].logprob,
        d.before.neighbourhood[0].logprob,
        d.after.neighbourhood[0].logprob
    );
    assert!(d.after.target.logprob > d.before.target.logprob + 0.5, "the stored-base edit raises its target");
    for ((name, want), (dname, got)) in written_change(&on_host).iter().zip(&written_change(&on_device)) {
        assert_eq!(name, dname);
        let rel = rel_l2(got, want);
        println!("  {name}: the device's change against the host's rel L2 {rel:.2e} (|dW| {:.3e})", want.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt());
        assert!(rel < 1e-4, "{name}: the stored-base edit writes rel L2 {rel:.3e} from the host editor's change");
    }

    // Written as the editor writes it (each pair named by the weight it corrects) and folded into the release as the
    // adapter serving path folds it: each edited linear reads as the stored weight plus the change.
    let file = dir.0.join("edit.safetensors");
    let leaf = on_device.report.settings.leaf.clone().unwrap_or_default();
    let r = on_device.rank;
    let pairs: Vec<model::adapter::file::PairToSave> = on_device.factors.iter().map(|(name, a, b)| model::adapter::file::PairToSave { base: name, leaf: &leaf, dims: (b.len() / r, a.len() / r), a, b }).collect();
    model::adapter::file::save_pairs(file.to_str().unwrap(), r as u32, &pairs, "edit", "tiny", qwen4exp::train::finetune::FAMILY, None).unwrap();
    let release_source = qwen4exp::import::open_dir(&release, &cfg, qwen4exp::import::ImportScope::default()).unwrap();
    let folded = qwen4exp::train::Folded::open(release_source, &file).unwrap_or_else(|e| panic!("an edit's adapter folds into the release: {e}"));
    for (name, change) in written_change(&on_device) {
        let want: Vec<f32> = qwen4exp::weights::Weights::tensor(&*table, &name).unwrap().iter().zip(&change).map(|(w, d)| w + d).collect();
        let got = qwen4exp::weights::Weights::tensor(&folded, &name).unwrap();
        assert!(rel_l2(&got, &want) < 1e-6, "{name}: the folded linear is the stored weight plus the edit");
    }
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
    assert_placed(&trained);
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

/// One micro-batch of `rows` records: the reply half scored, each scored position weighted by a draw from `seed`.
fn weighted_batch(rows: &[Vec<u32>], seed: u64) -> (Vec<u32>, Vec<u32>, Vec<f32>) {
    let mut rng = data::rng::Lcg::new(seed);
    let tokens: Vec<u32> = rows.concat();
    let targets: Vec<u32> = rows.iter().flat_map(|ids| (0..SEQ).map(|p| if p + 1 < SEQ && p + 1 >= SEQ / 2 { ids[p + 1] } else { IGNORE })).collect();
    let weights = targets.iter().map(|&t| if t == IGNORE { 0.0 } else { 0.5 + rng.unit() }).collect();
    (tokens, targets, weights)
}

/// A LoRA build over every default site and the head with nonzero factors (a fresh adapter's `B = 0` zeroes `dA`).
fn nonzero_lora(cfg: &TrainConfig, params: &qwen4exp::train::Params<f32>, table: &Rc<dyn qwen4exp::weights::Weights>, rows: usize) -> Qwen4Train<'static> {
    let host = HostLoraCfg { rank: RANK as usize, alpha: ALPHA, seed: 3 };
    let targets = LoraTargets { experts: false, head: true };
    let mut rng = data::rng::Lcg::new(17);
    let tensors = Adapter::new(&cfg.model.text, targets, host).to_tensors().into_iter().map(|(n, s, v)| (n, (s, v.iter().map(|_| rng.scaled(0.05)).collect()))).collect();
    let adapter = Adapter::from_tensors(&cfg.model.text, targets, host, &tensors).unwrap();
    let leaves = qwen4exp::train::lora::sites(&cfg.model.text, targets).into_iter().map(|s| s.leaf.to_string()).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    let cfg = TrainConfig { lora: Some(model::adapter::device::LoraCfg::new(RANK, ALPHA, leaves)), ..cfg.clone() };
    Qwen4Train::lora(cfg, params.clone(), Rc::clone(table), rows, adapter).unwrap()
}

#[brain_testutil::test]
fn the_device_build_trains_what_the_host_build_trains_through_the_model_interface() {
    let Some(gpu) = trainer_device() else {
        return brain_testutil::skip_unavailable("the device trainer's sparse attention runs workgroup-barrier kernels, which this backend does not");
    };
    let dir = Scratch::new("interface");
    let release = dir.0.join("release");
    std::fs::create_dir_all(&release).unwrap();
    let Some(_) = tiny_release(&release) else { return };
    let (cfg, params, table) = open_base(&release, SEQ as u32).unwrap();
    let vocab = cfg.model.text.vocab_size;
    let micro = [records(51, 2, vocab), records(52, 2, vocab)];
    let batches: Vec<_> = micro.iter().zip([61, 62]).map(|(rows, seed)| weighted_batch(rows, seed)).collect();
    let denominator = batches.iter().map(|(_, t, _)| t.iter().filter(|&&t| t != IGNORE).count()).sum::<usize>() as f32;
    type Build<'b> = Box<dyn Fn() -> Qwen4Train<'static> + 'b>;
    let builds: [(&str, Build); 2] = [
        ("LoRA", Box::new(|| nonzero_lora(&cfg, &params, &table, 2))),
        ("full fine-tune", Box::new(|| Qwen4Train::full(cfg.clone(), params.clone(), Rc::clone(&table), 2, Default::default()).unwrap())),
    ];
    for (what, build) in builds {
        let host = build();
        let device = build().on_device(gpu.share()).unwrap();
        // two micro-batches accumulated, the loss of each over the pair's scored positions
        let run = |m: &mut Qwen4Train<'static>| -> (Vec<f32>, Vec<Vec<f32>>) {
            m.zero_grads();
            let mut losses = Vec::new();
            let mut logprobs = Vec::new();
            for (tokens, targets, weights) in &batches {
                m.set_batch(Batch::LmWeighted { tokens, targets, weights });
                let objectives = m.token_objectives_mut().unwrap();
                objectives.set_loss_denominator(denominator);
                losses.push(m.forward());
                logprobs.push(m.token_objectives().unwrap().batch_token_logprobs());
                m.backward();
            }
            (losses, logprobs)
        };
        let (mut host, mut device) = (host, device);
        let ((host_losses, host_lp), (dev_losses, dev_lp)) = (run(&mut host), run(&mut device));
        let loss_err = host_losses.iter().zip(&dev_losses).map(|(h, d)| f64::from((h - d).abs() / h.abs())).fold(0f64, f64::max);
        let lp_err = host_lp.iter().zip(&dev_lp).flat_map(|(h, d)| h.iter().zip(d).map(|(a, b)| f64::from((a - b).abs()))).fold(0f64, f64::max);
        let (mut worst, mut worst_name) = (0f64, String::new());
        let names = host.param_names();
        for name in &names {
            let e = rel_l2(&device.read_grad(name), &host.read_grad(name));
            if e > worst {
                (worst, worst_name) = (e, name.clone());
            }
        }
        let after = |m: &mut Qwen4Train<'static>| {
            m.adamw_step(1, 2e-3, 0.0, model::Adam::default(), None, 1.0);
            let (tokens, targets, weights) = &batches[0];
            m.set_batch(Batch::LmWeighted { tokens, targets, weights });
            m.forward()
        };
        let (host_after, dev_after) = (after(&mut host), after(&mut device));
        let after_err = f64::from((host_after - dev_after).abs() / host_after.abs());
        println!(
            "{what} through the model interface ({}): losses {dev_losses:?} vs {host_losses:?} (rel {loss_err:.2e}); log-probabilities max abs {lp_err:.2e}; {} gradients, worst rel L2 {worst:.2e} ({worst_name}); after one AdamW step {dev_after:.6} vs {host_after:.6} (rel {after_err:.2e})",
            gpu_core::backend_name(),
            names.len()
        );
        assert!(device.is_on_device() && !host.is_on_device());
        assert!(loss_err < 1e-5, "{what}: device losses {dev_losses:?}, host {host_losses:?}");
        assert!(lp_err < 1e-4, "{what}: per-token log-probabilities differ by {lp_err:.3e}");
        assert!(worst < 2e-4, "{what}: {worst_name}'s accumulated gradient is rel L2 {worst:.3e} from the host's");
        assert!(after_err < 1e-4, "{what}: after one step device {dev_after}, host {host_after}");
    }
}

#[brain_testutil::test]
fn a_lora_run_of_the_registered_trainer_on_the_device_ends_on_the_host_runs_adapter() {
    if trainer_device().is_none() {
        return brain_testutil::skip_unavailable("the device trainer's sparse attention runs workgroup-barrier kernels, which this backend does not");
    }
    let dir = Scratch::new("placement");
    let release = dir.0.join("release");
    std::fs::create_dir_all(&release).unwrap();
    let Some(cfg) = tiny_release(&release) else { return };
    let rows = records(71, 2, cfg.text.vocab_size);
    let prepared = dir.0.join("prepared");
    prepare(&prepared, &rows, cfg.text.vocab_size);
    let seed = 73;
    let (device_report, device) = lora_run(&release, &prepared, &opts(2, seed), None, None);
    let (host_report, host) = gpu_core::with_backend(gpu_core::Backend::Cpu, || lora_run(&release, &prepared, &opts(2, seed), None, None));
    assert!(device.is_on_device() && !host.is_on_device(), "one run on the device, one on the host");
    let (h, d) = (host.adapter_tensors().unwrap(), device.adapter_tensors().unwrap());
    let flat = |t: &[(String, Vec<usize>, Vec<f32>)]| t.iter().flat_map(|(_, _, v)| v.iter().copied()).collect::<Vec<f32>>();
    assert_eq!(h.iter().map(|(n, s, _)| (n, s)).collect::<Vec<_>>(), d.iter().map(|(n, s, _)| (n, s)).collect::<Vec<_>>(), "the same factors");
    let err = rel_l2(&flat(&d), &flat(&h));
    let loss = |r: &FitReport| r.final_loss.unwrap_or(f32::NAN);
    println!("registered trainer, two LoRA steps: device loss {:.6} -> {:.6}, host {:.6} -> {:.6}; adapter rel L2 {err:.2e}", device_report.initial_loss, loss(&device_report), host_report.initial_loss, loss(&host_report));
    assert!((device_report.initial_loss - host_report.initial_loss).abs() < 1e-5 * host_report.initial_loss.abs(), "the first step's loss");
    assert!((loss(&device_report) - loss(&host_report)).abs() < 1e-5 * loss(&host_report).abs(), "the second step's loss");
    // AdamW moves a coordinate by about the learning rate whatever its gradient's size, so the few factor entries
    // whose gradient is at the rounding level of the two paths' sums may step either way: the bound is theirs.
    assert!(err < 1e-3, "the device run's adapter is rel L2 {err:.3e} from the host run's");
}

/// The real release's LoRA plan (rank 16 over the default sites, one 2048-token row a step, f32 factors with their
/// gradients and AdamW moments) against a 24 GB card less its 2 GiB headroom, from the configuration and each release's
/// encodings, as the registered trainer plans it (`stored_lora_plan`): with every layer of the stored base resident no
/// release fits, with one layer streamed (each layer's activations rebuilt in its backward) each fits one card, so
/// each of two such cards holds a run of its own.
#[brain_testutil::test]
fn the_real_releases_lora_plan_fits_a_24_gb_card_with_the_base_streamed_by_layer() {
    use qwen4exp::train::device::BaseResidency;
    use qwen4exp::train::finetune::{stored_lora_footprint, stored_lora_plan};
    const GIB: u64 = 1 << 30;
    let cfg = super::manifest::real_config();
    let adapter = Adapter::new(&cfg.text, LoraTargets::default(), HostLoraCfg { rank: 16, alpha: 32.0, seed: 1 });
    let tokens = 2048;
    let capacity = model::memplan::Capacity { device_bytes: 22 * GIB, host_bytes: u64::MAX };
    let fp8 = |name: &str| Ok(if name.contains(".mlp.experts.") { Dtype::F8E4M3 } else { Dtype::BF16 });
    type TierOf = Box<dyn Fn(&str) -> Result<Dtype, String>>;
    let releases: [(&str, TierOf); 3] = [("Q4_K GGUF", Box::new(super::device::sharded::q4k_tier(&cfg))), ("FP8 safetensors", Box::new(fp8)), ("BF16 safetensors", Box::new(|_: &str| Ok(Dtype::BF16)))];
    let gib = |b: u64| b as f64 / GIB as f64;
    for (name, tier_of) in releases {
        let resident = model::memplan::training_demands(&stored_lora_footprint(&cfg, &*tier_of, &adapter, tokens, BaseResidency::Resident).unwrap()).unwrap();
        let (residency, policy, planned) = stored_lora_plan(&cfg, &*tier_of, &adapter, tokens, capacity).unwrap_or_else(|e| panic!("{name}: the plan does not fit a 24 GB card: {e}"));
        println!(
            "qwen4exp LoRA plan, {name}: every layer resident {:.2} GiB with every layer's activations kept; planned {residency:?}, activations {}: {:.2} GiB ({})",
            gib(model::memplan::device_total(&resident)),
            policy.label(),
            gib(model::memplan::device_total(&planned)),
            model::memplan::summary(&planned),
        );
        assert_eq!(residency, BaseResidency::Streamed, "{name}: the whole stored base and its training state fit one card, which the release's size rules out");
        assert!(model::memplan::device_total(&planned) <= capacity.device_bytes);
    }
}

/// A full fine-tune of the real release holds every text weight in f32 with its gradient and two AdamW moments: from
/// the configuration, far past one 24 GB card (and past two), with the activations of one 256-token row rebuilt layer by
/// layer; and its f32 values alone past the host memory a machine with two such cards has.
#[brain_testutil::test]
fn a_full_fine_tune_of_the_real_release_fits_no_card() {
    use qwen4exp::train::finetune::full_footprint;
    use qwen4exp::train::FullTargets;
    const GIB: u64 = 1 << 30;
    let cfg = super::manifest::real_config();
    let footprint = full_footprint(&cfg, FullTargets::default(), 256).unwrap();
    let trained: u64 = footprint.trainable.iter().map(|(_, n)| *n as u64).sum();
    let demands = model::memplan::training_demands(&footprint).unwrap();
    let total = model::memplan::device_total(&demands);
    let gib = |b: u64| b as f64 / GIB as f64;
    println!(
        "qwen4exp full fine-tune plan, the real release: {:.2}B trained values, {:.1} GiB frozen; {:.1} GiB on the device in all ({})",
        trained as f64 / 1e9,
        gib(footprint.frozen_weight_bytes),
        gib(total),
        model::memplan::summary(&demands),
    );
    let two_cards = model::memplan::Capacity { device_bytes: 2 * 22 * GIB, host_bytes: u64::MAX };
    assert!(model::memplan::plan(&demands, two_cards, &model::memplan::Authorized::only(&[model::memplan::Lever::Recompute])).is_err(), "a full fine-tune of the release fits two 24 GB cards");
    assert!(trained * 4 > 128 * GIB, "the release's f32 values alone fit a 128 GiB host");
}
