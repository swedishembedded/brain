// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pipeline-parallel pretraining that does not stop its pipeline at every
// update for its clients. If your team needs expertise in asynchronous pipeline schedules, weight stashing and their
// accounting then you can procure our services by sending an email to info@swedishembedded.com.

//! The PipeTempo experiment arm over a [`Pipeline`]: stage-local accumulation windows, versioned stage weights with
//! weight stashing, bounded staleness and its accounting, and a checkpoint that is consistent across the stages
//! ([`crate::pipesched`] has the rule and the paper).
//!
//! # A segment
//!
//! [`TempoTrainer::segment`] runs `m` micro-batches through the stages in the ordered 1F1B order and never flushes
//! inside the segment: stage `i` averages the gradients of its own window of [`crate::pipesched::tempo_interval`]
//! backwards and updates its own weights (host AdamW on f32 masters, its own step count) the moment a window
//! completes, while micro-batches it has forwarded with the old weights are still in flight. Their backward runs
//! against the version their forward read: the stage keeps that version's weights (at most one old version, the
//! paper's Proposition 1) and puts them back for the recomputed forward and the backward, then restores its current
//! weights. Windows run across segment boundaries; a partial window's gradient stays in the stage's gradient buffers.
//!
//! The ops run one at a time in an order that respects every dependency (each stage's own order, a forward after the
//! previous stage's forward, a backward after the next stage's backward). What a stage computes depends only on its
//! own order and on what its neighbours hand it, so the arithmetic is the concurrent pipeline's; the time the stages
//! would take running concurrently is modelled from each stage's measured op costs ([`crate::pipesched::simulate`]).
//!
//! # Departures from the paper (each a choice of this experiment)
//!
//! - A segment drains at its end: no micro-batch is in flight between segments, so a checkpoint taken there is
//!   consistent across the stages (every stage's weights, moments, step count, window position and partial window
//!   gradient, and no stashed version is needed). The paper never drains; the segment length is this arm's knob,
//!   and the drain's idle time is reported, not hidden.
//! - The optimizer is AdamW, not the paper's SCG/Muon; its learning rate per stage is the caller's [`StageLr`] rule
//!   (the paper's experiments scale by `sqrt(m_s)`, its corollary by `m_s`: neither is a default here).
//! - Gradient clipping, when asked, clips each stage's window gradient on that stage's own norm: no global norm
//!   exists without a flush.
//! - A tensor several stages hold (a tied embedding) would be updated by stages on different windows: refused.
//!
//! The arm is an optimisation experiment: its updates are not the synchronous schedule's and are never reported as
//! numerically equivalent to them.
//!
//! # As a run's driver
//!
//! [`TempoFit`] runs the arm as a training run of its own, beside the shared fit loop rather than inside it (the loop's
//! step is one synchronous update through one optimizer, which a segment is not): over a model cut into pipeline
//! stages ([`crate::Model::tempo_pipeline`]), each segment is `grad_accum` micro-batches of `batch_size` document
//! windows drawn exactly as the causal-LM objective draws them (shuffled epochs, positioned by the records drawn), at
//! the run's warmup-cosine rate for that segment. Every segment is reported as one [`crate::StepReport`] carrying its
//! [`TempoSegmentReport`] (`tempo`), the arm's state is saved at segment boundaries into the run's state path together
//! with the run's identity and position, and a run continued from it ends where the uninterrupted one does. Every
//! setting the arm does not run (a selected optimizer or schedule, objective terms, a mixture, a data-parallel group,
//! a non-default precision, evaluations, a budget, run control) is refused by name, never ignored.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use crate::pipesched::{stage_ops, PipelineSchedule, StageOp, TempoStage};
use crate::shard::{Pipeline, Shardable};

/// How a stage's learning rate scales with its window `m_s`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StageLr {
    /// The run's rate on every stage.
    Unscaled,
    /// `lr * sqrt(m_s)` (the paper's experiments).
    Sqrt,
    /// `lr * m_s` (the paper's matched-scaling corollary).
    Linear,
}

impl StageLr {
    fn scale(self, interval: u64) -> f32 {
        match self {
            StageLr::Unscaled => 1.0,
            StageLr::Sqrt => (interval as f32).sqrt(),
            StageLr::Linear => interval as f32,
        }
    }
}

/// The experiment's settings; every field is required.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TempoSpec {
    pub adam_beta1: f32,
    pub adam_beta2: f32,
    pub adam_eps: f32,
    pub weight_decay: f32,
    pub stage_lr: StageLr,
    /// Clip each stage's window gradient to this norm (per stage, see the module docs).
    pub clip: Option<f32>,
}

impl TempoSpec {
    fn adam(&self) -> crate::Adam {
        crate::Adam { beta1: self.adam_beta1, beta2: self.adam_beta2, eps: self.adam_eps }
    }
}

/// One stage's experiment state: the version rule, its parameters' f32 masters and moments, and the old weight
/// versions its in-flight micro-batches still need.
struct TempoStageState {
    rule: TempoStage,
    params: Vec<String>,
    /// `(master, m, v)` per parameter, in `params` order.
    adam: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>,
    stash: BTreeMap<u64, Vec<Vec<f32>>>,
}

pub use crate::pipesched::{TempoSegmentReport, TempoStageReport};

/// The PipeTempo arm's state beside a [`Pipeline`] ([module docs](self)).
pub struct TempoTrainer {
    spec: TempoSpec,
    stages: Vec<TempoStageState>,
    /// The pipeline's layer ranges, which a checkpoint must match.
    layout: Vec<(usize, usize)>,
}

fn write_stage<M: Shardable>(stage: &M, params: &[String], weights: &[Vec<f32>]) {
    for (n, w) in params.iter().zip(weights) {
        stage.write_weight(n, w);
    }
}

impl TempoTrainer {
    /// The arm over `pipe`'s stages as they stand (their weights become the masters, moments zero, every window
    /// empty). Refused by name: a tensor several stages hold.
    pub fn new<M: Shardable>(pipe: &Pipeline<M>, spec: TempoSpec) -> Result<TempoTrainer, String> {
        let n = pipe.n_stages();
        let mut seen: BTreeMap<String, usize> = BTreeMap::new();
        let mut stages = Vec::with_capacity(n);
        for i in 0..n {
            let stage = pipe.stage(i);
            let params = stage.param_names();
            for p in &params {
                if let Some(first) = seen.insert(p.clone(), i) {
                    return Err(format!("PipeTempo updates each stage on its own window, and {p} is held by stages {first} and {i} (a tied tensor): untie it or train it synchronously"));
                }
            }
            let adam = params
                .iter()
                .map(|p| {
                    let w = stage.read_weight(p);
                    let z = vec![0.0; w.len()];
                    (w, z.clone(), z)
                })
                .collect();
            stage.zero_grads();
            stages.push(TempoStageState { rule: TempoStage::new(i, n, 0, 0), params, adam, stash: BTreeMap::new() });
        }
        Ok(TempoTrainer { spec, stages, layout: pipe.shards().iter().map(|s| (s.start, s.end)).collect() })
    }

    /// Run `microbatches` through the stages as one drained segment at base rate `lr` ([module docs](self)).
    ///
    /// # Panics
    /// When `pipe` is not the pipeline this trainer was built over (another number of stages).
    pub fn segment<M: Shardable>(&mut self, pipe: &mut Pipeline<M>, microbatches: &[crate::Batch], lr: f32) -> TempoSegmentReport {
        let s_count = pipe.n_stages();
        assert_eq!(s_count, self.stages.len(), "a PipeTempo trainer runs the pipeline it was built over");
        let m = microbatches.len();
        let ops = stage_ops(PipelineSchedule::OneFOneB, s_count, m);
        let order = crate::pipesched::simulate(&ops, &vec![1.0; s_count], &vec![1.0; s_count]).expect("1F1B always proceeds").ops;
        let adam = self.spec.adam();
        let mut reports: Vec<TempoStageReport> = self
            .stages
            .iter()
            .map(|st| TempoStageReport { interval: st.rule.interval, version: st.rule.version, updates: 0, forwards: 0, recomputes: 0, backwards: 0, stale_backwards: 0, max_staleness: 0, mean_staleness: 0.0, max_versions: 1, useful_seconds: 0.0, overhead_seconds: 0.0 })
            .collect();
        let (mut forward_seconds, mut backward_seconds) = (vec![0.0f64; s_count], vec![0.0f64; s_count]);
        // Residuals in flight between stages, and each stage's stored inputs for its recomputed forwards.
        let mut out_res: BTreeMap<(usize, usize), Vec<f32>> = BTreeMap::new();
        let mut in_dres: BTreeMap<(usize, usize), Vec<f32>> = BTreeMap::new();
        let mut inputs: BTreeMap<(usize, usize), Vec<f32>> = BTreeMap::new();
        let mut previous: Vec<Option<StageOp>> = vec![None; s_count];
        let mut loss = 0.0f32;
        for timed in order {
            let (i, op) = (timed.stage, timed.op);
            let stage = pipe.stage(i);
            let head = i + 1 == s_count;
            let state = &mut self.stages[i];
            match op {
                StageOp::Forward(mb) => {
                    let clock = Instant::now();
                    state.rule.forward(mb);
                    stage.set_batch(clone(&microbatches[mb]));
                    if i > 0 {
                        let input = out_res.remove(&(i - 1, mb)).expect("the previous stage's forward ran first");
                        stage.write_in_res(&input);
                        inputs.insert((i, mb), input);
                    }
                    let l = stage.run_forward_stage();
                    if head {
                        loss += l.expect("the head stage returns a loss");
                    } else {
                        out_res.insert((i, mb), stage.read_out_res());
                    }
                    let seconds = clock.elapsed().as_secs_f64();
                    forward_seconds[i] += seconds;
                    reports[i].useful_seconds += seconds;
                    reports[i].forwards += 1;
                }
                StageOp::Backward(mb) => {
                    let current = state.rule.version;
                    let done = state.rule.backward(mb);
                    let clock = Instant::now();
                    let stale = done.version != current;
                    if stale {
                        write_stage(stage, &state.params, &state.stash[&done.version]);
                        reports[i].stale_backwards += 1;
                    }
                    let input = inputs.remove(&(i, mb));
                    if stale || previous[i] != Some(StageOp::Forward(mb)) {
                        stage.set_batch(clone(&microbatches[mb]));
                        if let Some(input) = &input {
                            stage.write_in_res(input);
                        }
                        stage.run_forward_stage();
                        reports[i].recomputes += 1;
                    }
                    let overhead = clock.elapsed().as_secs_f64();
                    let clock = Instant::now();
                    if !head {
                        stage.write_out_dres(&in_dres.remove(&(i + 1, mb)).expect("the next stage's backward ran first"));
                    }
                    stage.run_backward_stage();
                    if i > 0 {
                        in_dres.insert((i, mb), stage.read_in_dres());
                    } else {
                        stage.poll_wait();
                    }
                    let useful = clock.elapsed().as_secs_f64();
                    let clock = Instant::now();
                    if stale {
                        let current: Vec<Vec<f32>> = state.adam.iter().map(|(w, _, _)| w.clone()).collect();
                        write_stage(stage, &state.params, &current);
                    }
                    if done.update {
                        if done.stashed.contains(&current) {
                            // A micro-batch in flight read the version this update replaces: keep it.
                            state.stash.insert(current, state.adam.iter().map(|(w, _, _)| w.clone()).collect());
                        }
                        let grads: Vec<Vec<f32>> = state.params.iter().map(|p| stage.read_grad(p)).collect();
                        let sum_sq = if self.spec.clip.is_some() { grads.iter().flatten().map(|&g| f64::from(g) * f64::from(g)).sum() } else { 0.0 };
                        let scale = optim::grad_multiplier(sum_sq, self.spec.clip, 1.0 / state.rule.interval as f32);
                        let rate = lr * self.spec.stage_lr.scale(state.rule.interval);
                        let t = u32::try_from(state.rule.version).expect("a stage's update count fits u32");
                        for ((w, mo, v), g) in state.adam.iter_mut().zip(&grads) {
                            adam.update_slice(t, rate, self.spec.weight_decay, scale, w, mo, v, g);
                        }
                        let current: Vec<Vec<f32>> = state.adam.iter().map(|(w, _, _)| w.clone()).collect();
                        write_stage(stage, &state.params, &current);
                        stage.zero_grads();
                        reports[i].updates += 1;
                    }
                    state.stash.retain(|v, _| done.stashed.contains(v));
                    let overhead = overhead + clock.elapsed().as_secs_f64();
                    backward_seconds[i] += useful + overhead;
                    reports[i].useful_seconds += useful;
                    reports[i].overhead_seconds += overhead;
                    reports[i].backwards += 1;
                    reports[i].max_staleness = reports[i].max_staleness.max(done.staleness);
                    reports[i].mean_staleness += done.staleness as f64;
                }
            }
            previous[i] = Some(op);
        }
        for (report, state) in reports.iter_mut().zip(&self.stages) {
            debug_assert!(state.rule.drained(), "a segment ends with every micro-batch's backward run");
            report.version = state.rule.version;
            report.max_versions = state.rule.max_versions;
            if report.backwards > 0 {
                report.mean_staleness /= report.backwards as f64;
            }
        }
        let mean = |seconds: &[f64], n: usize| seconds.iter().map(|s| if n == 0 { 0.0 } else { s / n as f64 }).collect::<Vec<f64>>();
        let modelled = crate::pipesched::simulate(&ops, &mean(&forward_seconds, m), &mean(&backward_seconds, m)).expect("1F1B always proceeds");
        TempoSegmentReport { microbatches: m, loss: if m == 0 { 0.0 } else { loss / m as f32 }, stages: reports, modelled }
    }

    /// Write the arm's state at a segment boundary to `path`: every stage's version, window position, masters,
    /// moments and partial window gradient, under the pipeline's layer layout and the spec, in one file written
    /// atomically, so no stage's state is from another moment than the others'.
    pub fn save<M: Shardable>(&self, pipe: &Pipeline<M>, path: &Path) -> std::io::Result<()> {
        self.save_with(pipe, path, &serde_json::Value::Null)
    }

    /// [`Self::save`] with `run`, what the driver of the run records beside the arm's state (its identity and position),
    /// in the same file: [`Self::load_with`] answers it back.
    pub fn save_with<M: Shardable>(&self, pipe: &Pipeline<M>, path: &Path, run: &serde_json::Value) -> std::io::Result<()> {
        let mut tensors = Vec::new();
        let mut stages = Vec::new();
        for (i, state) in self.stages.iter().enumerate() {
            if !state.rule.drained() {
                return Err(std::io::Error::other(format!("stage {i} has micro-batches in flight: PipeTempo saves only at a segment boundary")));
            }
            for (p, (w, mo, v)) in state.params.iter().zip(&state.adam) {
                let g = pipe.stage(i).read_grad(p);
                for (kind, data) in [("w", w.clone()), ("m", mo.clone()), ("v", v.clone()), ("g", g)] {
                    tensors.push((format!("{i}:{kind}:{p}"), vec![data.len() as u64], data));
                }
            }
            stages.push(serde_json::json!({ "version": state.rule.version, "backwards": state.rule.backwards }));
        }
        let header = serde_json::json!({ "format": TEMPO_FORMAT, "spec": self.spec, "layout": self.layout, "stages": stages, "run": run });
        let p = path.to_str().ok_or_else(|| std::io::Error::other(format!("{}: not a UTF-8 path", path.display())))?;
        checkpoint::st::save_safetensors(p, &tensors, &header, None)
    }

    /// The arm resumed from `path` over `pipe` (built with the same layer layout): every stage's weights, moments,
    /// version, window position and partial window gradient restored. A file of another format, spec or layout is
    /// refused.
    pub fn load<M: Shardable>(pipe: &Pipeline<M>, spec: TempoSpec, path: &Path) -> std::io::Result<TempoTrainer> {
        Self::load_with(pipe, spec, path).map(|(trainer, _)| trainer)
    }

    /// [`Self::load`], and the `run` record [`Self::save_with`] wrote beside the state (`null` when none was).
    pub fn load_with<M: Shardable>(pipe: &Pipeline<M>, spec: TempoSpec, path: &Path) -> std::io::Result<(TempoTrainer, serde_json::Value)> {
        let invalid = |why: String| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{}: {why}", path.display()));
        let p = path.to_str().ok_or_else(|| invalid("not a UTF-8 path".into()))?;
        let mut st = checkpoint::st::load_safetensors(p)?;
        let header = st.config().clone();
        if header["format"] != TEMPO_FORMAT {
            return Err(invalid(format!("not a {TEMPO_FORMAT} file")));
        }
        let saved: Option<TempoSpec> = serde_json::from_value(header["spec"].clone()).ok();
        if saved != Some(spec) {
            return Err(invalid("saved by a run with other PipeTempo settings".into()));
        }
        let mut trainer = TempoTrainer::new(pipe, spec).map_err(std::io::Error::other)?;
        if header["layout"] != serde_json::to_value(&trainer.layout).map_err(std::io::Error::other)? {
            return Err(invalid("saved over another stage layout".into()));
        }
        let n = trainer.stages.len();
        for (i, state) in trainer.stages.iter_mut().enumerate() {
            let saved = &header["stages"][i];
            let (Some(version), Some(backwards)) = (saved["version"].as_u64(), saved["backwards"].as_u64()) else {
                return Err(invalid(format!("no position for stage {i}")));
            };
            state.rule = TempoStage::new(i, n, version, backwards);
            let stage = pipe.stage(i);
            for (param, slot) in state.params.iter().zip(state.adam.iter_mut()) {
                let mut take = |kind: &str| st.tensors.remove(&format!("{i}:{kind}:{param}")).ok_or_else(|| invalid(format!("no {kind} for {param} of stage {i}")));
                let (w, mo, v, g) = (take("w")?, take("m")?, take("v")?, take("g")?);
                if w.len() != slot.0.len() {
                    return Err(invalid(format!("{param} holds {} values, the stage's has {}", w.len(), slot.0.len())));
                }
                stage.write_weight(param, &w);
                stage.write_grad(param, &g).map_err(std::io::Error::other)?;
                *slot = (w, mo, v);
            }
        }
        Ok((trainer, header["run"].clone()))
    }
}

/// A model cut into pipeline stages, as the arm runs over it ([`crate::Model::tempo_pipeline`]): the arm's
/// operations over the model's own pipeline.
pub trait TempoPipeline {
    /// [`TempoTrainer::new`] over the pipeline.
    fn tempo_start(&self, spec: TempoSpec) -> Result<TempoTrainer, String>;
    /// [`TempoTrainer::load_with`] over the pipeline.
    fn tempo_resume(&self, spec: TempoSpec, path: &Path) -> std::io::Result<(TempoTrainer, serde_json::Value)>;
    /// [`TempoTrainer::segment`] over the pipeline.
    fn tempo_segment(&self, trainer: &mut TempoTrainer, microbatches: &[crate::Batch], lr: f32) -> TempoSegmentReport;
    /// [`TempoTrainer::save_with`] over the pipeline.
    fn tempo_save(&self, trainer: &TempoTrainer, path: &Path, run: &serde_json::Value) -> std::io::Result<()>;
    /// The pipeline's stage count.
    fn tempo_stages(&self) -> usize;
}

/// The format of the run record a [`TempoFit`] keeps beside the arm's state.
const TEMPO_RUN_FORMAT: &str = "brain-pipetempo-run-v1";

/// The PipeTempo arm as a training run's driver ([module docs](self#as-a-runs-driver)): a [`crate::finetune::ModelFit`]
/// over the prepared causal-LM dataset in `dir`.
pub struct TempoFit<'a, 'c> {
    /// The prepared dataset directory.
    pub dir: &'a Path,
    pub opts: &'a crate::FitOpts,
    pub spec: TempoSpec,
    /// Where the trained model is written when the run completes.
    pub out: Option<&'a Path>,
    /// The progress callback ([`crate::FitControl::on_step`], one report per segment; `false` stops the run at that
    /// segment boundary, its state saved), the state path and cadence ([`crate::FitControl::state`],
    /// [`crate::FitControl::state_every`], counted in segments) and the identity a saved state must agree with. Consumed
    /// by the one run this value performs.
    pub control: Option<crate::FitControl<'c>>,
}

/// Refuse, naming it, every setting of `opts` the arm does not run: a selected optimizer or schedule, objective terms,
/// a mixture, sharding, a precision other than fp32, evaluations, a budget, run control, a utility probe, initial
/// moments, head skipping, loop forcing and an exit-entropy weight. What a caller checks before anything is read; the
/// driver checks it again.
pub fn refuse_unrun(opts: &crate::FitOpts) -> Result<(), String> {
    let checks: [(bool, &str); 15] = [
        (opts.optimizer.is_some(), "a selected optimizer (each stage steps its own AdamW)"),
        (opts.schedule.is_some(), "a selected schedule (the arm runs the warmup-cosine rate per segment)"),
        (!opts.objectives.terms.is_empty(), "an auxiliary objective term"),
        (opts.mixture.is_some(), "a domain mixture"),
        (!opts.sharding.is_replicated(), "a sharded data-parallel group"),
        (!opts.precision.is_default(), "a training precision other than fp32"),
        (opts.eval_interval > 0, "a held-out evaluation"),
        (opts.budget != crate::runctl::Budget::default(), "a budget"),
        (opts.control.is_some(), "run control"),
        (opts.utility.is_some(), "a utility probe"),
        (opts.probes.is_some(), "mechanistic probes"),
        (opts.initial_moments.is_some(), "initial moments"),
        (opts.head_skipping, "head skipping"),
        (opts.loop_passes.is_some(), "loop forcing"),
        (opts.exit_entropy != 0.0, "an exit-entropy weight"),
    ];
    match checks.iter().find(|(asked, _)| *asked) {
        Some((_, what)) => Err(format!("PipeTempo (experimental): {what} is not run by this arm; train it with the synchronous schedule")),
        None => Ok(()),
    }
}

impl TempoFit<'_, '_> {
    /// Refuse every setting the arm does not run, naming it ([`refuse_unrun`], and a data-parallel group, a reshard or
    /// a publication of the run's control).
    fn refuse_unrun(opts: &crate::FitOpts, control: &crate::FitControl<'_>) -> std::io::Result<()> {
        let unsupported = |why: String| std::io::Error::new(std::io::ErrorKind::Unsupported, why);
        refuse_unrun(opts).map_err(unsupported)?;
        if control.grad_sync.is_some() || control.reshard.is_some() || control.publish.is_some() {
            return Err(unsupported("PipeTempo (experimental): a data-parallel group, a reshard or a publication of versions is not run by this arm; train it with the synchronous schedule".to_string()));
        }
        Ok(())
    }

    /// The run record saved beside the arm's state after `segments` segments: what a continuation must agree with.
    fn run_record(opts: &crate::FitOpts, spec: TempoSpec, identity: &serde_json::Value, segments: u32) -> serde_json::Value {
        serde_json::json!({"format": TEMPO_RUN_FORMAT, "identity": identity, "fingerprint": crate::train::schedule_fingerprint(opts), "spec": spec, "segments": segments})
    }
}

impl crate::finetune::ModelFit for TempoFit<'_, '_> {
    fn fit<M: crate::Model>(&mut self, mut model: M) -> std::io::Result<(crate::FitReport, M)> {
        use crate::Objective;
        let mut control = self.control.take().ok_or_else(|| std::io::Error::other("a TempoFit trains one model"))?;
        let (opts, spec) = (self.opts, self.spec);
        opts.validate().map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
        Self::refuse_unrun(opts, &control)?;
        let pipe = model.tempo_pipeline().ok_or_else(|| std::io::Error::new(std::io::ErrorKind::Unsupported, format!("PipeTempo (experimental): {} is not cut into pipeline stages; ask for two or more stages", std::any::type_name::<M>())))?;
        if pipe.tempo_stages() < 2 {
            return Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "PipeTempo (experimental): the model runs as one stage; ask for two or more stages"));
        }
        let (train, val, bcfg, _vocab, itos) = crate::load_dataset_with_itos(self.dir, opts)?;
        if train.example_count().is_none() {
            return Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "PipeTempo (experimental): the run draws document windows; a plain token stream is not run by this arm"));
        }
        let mut source = crate::train::CausalLm::new(train, val, bcfg, itos);
        <crate::train::CausalLm as Objective<M>>::prepare(&mut source, &mut model).map_err(std::io::Error::from)?;
        <crate::train::CausalLm as Objective<M>>::check_data(&mut source, &model)?;
        let pipe = model.tempo_pipeline().expect("checked above");
        let identity = control.identity.clone();
        let (mut trainer, done) = match control.state.filter(|p| p.exists()) {
            Some(path) => {
                let (trainer, run) = pipe.tempo_resume(spec, path)?;
                let segments = run["segments"].as_u64().and_then(|n| u32::try_from(n).ok()).ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{}: no PipeTempo run record", path.display())))?;
                if run != Self::run_record(opts, spec, &identity, segments) {
                    return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{}: saved by another PipeTempo run (other settings, data or base); resuming it would not continue this run", path.display())));
                }
                (trainer, segments)
            }
            None => (pipe.tempo_start(spec).map_err(|e| std::io::Error::new(std::io::ErrorKind::Unsupported, e))?, 0),
        };
        let micro = opts.grad_accum.max(1);
        <crate::train::CausalLm as Objective<M>>::begin(&mut source, opts.seed, u64::from(done) * u64::from(micro) * u64::from(opts.batch_size));
        // A document-window stream is drawn by its epoch order; the generator is never consulted.
        let mut rng = data::rng::Rng::new(opts.seed ^ 0xA5A5_5A5A);
        let rates = crate::LrSchedule::from(opts);
        let clock = std::time::Instant::now();
        let mut ledger = crate::runctl::RunLedger { attempted: done, applied: done, counted_from: done, ..Default::default() };
        let (mut first_loss, mut last_loss, mut completed, mut interrupted) = (None, None, done, false);
        let state_path = control.state;
        let save = |trainer: &TempoTrainer, completed: u32| -> std::io::Result<()> {
            match state_path {
                Some(path) => pipe.tempo_save(trainer, path, &Self::run_record(opts, spec, &identity, completed)),
                None => Ok(()),
            }
        };
        for segment in done..opts.steps {
            let drawn: Vec<crate::train::Drawn> = (0..micro).map(|_| source.draw(&mut rng)).collect();
            let targets: Vec<Vec<u32>> = drawn.iter().map(|d| crate::train::targets_to_u32(&d.y)).collect();
            let batches: Vec<crate::Batch> = drawn.iter().zip(&targets).map(|(d, t)| crate::Batch::Lm { tokens: &d.x, targets: t }).collect();
            let lr = rates.at(segment);
            let report = pipe.tempo_segment(&mut trainer, &batches, lr);
            completed = segment + 1;
            let supervised = targets.iter().flatten().filter(|&&t| t != crate::IGNORE).count() as u64;
            let computed: u64 = drawn.iter().map(|d| d.x.len() as u64).sum();
            ledger.attempted = completed;
            ledger.applied = completed;
            ledger.forwarded_tokens += computed;
            ledger.loss_tokens += supervised;
            ledger.seconds = clock.elapsed().as_secs_f64();
            first_loss.get_or_insert(report.loss);
            last_loss = Some(report.loss);
            let work = crate::StepWork { useful_tokens: drawn.iter().map(|d| d.useful_tokens).sum(), computed_tokens: computed, supervised_positions: supervised, ..Default::default() };
            let step = crate::StepReport { step: completed, steps: opts.steps, loss: report.loss, lr, grad_norm: None, work, eval_loss: None, metrics: Vec::new(), time: Default::default(), exposure: None, terms: Vec::new(), optimizer: None, ledger: ledger.clone(), pipeline: None, tempo: Some(report) };
            let keep_going = control.on_step.as_mut().is_none_or(|f| f(&step));
            let due = control.state_every > 0 && completed % control.state_every == 0;
            if !keep_going {
                save(&trainer, completed)?;
                interrupted = true;
                break;
            }
            if due {
                save(&trainer, completed)?;
            }
        }
        if !interrupted {
            if let Some(out) = self.out {
                model.save(out.to_str().ok_or_else(|| std::io::Error::other(format!("{}: not a UTF-8 path", out.display())))?);
            }
        }
        let report = crate::FitReport {
            initial_loss: first_loss.unwrap_or(f32::NAN),
            final_loss: last_loss,
            steps_completed: completed,
            resumed_at: (done > 0).then_some(done),
            interrupted,
            evaluations: Vec::new(),
            kept_best: None,
            stopped_early: false,
            applied_steps: completed,
            exposure: None,
            ledger,
            utility: Vec::new(),
            probes: Vec::new(),
            emulated_gemm: None,
            optimizer_groups: None,
        };
        Ok((report, model))
    }
}

const TEMPO_FORMAT: &str = "brain-pipetempo-v1";

fn clone<'a>(b: &crate::Batch<'a>) -> crate::Batch<'a> {
    match b {
        crate::Batch::Lm { tokens, targets } => crate::Batch::Lm { tokens, targets },
        other => panic!("PipeTempo trains plain language-model micro-batches, not {:?}", std::mem::discriminant(other)),
    }
}
