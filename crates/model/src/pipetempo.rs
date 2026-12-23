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

/// What one stage did in a segment.
#[derive(Clone, Debug, PartialEq)]
pub struct TempoStageReport {
    pub interval: u64,
    /// Local updates over the whole run, and in this segment.
    pub version: u64,
    pub updates: u64,
    pub forwards: u64,
    pub recomputes: u64,
    pub backwards: u64,
    /// Backwards that ran against a stashed (older) version.
    pub stale_backwards: u64,
    /// The largest and the mean staleness of this segment's backwards, in local updates.
    pub max_staleness: u64,
    pub mean_staleness: f64,
    /// The most weight versions the stage held at once.
    pub max_versions: usize,
    /// Seconds of forwards and backwards (useful work), and of recomputed forwards, weight swaps and updates.
    pub useful_seconds: f64,
    pub overhead_seconds: f64,
}

/// What a segment did: its mean loss, each stage's report, and the modelled concurrent timeline.
#[derive(Clone, Debug, PartialEq)]
pub struct TempoSegmentReport {
    pub microbatches: usize,
    /// The mean of the micro-batches' losses, each computed by its forward with the weights it read.
    pub loss: f32,
    pub stages: Vec<TempoStageReport>,
    /// The stages running concurrently under their measured mean op costs: makespan, busy and idle per stage.
    pub modelled: crate::pipesched::Timeline,
}

impl TempoSegmentReport {
    /// The share of the modelled stage-time spent on useful work (forwards and backwards), rather than on
    /// recomputation, weight swaps, updates or idling.
    pub fn useful_fraction(&self) -> f64 {
        let total = self.modelled.makespan * self.stages.len() as f64;
        if total <= 0.0 {
            0.0
        } else {
            self.stages.iter().map(|s| s.useful_seconds).sum::<f64>() / total
        }
    }
}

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
        let header = serde_json::json!({ "format": TEMPO_FORMAT, "spec": self.spec, "layout": self.layout, "stages": stages });
        let p = path.to_str().ok_or_else(|| std::io::Error::other(format!("{}: not a UTF-8 path", path.display())))?;
        checkpoint::st::save_safetensors(p, &tensors, &header, None)
    }

    /// The arm resumed from `path` over `pipe` (built with the same layer layout): every stage's weights, moments,
    /// version, window position and partial window gradient restored. A file of another format, spec or layout is
    /// refused.
    pub fn load<M: Shardable>(pipe: &Pipeline<M>, spec: TempoSpec, path: &Path) -> std::io::Result<TempoTrainer> {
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
        Ok(trainer)
    }
}

const TEMPO_FORMAT: &str = "brain-pipetempo-v1";

fn clone<'a>(b: &crate::Batch<'a>) -> crate::Batch<'a> {
    match b {
        crate::Batch::Lm { tokens, targets } => crate::Batch::Lm { tokens, targets },
        other => panic!("PipeTempo trains plain language-model micro-batches, not {:?}", std::mem::discriminant(other)),
    }
}
