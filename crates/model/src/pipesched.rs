// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for keeping every card of a pipeline-parallel training run busy for its
// clients. If your team needs expertise in pipeline schedules and their idle-time accounting then you can procure our
// services by sending an email to info@swedishembedded.com.

//! Pipeline schedules as data: which forward and backward each stage runs in which order, the timeline those orders
//! give under per-stage costs, and the stage-local version rule of the PipeTempo experiment.
//!
//! # Synchronous schedules
//!
//! A step of `m` micro-batches over `S` stages is one list of [`StageOp`]s per stage ([`stage_ops`]):
//! [`PipelineSchedule::GPipe`] runs every forward, then every backward in reverse; [`PipelineSchedule::OneFOneB`]
//! runs `S - 1 - i` warm-up forwards on stage `i`, then alternates a forward and a backward, then drains the
//! remaining backwards, so stage `i` holds at most `S - i` micro-batches in flight instead of `m`. Both end with every
//! gradient of the step accumulated and are flushed before the optimizer step, so they compute the same update up
//! to the order of the accumulation.
//!
//! [`simulate`] lays the lists out in time: a forward waits for the previous stage's forward of its micro-batch, a
//! backward for the next stage's backward of its micro-batch, and each stage runs one op at a time in its list's
//! order. Each stage's idle time is the makespan less its busy time; with equal costs `f` and `b` both schedules take
//! `(m + S - 1)(f + b)` and idle a fraction `(S - 1) / (m + S - 1)` of the stage-time (the bubble), which the tests
//! hold. A measured run feeds its measured per-op seconds to the same function.
//!
//! # PipeTempo (an experiment, not an equivalent schedule)
//!
//! "PipeTempo: Stagewise Accumulation for Asynchronous Pipeline-Parallel Training" (Maranjyan, Zmushko, Alistarh,
//! Cevher; arXiv:2612.17260, read 2026-12-23) keeps the 1F1B order but never flushes: stage `s` (1-based) of `S`
//! averages its gradients over its own window of `m_s = max(1, S - s)` backwards ([`tempo_interval`]) and updates
//! its own weights when a window completes, while other micro-batches are in flight. A forward reads the stage's
//! newest weights and its backward uses that same version (weight stashing); with `m_s >= S - s` a backward's weights
//! are at most one local update old and a stage keeps at most one old version besides its current one (the paper's
//! Proposition 1). [`TempoStage`] is that rule as a state machine: it says which version each forward reads, which
//! version each backward must use, when a window completes, and keeps the staleness and version counts the run
//! reports. The update it computes is not the synchronous one and is never claimed equal to it.

use std::collections::BTreeMap;

/// A synchronous micro-batch pipeline schedule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineSchedule {
    /// Every forward of the step, then every backward in reverse order.
    #[default]
    GPipe,
    /// Warm-up forwards, then one forward and one backward in turn, then the remaining backwards.
    OneFOneB,
}

impl PipelineSchedule {
    /// Parse `gpipe` or `1f1b`.
    pub fn parse(s: &str) -> Result<PipelineSchedule, String> {
        match s {
            "gpipe" => Ok(PipelineSchedule::GPipe),
            "1f1b" | "one_f_one_b" => Ok(PipelineSchedule::OneFOneB),
            other => Err(format!("pipeline schedule {other:?}: expected gpipe or 1f1b")),
        }
    }

    /// The schedule's name as [`Self::parse`] reads it.
    pub fn name(self) -> &'static str {
        match self {
            PipelineSchedule::GPipe => "gpipe",
            PipelineSchedule::OneFOneB => "1f1b",
        }
    }
}

/// One op of a stage: the forward or the backward of a micro-batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageOp {
    Forward(usize),
    Backward(usize),
}

/// Every stage's ops, in the order it runs them, for `microbatches` micro-batches over `stages` stages.
pub fn stage_ops(schedule: PipelineSchedule, stages: usize, microbatches: usize) -> Vec<Vec<StageOp>> {
    let m = microbatches;
    (0..stages)
        .map(|i| match schedule {
            PipelineSchedule::GPipe => (0..m).map(StageOp::Forward).chain((0..m).rev().map(StageOp::Backward)).collect(),
            PipelineSchedule::OneFOneB => {
                let warmup = (stages - 1 - i).min(m);
                let mut ops: Vec<StageOp> = (0..warmup).map(StageOp::Forward).collect();
                for k in 0..m - warmup {
                    ops.push(StageOp::Forward(warmup + k));
                    ops.push(StageOp::Backward(k));
                }
                ops.extend((m - warmup..m).map(StageOp::Backward));
                ops
            }
        })
        .collect()
}

/// When one op ran in a [`Timeline`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpTiming {
    pub stage: usize,
    pub op: StageOp,
    pub start: f64,
    pub end: f64,
}

/// The ops of a step laid out in time ([`simulate`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Timeline {
    /// Every op, ordered by start time (then stage): an order that respects every dependency.
    pub ops: Vec<OpTiming>,
    /// When the last op ends; the step starts at 0.
    pub makespan: f64,
    /// Each stage's summed op time.
    pub busy: Vec<f64>,
}

impl Timeline {
    /// Each stage's time not running an op within the step.
    pub fn idle(&self) -> Vec<f64> {
        self.busy.iter().map(|b| (self.makespan - b).max(0.0)).collect()
    }

    /// The idle share of the step's stage-time, `sum idle / (stages * makespan)`; 0 for an empty step.
    pub fn bubble_fraction(&self) -> f64 {
        let total = self.makespan * self.busy.len() as f64;
        if total <= 0.0 {
            0.0
        } else {
            self.idle().iter().sum::<f64>() / total
        }
    }
}

/// Lay `ops` (one list per stage) out in time, stage `i`'s forward taking `forward[i]` and its backward
/// `backward[i]`: each op starts when its stage is free and its inputs exist (the previous stage's forward of the
/// micro-batch; the next stage's backward of it and this stage's own forward). An order that can never run (a
/// backward before its forward, a cycle between stages) is an error naming the stuck ops.
pub fn simulate(ops: &[Vec<StageOp>], forward: &[f64], backward: &[f64]) -> Result<Timeline, String> {
    let stages = ops.len();
    if forward.len() != stages || backward.len() != stages {
        return Err(format!("{stages} stages, {} forward and {} backward costs", forward.len(), backward.len()));
    }
    let mut next = vec![0usize; stages];
    let mut free = vec![0.0f64; stages];
    let mut forward_end: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); stages];
    let mut backward_end: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); stages];
    let mut timed = Vec::with_capacity(ops.iter().map(Vec::len).sum());
    loop {
        let mut progressed = false;
        for i in 0..stages {
            while let Some(&op) = ops[i].get(next[i]) {
                let ready = match op {
                    StageOp::Forward(t) => if i == 0 { Some(0.0) } else { forward_end[i - 1].get(&t).copied() },
                    StageOp::Backward(t) => {
                        let own = forward_end[i].get(&t).copied();
                        let downstream = if i + 1 == stages { Some(0.0) } else { backward_end[i + 1].get(&t).copied() };
                        own.zip(downstream).map(|(a, b)| a.max(b))
                    }
                };
                let Some(ready) = ready else { break };
                let start = free[i].max(ready);
                let (end, done) = match op {
                    StageOp::Forward(t) => (start + forward[i], (&mut forward_end[i], t)),
                    StageOp::Backward(t) => (start + backward[i], (&mut backward_end[i], t)),
                };
                if done.0.insert(done.1, end).is_some() {
                    return Err(format!("stage {i} runs {op:?} twice"));
                }
                free[i] = end;
                timed.push(OpTiming { stage: i, op, start, end });
                next[i] += 1;
                progressed = true;
            }
        }
        if next.iter().zip(ops).all(|(n, o)| *n == o.len()) {
            break;
        }
        if !progressed {
            let stuck: Vec<String> = (0..stages).filter_map(|i| ops[i].get(next[i]).map(|op| format!("stage {i} {op:?}"))).collect();
            return Err(format!("the schedule cannot proceed: {}", stuck.join(", ")));
        }
    }
    timed.sort_by(|a, b| a.start.total_cmp(&b.start).then(a.stage.cmp(&b.stage)));
    let makespan = timed.iter().map(|o| o.end).fold(0.0, f64::max);
    let busy = (0..stages).map(|i| timed.iter().filter(|o| o.stage == i).map(|o| o.end - o.start).sum()).collect();
    Ok(Timeline { ops: timed, makespan, busy })
}

/// PipeTempo's accumulation window of stage `stage` (0-based) of `stages`: `max(1, S - s)` backwards with `s` the
/// 1-based stage, the shortest window that keeps a backward's weights at most one local update old.
pub fn tempo_interval(stage: usize, stages: usize) -> usize {
    (stages - 1 - stage).max(1)
}

/// What a backward of a [`TempoStage`] does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TempoBackward {
    /// The weight version the micro-batch's forward read, which its backward must use.
    pub version: u64,
    /// Local updates between that forward and this backward.
    pub staleness: u64,
    /// This backward completes a window: the stage updates now (its version becomes `version + 1` of the current).
    pub update: bool,
    /// Versions older than the current one that a micro-batch still in flight needs after this backward (and after
    /// its update, when `update`): the copies the stage must keep.
    pub stashed: Vec<u64>,
}

/// One stage's PipeTempo bookkeeping: its window, its weight version and the versions its in-flight micro-batches
/// read, and the staleness and version counts a run reports. Persisted at a drained boundary (no micro-batch in
/// flight) as `(version, backwards)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TempoStage {
    pub interval: u64,
    /// Local updates applied: the current weights' version.
    pub version: u64,
    /// Backwards run, over every segment: the window position is `backwards % interval`.
    pub backwards: u64,
    in_flight: BTreeMap<usize, u64>,
    /// The largest staleness any backward saw.
    pub max_staleness: u64,
    /// Summed staleness over every backward (its mean is this over `backwards`).
    pub staleness_sum: u64,
    /// The most weight versions (current included) held at once.
    pub max_versions: usize,
}

impl TempoStage {
    /// Stage `stage` of `stages`, `version` updates and `backwards` backwards into its run.
    pub fn new(stage: usize, stages: usize, version: u64, backwards: u64) -> TempoStage {
        TempoStage { interval: tempo_interval(stage, stages) as u64, version, backwards, in_flight: BTreeMap::new(), max_staleness: 0, staleness_sum: 0, max_versions: 1 }
    }

    /// The forward of micro-batch `mb` reads the current version, which its backward will use; returned.
    pub fn forward(&mut self, mb: usize) -> u64 {
        self.in_flight.insert(mb, self.version);
        self.max_versions = self.max_versions.max(self.versions_held());
        self.version
    }

    fn versions_held(&self) -> usize {
        let mut versions: Vec<u64> = self.in_flight.values().copied().chain(std::iter::once(self.version)).collect();
        versions.sort_unstable();
        versions.dedup();
        versions.len()
    }

    /// The backward of micro-batch `mb`, after its forward.
    ///
    /// # Panics
    /// When `mb` has no forward in flight: the executor ran an order no schedule allows.
    pub fn backward(&mut self, mb: usize) -> TempoBackward {
        let version = self.in_flight.remove(&mb).unwrap_or_else(|| panic!("micro-batch {mb}'s backward ran before its forward"));
        let staleness = self.version - version;
        self.max_staleness = self.max_staleness.max(staleness);
        self.staleness_sum += staleness;
        self.backwards += 1;
        let update = self.backwards.is_multiple_of(self.interval);
        if update {
            self.version += 1;
        }
        self.max_versions = self.max_versions.max(self.versions_held());
        let mut stashed: Vec<u64> = self.in_flight.values().copied().filter(|&v| v != self.version).collect();
        stashed.sort_unstable();
        stashed.dedup();
        TempoBackward { version, staleness, update, stashed }
    }

    /// Whether a micro-batch is in flight: a stage persists only when none is.
    pub fn drained(&self) -> bool {
        self.in_flight.is_empty()
    }
}

/// One stage's share of a pipelined step ([`PipelineStepReport`]).
#[derive(Clone, Debug, PartialEq)]
pub struct StageStepReport {
    /// The stage's layers, `[start, end)`.
    pub layers: (usize, usize),
    /// Seconds the stage spent running its ops (uploading a micro-batch, its forward, its recomputed forward and its
    /// backward, and the read that hands the result on), measured on the host around each op.
    pub busy_seconds: f64,
    /// The step's wall time less the busy time: waiting for a neighbour, or for the step to end.
    pub idle_seconds: f64,
    pub forwards: u32,
    /// Forwards run again before a backward (activations are rematerialised, not kept).
    pub recomputes: u32,
    pub backwards: u32,
    /// Seconds of the forwards, and of each backward with its recomputed forward: the per-op costs the modelled
    /// timeline ([`PipelineStepReport::modelled`]) takes.
    pub forward_seconds: f64,
    pub backward_seconds: f64,
}

/// What one pipelined step of micro-batches measured: its schedule, its wall time and each stage's busy and idle
/// time.
#[derive(Clone, Debug, PartialEq)]
pub struct PipelineStepReport {
    pub schedule: PipelineSchedule,
    pub microbatches: usize,
    pub wall_seconds: f64,
    pub stages: Vec<StageStepReport>,
}

impl PipelineStepReport {
    /// The measured idle share of the step's stage-time.
    pub fn bubble_fraction(&self) -> f64 {
        let total = self.wall_seconds * self.stages.len() as f64;
        if total <= 0.0 {
            0.0
        } else {
            self.stages.iter().map(|s| s.idle_seconds).sum::<f64>() / total
        }
    }

    /// The report as a step's frame states it: the schedule, the micro-batches, the wall time, the measured bubble and
    /// each stage's layers, busy and idle seconds and op counts.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "schedule": self.schedule.name(),
            "microbatches": self.microbatches,
            "wall_s": self.wall_seconds,
            "bubble_fraction": self.bubble_fraction(),
            "stages": self.stages.iter().map(|s| serde_json::json!({
                "layers": [s.layers.0, s.layers.1], "busy_s": s.busy_seconds, "idle_s": s.idle_seconds,
                "forwards": s.forwards, "recomputes": s.recomputes, "backwards": s.backwards,
            })).collect::<Vec<_>>(),
        })
    }

    /// The schedule's timeline under the step's measured mean op costs ([`simulate`]): the idle time
    /// the schedule itself causes, without the host's own scheduling noise.
    pub fn modelled(&self) -> Result<Timeline, String> {
        let mean = |seconds: f64, n: u32| if n == 0 { 0.0 } else { seconds / f64::from(n) };
        let forward: Vec<f64> = self.stages.iter().map(|s| mean(s.forward_seconds, s.forwards)).collect();
        let backward: Vec<f64> = self.stages.iter().map(|s| mean(s.backward_seconds, s.backwards)).collect();
        simulate(&stage_ops(self.schedule, self.stages.len(), self.microbatches), &forward, &backward)
    }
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
    pub modelled: Timeline,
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

impl TempoSegmentReport {
    /// The segment as a progress frame states it: always named `pipetempo` and `experimental`, its micro-batches, mean
    /// loss and useful fraction, the modelled makespan, and per stage its window, version, updates, op counts,
    /// staleness and seconds.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "arm": "pipetempo",
            "experimental": true,
            "microbatches": self.microbatches,
            "loss": self.loss,
            "useful_fraction": self.useful_fraction(),
            "modelled_makespan_s": self.modelled.makespan,
            "stages": self.stages.iter().map(|s| serde_json::json!({
                "interval": s.interval, "version": s.version, "updates": s.updates, "forwards": s.forwards,
                "recomputes": s.recomputes, "backwards": s.backwards, "stale_backwards": s.stale_backwards,
                "max_staleness": s.max_staleness, "mean_staleness": s.mean_staleness, "max_versions": s.max_versions,
                "useful_s": s.useful_seconds, "overhead_s": s.overhead_seconds,
            })).collect::<Vec<_>>(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_schedules_run_every_op_once_and_1f1b_bounds_what_is_in_flight() {
        for schedule in [PipelineSchedule::GPipe, PipelineSchedule::OneFOneB] {
            for (stages, m) in [(1, 3), (2, 5), (4, 8), (4, 2)] {
                let ops = stage_ops(schedule, stages, m);
                for (i, list) in ops.iter().enumerate() {
                    let mut forwards: Vec<usize> = list.iter().filter_map(|op| if let StageOp::Forward(t) = op { Some(*t) } else { None }).collect();
                    let mut backwards: Vec<usize> = list.iter().filter_map(|op| if let StageOp::Backward(t) = op { Some(*t) } else { None }).collect();
                    forwards.sort_unstable();
                    backwards.sort_unstable();
                    assert_eq!(forwards, (0..m).collect::<Vec<_>>(), "{schedule:?} {stages}x{m} stage {i}");
                    assert_eq!(backwards, forwards);
                    let mut in_flight = 0usize;
                    let mut most = 0usize;
                    for op in list {
                        in_flight = match op {
                            StageOp::Forward(_) => in_flight + 1,
                            StageOp::Backward(_) => in_flight - 1,
                        };
                        most = most.max(in_flight);
                    }
                    let bound = if schedule == PipelineSchedule::OneFOneB { (stages - i).min(m) } else { m };
                    assert_eq!(most, bound, "{schedule:?} {stages}x{m} stage {i} holds {most} micro-batches at once");
                }
            }
        }
    }

    /// With equal op costs both synchronous schedules take `(m + S - 1)(f + b)` and idle `(S - 1) / (m + S - 1)`.
    #[test]
    fn equal_costs_give_the_textbook_makespan_and_bubble() {
        let (f, b) = (1.0, 2.0);
        for schedule in [PipelineSchedule::GPipe, PipelineSchedule::OneFOneB] {
            for (stages, m) in [(1usize, 4usize), (2, 4), (4, 8), (3, 1)] {
                let timeline = simulate(&stage_ops(schedule, stages, m), &vec![f; stages], &vec![b; stages]).unwrap();
                let want = (m + stages - 1) as f64 * (f + b);
                assert!((timeline.makespan - want).abs() < 1e-9, "{schedule:?} {stages}x{m}: makespan {} want {want}", timeline.makespan);
                let bubble = (stages - 1) as f64 / (m + stages - 1) as f64;
                assert!((timeline.bubble_fraction() - bubble).abs() < 1e-9, "{schedule:?} {stages}x{m}: bubble {}", timeline.bubble_fraction());
                for (busy, idle) in timeline.busy.iter().zip(timeline.idle()) {
                    assert!((busy + idle - timeline.makespan).abs() < 1e-9);
                    assert!((busy - m as f64 * (f + b)).abs() < 1e-9);
                }
            }
        }
        // A backward listed before its forward never runs.
        let err = simulate(&[vec![StageOp::Backward(0), StageOp::Forward(0)]], &[1.0], &[1.0]).unwrap_err();
        assert!(err.contains("cannot proceed"), "{err}");
    }

    /// The paper's Proposition 1 with its window: over a long ordered-1F1B stream, every stage's backward uses
    /// weights at most one local update old and the stage holds at most two versions (the last stage one); the
    /// version each forward reads is the paper's Eq. 1, `floor(max(t - delta_s, 0) / m_s)`.
    #[test]
    fn tempo_windows_bound_staleness_by_one_update_and_versions_by_two() {
        for stages in [1usize, 2, 3, 4, 8] {
            let m = 64;
            let ops = stage_ops(PipelineSchedule::OneFOneB, stages, m);
            for (i, list) in ops.iter().enumerate() {
                let delta = stages - 1 - i;
                let mut stage = TempoStage::new(i, stages, 0, 0);
                for op in list {
                    match *op {
                        StageOp::Forward(t) => {
                            let read = stage.forward(t);
                            assert_eq!(read, (t.saturating_sub(delta) / tempo_interval(i, stages)) as u64, "S={stages} stage {i} micro-batch {t}");
                        }
                        StageOp::Backward(t) => {
                            let done = stage.backward(t);
                            assert!(done.stashed.len() <= 1, "S={stages} stage {i} keeps {:?}", done.stashed);
                        }
                    }
                }
                assert!(stage.drained());
                assert!(stage.max_staleness <= 1, "S={stages} stage {i}: staleness {}", stage.max_staleness);
                let versions = if i + 1 == stages { 1 } else { 2 };
                assert!(stage.max_versions <= versions, "S={stages} stage {i}: {} versions", stage.max_versions);
                assert_eq!(stage.version, m as u64 / stage.interval);
            }
        }
    }
}
