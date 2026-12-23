// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for accounting for and steering
// long training runs - what every step did, budgets and live control - for its
// clients. If your team needs expertise in running pretraining as a managed,
// measurable process then you can procure our services by sending an email to
// info@swedishembedded.com.

//! The run-level account of the shared fit loop ([`crate::fit_controlled`]): what a run has done in total, the steps
//! before a resume included ([`RunLedger`]). Every [`crate::StepReport`] carries it as of that step and the
//! [`crate::FitReport`] as the run ended; the exact-resume state carries it across a stop.

/// Whose work a [`RunLedger`]'s token and time totals count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LedgerScope {
    /// The whole run: a single process, or every rank of a data-parallel group (the ranks exchanged their counts).
    #[default]
    Run,
    /// This rank of a data-parallel group only: the ranks did not exchange their counts.
    Rank,
}

impl LedgerScope {
    /// The wire name (`run`, `rank`).
    pub fn name(self) -> &'static str {
        match self {
            LedgerScope::Run => "run",
            LedgerScope::Rank => "rank",
        }
    }
}

/// What a run has done in total, those steps before a resume included.
///
/// `attempted` and `applied` are exact for every run. The other counts start after [`Self::counted_from`]: zero for
/// a run counted from its first step, and the step a run resumed at when its saved state was written before these
/// counts existed (what happened before it is not known, and is not reported as nothing).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunLedger {
    /// Optimizer steps attempted (completed steps, applied or not).
    pub attempted: u32,
    /// Steps whose update reached the weights and the optimizer state.
    pub applied: u32,
    /// Steps the update gate skipped for a non-finite loss or gradient ([`crate::stepgate::UpdateGate`]). A step the
    /// objective itself declined (nothing to learn from) is attempted and neither applied nor counted here.
    pub skipped_nonfinite: u32,
    /// Tokens the forward passes computed ([`crate::StepWork::computed_tokens`] summed).
    pub forwarded_tokens: u64,
    /// Positions that carried a supervised target ([`crate::StepWork::supervised_positions`] summed).
    pub loss_tokens: u64,
    /// Seconds inside the training loop.
    pub seconds: f64,
    /// The step the counts other than `attempted` and `applied` start after (see the type's doc).
    pub counted_from: u32,
    /// Whose work the token and time totals count.
    pub scope: LedgerScope,
    /// The limit of the run's [`Budget`] that stopped it, when one did.
    pub budget_stop: Option<BudgetStop>,
    /// The run control the run is under and every update it took ([`RunControl`]).
    pub control: AppliedControl,
}

impl RunLedger {
    /// Steps attempted that were neither applied nor skipped for non-finite values: the objective declined them.
    pub fn declined(&self) -> u32 {
        self.attempted.saturating_sub(self.applied).saturating_sub(self.skipped_nonfinite)
    }

    /// The counts as the exact-resume state records them.
    pub(crate) fn to_state(&self) -> serde_json::Value {
        serde_json::json!({
            "skipped_nonfinite": self.skipped_nonfinite,
            "forwarded_tokens": self.forwarded_tokens,
            "loss_tokens": self.loss_tokens,
            "seconds": self.seconds,
            "counted_from": self.counted_from,
            "control": self.control.to_json(true),
        })
    }

    /// The ledger of a state saved after `step` steps with `applied` updates: its recorded counts, or for a state
    /// written before they were recorded, counts that start at `step`. A malformed record is refused.
    pub(crate) fn from_state(saved: Option<&serde_json::Value>, step: u32, applied: u32) -> Result<RunLedger, String> {
        let Some(saved) = saved else { return Ok(RunLedger { attempted: step, applied, counted_from: step, ..RunLedger::default() }) };
        let count = |key: &str| saved.get(key).and_then(serde_json::Value::as_u64).ok_or_else(|| format!("the run ledger names no {key}"));
        let narrow = |key: &str| count(key).and_then(|n| u32::try_from(n).map_err(|_| format!("the run ledger's {key} {n} is out of range")));
        let ledger = RunLedger {
            attempted: step,
            applied,
            skipped_nonfinite: narrow("skipped_nonfinite")?,
            forwarded_tokens: count("forwarded_tokens")?,
            loss_tokens: count("loss_tokens")?,
            seconds: saved.get("seconds").and_then(serde_json::Value::as_f64).filter(|s| s.is_finite() && *s >= 0.0).ok_or("the run ledger names no seconds")?,
            counted_from: narrow("counted_from")?,
            scope: LedgerScope::Run,
            budget_stop: None,
            control: AppliedControl::from_state(saved.get("control"))?,
        };
        if ledger.counted_from > step || ledger.skipped_nonfinite > step - applied {
            return Err(format!("the run ledger counts {} skipped steps from step {}, which {step} steps with {applied} applied cannot hold", ledger.skipped_nonfinite, ledger.counted_from));
        }
        Ok(ledger)
    }
}

/// How much work a run may do before it stops at a step boundary, completed (its checkpoint is written as at its last
/// step): forwarded tokens and seconds in the training loop, each counted over the whole run, the steps before a resume
/// included. Not part of the run's arithmetic: a resumed run may be given another budget.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Budget {
    /// Stop after the step at which the forwarded tokens ([`RunLedger::forwarded_tokens`]) reach this many.
    pub max_tokens: Option<u64>,
    /// Stop after the step at which the seconds in the loop ([`RunLedger::seconds`]) reach this many.
    pub max_seconds: Option<f64>,
}

impl Budget {
    /// Whether either limit is set.
    pub fn is_set(&self) -> bool {
        self.max_tokens.is_some() || self.max_seconds.is_some()
    }

    /// Refuse a limit no run can be held to: zero tokens, or seconds that are not a positive finite number.
    pub fn validate(&self) -> Result<(), String> {
        if self.max_tokens == Some(0) {
            return Err("budget max_tokens must be at least 1".to_string());
        }
        if let Some(s) = self.max_seconds.filter(|s| !(s.is_finite() && *s > 0.0)) {
            return Err(format!("budget max_seconds must be a positive number of seconds, got {s}"));
        }
        Ok(())
    }

    /// The limit `ledger` has reached after `step` steps, tokens first.
    pub(crate) fn reached(&self, ledger: &RunLedger, step: u32) -> Option<BudgetStop> {
        if let Some(max) = self.max_tokens.filter(|max| ledger.forwarded_tokens >= *max) {
            return Some(BudgetStop { step, spent: Spent::Tokens { max, used: ledger.forwarded_tokens } });
        }
        self.max_seconds.filter(|max| ledger.seconds >= *max).map(|max| BudgetStop { step, spent: Spent::Seconds { max, used: ledger.seconds } })
    }
}

/// Which limit of a [`Budget`] a run reached, and by how much it went past it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Spent {
    Tokens { max: u64, used: u64 },
    Seconds { max: f64, used: f64 },
}

/// Where and why a [`Budget`] stopped a run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BudgetStop {
    /// The last step the run took: the step boundary at which the limit was found reached.
    pub step: u32,
    pub spent: Spent,
}

impl BudgetStop {
    /// The limit's wire name (`max_tokens`, `max_seconds`).
    pub fn limit(&self) -> &'static str {
        match self.spent {
            Spent::Tokens { .. } => "max_tokens",
            Spent::Seconds { .. } => "max_seconds",
        }
    }

    /// The stop as a report states it: the limit, its value, what was used and the overshoot past it.
    pub fn to_json(&self) -> serde_json::Value {
        match self.spent {
            Spent::Tokens { max, used } => serde_json::json!({"limit": self.limit(), "step": self.step, "max": max, "used": used, "overshoot": used - max}),
            Spent::Seconds { max, used } => serde_json::json!({"limit": self.limit(), "step": self.step, "max": max, "used": used, "overshoot": used - max}),
        }
    }
}

/// The time source a run's seconds are counted by: monotonic seconds from any origin. The default reads the system's
/// monotonic clock; a test hands the run a clock it owns.
pub trait RunClock: Send + Sync + std::fmt::Debug {
    fn now_secs(&self) -> f64;
}

/// The system's monotonic clock.
#[derive(Debug)]
pub struct MonotonicClock(std::time::Instant);

impl Default for MonotonicClock {
    fn default() -> Self {
        MonotonicClock(std::time::Instant::now())
    }
}

impl RunClock for MonotonicClock {
    fn now_secs(&self) -> f64 {
        self.0.elapsed().as_secs_f64()
    }
}

/// What a caller asks of a running fit through its [`RunControl`]: each field it sets replaces the run's current
/// setting at the next step boundary.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ControlUpdate {
    /// Multiply the schedule's learning rate by this from the next step on (1 is the schedule as planned).
    pub lr_scale: Option<f32>,
    /// Write the exact-resume state after the next step (the run needs a [`crate::FitControl::state`]).
    pub checkpoint_now: bool,
    /// End the run, completed, after this many steps (or at the next boundary when it has taken them already).
    pub stop_after: Option<u32>,
    /// Draw the data's domains in these proportions from the next step on (an objective with weighted domains).
    pub domain_weights: Option<Vec<f32>>,
}

impl ControlUpdate {
    fn validate(&self) -> Result<(), String> {
        if let Some(s) = self.lr_scale.filter(|s| !(s.is_finite() && *s > 0.0)) {
            return Err(format!("lr_scale must be a positive finite number, got {s}"));
        }
        if let Some(w) = &self.domain_weights {
            if w.is_empty() || w.iter().any(|v| !(v.is_finite() && *v >= 0.0)) || w.iter().sum::<f32>() <= 0.0 {
                return Err("domain_weights must be finite, not negative, and not all zero".to_string());
            }
        }
        Ok(())
    }

    /// `newer` laid over this one: what it sets replaces, a checkpoint asked by either is asked.
    fn merged(&self, newer: &ControlUpdate) -> ControlUpdate {
        ControlUpdate {
            lr_scale: newer.lr_scale.or(self.lr_scale),
            checkpoint_now: self.checkpoint_now || newer.checkpoint_now,
            stop_after: newer.stop_after.or(self.stop_after),
            domain_weights: newer.domain_weights.clone().or_else(|| self.domain_weights.clone()),
        }
    }
}

/// The live control handle of a running fit ([`crate::FitOpts::control`]): a caller on another thread sends
/// [`ControlUpdate`]s, each numbered by the handle, and the loop applies what has arrived since it last looked at the
/// next step boundary, records it with the step in the run's [`AppliedControl`] and carries that in the exact-resume
/// state. A data-parallel group applies rank 0's view on every rank. Clones share the handle.
#[derive(Clone, Debug, Default)]
pub struct RunControl(std::sync::Arc<std::sync::Mutex<(u64, ControlUpdate)>>);

impl RunControl {
    /// A handle with nothing sent.
    pub fn new() -> RunControl {
        RunControl::default()
    }

    /// Send `update`; returns its number on this handle. A value no run can take is refused here.
    pub fn send(&self, update: ControlUpdate) -> Result<u64, String> {
        update.validate()?;
        let mut pending = self.0.lock().unwrap_or_else(|e| e.into_inner());
        pending.0 += 1;
        pending.1 = pending.1.merged(&update);
        Ok(pending.0)
    }

    /// The number of the last update sent on this handle (0 before any): what a caller compares to send an update
    /// only on top of the ones it has seen.
    pub fn version(&self) -> u64 {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).0
    }

    /// [`Self::send`] only when the last update sent is number `seen`: `Ok(None)` (nothing sent) when another update
    /// came in between, so a caller that steers from what it saw never overrides an update it did not see.
    ///
    /// # Errors
    /// A value no run can take.
    pub fn send_if(&self, seen: u64, update: ControlUpdate) -> Result<Option<u64>, String> {
        update.validate()?;
        let mut pending = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if pending.0 != seen {
            return Ok(None);
        }
        pending.0 += 1;
        pending.1 = pending.1.merged(&update);
        Ok(Some(pending.0))
    }

    /// The updates sent and not yet taken, merged, cleared from the handle.
    pub(crate) fn take(&self) -> Option<ControlUpdate> {
        let mut pending = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let update = std::mem::take(&mut pending.1);
        (update != ControlUpdate::default()).then_some(update)
    }

    /// `update` as words a collective carries exactly (a header of six, then the domain weights' bits).
    pub(crate) fn to_words(update: Option<&ControlUpdate>) -> (Vec<u64>, Vec<u64>) {
        let Some(u) = update else { return (vec![0; 6], Vec::new()) };
        let weights: Vec<u64> = u.domain_weights.iter().flatten().map(|w| u64::from(w.to_bits())).collect();
        let header = vec![1, u64::from(u.lr_scale.is_some()), u64::from(u.lr_scale.unwrap_or(1.0).to_bits()), u64::from(u.checkpoint_now), u.stop_after.map_or(0, |s| u64::from(s) + 1), if u.domain_weights.is_some() { weights.len() as u64 + 1 } else { 0 }];
        (header, weights)
    }

    /// The update [`Self::to_words`] encoded, `None` for none.
    pub(crate) fn from_words(header: &[u64], weights: &[u64]) -> Option<ControlUpdate> {
        let narrow = |w: u64| f32::from_bits(w as u32);
        (header.first() == Some(&1)).then(|| ControlUpdate {
            lr_scale: (header[1] == 1).then(|| narrow(header[2])),
            checkpoint_now: header[3] == 1,
            stop_after: header[4].checked_sub(1).map(|s| s as u32),
            domain_weights: (header[5] > 0).then(|| weights.iter().map(|w| narrow(*w)).collect()),
        })
    }
}

/// One update as a run applied it: the run-wide sequence number, the step boundary it took effect after (the steps
/// completed when it did), and the refusal when the run could not honour it (nothing of a refused update applies).
#[derive(Clone, Debug, PartialEq)]
pub struct ControlRecord {
    pub version: u64,
    pub after_step: u32,
    pub update: ControlUpdate,
    pub refused: Option<String>,
}

/// The control settings a run is under and every update it took, those before a resume included.
#[derive(Clone, Debug, PartialEq)]
pub struct AppliedControl {
    pub lr_scale: f32,
    pub stop_after: Option<u32>,
    pub domain_weights: Option<Vec<f32>>,
    pub history: Vec<ControlRecord>,
}

impl Default for AppliedControl {
    fn default() -> Self {
        AppliedControl { lr_scale: 1.0, stop_after: None, domain_weights: None, history: Vec::new() }
    }
}

impl AppliedControl {
    /// The number the next applied update takes.
    pub fn version(&self) -> u64 {
        self.history.len() as u64
    }

    /// Whether the run should end, completed, having taken `completed` steps.
    pub(crate) fn stops_at(&self, completed: u32) -> bool {
        self.stop_after.is_some_and(|last| completed >= last)
    }

    /// Record `update` after `step` steps, refused when `refused` names why, else applied.
    pub(crate) fn record(&mut self, update: ControlUpdate, step: u32, refused: Option<String>) {
        if refused.is_none() {
            self.lr_scale = update.lr_scale.unwrap_or(self.lr_scale);
            self.stop_after = update.stop_after.or(self.stop_after);
            self.domain_weights = update.domain_weights.clone().or_else(|| self.domain_weights.clone());
        }
        self.history.push(ControlRecord { version: self.version() + 1, after_step: step, update, refused });
    }

    /// As the report and the exact-resume state state it (rates by their bits in the state: `bits`).
    pub fn to_json(&self, bits: bool) -> serde_json::Value {
        let f = |v: f32| if bits { serde_json::json!(v.to_bits()) } else { serde_json::json!(v) };
        let weights = |w: &Option<Vec<f32>>| w.as_ref().map(|w| w.iter().map(|v| f(*v)).collect::<Vec<_>>());
        serde_json::json!({
            "version": self.version(),
            "lr_scale": f(self.lr_scale),
            "stop_after": self.stop_after,
            "domain_weights": weights(&self.domain_weights),
            "history": self.history.iter().map(|r| serde_json::json!({
                "version": r.version,
                "after_step": r.after_step,
                "lr_scale": r.update.lr_scale.map(f),
                "checkpoint_now": r.update.checkpoint_now,
                "stop_after": r.update.stop_after,
                "domain_weights": weights(&r.update.domain_weights),
                "refused": r.refused,
            })).collect::<Vec<_>>(),
        })
    }

    /// The control a state recorded (`to_json(true)`); a state without one ran under none.
    pub(crate) fn from_state(saved: Option<&serde_json::Value>) -> Result<AppliedControl, String> {
        let Some(saved) = saved else { return Ok(AppliedControl::default()) };
        let rate = |v: &serde_json::Value| v.as_u64().and_then(|b| u32::try_from(b).ok()).map(f32::from_bits).ok_or_else(|| format!("the run control holds {v}, not a rate's bits"));
        let weights = |v: &serde_json::Value| -> Result<Option<Vec<f32>>, String> {
            match v {
                serde_json::Value::Null => Ok(None),
                serde_json::Value::Array(w) => w.iter().map(rate).collect::<Result<Vec<_>, _>>().map(Some),
                other => Err(format!("the run control's domain weights are {other}")),
            }
        };
        let step = |v: &serde_json::Value| -> Result<Option<u32>, String> { if v.is_null() { Ok(None) } else { v.as_u64().and_then(|s| u32::try_from(s).ok()).map(Some).ok_or_else(|| format!("the run control names step {v}")) } };
        let history = saved["history"].as_array().ok_or("the run control has no history")?.iter().map(|r| {
            Ok(ControlRecord {
                version: r["version"].as_u64().ok_or("a control record has no version")?,
                after_step: step(&r["after_step"])?.ok_or("a control record has no step")?,
                update: ControlUpdate { lr_scale: if r["lr_scale"].is_null() { None } else { Some(rate(&r["lr_scale"])?) }, checkpoint_now: r["checkpoint_now"].as_bool().unwrap_or(false), stop_after: step(&r["stop_after"])?, domain_weights: weights(&r["domain_weights"])? },
                refused: r["refused"].as_str().map(str::to_string),
            })
        }).collect::<Result<Vec<_>, String>>()?;
        Ok(AppliedControl { lr_scale: rate(&saved["lr_scale"])?, stop_after: step(&saved["stop_after"])?, domain_weights: weights(&saved["domain_weights"])?, history })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ledger survives the resume state's round trip; a state from before it existed starts its counts at its
    /// step instead of claiming nothing happened before; a record that cannot be true is refused.
    #[test]
    fn a_ledger_round_trips_through_the_resume_state_and_an_older_state_counts_from_its_step() {
        let ledger = RunLedger { attempted: 7, applied: 5, skipped_nonfinite: 2, forwarded_tokens: 1 << 40, loss_tokens: 99, seconds: 12.5, counted_from: 0, scope: LedgerScope::Run, budget_stop: None, control: AppliedControl::default() };
        let state: serde_json::Value = serde_json::from_str(&ledger.to_state().to_string()).unwrap();
        assert_eq!(RunLedger::from_state(Some(&state), 7, 5).unwrap(), ledger);
        assert_eq!(ledger.declined(), 0);
        assert_eq!(RunLedger::from_state(None, 7, 5).unwrap(), RunLedger { attempted: 7, applied: 5, counted_from: 7, ..RunLedger::default() });
        assert!(RunLedger::from_state(Some(&state), 7, 6).unwrap_err().contains("cannot hold"));
        assert!(RunLedger::from_state(Some(&serde_json::json!({"skipped_nonfinite": 0})), 7, 5).unwrap_err().contains("forwarded_tokens"));
    }

    /// A budget stops at the first step boundary where a limit is reached, tokens before seconds, and states the
    /// overshoot past it; a limit no run can be held to is refused.
    #[test]
    fn a_budget_is_reached_at_the_first_boundary_past_its_limit() {
        let budget = Budget { max_tokens: Some(150), max_seconds: Some(25.0) };
        let at = |tokens: u64, seconds: f64| budget.reached(&RunLedger { forwarded_tokens: tokens, seconds, ..RunLedger::default() }, 3);
        assert_eq!(at(149, 24.0), None);
        assert_eq!(at(192, 30.0).unwrap().to_json(), serde_json::json!({"limit": "max_tokens", "step": 3, "max": 150, "used": 192, "overshoot": 42}));
        assert_eq!(at(10, 30.0).unwrap().to_json(), serde_json::json!({"limit": "max_seconds", "step": 3, "max": 25.0, "used": 30.0, "overshoot": 5.0}));
        assert!(Budget { max_tokens: Some(0), max_seconds: None }.validate().is_err());
        assert!(Budget { max_tokens: None, max_seconds: Some(f64::NAN) }.validate().is_err());
        assert!(budget.validate().is_ok() && !Budget::default().is_set());
    }

    /// Updates are numbered by the handle; one sent on top of a number another update has passed sends nothing.
    #[test]
    fn an_update_sent_on_top_of_a_stale_version_is_not_sent() {
        let handle = RunControl::new();
        assert_eq!(handle.version(), 0);
        assert_eq!(handle.send_if(0, ControlUpdate { lr_scale: Some(0.5), ..Default::default() }).unwrap(), Some(1));
        assert_eq!(handle.send_if(0, ControlUpdate { stop_after: Some(3), ..Default::default() }).unwrap(), None, "version 1 came in between");
        assert_eq!(handle.take(), Some(ControlUpdate { lr_scale: Some(0.5), ..Default::default() }));
        assert!(handle.send_if(1, ControlUpdate { lr_scale: Some(-1.0), ..Default::default() }).is_err());
        assert_eq!(handle.version(), 1);
    }
}
