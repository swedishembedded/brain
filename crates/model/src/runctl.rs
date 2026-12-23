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

#[cfg(test)]
mod tests {
    use super::*;

    /// The ledger survives the resume state's round trip; a state from before it existed starts its counts at its
    /// step instead of claiming nothing happened before; a record that cannot be true is refused.
    #[test]
    fn a_ledger_round_trips_through_the_resume_state_and_an_older_state_counts_from_its_step() {
        let ledger = RunLedger { attempted: 7, applied: 5, skipped_nonfinite: 2, forwarded_tokens: 1 << 40, loss_tokens: 99, seconds: 12.5, counted_from: 0, scope: LedgerScope::Run, budget_stop: None };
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
}
