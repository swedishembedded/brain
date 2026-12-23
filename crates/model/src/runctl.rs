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
        };
        if ledger.counted_from > step || ledger.skipped_nonfinite > step - applied {
            return Err(format!("the run ledger counts {} skipped steps from step {}, which {step} steps with {applied} applied cannot hold", ledger.skipped_nonfinite, ledger.counted_from));
        }
        Ok(ledger)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ledger survives the resume state's round trip; a state from before it existed starts its counts at its
    /// step instead of claiming nothing happened before; a record that cannot be true is refused.
    #[test]
    fn a_ledger_round_trips_through_the_resume_state_and_an_older_state_counts_from_its_step() {
        let ledger = RunLedger { attempted: 7, applied: 5, skipped_nonfinite: 2, forwarded_tokens: 1 << 40, loss_tokens: 99, seconds: 12.5, counted_from: 0, scope: LedgerScope::Run };
        let state: serde_json::Value = serde_json::from_str(&ledger.to_state().to_string()).unwrap();
        assert_eq!(RunLedger::from_state(Some(&state), 7, 5).unwrap(), ledger);
        assert_eq!(ledger.declined(), 0);
        assert_eq!(RunLedger::from_state(None, 7, 5).unwrap(), RunLedger { attempted: 7, applied: 5, counted_from: 7, ..RunLedger::default() });
        assert!(RunLedger::from_state(Some(&state), 7, 6).unwrap_err().contains("cannot hold"));
        assert!(RunLedger::from_state(Some(&serde_json::json!({"skipped_nonfinite": 0})), 7, 5).unwrap_err().contains("forwarded_tokens"));
    }
}
