// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for keeping accelerators busy while a language model is fine-tuned on
// short records, for its clients. If your team needs expertise in sizing the micro-batches of a training step to a
// card then you can procure our services by sending an email to info@swedishembedded.com.

//! How the records of one optimiser step are laid out in micro-batches.
//!
//! A record of a few hundred tokens trained alone gives every GEMM of the model a few hundred rows, which an
//! accelerator cannot fill. A micro-batch of several records, one per row of the trainer's batch, gives them as many
//! rows as the records have tokens together, and trains exactly what the records train alone: a row attends only to
//! itself, a row shorter than the longest of its micro-batch is computed to the batch's run length and masked
//! (`model::StepWork::padded_tokens` counts it), and the step's loss, gradient and statistics are normalised over the
//! same records however they are split.
//!
//! The split is a layout, not a hyper-parameter: [`step_layout`] cuts a step of `records` records into
//! micro-batches of `rows` records, and the step is still `records` records.

use crate::{Error, Result};

/// Tokens a micro-batch holds at most unless the caller sets its rows: rows times the training row's length. It is
/// where a GEMM over the batch has filled a card; more rows only cost activation memory.
pub(crate) const MICRO_BATCH_TOKENS: u32 = 8192;

/// A step laid out in micro-batches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StepLayout {
    /// Records in a micro-batch: the trainer's batch rows.
    pub rows: u32,
    /// Micro-batches accumulated into one optimiser step.
    pub micro_batches: u32,
}

/// The rows of a micro-batch the token budget allows for training rows of `block` tokens.
pub(crate) fn token_budget_rows(block: u32) -> u32 {
    (MICRO_BATCH_TOKENS / block.max(1)).max(1)
}

/// Cut a step of `records` records into micro-batches. `asked` is the caller's rows per micro-batch, which must cut
/// the step into whole micro-batches (a partial one would train other records than the step names); unset, the rows
/// are the most `fit` allows that do, so the default is never a different step.
///
/// # Errors
/// Zero rows, or rows that do not divide the step's records.
pub(crate) fn step_layout(who: &str, records: u32, asked: Option<u32>, fit: u32) -> Result<StepLayout> {
    let records = records.max(1);
    let rows = match asked {
        Some(0) => return Err(Error::InvalidRequest(format!("{who}: micro_batch_rows must be at least 1"))),
        Some(rows) if !records.is_multiple_of(rows) => {
            return Err(Error::InvalidRequest(format!("{who}: a step of {records} records is not a whole number of micro-batches of {rows} records; set micro_batch_rows to a divisor of grad_accum")));
        }
        Some(rows) => rows,
        None => (1..=fit.min(records)).rev().find(|&rows| records.is_multiple_of(rows)).unwrap_or(1),
    };
    Ok(StepLayout { rows, micro_batches: records / rows })
}

/// The rows of a micro-batch of a streamed run, whose steps are cut by tokens and so hold no fixed count of records:
/// `asked`, else what `fit` allows. A micro-batch the step's records do not fill is padded with rows that train nothing.
///
/// # Errors
/// Zero rows.
pub(crate) fn stream_rows(who: &str, asked: Option<u32>, fit: u32) -> Result<u32> {
    match asked {
        Some(0) => Err(Error::InvalidRequest(format!("{who}: micro_batch_rows must be at least 1"))),
        Some(rows) => Ok(rows),
        None => Ok(fit.max(1)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_is_cut_into_whole_micro_batches() {
        let layout = |records, asked, fit| step_layout("t", records, asked, fit).map(|l| (l.rows, l.micro_batches));
        assert_eq!(layout(32, Some(8), 1).unwrap(), (8, 4), "an asked layout is taken whatever the device fits");
        assert_eq!(layout(32, None, 16).unwrap(), (16, 2), "the default is the most the fit allows");
        assert_eq!(layout(12, None, 5).unwrap(), (4, 3), "the default is the largest divisor within the fit: the step stays the step");
        assert_eq!(layout(7, None, 5).unwrap(), (1, 7), "a prime step is not cut");
        assert_eq!(layout(4, None, 64).unwrap(), (4, 1), "a micro-batch never holds more records than the step");
        assert_eq!(layout(1, None, 64).unwrap(), (1, 1));
        let err = layout(10, Some(4), 8).unwrap_err().to_string();
        assert!(err.contains("10 records") && err.contains("micro_batch_rows"), "{err}");
        assert!(layout(10, Some(0), 8).unwrap_err().to_string().contains("at least 1"));
    }

    #[test]
    fn a_stream_takes_the_asked_rows_or_the_fit() {
        assert_eq!(stream_rows("t", Some(3), 9).unwrap(), 3);
        assert_eq!(stream_rows("t", None, 9).unwrap(), 9);
        assert_eq!(stream_rows("t", None, 0).unwrap(), 1);
        assert!(stream_rows("t", Some(0), 9).is_err());
    }

    #[test]
    fn the_token_budget_bounds_the_rows() {
        assert_eq!(token_budget_rows(256), MICRO_BATCH_TOKENS / 256);
        assert_eq!(token_budget_rows(MICRO_BATCH_TOKENS * 4), 1, "a row longer than the budget is a micro-batch of its own");
    }
}
