// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for correcting a deployed text
// recognizer's misreadings without retraining it, for its clients. If your
// team needs expertise in OCR model repair then you can procure our services
// by sending an email to info@swedishembedded.com.

//! What an edit of a recognizer's readout (its 1x1 classifier) is made from:
//! the readout rows of lines, one per frame.
//!
//! A preserved line gives each frame's readout input. An edited line also
//! gives the frames' logits and the class each should emit: the one on the
//! best path of its frames to its true label ([`model::ctc::align`] on the
//! current logits). The solve that turns these into a new classifier weight
//! is the model-independent readout edit of `modelopt`; only the classifier's
//! weight changes, everything below it and its bias stay as they were.

use data::vision::{Charset, Dataset};

use crate::model::TextRec;
use crate::train::for_batches;

/// An even spread of at most `most` of `lines`, in order.
pub fn spread(lines: Vec<(usize, usize)>, most: usize) -> Vec<(usize, usize)> {
    let stride = lines.len().div_ceil(most.max(1)).max(1);
    lines.into_iter().step_by(stride).collect()
}

/// Call `f(features)` with the readout inputs (`[lines * T, C]`) of each batch of `lines`.
pub fn preserved_rows(model: &TextRec, ds: &Dataset, lines: &[(usize, usize)], mut f: impl FnMut(&[f32]) -> Result<(), String>) -> Result<(), String> {
    let ctx = model.ctx();
    let rows = model.cfg.frames() as usize * model.net.readout().2 as usize;
    for_batches(model, ds, lines, |chunk, _| {
        let (features, _) = model.readout_rows(&model.logits(&ctx));
        f(&features[..chunk.len() * rows])
    })
}

/// Call `f(features, logits, wanted)` for each of `lines` whose true label
/// its frames can be aligned to: its frames' readout inputs (`[T, C]`),
/// logits (`[T, K]`) and aligned classes (`[T]`). Returns how many lines
/// could not be aligned (left out).
pub fn aligned_rows(model: &TextRec, ds: &Dataset, lines: &[(usize, usize)], mut f: impl FnMut(&[f32], &[f32], &[u32]) -> Result<(), String>) -> Result<usize, String> {
    let ctx = model.ctx();
    let charset = Charset::new(&model.cfg.charset)?;
    let (t, k, c) = (model.cfg.frames() as usize, model.cfg.classes() as usize, model.net.readout().2 as usize);
    let mut unalignable = 0;
    for_batches(model, ds, lines, |chunk, _| {
        let (features, logits) = model.readout_rows(&model.logits(&ctx));
        for (i, &(si, oi)) in chunk.iter().enumerate() {
            let s = &ds.samples[si];
            let label = charset.encode(s.objects[oi].text.as_deref().unwrap_or("")).map_err(|e| format!("sample {}: {e}", s.id))?;
            let line_logits = &logits[i * t * k..(i + 1) * t * k];
            match model::ctc::align(line_logits, t, k, &label) {
                Some(wanted) => f(&features[i * t * c..(i + 1) * t * c], line_logits, &wanted)?,
                None => unalignable += 1,
            }
        }
        Ok(())
    })?;
    Ok(unalignable)
}
