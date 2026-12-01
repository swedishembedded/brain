// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! What a model offers a direct weight edit ([`EditSeams`]): reading the
//! activations an edit is solved from, and overriding rows of the residual
//! stream to find the representation an edit should write.
//!
//! An edit of a linear `W` at one site needs, at chosen positions of chosen
//! sequences, the linear's **input** (the key the edit is keyed on) and the
//! **residual stream** at a layer boundary (what the network carries forward).
//! Finding the representation to write takes one more seam: the rows of the
//! residual stream at one boundary **replaced** by caller-supplied vectors in
//! the forward, and the loss gradient with respect to those vectors read back
//! after the backward. Rows at or before the replaced position do not depend
//! on it in a causal model, so replacing a row with `h + delta` is the same as
//! adding `delta`, and the gradient read back is the gradient of `delta`.
//!
//! Positions are `(sequence, position)` pairs in the batch the caller set
//! ([`crate::Model::set_batch`]); the model maps them to its own row layout
//! (a build that trims a batch computes fewer rows than it was sized for).
//! A model that offers none of this returns `None` from
//! [`crate::Model::edit_seams`], and an edit refuses it by name.

/// A place in the network an edit reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tap<'a> {
    /// The residual stream at a boundary: `0` is the embedding output, `l` the
    /// output of layer `l - 1`, the last boundary is the input of the final norm.
    Residual(usize),
    /// The input of the linear stored as this tensor (an adapter site's name,
    /// [`crate::adapter::LinearSite::name`]).
    LinearInput(&'a str),
}

/// A `(sequence, position)` pair of the current batch.
pub type Position = (u32, u32);

/// The seams a direct weight edit is computed through. Every method refuses
/// with a reason a caller can show when the build cannot serve it (a
/// decode-only build, quantized boundary residuals, a pipeline stage).
pub trait EditSeams {
    /// The residual stream's width.
    fn residual_width(&self) -> usize;

    /// The residual boundaries: `layers + 1`.
    fn boundaries(&self) -> usize;

    /// Run the current batch forward and read every tap at `positions`: one
    /// `[positions.len(), width]` row-major block per tap, in the order asked.
    fn capture(&self, taps: &[Tap<'_>], positions: &[Position]) -> Result<Vec<Vec<f32>>, String>;

    /// Replace `rows` rows of the residual stream at `boundary` in every
    /// following forward ([`Self::write_override`] says which and with what),
    /// and keep their loss gradient from every following backward
    /// ([`Self::override_grad`]). `None` removes the override. While it is
    /// set the backward need not compute any weight gradient (only the rows'
    /// gradient is read), and no weight may be trained. Rebuilds the recorded
    /// passes; set it once, not per batch.
    fn set_residual_override(&mut self, at: Option<(usize, u32)>) -> Result<(), String>;

    /// The rows the override replaces and their new values (`[positions.len(),
    /// width]`): exactly the row count [`Self::set_residual_override`] named.
    fn write_override(&self, positions: &[Position], values: &[f32]) -> Result<(), String>;

    /// The loss gradient of the overriding rows from the latest backward,
    /// `[rows, width]` in the order [`Self::write_override`] named them.
    fn override_grad(&self) -> Result<Vec<f32>, String>;
}
