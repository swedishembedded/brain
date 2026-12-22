// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for pretraining language models with
// fewer tokens through matrix-aware optimizers for its clients. If your team
// needs expertise in optimizer research and its exact reproduction then you can
// procure our services by sending an email to info@swedishembedded.com.

//! Shape-aware update rules: the matrix update interface beside the element-wise
//! one (`optim::rule::Rule::update`).
//!
//! An element-wise rule updates every element from its own gradient and state.
//! A matrix rule sees a whole `[rows, cols]` weight and its gradient at once,
//! because its update is a function of the matrix: an orthogonalization, a
//! Kronecker-factored preconditioner, a spectral profile. The rules live here,
//! above `optim`, because they run on `crate::hostmath::matrix`.
//!
//! Each rule is a versioned CPU reference: [`MatrixRule::version`] names the
//! specification a saved state was produced by, and a change to a rule's
//! arithmetic is a new version. Every published constant a rule needs is a
//! required field of its configuration; where a paper leaves a constant open
//! (an epsilon, a scaling convention) the field has no default here and the
//! pretraining ledger records it.
//!
//! # Step contract
//!
//! [`MatrixRule::update`] takes the raw gradient and a [`StepScalars`]: the
//! gradient is multiplied by `grad_scale` (the accumulation average and the
//! global-norm clip, decided over every tensor) before anything else, `lr` is
//! the step's learning rate after any schedule and group scale, and `t` is the
//! 1-based count of applied updates (bias corrections and warmups read it).
//! Decoupled weight decay, where a rule has it, shrinks the weight the step
//! started from: `W <- W - lr (D + wd W)`.
//!
//! The rules:
//!
//! - [`muon::Muon`] (`muon/1`), Keller Jordan's orthogonalized momentum.
//! - [`muon::Hyperball`] (`hyperball/1`), MuonH of arXiv:2606.16899: weight and update on a sphere of fixed
//!   Frobenius radius.
//! - [`muon::MuonGs`] (`muon_gs/1`), arXiv:2610.37647: Muon with the radial component of each update removed.
//! - [`muon::SaMuon`] (`samuon/1`, `samuon_lite/1`), arXiv:2608.25990: a head-anchored spectral profile.
//! - [`muon::VarianceAdaptiveMuon`] (`muon_nsr/1`, `muon_vs/1`), arXiv:2601.14603: variance-normalized momentum
//!   before orthogonalization.
//! - [`muon::MonarchMuon`] (`monarch_muon/1`), arXiv:2610.17429: blockwise orthogonalization of a block-diagonal
//!   factor.
//! - [`kron::Shampoo`] (`shampoo/1`), arXiv:1802.09568: Kronecker-factored inverse fourth roots.
//! - [`kron::Soap`] (`soap/1`), arXiv:2409.11321: Adam in Shampoo's eigenbasis.

pub mod kron;
pub mod muon;

use optim::rule::StepScalars;

/// The shape of a weight as a matrix rule sees it: `rows` outputs by `cols` inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MatrixShape {
    pub rows: usize,
    pub cols: usize,
}

impl MatrixShape {
    pub fn numel(&self) -> usize {
        self.rows * self.cols
    }
}

/// The per-tensor state of a matrix rule: named f32 slots whose layout each rule documents. Saved and restored whole.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MatrixState {
    pub slots: Vec<Vec<f32>>,
}

const STATE_MAGIC: &[u8; 4] = b"BMS1";

impl MatrixState {
    /// The state as bytes: magic, slot count, then each slot's length and its little-endian values.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + self.slots.iter().map(|s| 8 + 4 * s.len()).sum::<usize>());
        out.extend_from_slice(STATE_MAGIC);
        out.extend_from_slice(&(self.slots.len() as u32).to_le_bytes());
        for slot in &self.slots {
            out.extend_from_slice(&(slot.len() as u64).to_le_bytes());
            slot.iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
        }
        out
    }

    /// Read back what [`Self::to_bytes`] wrote, refusing anything that is not exactly the slots of `expected` lengths.
    pub fn from_bytes(bytes: &[u8], expected: &[usize]) -> Result<MatrixState, String> {
        let bad = |why: &str| format!("matrix optimizer state: {why}");
        if bytes.len() < 8 || &bytes[..4] != STATE_MAGIC {
            return Err(bad("not a matrix optimizer state"));
        }
        let count = u32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes")) as usize;
        if count != expected.len() {
            return Err(bad(&format!("{count} slots, this rule keeps {}", expected.len())));
        }
        let mut at = 8;
        let mut slots = Vec::with_capacity(count);
        for &want in expected {
            let len = bytes.get(at..at + 8).map(|b| u64::from_le_bytes(b.try_into().expect("8 bytes"))).ok_or_else(|| bad("truncated"))?;
            if len != want as u64 {
                return Err(bad(&format!("a slot of {len} values where this tensor's has {want}")));
            }
            at += 8;
            let raw = bytes.get(at..at + 4 * want).ok_or_else(|| bad("truncated"))?;
            slots.push(raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect());
            at += 4 * want;
        }
        if at != bytes.len() {
            return Err(bad("trailing bytes"));
        }
        Ok(MatrixState { slots })
    }

    /// The lengths of the slots, in order.
    pub fn lengths(&self) -> Vec<usize> {
        self.slots.iter().map(Vec::len).collect()
    }
}

/// How an orthogonalized update is scaled for its shape (the step is `lr * scale * O`).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum MuonScale {
    /// `sqrt(max(1, rows / cols))`: the original Muon convention.
    ShapeRatio,
    /// `rms * sqrt(max(rows, cols))`: the update's RMS matched to an element-wise optimizer's (`rms` 0.2 in the
    /// Moonlight report, arXiv:2502.16982).
    MatchRms { rms: f32 },
    /// No shape factor.
    Unit,
}

impl MuonScale {
    pub fn factor(&self, shape: MatrixShape) -> f32 {
        let (r, c) = (shape.rows as f32, shape.cols as f32);
        match *self {
            MuonScale::ShapeRatio => (r / c).max(1.0).sqrt(),
            MuonScale::MatchRms { rms } => rms * r.max(c).sqrt(),
            MuonScale::Unit => 1.0,
        }
    }
}

/// A matrix update rule with its constants.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "rule", rename_all = "snake_case")]
pub enum MatrixRule {
    Muon(muon::Muon),
    Hyperball(muon::Hyperball),
    MuonGs(muon::MuonGs),
    #[serde(rename = "samuon")]
    SaMuon(muon::SaMuon),
    VarianceAdaptiveMuon(muon::VarianceAdaptiveMuon),
    MonarchMuon(muon::MonarchMuon),
    Shampoo(kron::Shampoo),
    Soap(kron::Soap),
}

impl MatrixRule {
    /// The versioned specification this rule computes; a saved state names it.
    pub fn version(&self) -> &'static str {
        match self {
            MatrixRule::Muon(_) => "muon/1",
            MatrixRule::Hyperball(_) => "hyperball/1",
            MatrixRule::MuonGs(_) => "muon_gs/1",
            MatrixRule::SaMuon(s) if s.lite => "samuon_lite/1",
            MatrixRule::SaMuon(_) => "samuon/1",
            MatrixRule::VarianceAdaptiveMuon(v) => match v.variant {
                muon::VarianceVariant::NoiseToSignal { .. } => "muon_nsr/1",
                muon::VarianceVariant::VarianceScaled => "muon_vs/1",
            },
            MatrixRule::MonarchMuon(_) => "monarch_muon/1",
            MatrixRule::Shampoo(_) => "shampoo/1",
            MatrixRule::Soap(_) => "soap/1",
        }
    }

    /// The rule's name without its version.
    pub fn name(&self) -> &'static str {
        self.version().split('/').next().expect("a version has a name")
    }

    /// Refuse constants the rule cannot run with, naming the field.
    pub fn validate(&self, shape: MatrixShape) -> Result<(), String> {
        if shape.rows == 0 || shape.cols == 0 {
            return Err(format!("{}: a {} x {} matrix", self.name(), shape.rows, shape.cols));
        }
        match self {
            MatrixRule::SaMuon(s) => s.validate(shape),
            MatrixRule::MonarchMuon(m) => m.validate(shape),
            _ => self.validate_constants(),
        }
    }

    /// Refuse constants the rule cannot run with whatever the tensor, naming the field.
    pub fn validate_constants(&self) -> Result<(), String> {
        match self {
            MatrixRule::Muon(m) => m.validate(),
            MatrixRule::MuonGs(m) => m.validate(),
            MatrixRule::Hyperball(h) => h.validate(),
            MatrixRule::SaMuon(s) => s.validate_constants(),
            MatrixRule::VarianceAdaptiveMuon(v) => v.validate(),
            MatrixRule::MonarchMuon(m) => m.validate_constants(),
            MatrixRule::Shampoo(s) => s.validate(),
            MatrixRule::Soap(s) => s.validate(),
        }
    }

    /// The slot lengths of a tensor of `shape`'s state.
    pub fn state_lengths(&self, shape: MatrixShape) -> Vec<usize> {
        let n = shape.numel();
        let (r, c) = (shape.rows, shape.cols);
        match self {
            MatrixRule::Muon(_) | MatrixRule::MuonGs(_) | MatrixRule::SaMuon(_) | MatrixRule::MonarchMuon(_) => vec![n],
            MatrixRule::Hyperball(_) => vec![n, 1],
            MatrixRule::VarianceAdaptiveMuon(_) => vec![n, n],
            MatrixRule::Shampoo(_) => vec![r * r, c * c],
            MatrixRule::Soap(_) => vec![n, n, r * r, c * c, r * r, c * c],
        }
    }

    /// A fresh state for a tensor of `shape` whose weight is `w` (a rule that pins a radius reads it here).
    pub fn new_state(&self, shape: MatrixShape, w: &[f32]) -> MatrixState {
        let mut slots: Vec<Vec<f32>> = self.state_lengths(shape).into_iter().map(|n| vec![0.0; n]).collect();
        match self {
            MatrixRule::Hyperball(h) => slots[1][0] = h.radius.unwrap_or(crate::hostmath::matrix::frobenius(w) as f32),
            MatrixRule::Shampoo(s) => {
                kron::add_identity(&mut slots[0], shape.rows, s.epsilon);
                kron::add_identity(&mut slots[1], shape.cols, s.epsilon);
            }
            _ => {}
        }
        MatrixState { slots }
    }

    /// One update of `w` (`shape`) from the raw gradient `g` (see the module's step contract).
    pub fn update(&self, shape: MatrixShape, w: &mut [f32], g: &[f32], state: &mut MatrixState, s: StepScalars) -> Result<(), String> {
        let n = shape.numel();
        if w.len() != n || g.len() != n {
            return Err(format!("{}: a {} x {} update got {} values and {} gradients", self.name(), shape.rows, shape.cols, w.len(), g.len()));
        }
        if state.lengths() != self.state_lengths(shape) {
            return Err(format!("{}: the state does not belong to a {} x {} tensor under this rule", self.name(), shape.rows, shape.cols));
        }
        if s.t == 0 {
            return Err(format!("{}: the step index is 1-based", self.name()));
        }
        let g: Vec<f32> = g.iter().map(|x| x * s.grad_scale).collect();
        match self {
            MatrixRule::Muon(m) => m.update(shape, w, &g, state, s),
            MatrixRule::Hyperball(h) => h.update(shape, w, &g, state, s),
            MatrixRule::MuonGs(m) => m.update(shape, w, &g, state, s),
            MatrixRule::SaMuon(m) => m.update(shape, w, &g, state, s),
            MatrixRule::VarianceAdaptiveMuon(m) => m.update(shape, w, &g, state, s),
            MatrixRule::MonarchMuon(m) => m.update(shape, w, &g, state, s),
            MatrixRule::Shampoo(m) => m.update(shape, w, &g, state, s),
            MatrixRule::Soap(m) => m.update(shape, w, &g, state, s),
        }
        Ok(())
    }
}

/// `w <- w - lr (d + wd w)`, the decoupled step every rule ends with.
fn apply(w: &mut [f32], d: &[f32], lr: f32, wd: f32) {
    for (w, &d) in w.iter_mut().zip(d) {
        *w -= lr * (d + wd * *w);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Spec: a state round-trips through bytes, and bytes of another shape or rule are refused.
    #[test]
    fn state_bytes_round_trip_and_refuse_a_foreign_shape() {
        let state = MatrixState { slots: vec![vec![1.0, -2.5, 3.0], vec![0.25]] };
        let bytes = state.to_bytes();
        assert_eq!(MatrixState::from_bytes(&bytes, &[3, 1]).unwrap(), state);
        assert!(MatrixState::from_bytes(&bytes, &[3]).is_err());
        assert!(MatrixState::from_bytes(&bytes, &[4, 1]).is_err());
        assert!(MatrixState::from_bytes(&bytes[..bytes.len() - 1], &[3, 1]).is_err());
    }
}
