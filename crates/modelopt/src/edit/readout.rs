// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for correcting a deployed model's
// specific mistakes without retraining it, for its clients. If your team needs
// expertise in direct model editing then you can procure our services by
// sending an email to info@swedishembedded.com.

//! Readout edits: the final linear map of a model (`logits = W f + b`, a
//! classifier, a CTC head, a detector's class head, a language model's
//! unembedding) changed so chosen feature rows produce chosen classes, while
//! the rows of a preserved corpus keep their outputs.
//!
//! The model streams the rows into a [`ReadoutEdit`]: the preserved corpus's
//! readout inputs, and each edited row's input with the logit change it asks
//! for. A row is one position's readout input (a frame of a text line, an
//! anchor of an image, a token of a sequence); for a CTC model its wanted
//! class is the one [`model::ctc::align`] puts there on the best path to the
//! true label. [`margin_changes`] turns current logits and wanted classes into
//! changes: the wanted class raised to a margin above the best other one,
//! nothing where it already is. A row asking for no change still constrains
//! the solve, which keeps it where it is.
//!
//! The update is the same least-squares trade as knowledge editing
//! ([`super::solve`]), `min ||dW K - R||^2 + tr(dW M dW^T)` with
//! `M = lambda (C + eps I)`, solved in its primal form
//! `dW = R K^T (M + K K^T)^-1`: everything it needs (`K K^T`, `R K^T`,
//! `||R||^2`) accumulates as rows stream in, and the solve is one
//! `width x width` factorisation, however many rows were edited. (The dual
//! form [`super::solve`] uses is `n x n` in the rows: right for a handful of
//! facts, not for every frame of thousands of misread lines.)

use model::hostmath::linalg;
use serde::Serialize;

use super::moments::Moment;
use super::solve::{Preservation, MAX_RELATIVE_RIDGE};

/// The most asking rows kept to calibrate `lambda` on (an even spread of all of them).
const CALIBRATION_ROWS: usize = 4096;

/// How exactly [`Moment`] accumulates a Gram matrix: each batch is summed in f32 (see [`Moment::add`]).
const GRAM_ROUNDING: f64 = 1e-6;

/// Factor the normal matrix `a` (`[w, w]`) with `ridge` added to its diagonal. `K K^T` is accumulated in f32, so in
/// a direction where `lambda (C + eps I)` is below its rounding (a share near 1, edited rows far larger than the
/// preserved ones) `a` can factor as indefinite; the ridge then grows from that rounding, tenfold, until it factors,
/// up to [`MAX_RELATIVE_RIDGE`] of the mean diagonal.
fn factor_normal(a: &[f64], w: usize, ridge: f64) -> Result<Vec<f64>, String> {
    let scale = (0..w).map(|i| a[i * w + i]).sum::<f64>() / w.max(1) as f64;
    let mut ridge = ridge;
    loop {
        match linalg::cholesky(a, w, ridge) {
            Ok(factor) => return Ok(factor),
            Err(e) if ridge >= MAX_RELATIVE_RIDGE * scale => return Err(format!("the edit's normal matrix: {e}")),
            Err(_) => ridge = (ridge * 10.0).max(GRAM_ROUNDING * scale).min(MAX_RELATIVE_RIDGE * scale),
        }
    }
}

/// The logit change each row asks for (`[n, out]`): the wanted class raised
/// to `margin` above the best other class, or zero where it already is.
pub fn margin_changes(logits: &[f32], out: usize, wanted: &[u32], margin: f32) -> Result<Vec<f32>, String> {
    if out < 2 || logits.len() != wanted.len() * out {
        return Err(format!("{} logits are not {} rows of {out} classes", logits.len(), wanted.len()));
    }
    let mut changes = vec![0.0f32; logits.len()];
    for (r, (row, &w)) in logits.chunks(out).zip(wanted).enumerate() {
        let w = w as usize;
        if w >= out {
            return Err(format!("row {r} wants class {w} of {out}"));
        }
        let best_other = row.iter().enumerate().filter(|&(c, _)| c != w).map(|(_, &v)| v).fold(f32::NEG_INFINITY, f32::max);
        let need = best_other + margin - row[w];
        if need > 0.0 {
            changes[r * out + w] = need;
        }
    }
    Ok(changes)
}

/// How a readout edit went.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct ReadoutDiagnostics {
    /// Rows of the preserved corpus.
    pub preserved_rows: u64,
    /// Edited rows, and those of them that asked for a change.
    pub rows: u64,
    pub asking_rows: u64,
    /// The preservation weight solved at, and the ridge relative to the preserved moment's mean diagonal.
    pub lambda: f64,
    pub relative_ridge: f64,
    /// `||dW K - R|| / ||R||` over the edited rows: how much of what was asked is not written.
    pub residual_fraction: f64,
    /// `||dW||_F / ||W||_F`.
    pub relative_norm: f64,
}

/// The edited readout.
pub struct Edited {
    /// `W + dW`, `[out, in]`.
    pub weight: Vec<f32>,
    pub diagnostics: ReadoutDiagnostics,
}

/// One readout edit, gathered from the rows a model streams.
pub struct ReadoutEdit {
    out: usize,
    preserved: Moment,
    /// `K K^T` over the edited rows.
    edited: Moment,
    /// `R K^T`, `[out, width]`.
    target: Vec<f64>,
    /// `||R||^2`.
    target_energy: f64,
    asking_rows: u64,
    /// Every `stride`-th asking row, at most [`CALIBRATION_ROWS`].
    calibration: Vec<f32>,
    stride: u64,
}

impl ReadoutEdit {
    /// An edit of a readout with `out` classes over `width` inputs.
    pub fn new(out: usize, width: usize) -> Result<ReadoutEdit, String> {
        if out < 2 || width == 0 {
            return Err(format!("a readout of {out} classes over {width} inputs cannot be edited"));
        }
        Ok(ReadoutEdit { out, preserved: Moment::new(width), edited: Moment::new(width), target: vec![0.0; out * width], target_energy: 0.0, asking_rows: 0, calibration: Vec::new(), stride: 1 })
    }

    pub fn width(&self) -> usize {
        self.preserved.width
    }

    /// Add preserved rows (`[n, width]`): inputs whose outputs the edit keeps.
    pub fn preserve(&mut self, keys: &[f32]) -> Result<(), String> {
        self.check(keys, None)?;
        self.preserved.add(keys);
        Ok(())
    }

    /// Add edited rows (`[n, width]`) and the logit change each asks for
    /// (`[n, out]`, e.g. from [`margin_changes`]). Returns how many asked.
    pub fn add(&mut self, keys: &[f32], changes: &[f32]) -> Result<usize, String> {
        self.check(keys, Some(changes))?;
        let (w, out) = (self.width(), self.out);
        self.edited.add(keys);
        let mut asking = 0;
        for (k, r) in keys.chunks(w).zip(changes.chunks(out)) {
            if r.iter().all(|&c| c == 0.0) {
                continue;
            }
            asking += 1;
            for (o, &c) in r.iter().enumerate().filter(|(_, c)| **c != 0.0) {
                let c = f64::from(c);
                self.target_energy += c * c;
                for (t, &x) in self.target[o * w..(o + 1) * w].iter_mut().zip(k) {
                    *t += c * f64::from(x);
                }
            }
            if self.asking_rows.is_multiple_of(self.stride) {
                self.calibration.extend_from_slice(k);
                if self.calibration.len() / w >= 2 * CALIBRATION_ROWS {
                    // Keep every other one and sample half as often from now on.
                    self.calibration = self.calibration.chunks(w).step_by(2).flatten().copied().collect();
                    self.stride *= 2;
                }
            }
            self.asking_rows += 1;
        }
        Ok(asking)
    }

    fn check(&self, keys: &[f32], changes: Option<&[f32]>) -> Result<(), String> {
        let w = self.width();
        if !keys.len().is_multiple_of(w) {
            return Err(format!("{} key values are not whole rows of {w}", keys.len()));
        }
        if let Some(c) = changes {
            if c.len() != keys.len() / w * self.out {
                return Err(format!("{} rows ask for {} changes, not {} rows of {}", keys.len() / w, c.len(), keys.len() / w, self.out));
            }
        }
        if keys.iter().chain(changes.unwrap_or(&[])).any(|v| !v.is_finite()) {
            return Err("a key or a wanted change is not finite".into());
        }
        Ok(())
    }

    /// Solve the edit of `weight` (`[out, in]`): `share` (in (0, 1)) of the
    /// median asking row's change is written, the rest is the price of not
    /// moving the preserved outputs; `relative_ridge` is the ridge of the
    /// preserved moment (see [`Preservation::new`]).
    pub fn solve(&self, weight: &[f32], relative_ridge: f64, share: f64) -> Result<Edited, String> {
        let (w, out) = (self.width(), self.out);
        if weight.len() != out * w {
            return Err(format!("the readout holds {} values, not [{out}, {w}]", weight.len()));
        }
        if self.asking_rows == 0 {
            return Err("no row asks for a change: the readout already emits every wanted class".into());
        }
        let c = self.preserved.mean().map_err(|e| format!("the preserved corpus: {e}"))?;
        let pres = Preservation::new(&c, w, relative_ridge)?;
        let lambda = pres.lambda_for_share(&self.calibration, share)?;
        // A = lambda (C + eps I) + K K^T; dW's rows are A^-1 of R K^T's.
        let mut a = self.edited.total();
        for (v, &m) in a.iter_mut().zip(&c) {
            *v += lambda * m;
        }
        let factor = factor_normal(&a, w, lambda * pres.ridge)?;
        let mut dw = self.target.clone();
        linalg::cholesky_solve_rows(&factor, w, &mut dw);
        // ||dW K - R||^2 = sum_o dw_o^T (K K^T) dw_o - 2 dw_o . (R K^T)_o + ||R||^2.
        let kk = self.edited.total();
        let mut residual = self.target_energy;
        for o in 0..out {
            let d = &dw[o * w..(o + 1) * w];
            let quad: f64 = (0..w).map(|i| d[i] * kk[i * w..(i + 1) * w].iter().zip(d).map(|(g, x)| g * x).sum::<f64>()).sum();
            let cross: f64 = d.iter().zip(&self.target[o * w..(o + 1) * w]).map(|(x, t)| x * t).sum();
            residual += quad - 2.0 * cross;
        }
        let norm = |v: &mut dyn Iterator<Item = f64>| v.map(|x| x * x).sum::<f64>().sqrt();
        let base = norm(&mut weight.iter().map(|&x| f64::from(x)));
        let edited: Vec<f32> = weight.iter().zip(&dw).map(|(&x, &d)| (f64::from(x) + d) as f32).collect();
        Ok(Edited {
            diagnostics: ReadoutDiagnostics {
                preserved_rows: self.preserved.rows,
                rows: self.edited.rows,
                asking_rows: self.asking_rows,
                lambda,
                relative_ridge: pres.relative_ridge,
                residual_fraction: residual.max(0.0).sqrt() / self.target_energy.sqrt(),
                relative_norm: norm(&mut dw.iter().copied()) / base.max(f64::MIN_POSITIVE),
            },
            weight: edited,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matvec(w: &[f32], out: usize, x: &[f32]) -> Vec<f32> {
        let inn = x.len();
        (0..out).map(|o| (0..inn).map(|i| w[o * inn + i] * x[i]).sum()).collect()
    }

    #[test]
    fn margins_raise_only_the_wanted_class_and_only_where_needed() {
        let logits = [1.0, 3.0, 0.0, 5.0, 1.0, 0.0];
        let c = margin_changes(&logits, 3, &[0, 0], 1.0).unwrap();
        assert_eq!(c, vec![3.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert!(margin_changes(&logits, 3, &[0, 7], 1.0).is_err());
    }

    /// Many more edited rows than the readout is wide (noisy copies of three
    /// prototypes, as the frames of misread lines are) emit their wanted
    /// classes, and the preserved rows keep theirs: the change lives where the
    /// preserved inputs do not.
    #[test]
    fn an_edit_of_many_rows_corrects_them_and_keeps_the_preserved_ones() {
        let (inn, out) = (16usize, 5usize);
        let mut rng = data::rng::Lcg::new(7);
        let w = rng.vec_scaled(out * inn, 1.0);
        // Preserved inputs span the first 12 directions; the edited rows also reach the last 4.
        let preserved: Vec<Vec<f32>> = (0..200)
            .map(|_| {
                let mut x = rng.vec_scaled(inn, 1.0);
                x[12..].iter_mut().for_each(|v| *v = 0.0);
                x
            })
            .collect();
        let prototypes: Vec<Vec<f32>> = (0..3).map(|_| rng.vec_scaled(inn, 1.0)).collect();
        let wanted_of: Vec<u32> = prototypes.iter().map(|x| ((model::hostmath::argmax_row(&matvec(&w, out, x)) as usize + 1) % out) as u32).collect();
        let (mut rows, mut wanted) = (Vec::new(), Vec::new());
        for _ in 0..60 {
            for (p, &c) in prototypes.iter().zip(&wanted_of) {
                rows.push(p.iter().zip(rng.vec_scaled(inn, 0.05)).map(|(a, n)| a + n).collect::<Vec<f32>>());
                wanted.push(c);
            }
        }
        let logits: Vec<f32> = rows.iter().flat_map(|x| matvec(&w, out, x)).collect();
        let changes = margin_changes(&logits, out, &wanted, 2.0).unwrap();
        let mut ed = ReadoutEdit::new(out, inn).unwrap();
        ed.preserve(&preserved.concat()).unwrap();
        assert_eq!(ed.add(&rows.concat(), &changes).unwrap(), 180);
        let edited = ed.solve(&w, 1e-4, 0.99).unwrap();
        let right = rows.iter().zip(&wanted).filter(|(x, &c)| model::hostmath::argmax_row(&matvec(&edited.weight, out, x)) == c).count();
        assert!(right >= 176, "{right} of 180 edited rows emit their wanted class");
        let kept = preserved.iter().filter(|x| model::hostmath::argmax_row(&matvec(&edited.weight, out, x)) == model::hostmath::argmax_row(&matvec(&w, out, x))).count();
        assert!(kept >= 196, "{kept} of 200 preserved rows kept their class");
        let d = &edited.diagnostics;
        assert_eq!((d.rows, d.asking_rows, d.preserved_rows), (180, 180, 200));
        assert!(d.residual_fraction < 0.5, "{d:?}");
        assert!(ReadoutEdit::new(out, inn).unwrap().solve(&w, 1e-4, 0.99).is_err(), "an edit with nothing asked is refused");
    }

    /// A small preservation weight (a share near 1, a median asking row the
    /// preserved inputs already span) beside edited rows far larger than the
    /// rest leaves `lambda (C + eps I)` below the rounding of `K K^T` in the
    /// directions neither spans: the normal matrix still factors.
    #[test]
    fn a_share_near_one_beside_large_edited_rows_still_solves() {
        let (inn, out) = (48usize, 4usize);
        let mut rng = data::rng::Lcg::new(11);
        let w = rng.vec_scaled(out * inn, 1.0);
        let basis: Vec<Vec<f32>> = (0..6).map(|_| rng.vec_scaled(inn, 1.0)).collect();
        let span = |rng: &mut data::rng::Lcg, scale: f32| -> Vec<f32> {
            let c = rng.vec_scaled(basis.len(), scale);
            (0..inn).map(|i| basis.iter().zip(&c).map(|(b, a)| b[i] * a).sum()).collect()
        };
        let preserved: Vec<f32> = (0..64).flat_map(|_| span(&mut rng, 1.0)).collect();
        // Most asking rows are huge and off the preserved span; the median one is a preserved-like row.
        let mut rows: Vec<Vec<f32>> = (0..40).map(|_| rng.vec_scaled(inn, 1e4)).collect();
        rows.extend((0..41).map(|_| span(&mut rng, 1.0)));
        let changes: Vec<f32> = rows.iter().flat_map(|_| [1.0f32, 0.0, 0.0, 0.0]).collect();
        let mut ed = ReadoutEdit::new(out, inn).unwrap();
        ed.preserve(&preserved).unwrap();
        ed.add(&rows.concat(), &changes).unwrap();
        let edited = ed.solve(&w, 1e-4, 0.999).unwrap();
        assert!(edited.weight.iter().all(|v| v.is_finite()));
    }
}
