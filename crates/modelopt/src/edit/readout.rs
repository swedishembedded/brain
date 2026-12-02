// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for correcting a deployed model's
// specific mistakes without retraining it, for its clients. If your team needs
// expertise in direct model editing then you can procure our services by
// sending an email to info@swedishembedded.com.

//! Readout edits: the final linear map of a model (`logits = W f + b`, a
//! classifier, a CTC head, a detector's class head, a language model's
//! unembedding) changed so chosen feature rows produce chosen classes, by the
//! same constrained least-squares solve as knowledge editing ([`super::solve`]):
//! the least change of `W`, measured on the second moment of a preserved
//! corpus's features, that writes the requested change of each edited row's
//! logits.
//!
//! The model supplies the rows: each is one position's readout input (a
//! frame of a text line, an anchor of an image, a token of a sequence) with
//! its current logits and the class it should emit there (for a CTC model,
//! the class [`model::ctc::align`] puts there on the best path to the true
//! label). [`margin_changes`] turns those into the change each row asks for:
//! the wanted class raised to a margin above the best other one, nothing for
//! a row that already emits it with that margin. A row asking for no change
//! still constrains the solve, which keeps it where it is.

use super::moments::Moment;
use super::solve::{solve, Diagnostics, Preservation};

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

/// The edited readout and how the solve went.
pub struct Edited {
    /// `W + dW`, `[out, in]`.
    pub weight: Vec<f32>,
    pub diagnostics: Diagnostics,
    /// Rows that asked for a change.
    pub changed_rows: usize,
}

/// What a readout edit preserves and how hard.
pub struct Preserve<'a> {
    /// The second moment of the readout's inputs over the preserved corpus.
    pub moment: &'a Moment,
    /// The ridge relative to the moment's mean diagonal (see [`Preservation::new`]).
    pub relative_ridge: f64,
    /// The share of the median edited row's change the solve writes (in (0, 1));
    /// the rest is the price of not moving the preserved outputs.
    pub share: f64,
}

/// Edit the readout `weight` (`[out, in]`) so each row of `keys` (`[n, in]`)
/// moves its logits by the matching row of `changes` (`[n, out]`), keeping its
/// outputs on the preserved corpus.
pub fn edit(weight: &[f32], out: usize, keys: &[f32], changes: &[f32], preserve: &Preserve<'_>) -> Result<Edited, String> {
    let width = preserve.moment.width;
    let pres = Preservation::new(&preserve.moment.mean()?, width, preserve.relative_ridge)?;
    let n = keys.len() / width.max(1);
    let asking: Vec<f32> = (0..n).filter(|&r| changes[r * out..(r + 1) * out].iter().any(|&c| c != 0.0)).flat_map(|r| keys[r * width..(r + 1) * width].to_vec()).collect();
    if asking.is_empty() {
        return Err("no row asks for a change: the readout already emits every wanted class".into());
    }
    let lambda = pres.lambda_for_share(&asking, preserve.share)?;
    let update = solve(weight, out, keys, changes, &pres, lambda)?;
    let mut w = weight.to_vec();
    for o in 0..out {
        for i in 0..width {
            let delta: f32 = (0..update.rank).map(|r| update.b[o * update.rank + r] * update.a[r * width + i]).sum();
            w[o * width + i] += delta;
        }
    }
    Ok(Edited { weight: w, diagnostics: update.diagnostics, changed_rows: asking.len() / width })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matvec(w: &[f32], out: usize, x: &[f32]) -> Vec<f32> {
        let inn = x.len();
        (0..out).map(|o| (0..inn).map(|i| w[o * inn + i] * x[i]).sum()).collect()
    }

    fn argmax(v: &[f32]) -> usize {
        (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap()
    }

    #[test]
    fn margins_raise_only_the_wanted_class_and_only_where_needed() {
        let logits = [1.0, 3.0, 0.0, 5.0, 1.0, 0.0];
        let c = margin_changes(&logits, 3, &[0, 0], 1.0).unwrap();
        assert_eq!(c, vec![3.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert!(margin_changes(&logits, 3, &[0, 7], 1.0).is_err());
    }

    /// The edited rows emit their wanted classes, and the preserved rows keep
    /// theirs: the change lives where the preserved inputs do not.
    #[test]
    fn an_edit_corrects_its_rows_and_keeps_the_preserved_ones() {
        let (inn, out) = (16usize, 5usize);
        let mut rng = data::rng::Lcg::new(7);
        let w = rng.vec_scaled(out * inn, 1.0);
        // Preserved inputs span the first 12 directions; the rows edited also reach the last 4.
        let preserved: Vec<Vec<f32>> = (0..200)
            .map(|_| {
                let mut x = rng.vec_scaled(inn, 1.0);
                x[12..].iter_mut().for_each(|v| *v = 0.0);
                x
            })
            .collect();
        let mut moment = Moment::new(inn);
        moment.add(&preserved.concat());
        let edits: Vec<Vec<f32>> = (0..3).map(|_| rng.vec_scaled(inn, 1.0)).collect();
        let logits: Vec<f32> = edits.iter().flat_map(|x| matvec(&w, out, x)).collect();
        let wanted: Vec<u32> = edits.iter().map(|x| ((argmax(&matvec(&w, out, x)) + 1) % out) as u32).collect();
        let changes = margin_changes(&logits, out, &wanted, 2.0).unwrap();
        let edited = edit(&w, out, &edits.concat(), &changes, &Preserve { moment: &moment, relative_ridge: 1e-4, share: 0.99 }).unwrap();
        for (x, &c) in edits.iter().zip(&wanted) {
            assert_eq!(argmax(&matvec(&edited.weight, out, x)) as u32, c);
        }
        let kept = preserved.iter().filter(|x| argmax(&matvec(&edited.weight, out, x)) == argmax(&matvec(&w, out, x))).count();
        assert!(kept >= 196, "{kept} of 200 preserved rows kept their class");
        assert_eq!(edited.changed_rows, 3);
    }
}
