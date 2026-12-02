// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements evaluation protocols that make text-spotting
// recognition results comparable and honest for its clients. If your team needs
// expertise in measuring detection and OCR pipelines then you can procure our
// services by sending an email to info@swedishembedded.com.

//! Box overlap, greedy one-to-one matching and average precision.

/// Intersection over union of two `[x, y, w, h]` boxes.
pub fn iou(a: &[f32; 4], b: &[f32; 4]) -> f64 {
    let [ax, ay, aw, ah] = a.map(f64::from);
    let [bx, by, bw, bh] = b.map(f64::from);
    let iw = ((ax + aw).min(bx + bw) - ax.max(bx)).max(0.0);
    let ih = ((ay + ah).min(by + bh) - ay.max(by)).max(0.0);
    let inter = iw * ih;
    let union = aw * ah + bw * bh - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// For each prediction (`boxes`, `scores` aligned) the truth box it matches, if any. Predictions
/// are taken by descending score (ties in input order); each takes the unmatched truth box of
/// highest IoU and matches when that IoU reaches `threshold`.
pub fn match_image(
    truth: &[[f32; 4]],
    boxes: &[[f32; 4]],
    scores: &[f32],
    threshold: f64,
) -> Vec<Option<usize>> {
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let mut taken = vec![false; truth.len()];
    let mut matches = vec![None; boxes.len()];
    for p in order {
        let best = (0..truth.len())
            .filter(|&t| !taken[t])
            .map(|t| (t, iou(&boxes[p], &truth[t])))
            .filter(|&(_, overlap)| overlap >= threshold)
            .fold(None, |best: Option<(usize, f64)>, cand| match best {
                Some((_, o)) if o >= cand.1 => best,
                _ => Some(cand),
            });
        if let Some((t, _)) = best {
            taken[t] = true;
            matches[p] = Some(t);
        }
    }
    matches
}

/// COCO-style average precision from predictions ranked by descending score (`true` = true
/// positive): precision made monotone from the right, sampled at 101 recall points. `None` when
/// there is no truth.
pub fn average_precision(ranked: &[bool], truth_count: usize) -> Option<f64> {
    if truth_count == 0 {
        return None;
    }
    let mut tp = 0usize;
    // (true positives so far, precision) after each prediction.
    let mut curve: Vec<(usize, f64)> = ranked
        .iter()
        .enumerate()
        .map(|(i, &hit)| {
            tp += usize::from(hit);
            (tp, tp as f64 / (i + 1) as f64)
        })
        .collect();
    for i in (0..curve.len().saturating_sub(1)).rev() {
        curve[i].1 = curve[i].1.max(curve[i + 1].1);
    }
    let sum: f64 = (0..=100)
        .map(|point| {
            let needed = (point as f64 / 100.0 * truth_count as f64 - 1e-9)
                .ceil()
                .max(0.0) as usize;
            curve
                .iter()
                .find(|&&(hits, _)| hits >= needed)
                .map_or(0.0, |&(_, p)| p)
        })
        .sum();
    Some(sum / 101.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iou_of_identical_disjoint_and_half_overlapping_boxes() {
        let a = [0.0, 0.0, 10.0, 10.0];
        assert_eq!(iou(&a, &a), 1.0);
        assert_eq!(iou(&a, &[20.0, 0.0, 10.0, 10.0]), 0.0);
        assert!((iou(&a, &[5.0, 0.0, 10.0, 10.0]) - 1.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn the_higher_score_claims_the_truth_first() {
        let truth = [[0.0, 0.0, 10.0, 10.0]];
        let boxes = [[1.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]];
        assert_eq!(
            match_image(&truth, &boxes, &[0.5, 0.9], 0.5),
            [None, Some(0)]
        );
    }

    #[test]
    fn precision_is_interpolated_at_101_recall_points() {
        // Hit then miss over two truths: precision 1 up to recall 0.5 (51 points).
        let ap = average_precision(&[true, false], 2).unwrap();
        assert!((ap - 51.0 / 101.0).abs() < 1e-12);
        assert_eq!(average_precision(&[], 3), Some(0.0));
        assert_eq!(average_precision(&[true], 0), None);
        assert_eq!(average_precision(&[true, true], 2), Some(1.0));
    }
}
