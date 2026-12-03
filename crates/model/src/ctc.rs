// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training sequence recognizers
// (text, speech) without frame-level alignments for its clients. If your team
// needs expertise in connectionist temporal classification then you can
// procure our services by sending an email to info@swedishembedded.com.

//! Connectionist temporal classification (Graves et al., 2006): the loss of a
//! label sequence under per-frame class scores, marginalised over every
//! alignment, and the decoders that turn frame scores back into a sequence.
//!
//! Class 0 is the blank. Logits are `[n, t, k]`. The device loss is the
//! `ctc_loss` kernel ([`CtcLoss`]); [`loss_and_grad`] is its host reference
//! (f64, the oracle the kernel and the gradient check are held to). Decoding
//! ([`greedy`], [`beam`]) runs on the host: it reads `t * k` scores per
//! sequence once, after the forward.

use gpu_core::{DeviceBuffer, Gpu, Step};

/// The kernel this module dispatches.
pub const KERNELS: &[&str] = &["ctc_loss"];

fn lse(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

fn log_softmax(row: &[f32]) -> Vec<f64> {
    let m = row.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64));
    let z = m + row.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln();
    row.iter().map(|&v| v as f64 - z).collect()
}

/// The loss `-log p(label | logits)` of one sequence and its gradient wrt the
/// `t x k` logits; `None` when no alignment of `t` frames yields `label`.
pub fn loss_and_grad(logits: &[f32], t: usize, k: usize, label: &[u32]) -> Option<(f64, Vec<f64>)> {
    assert_eq!(logits.len(), t * k, "logits must be t x k");
    let lp: Vec<Vec<f64>> = (0..t).map(|i| log_softmax(&logits[i * k..(i + 1) * k])).collect();
    let ext: Vec<usize> = (0..2 * label.len() + 1).map(|s| if s % 2 == 1 { label[s / 2] as usize } else { 0 }).collect();
    let s_len = ext.len();
    let ninf = f64::NEG_INFINITY;
    let skip = |s: usize| s >= 2 && s % 2 == 1 && ext[s] != ext[s - 2];
    let mut alpha = vec![vec![ninf; s_len]; t];
    let mut beta = vec![vec![ninf; s_len]; t];
    if t == 0 {
        return None;
    }
    for s in 0..s_len.min(2) {
        alpha[0][s] = lp[0][ext[s]];
    }
    for i in 1..t {
        for s in 0..s_len {
            let mut a = alpha[i - 1][s];
            if s >= 1 {
                a = lse(a, alpha[i - 1][s - 1]);
            }
            if skip(s) {
                a = lse(a, alpha[i - 1][s - 2]);
            }
            alpha[i][s] = if a == ninf { ninf } else { a + lp[i][ext[s]] };
        }
    }
    let mut logp = alpha[t - 1][s_len - 1];
    if s_len >= 2 {
        logp = lse(logp, alpha[t - 1][s_len - 2]);
    }
    if logp == ninf {
        return None;
    }
    // The path may end on the last label or the trailing blank.
    for b in beta[t - 1].iter_mut().skip(s_len.saturating_sub(2)) {
        *b = 0.0;
    }
    for i in (0..t - 1).rev() {
        for s in 0..s_len {
            let mut b = beta[i + 1][s] + lp[i + 1][ext[s]];
            if s + 1 < s_len {
                b = lse(b, beta[i + 1][s + 1] + lp[i + 1][ext[s + 1]]);
            }
            if s + 2 < s_len && skip(s + 2) {
                b = lse(b, beta[i + 1][s + 2] + lp[i + 1][ext[s + 2]]);
            }
            beta[i][s] = b;
        }
    }
    let mut grad = vec![0.0f64; t * k];
    for i in 0..t {
        for c in 0..k {
            grad[i * k + c] = lp[i][c].exp();
        }
        for s in 0..s_len {
            let g = alpha[i][s] + beta[i][s] - logp;
            if g > ninf {
                grad[i * k + ext[s]] -= g.exp();
            }
        }
    }
    Some((-logp, grad))
}

/// The most likely alignment of `label` to the `t` frames of `logits`
/// (`t x k`): the class each frame emits on the single best path that
/// collapses to `label` (Viterbi over the blank-extended label, the same
/// transitions as the loss). `None` when no path of `t` frames yields
/// `label`. What frame-level targets for a CTC model are read from (an edit
/// of its readout, a distillation target, a forced alignment of speech).
pub fn align(logits: &[f32], t: usize, k: usize, label: &[u32]) -> Option<Vec<u32>> {
    assert_eq!(logits.len(), t * k, "logits must be t x k");
    if t == 0 {
        return None;
    }
    let lp: Vec<Vec<f64>> = (0..t).map(|i| log_softmax(&logits[i * k..(i + 1) * k])).collect();
    let ext: Vec<usize> = (0..2 * label.len() + 1).map(|s| if s % 2 == 1 { label[s / 2] as usize } else { 0 }).collect();
    let s_len = ext.len();
    let ninf = f64::NEG_INFINITY;
    let skip = |s: usize| s >= 2 && s % 2 == 1 && ext[s] != ext[s - 2];
    let mut score = vec![vec![ninf; s_len]; t];
    let mut from = vec![vec![0usize; s_len]; t];
    for s in 0..s_len.min(2) {
        score[0][s] = lp[0][ext[s]];
    }
    for i in 1..t {
        for s in 0..s_len {
            let mut best = (score[i - 1][s], s);
            if s >= 1 && score[i - 1][s - 1] > best.0 {
                best = (score[i - 1][s - 1], s - 1);
            }
            if skip(s) && score[i - 1][s - 2] > best.0 {
                best = (score[i - 1][s - 2], s - 2);
            }
            if best.0 > ninf {
                score[i][s] = best.0 + lp[i][ext[s]];
                from[i][s] = best.1;
            }
        }
    }
    let last = &score[t - 1];
    let mut s = if s_len >= 2 && last[s_len - 2] > last[s_len - 1] { s_len - 2 } else { s_len - 1 };
    if last[s] == ninf {
        return None;
    }
    let mut path = vec![0u32; t];
    for i in (0..t).rev() {
        path[i] = ext[s] as u32;
        if i > 0 {
            s = from[i][s];
        }
    }
    Some(path)
}

/// The most likely frame classes, repeats merged, blanks removed.
pub fn greedy(logits: &[f32], t: usize, k: usize) -> Vec<u32> {
    let mut out = Vec::new();
    let mut prev = 0usize;
    for i in 0..t {
        let row = &logits[i * k..(i + 1) * k];
        let best = (0..k).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap_or(0);
        if best != 0 && best != prev {
            out.push(best as u32);
        }
        prev = best;
    }
    out
}

/// [`greedy`] with the best path's log-probability and the per-character
/// confidences [`beam`] reports.
pub fn greedy_decoded(logits: &[f32], t: usize, k: usize) -> Decoded {
    let labels = greedy(logits, t, k);
    let logp = (0..t).map(|i| log_softmax(&logits[i * k..(i + 1) * k]).into_iter().fold(f64::NEG_INFINITY, f64::max)).sum();
    let char_conf = peak_confidences(logits, t, k, &labels);
    Decoded { labels, logp, char_conf }
}

/// A decoded sequence: its classes, its log-probability under the model and
/// the probability of each emitted class at the frame it peaked in (a
/// per-character confidence).
#[derive(Clone, Debug, PartialEq)]
pub struct Decoded {
    pub labels: Vec<u32>,
    pub logp: f64,
    pub char_conf: Vec<f32>,
}

/// Prefix beam search of width `width`; `allow(prefix, class)` may forbid a
/// class after a prefix (a grammar), and is asked only about non-blank
/// extensions. Returns the beams best first.
pub fn beam(logits: &[f32], t: usize, k: usize, width: usize, allow: &dyn Fn(&[u32], u32) -> bool) -> Vec<Decoded> {
    type Beams = std::collections::HashMap<Vec<u32>, (f64, f64), std::hash::BuildHasherDefault<PrefixHasher>>;
    let ninf = f64::NEG_INFINITY;
    // prefix -> (log p ending in blank, log p ending in non-blank)
    let mut beams: Beams = Beams::default();
    beams.insert(Vec::new(), (0.0, ninf));
    for i in 0..t {
        let lp = log_softmax(&logits[i * k..(i + 1) * k]);
        // A class this far below the frame's best extends no prefix (see `PRUNE_NATS`).
        let floor = lp.iter().copied().fold(f64::NEG_INFINITY, f64::max) - PRUNE_NATS;
        let mut next = Beams::with_capacity_and_hasher(beams.len() * k, Default::default());
        for (prefix, &(pb, pnb)) in &beams {
            let total = lse(pb, pnb);
            let e = next.entry(prefix.clone()).or_insert((ninf, ninf));
            e.0 = lse(e.0, total + lp[0]);
            if let Some(&last) = prefix.last() {
                // Repeating the last class without a blank stays on the prefix.
                e.1 = lse(e.1, pnb + lp[last as usize]);
            }
            for c in 1..k as u32 {
                if lp[c as usize] < floor || !allow(prefix, c) {
                    continue;
                }
                let mut ext = prefix.clone();
                ext.push(c);
                let from = if prefix.last() == Some(&c) { pb } else { total };
                let e = next.entry(ext).or_insert((ninf, ninf));
                e.1 = lse(e.1, from + lp[c as usize]);
            }
        }
        let mut ranked: Vec<_> = next.into_iter().collect();
        ranked.sort_by(|a, b| lse(b.1 .0, b.1 .1).total_cmp(&lse(a.1 .0, a.1 .1)).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(width.max(1));
        beams = ranked.into_iter().collect();
    }
    let mut out: Vec<Decoded> = beams
        .into_iter()
        .map(|(labels, (pb, pnb))| {
            let char_conf = peak_confidences(logits, t, k, &labels);
            Decoded { labels, logp: lse(pb, pnb), char_conf }
        })
        .collect();
    out.sort_by(|a, b| b.logp.total_cmp(&a.logp).then_with(|| a.labels.cmp(&b.labels)));
    out
}

/// How far (in nats) below a frame's most likely class a class may be and still extend a beam prefix: one
/// e^-20 (2e-9) times as likely carries no prefix into the top beams in practice, and skipping the rest spares
/// the search most of its candidates on a confident frame. An approximation of the exact search, chosen so
/// that every reading of the OpenALPR br benchmark is unchanged.
const PRUNE_NATS: f64 = 20.0;

/// The hash of a beam's prefix (a short run of class ids): a multiply per word. A beam hashes every candidate
/// prefix of every frame, where the default SipHash was most of a constrained decode's time; the keys are the
/// model's own class sequences, so their layout in the table is not chosen by a caller.
#[derive(Default)]
struct PrefixHasher(u64);

impl std::hash::Hasher for PrefixHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.0 = (self.0.rotate_left(5) ^ u64::from_le_bytes(word)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }
}

/// For each class of `labels` in order, its highest softmax probability over
/// the frames from the previous class's peak on.
fn peak_confidences(logits: &[f32], t: usize, k: usize, labels: &[u32]) -> Vec<f32> {
    let probs: Vec<Vec<f64>> = (0..t).map(|i| log_softmax(&logits[i * k..(i + 1) * k]).into_iter().map(f64::exp).collect()).collect();
    let mut from = 0usize;
    labels
        .iter()
        .map(|&c| {
            let (at, best) = (from..t).map(|i| (i, probs[i][c as usize])).fold((from, 0.0), |acc, x| if x.1 > acc.1 { x } else { acc });
            from = (at + 1).min(t.saturating_sub(1));
            best as f32
        })
        .collect()
}

/// The device CTC loss over a batch of `n` sequences of up to `t` frames,
/// `k` classes and labels of up to `l_max` classes.
pub struct CtcLoss {
    kernel: usize,
    /// Logits (and the gradient) are `[n, k, t]`, a conv head's `[N, K, 1, T]`,
    /// rather than `[n, t, k]`.
    pub channels_first: bool,
    pub n: u32,
    pub t: u32,
    pub k: u32,
    pub l_max: u32,
    labels: DeviceBuffer,
    lens: DeviceBuffer,
    /// Per-sequence loss after [`Self::step`]; `-1` marks an impossible label.
    pub loss: DeviceBuffer,
    /// `dL/dlogits`, `[n, t, k]`, scaled by the step's `scale`.
    pub grad: DeviceBuffer,
    alpha: DeviceBuffer,
    beta: DeviceBuffer,
}

impl CtcLoss {
    pub fn new(gpu: &Gpu, n: u32, t: u32, k: u32, l_max: u32, channels_first: bool) -> Result<CtcLoss, String> {
        let kernel = gpu.kernel_index("ctc_loss").ok_or("this device was built without the ctc_loss kernel")?;
        let sw = (2 * l_max + 1) as u64;
        Ok(CtcLoss {
            kernel,
            channels_first,
            n,
            t,
            k,
            l_max,
            labels: gpu.storage((n * l_max.max(1)) as u64),
            lens: gpu.storage(2 * n as u64),
            loss: gpu.storage(n as u64),
            grad: gpu.storage((n * t * k) as u64),
            alpha: gpu.storage(n as u64 * t as u64 * sw),
            beta: gpu.storage(n as u64 * t as u64 * sw),
        })
    }

    /// Upload the batch's labels and frame counts.
    pub fn set_targets(&self, gpu: &Gpu, labels: &[Vec<u32>], frames: &[u32]) -> Result<(), String> {
        if labels.len() != self.n as usize || frames.len() != self.n as usize {
            return Err(format!("ctc: {} labels and {} frame counts for a batch of {}", labels.len(), frames.len(), self.n));
        }
        let mut flat = vec![0.0f32; (self.n * self.l_max.max(1)) as usize];
        let mut lens = vec![0.0f32; 2 * self.n as usize];
        for (i, (l, &f)) in labels.iter().zip(frames).enumerate() {
            if l.len() > self.l_max as usize || f > self.t {
                return Err(format!("ctc: sequence {i} has {} labels over {f} frames (limits {} and {})", l.len(), self.l_max, self.t));
            }
            if let Some(&bad) = l.iter().find(|&&c| c == 0 || c >= self.k) {
                return Err(format!("ctc: sequence {i} holds class {bad}, outside 1..{}", self.k));
            }
            for (j, &c) in l.iter().enumerate() {
                flat[i * self.l_max as usize + j] = c as f32;
            }
            lens[2 * i] = f as f32;
            lens[2 * i + 1] = l.len() as f32;
        }
        gpu.write_f32(&self.labels, &flat);
        gpu.write_f32(&self.lens, &lens);
        Ok(())
    }

    /// The dispatch computing [`Self::loss`] and [`Self::grad`] from `logits`.
    pub fn step(&self, gpu: &Gpu, logits: &DeviceBuffer, scale: f32) -> Step {
        gpu.step(
            self.kernel,
            &[logits, &self.labels, &self.lens, &self.loss, &self.grad, &self.alpha, &self.beta],
            &[self.n, self.t, self.k, self.l_max, gpu_core::f(scale), self.channels_first as u32],
            self.n,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn logits(t: usize, k: usize, seed: u64) -> Vec<f32> {
        data::rng::Lcg::new(seed).vec_scaled(t * k, 2.0)
    }

    /// Brute force: sum over every frame path that collapses to the label.
    fn brute_logp(z: &[f32], t: usize, k: usize, label: &[u32]) -> f64 {
        let lp: Vec<Vec<f64>> = (0..t).map(|i| log_softmax(&z[i * k..(i + 1) * k])).collect();
        let mut total = 0.0f64;
        let mut path = vec![0usize; t];
        loop {
            let mut collapsed = Vec::new();
            let mut prev = 0;
            for &c in &path {
                if c != 0 && c != prev {
                    collapsed.push(c as u32);
                }
                prev = c;
            }
            if collapsed == label {
                total += path.iter().enumerate().map(|(i, &c)| lp[i][c]).sum::<f64>().exp();
            }
            let mut i = 0;
            while i < t {
                path[i] += 1;
                if path[i] < k {
                    break;
                }
                path[i] = 0;
                i += 1;
            }
            if i == t {
                return total.ln();
            }
        }
    }

    #[test]
    fn the_loss_is_the_sum_over_every_alignment_including_repeats() {
        let (t, k) = (5, 3);
        for (seed, label) in [(1u64, vec![1u32, 2]), (2, vec![1, 1]), (3, vec![2]), (4, vec![])] {
            let z = logits(t, k, seed);
            let (loss, _) = loss_and_grad(&z, t, k, &label).unwrap();
            assert!((loss + brute_logp(&z, t, k, &label)).abs() < 1e-9, "label {label:?}");
        }
        // "AA" needs a blank between the two A frames: two frames cannot hold it.
        assert!(loss_and_grad(&logits(2, 3, 9), 2, 3, &[1, 1]).is_none());
        assert!(loss_and_grad(&logits(3, 3, 9), 3, 3, &[1, 1]).is_some());
    }

    #[test]
    fn the_gradient_matches_finite_differences() {
        let (t, k) = (6, 4);
        let label = [1u32, 3, 3, 2];
        let z = logits(t, k, 11);
        let (_, g) = loss_and_grad(&z, t, k, &label).unwrap();
        let h = 1e-3f32;
        for i in 0..t * k {
            let (mut a, mut b) = (z.clone(), z.clone());
            a[i] += h;
            b[i] -= h;
            let fd = (loss_and_grad(&a, t, k, &label).unwrap().0 - loss_and_grad(&b, t, k, &label).unwrap().0) / (2.0 * h as f64);
            assert!((fd - g[i]).abs() < 2e-4, "logit {i}: fd {fd} vs analytic {}", g[i]);
        }
    }

    #[test]
    fn the_kernel_matches_the_host_reference() {
        let gpu = Gpu::new_cpu(&[("ctc_loss", kernels::CTC_LOSS)]);
        let (n, t, k, l_max) = (4u32, 9u32, 5u32, 4u32);
        let labels = vec![vec![1u32, 2, 2, 4], vec![3], vec![1, 1, 1, 1], vec![]];
        let frames = vec![9u32, 6, 5, 9];
        let z = logits((n * t * k) as usize, 1, 5);
        // The same logits laid out [n, k, t] must give the same loss and the transposed gradient.
        let transpose = |v: &[f32], rows: usize, cols: usize| -> Vec<f32> {
            v.chunks(rows * cols).flat_map(|m| (0..cols).flat_map(move |c| (0..rows).map(move |r| m[r * cols + c]))).collect()
        };
        let run = |channels_first: bool| {
            let loss = CtcLoss::new(&gpu, n, t, k, l_max, channels_first).unwrap();
            loss.set_targets(&gpu, &labels, &frames).unwrap();
            let input = if channels_first { transpose(&z, t as usize, k as usize) } else { z.clone() };
            let zb = gpu.storage(z.len() as u64);
            gpu.write_f32(&zb, &input);
            gpu.submit(&[], &[loss.step(&gpu, &zb, 0.5)]);
            let grad = gpu.read(&loss.grad, (n * t * k) as usize);
            (gpu.read(&loss.loss, n as usize), if channels_first { transpose(&grad, k as usize, t as usize) } else { grad })
        };
        let (got_loss, got_grad) = run(false);
        let (cf_loss, cf_grad) = run(true);
        assert_eq!(got_loss, cf_loss);
        assert_eq!(got_grad, cf_grad);
        for i in 0..n as usize {
            let base = i * (t * k) as usize;
            let f = frames[i] as usize;
            let reference = loss_and_grad(&z[base..base + f * k as usize], f, k as usize, &labels[i]);
            match reference {
                None => {
                    // [1,1,1,1] needs 7 frames: five cannot hold it.
                    assert_eq!(got_loss[i], -1.0, "sequence {i}");
                    assert!(got_grad[base..base + (t * k) as usize].iter().all(|&g| g == 0.0));
                }
                Some((l, g)) => {
                    assert!((got_loss[i] as f64 - l).abs() < 1e-3 * l.max(1.0), "sequence {i}: {} vs {l}", got_loss[i]);
                    for j in 0..f * k as usize {
                        assert!((got_grad[base + j] as f64 - 0.5 * g[j]).abs() < 1e-4, "sequence {i} logit {j}");
                    }
                    assert!(got_grad[base + f * k as usize..base + (t * k) as usize].iter().all(|&g| g == 0.0), "frames past the input are untouched");
                }
            }
        }
    }

    #[test]
    fn an_alignment_collapses_to_its_label_and_follows_the_evidence() {
        // Frames that clearly say A A _ A B: the forced alignment of "AAB" keeps them, and
        // a label the frames contradict still gets a path that collapses to it.
        let k = 3;
        let frames = [1usize, 1, 0, 1, 2];
        let mut z = vec![0.0f32; frames.len() * k];
        for (i, &c) in frames.iter().enumerate() {
            z[i * k + c] = 4.0;
        }
        assert_eq!(align(&z, 5, k, &[1, 1, 2]).unwrap(), vec![1, 1, 0, 1, 2]);
        let forced = align(&z, 5, k, &[2, 2]).unwrap();
        let mut collapsed = Vec::new();
        let mut prev = 0;
        for &c in &forced {
            if c != 0 && c != prev {
                collapsed.push(c);
            }
            prev = c;
        }
        assert_eq!(collapsed, vec![2, 2]);
        assert!(align(&z[..2 * k], 2, k, &[1, 1]).is_none(), "AA needs three frames");
    }

    #[test]
    fn greedy_merges_repeats_and_keeps_blank_separated_doubles() {
        // Frames: A A _ A B B _ -> "AAB"
        let k = 3;
        let frames = [1usize, 1, 0, 1, 2, 2, 0];
        let mut z = vec![0.0f32; frames.len() * k];
        for (i, &c) in frames.iter().enumerate() {
            z[i * k + c] = 5.0;
        }
        assert_eq!(greedy(&z, frames.len(), k), vec![1, 1, 2]);
        let beams = beam(&z, frames.len(), k, 8, &|_, _| true);
        assert_eq!(beams[0].labels, vec![1, 1, 2]);
        assert_eq!(beams[0].char_conf.len(), 3);
    }

    #[test]
    fn beam_search_finds_the_sequence_greedy_misses_and_honours_a_grammar() {
        // Two frames, classes {_, A, B}. Greedy picks the per-frame max (_ then _ -> ""),
        // but "A" collects probability over three alignments (A_, _A, AA).
        let z = [0.0f32, -0.1, -5.0, 0.0, -0.1, -5.0];
        assert_eq!(greedy(&z, 2, 3), Vec::<u32>::new());
        assert_eq!(beam(&z, 2, 3, 4, &|_, _| true)[0].labels, vec![1]);
        let no_a = beam(&z, 2, 3, 4, &|_, c| c != 1);
        assert!(no_a.iter().all(|d| !d.labels.contains(&1)));
    }
}
