// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements direct knowledge editing of deployed language models from their quantized releases
// for its clients. If your team needs expertise in changing what a 35B sparse model knows without converting or
// retraining it, you can procure our services by sending an email to info@swedishembedded.com.

//! What a direct weight edit reads and overrides of the device trainer, so an edit runs over a base held as the release
//! stores it (every layer resident, or streamed one layer at a time) and never decodes the base to f32:
//!
//! - **capture** ([`DeviceTrainer::capture`]): a forward through the first layers an edit needs, reading the streams
//!   entering chosen layers (the boundaries, all `hc` copies, before a PLE layer's write), and per chosen layer the
//!   shared expert's key (its SwiGLU product times its sigmoid gate) and the MLP gated residual's write gains
//!   (`2 sigmoid(inject)`), the host trainer's `MlpTap`;
//! - **residual override** ([`DeviceTrainer::forward_rows_replacing`], [`DeviceTrainer::replaced_rows_grad`]): rows of
//!   the streams at one boundary replaced in a forward, and the loss gradient of those rows from a backward that runs
//!   only the layers above the boundary and computes no trained tensor's gradient;
//! - **the write**: [`DeviceTrainer::write_weight`] keeps an edited stored linear as its stored value plus an f32
//!   difference every product adds.

use std::collections::{BTreeSet, HashMap};

use gpu_core::DeviceBuffer;

use super::{DeviceTrainer, LayerActs, Row, Seq, IGNORE};

/// Rows of the streams replaced at one boundary in a forward: `(sequence, position, values)`, each `hc * hidden`
/// values, the sequence an index into the forward's rows.
#[derive(Clone, Debug, Default)]
pub struct RowReplacement {
    pub boundary: usize,
    pub rows: Vec<(usize, usize, Vec<f32>)>,
}

/// What [`DeviceTrainer::capture`] read, keyed by `(sequence, boundary or layer)`, each `[tokens, width]` row-major.
#[derive(Debug, Default)]
pub struct Captured {
    /// The streams entering the layer (`hc * hidden` wide).
    pub boundaries: HashMap<(usize, usize), Vec<f32>>,
    /// The layer's shared expert key (`shared_expert_intermediate_size` wide).
    pub keys: HashMap<(usize, usize), Vec<f32>>,
    /// The gain with which each stream takes the layer's MLP output (`hc` wide).
    pub gains: HashMap<(usize, usize), Vec<f32>>,
}

/// What one forward does beyond running the layers: how deep it runs, which rows it replaces, what it reads.
pub(super) struct LayerProbe<'p> {
    pub(super) depth: usize,
    replace: Option<&'p RowReplacement>,
    /// Whether the forward started at the replaced boundary from streams an earlier forward reached.
    resumed: bool,
    read: Option<(&'p BTreeSet<usize>, &'p BTreeSet<usize>, &'p mut Captured)>,
}

impl<'p> LayerProbe<'p> {
    /// Every one of `layers`, `replace`'s rows put in place, nothing read.
    pub(super) fn whole(layers: usize, replace: Option<&'p RowReplacement>) -> LayerProbe<'p> {
        LayerProbe { depth: layers, replace, resumed: false, read: None }
    }

    /// For a forward that replaces rows: the replaced boundary and a copy of the streams every sequence reached there
    /// in an earlier forward ([`DeviceTrainer::reached`]), when every one is held; the forward starts there.
    pub(super) fn resume(&mut self, t: &DeviceTrainer, seqs: &[Seq]) -> Option<(usize, Vec<DeviceBuffer>)> {
        let at = self.replace.map(|r| r.boundary).filter(|&b| b > 0 && b <= self.depth)?;
        let width = (t.text.hc.count * t.text.hidden_size) as u32;
        let reached = t.reached.borrow();
        let held: Vec<&DeviceBuffer> = seqs.iter().map(|s| reached.get(&(at, s.row.tokens.clone()))).collect::<Option<_>>()?;
        let xs = held.iter().zip(seqs).map(|(x, s)| t.copied(x, s.rows * width)).collect();
        self.resumed = true;
        Some((at, xs))
    }

    /// At boundary `at`: the replacement rows written into the streams `xs` (the streams kept first, for a later
    /// forward to resume from), then the streams read when asked.
    pub(super) fn reach(&mut self, t: &DeviceTrainer, seqs: &[Seq], xs: &[DeviceBuffer], at: usize) -> Result<(), String> {
        let width = t.text.hc.count * t.text.hidden_size;
        if let Some(r) = self.replace.filter(|r| r.boundary == at) {
            if !self.resumed {
                let mut reached = t.reached.borrow_mut();
                for (seq, x) in seqs.iter().zip(xs) {
                    reached.insert((at, seq.row.tokens.clone()), t.copied(x, seq.rows * width as u32));
                }
            }
            let mut steps = Vec::with_capacity(r.rows.len());
            let mut held = Vec::with_capacity(r.rows.len());
            for (seq, pos, values) in &r.rows {
                let rows = seqs.get(*seq).map(|s| s.rows as usize).ok_or_else(|| format!("qwen4exp edit: a replaced row of sequence {seq} in a batch of {}", seqs.len()))?;
                if *pos >= rows || values.len() != width {
                    return Err(format!("qwen4exp edit: a replaced row at position {pos} of {rows} with {} values for streams of {width}", values.len()));
                }
                let src = t.g.storage_init("qwen4exp_edit_row", values);
                steps.push(t.copy_rows(&src, &xs[*seq], 1, width as u32, (width as u32, 0), (width as u32, (pos * width) as u32)));
                held.push(src);
            }
            t.g.submit(&[], &steps);
            t.g.flush();
            drop(held);
        }
        if let Some((bounds, _, out)) = self.read.as_mut() {
            if bounds.contains(&at) {
                for (i, (seq, x)) in seqs.iter().zip(xs).enumerate() {
                    out.boundaries.insert((i, at), t.g.read(x, seq.rows as usize * width));
                }
            }
        }
        Ok(())
    }

    /// After layer `layer` of sequence `seq` ran: its shared expert key and write gains, when asked.
    pub(super) fn ran(&mut self, t: &DeviceTrainer, i: usize, seq: &Seq, layer: usize, a: &LayerActs) {
        let Some((_, layers, out)) = self.read.as_mut() else { return };
        if !layers.contains(&layer) {
            return;
        }
        out.keys.insert((i, layer), a.moe.shared_key(t, seq.rows));
        let hc = t.text.hc.count;
        let logits = t.g.read(a.mlp.inject.as_ref().expect("an MLP residual injects"), seq.rows as usize * hc);
        out.gains.insert((i, layer), logits.iter().map(|&q| 2.0 / (1.0 + (-q).exp())).collect());
    }
}

impl DeviceTrainer<'_> {
    /// A forward of each of `tokens` through the layers below `depth`, reading the streams entering each layer in
    /// `boundaries` (`depth` itself included: the streams the last layer run leaves) and the shared expert key and MLP
    /// write gains of each layer in `layers` (each below `depth`). Nothing is kept for a backward.
    pub fn capture(&mut self, tokens: &[Vec<u32>], depth: usize, boundaries: &BTreeSet<usize>, layers: &BTreeSet<usize>) -> Result<Captured, String> {
        let total = self.text.num_hidden_layers;
        if depth > total || boundaries.iter().any(|&b| b > depth) || layers.iter().any(|&l| l >= depth) {
            return Err(format!("qwen4exp edit: a capture through {depth} of {total} layers reading boundaries {boundaries:?} and layers {layers:?}"));
        }
        let rows = tokens.iter().map(|t| Row { tokens: t.clone(), targets: vec![IGNORE; t.len()], weights: vec![0.0; t.len()] }).collect();
        let seqs = self.sequences(rows)?;
        let mut out = Captured::default();
        let saved = std::mem::replace(&mut self.saved, model::saved::SavedPolicy::Recompute);
        let run = {
            let mut probe = LayerProbe { depth, replace: None, resumed: false, read: Some((boundaries, layers, &mut out)) };
            self.forward(&seqs, None, &mut probe).map(drop)
        };
        self.saved = saved;
        run?;
        Ok(out)
    }

    /// [`Self::forward_rows`] with `replace`'s rows in place of the streams at its boundary; the pass is held for
    /// [`Self::replaced_rows_grad`].
    pub fn forward_rows_replacing(&mut self, rows: Vec<Row>, denom: f64, replace: &RowReplacement) -> Result<(f64, Vec<Vec<f32>>), String> {
        if replace.boundary > self.text.num_hidden_layers {
            return Err(format!("qwen4exp edit: residual boundary {} is past the last ({})", replace.boundary, self.text.num_hidden_layers));
        }
        self.forward_rows_with(rows, denom, Some(replace))
    }

    /// The backward of the latest [`Self::forward_rows_replacing`] through the layers above its boundary only (the
    /// replaced rows do not depend on the layers below), no trained tensor's gradient computed: each sequence's loss
    /// gradient of the streams at the boundary, `[tokens, hc * hidden]`.
    pub fn replaced_rows_grad(&mut self) -> Result<Vec<Vec<f32>>, String> {
        let pending = self.pending.take().ok_or("qwen4exp edit: a backward without a forward before it")?;
        let stop = pending.replaced.ok_or("qwen4exp edit: the latest forward replaced no rows")?;
        self.input_only.set(true);
        let run = self.run_backward_to(&pending, stop);
        self.input_only.set(false);
        let width = self.text.hc.count * self.text.hidden_size;
        Ok(run?.iter().zip(&pending.seqs).map(|(d, seq)| self.g.read(d, seq.rows as usize * width)).collect())
    }

    /// A copy of the first `words` of `x`.
    fn copied(&self, x: &DeviceBuffer, words: u32) -> DeviceBuffer {
        let out = self.g.storage(u64::from(words));
        self.g.submit(&[], &[self.copy_rows(x, &out, 1, words, (words, 0), (words, 0))]);
        out
    }

    /// The edits written into stored linears ([`Self::write_weight`]), by name.
    pub fn edited(&self) -> Vec<String> {
        let mut names: Vec<String> = self.deltas.borrow().keys().cloned().collect();
        names.sort();
        names
    }
}
