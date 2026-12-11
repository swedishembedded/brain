// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! Qwen4 as a direct-edit target: the host trainer's forward and backward ([`crate::train::Net`]) as
//! `model::editing::Editable`, so `modelopt::edit` (the target search, the moments, the preservation-constrained solve
//! and the measurement) runs on it unchanged.
//!
//! # What a residual row is
//!
//! The decoder carries **four gated streams** per token (`hc_count`), flattened to `hc * hidden` words. An edit's
//! residual row is that whole flattened stream, not one copy:
//!
//! - **`Tap::Residual(l)`** is the stream *entering* layer `l` (boundary `l`), the tensor the serving forward traces as
//!   `layers.{l}.in`: before the layer's PLE write, so a PLE layer's contribution is part of what the override feeds.
//!   Boundary `0` is the embedding repeated into every stream, the last boundary the head mixer's input.
//! - **The edited linear** is each layer's shared expert `down` (`blocks.{l}.mlp.shared_expert.down.weight`, leaf
//!   [`MLP_OUTPUT_LEAF`]). It sees every row, where a routed expert sees only the rows routed to it, so a key edited at
//!   it holds wherever the prompt is. Its **key** (`Tap::LinearInput`) is the shared expert's SwiGLU product times its
//!   sigmoid gate: what multiplies the weight in the MoE block's output, so `dW` writes exactly `dW key`. The product
//!   is computed from the MLP sublayer's mixed read (`hc_norm`, then the gated mean over streams), which is what the
//!   sublayer is fed; the read itself is the input of the router and of the shared `gate` and `up`, not of the linear
//!   written, so it is not offered as a key.
//! - **The value** is that linear's output, the block's contribution. The MLP gated residual writes it into every
//!   stream `g` as `x_g + inject_g * block_out`, so a change `dy` of the output moves stream `g` by `inject_g * dy`:
//!   `Tap::WriteGains` is `inject` of that layer's `mlp_hyper_connection`, `[positions, hc]`. `modelopt::edit` already
//!   solves for a stream of several copies through those gains (the precedent is DeepSeek V4.1's `hc = 4`), so a wanted
//!   change of the stream is written as the output change that comes closest to it.
//!
//! # What it runs on
//!
//! The model is held as f32 [`Params`] on the host (every tensor the trainer holds), so an edit applies to a
//! checkpoint that fits host memory in f32: the tiny and synthetic configurations and the real-weight slices, not the
//! 35B release. A capture runs only the layers it needs. A residual override replaces rows of one boundary in the
//! forward and reads their gradient from a backward that stops at that boundary (the layers below do not depend on
//! the replaced rows); no weight gradient is computed. The MoE selection and the QSA selection are the forward's own
//! for every override value, as they are in the served forward.

use std::cell::{Cell, Ref, RefCell};
use std::collections::BTreeMap;

use model::adapter::LinearSite;
use model::editing::{EditSeams, Editable, Position, Tap};
use model::saved::SavedPolicy;
use model::training::TokenObjectives;
use model::IGNORE;

use crate::config::TextConfig;
use crate::train::lora::{sites, LoraTargets};
use crate::train::net::{MlpTap, Net, Probe, Replace, Tape};
use crate::train::Params;
use crate::weights::Weights;

/// The leaf of each layer's shared expert down projection: the MLP output an association edit writes into.
pub const MLP_OUTPUT_LEAF: &str = "shared_down";

/// The residual override: rows replaced at one boundary, and their gradient from the latest backward.
struct Override {
    boundary: usize,
    rows: usize,
    positions: Vec<Position>,
    values: Vec<f32>,
    grad: RefCell<Vec<f32>>,
}

/// One sequence's forward kept for its backward while an override is set.
struct Saved {
    row: usize,
    tokens: Vec<u32>,
    tape: Tape<f32>,
    dlogits: Vec<f32>,
}

/// A site tap's layer.
struct SiteTap {
    layer: usize,
}

/// A Qwen4 text decoder as an edit target (module doc): a batch of `rows` sequences of up to `block` tokens.
pub struct Qwen4Editor<'t> {
    text: TextConfig,
    params: RefCell<Params<f32>>,
    table: &'t dyn Weights,
    rows: usize,
    block: usize,
    batch: RefCell<(Vec<u32>, Vec<u32>)>,
    logprobs: RefCell<Vec<f32>>,
    weights: RefCell<Option<Vec<f32>>>,
    denominator: Cell<Option<f32>>,
    ovr: RefCell<Option<Override>>,
    saved: RefCell<Vec<Saved>>,
}

impl<'t> Qwen4Editor<'t> {
    /// An editor over `params` (every tensor the trainer holds, [`crate::train::load`]) with the PLE rows from `table`,
    /// for batches of `rows` sequences of up to `block` tokens.
    pub fn new(text: &TextConfig, params: Params<f32>, table: &'t dyn Weights, rows: usize, block: usize) -> Result<Self, String> {
        if rows == 0 || block == 0 {
            return Err(format!("qwen4exp edit: a batch of {rows} rows of {block} tokens"));
        }
        let editor = Qwen4Editor { text: text.clone(), params: RefCell::new(params), table, rows, block, batch: RefCell::new((Vec::new(), Vec::new())), logprobs: RefCell::new(Vec::new()), weights: RefCell::new(None), denominator: Cell::new(None), ovr: RefCell::new(None), saved: RefCell::new(Vec::new()) };
        if let Some(site) = editor.linear_sites().iter().find(|s| !editor.params.borrow().contains(&s.name)) {
            return Err(format!("qwen4exp edit: the parameters hold no {}", site.name));
        }
        Ok(editor)
    }

    /// The parameters as edited so far.
    pub fn params(&self) -> Ref<'_, Params<f32>> {
        self.params.borrow()
    }

    fn width(&self) -> usize {
        self.text.hc.count * self.text.hidden_size
    }

    /// The layer a tap's linear belongs to, or why it is not an edit site.
    fn site_tap(&self, name: &str) -> Result<SiteTap, String> {
        let not_a_site = || format!("qwen4exp edit: {name} is not an edit site (each layer's shared expert down projection is)");
        let layer = name.strip_prefix("blocks.").and_then(|r| r.strip_suffix(".mlp.shared_expert.down.weight")).ok_or_else(not_a_site)?;
        let layer: usize = layer.parse().map_err(|_| not_a_site())?;
        if layer >= self.text.num_hidden_layers {
            return Err(format!("qwen4exp edit: {name} is past the model's {} layers", self.text.num_hidden_layers));
        }
        Ok(SiteTap { layer })
    }

    /// Row `r` of the batch: its tokens, its targets, and how many positions a forward must run (through the last
    /// scored one; 0 when nothing is scored).
    fn row(&self, r: usize) -> Result<(Vec<u32>, Vec<u32>, usize), String> {
        let b = self.batch.borrow();
        let span = r * self.block..(r + 1) * self.block;
        let (tokens, targets) = (&b.0[span.clone()], &b.1[span]);
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= self.text.vocab_size) {
            return Err(format!("qwen4exp edit: token id {t} is outside the {}-token vocabulary", self.text.vocab_size));
        }
        let len = targets.iter().rposition(|&t| t != IGNORE).map_or(0, |p| p + 1);
        Ok((tokens.to_vec(), targets.to_vec(), len))
    }

    /// The loss denominator of the batch set: the caller's, else its scored tokens.
    fn denom(&self) -> f32 {
        self.denominator.get().unwrap_or_else(|| self.batch.borrow().1.iter().filter(|&&t| t != IGNORE).count().max(1) as f32)
    }

    fn forward_impl(&self) -> Result<f32, String> {
        let params = self.params.borrow();
        let net = Net::new(&self.text, &params, None, self.table);
        let (width, vocab) = (self.width(), self.text.vocab_size);
        let denom = f64::from(self.denom());
        let ovr = self.ovr.borrow();
        let loss_weights = self.weights.borrow();
        let mut saved = self.saved.borrow_mut();
        saved.clear();
        let mut logprobs = vec![0.0f32; self.rows * self.block];
        let mut loss = 0.0f64;
        for r in 0..self.rows {
            let (tokens, targets, len) = self.row(r)?;
            if len == 0 {
                continue;
            }
            let replace = ovr.as_ref().map(|o| Replace { boundary: o.boundary, rows: o.positions.iter().enumerate().filter(|(_, p)| p.0 as usize == r).map(|(i, p)| (p.1 as usize, &o.values[i * width..(i + 1) * width])).collect() });
            let tape = net.forward(&tokens[..len], None, SavedPolicy::Keep, &mut Probe { replace, boundary: None, mlp: None })?;
            let wanted: Vec<Option<u32>> = targets[..len].iter().map(|&t| (t != IGNORE).then_some(t)).collect();
            let weights: Vec<f64> = (0..len).map(|p| loss_weights.as_ref().map_or(1.0, |w| f64::from(w[r * self.block + p]))).collect();
            let (sum, dlogits) = net.weighted_ce(tape.logits(), &wanted, &weights, denom);
            loss += sum / denom;
            for (p, target) in wanted.iter().enumerate() {
                if let Some(target) = target {
                    let row = &tape.logits()[p * vocab..(p + 1) * vocab];
                    let mx = row.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
                    let lse = mx + row.iter().map(|&x| (x - mx).exp()).sum::<f32>().ln();
                    logprobs[r * self.block + p] = row[*target as usize] - lse;
                }
            }
            if ovr.is_some() {
                saved.push(Saved { row: r, tokens: tokens[..len].to_vec(), tape, dlogits });
            }
        }
        *self.logprobs.borrow_mut() = logprobs;
        Ok(loss as f32)
    }

    fn backward_impl(&self) -> Result<(), String> {
        let ovr = self.ovr.borrow();
        let o = ovr.as_ref().ok_or("qwen4exp edit: a backward reads only a residual override's gradient; none is set")?;
        let params = self.params.borrow();
        let net = Net::new(&self.text, &params, None, self.table);
        let width = self.width();
        let mut grad = vec![0.0f32; o.rows * width];
        for sv in self.saved.borrow().iter() {
            let mine: Vec<(usize, usize)> = o.positions.iter().enumerate().filter(|(_, p)| p.0 as usize == sv.row && (p.1 as usize) < sv.tokens.len()).map(|(i, p)| (i, p.1 as usize)).collect();
            if mine.is_empty() {
                continue;
            }
            // no weight is trained: an empty gradient set computes only the streams' gradient
            let dx = net.backward(&sv.tokens, &sv.tape, &sv.dlogits, &mut Params::new(BTreeMap::new()), o.boundary)?;
            for (i, p) in mine {
                grad[i * width..(i + 1) * width].copy_from_slice(&dx[p * width..(p + 1) * width]);
            }
        }
        *o.grad.borrow_mut() = grad;
        Ok(())
    }

    fn capture_impl(&self, taps: &[Tap<'_>], positions: &[Position]) -> Result<Vec<Vec<f32>>, String> {
        let (width, hc, layers) = (self.width(), self.text.hc.count, self.text.num_hidden_layers);
        let sff = self.text.moe.shared_expert_intermediate_size;
        let mut depth = 0usize;
        let mut sites: Vec<Option<SiteTap>> = Vec::with_capacity(taps.len());
        for tap in taps {
            match *tap {
                Tap::Residual(b) if b <= layers => {
                    depth = depth.max(b);
                    sites.push(None);
                }
                Tap::Residual(b) => return Err(format!("qwen4exp edit: residual boundary {b} is past the last ({layers})")),
                Tap::LinearInput(name) | Tap::WriteGains(name) => {
                    let site = self.site_tap(name)?;
                    depth = depth.max(site.layer + 1);
                    sites.push(Some(site));
                }
            }
        }
        let widths: Vec<usize> = taps
            .iter()
            .map(|tap| match tap {
                Tap::Residual(_) => width,
                Tap::LinearInput(_) => sff,
                Tap::WriteGains(_) => hc,
            })
            .collect();
        let out: RefCell<Vec<Vec<f32>>> = RefCell::new(widths.iter().map(|w| vec![0.0f32; positions.len() * w]).collect());
        let rows: std::collections::BTreeSet<usize> = positions.iter().map(|&(r, _)| r as usize).collect();
        let params = self.params.borrow();
        let net = Net::new(&self.text, &params, None, self.table);
        for r in rows {
            if r >= self.rows {
                return Err(format!("qwen4exp edit: sequence {r} of a batch of {}", self.rows));
            }
            let (tokens, _, scored) = self.row(r)?;
            let mine: Vec<(usize, usize)> = positions.iter().enumerate().filter(|(_, p)| p.0 as usize == r).map(|(i, p)| (i, p.1 as usize)).collect();
            // as far as the scoring forward runs the row: a row's values do not depend on later positions
            let len = mine.iter().map(|&(_, p)| p + 1).max().expect("a row with positions").max(scored);
            if len > self.block {
                return Err(format!("qwen4exp edit: position {} is past the block of {}", len - 1, self.block));
            }
            let mut on_boundary = |at: usize, x: &[f32]| {
                let mut out = out.borrow_mut();
                for (slot, tap) in taps.iter().enumerate() {
                    if matches!(tap, Tap::Residual(b) if *b == at) {
                        for &(i, p) in &mine {
                            out[slot][i * width..(i + 1) * width].copy_from_slice(&x[p * width..(p + 1) * width]);
                        }
                    }
                }
            };
            let mut on_mlp = |t: MlpTap<'_, f32>| {
                let mut out = out.borrow_mut();
                for (slot, (tap, site)) in taps.iter().zip(&sites).enumerate() {
                    if !site.as_ref().is_some_and(|s| s.layer == t.layer) {
                        continue;
                    }
                    let (source, w) = match tap {
                        Tap::LinearInput(_) => (&t.shared_key[..], sff),
                        _ => (t.inject, hc),
                    };
                    for &(i, p) in &mine {
                        out[slot][i * w..(i + 1) * w].copy_from_slice(&source[p * w..(p + 1) * w]);
                    }
                }
            };
            net.read_layers(&tokens[..len], depth, &mut Probe { replace: None, boundary: Some(&mut on_boundary), mlp: Some(&mut on_mlp) })?;
        }
        Ok(out.into_inner())
    }
}

impl Editable for Qwen4Editor<'_> {
    fn set_batch(&self, batch: model::Batch) {
        let model::Batch::Lm { tokens, targets } = batch else { panic!("qwen4exp edit: only a causal-LM batch") };
        assert!(tokens.len() == self.rows * self.block && targets.len() == tokens.len(), "qwen4exp edit: a batch of {} tokens for {} rows of {}", tokens.len(), self.rows, self.block);
        *self.batch.borrow_mut() = (tokens.to_vec(), targets.to_vec());
        *self.weights.borrow_mut() = None;
        self.denominator.set(None);
        self.saved.borrow_mut().clear();
    }

    fn forward(&self) -> f32 {
        self.forward_impl().unwrap_or_else(|e| panic!("{e}"))
    }

    fn backward(&self) {
        self.backward_impl().unwrap_or_else(|e| panic!("{e}"))
    }

    fn zero_grads(&self) {
        if let Some(o) = self.ovr.borrow().as_ref() {
            o.grad.borrow_mut().iter_mut().for_each(|v| *v = 0.0);
        }
    }

    fn token_objectives(&self) -> Option<&dyn TokenObjectives> {
        Some(self)
    }

    fn token_objectives_mut(&mut self) -> Option<&mut dyn TokenObjectives> {
        Some(self)
    }

    fn edit_seams(&self) -> Option<&dyn EditSeams> {
        Some(self)
    }

    fn edit_seams_mut(&mut self) -> Option<&mut dyn EditSeams> {
        Some(self)
    }

    fn linear_sites(&self) -> Vec<LinearSite> {
        sites(&self.text, LoraTargets::default()).into_iter().filter(|s| s.leaf == MLP_OUTPUT_LEAF).collect()
    }

    fn read_weight(&self, name: &str) -> Vec<f32> {
        self.site_tap(name).unwrap_or_else(|e| panic!("{e}"));
        self.params.borrow().get(name).unwrap_or_else(|e| panic!("{e}")).to_vec()
    }

    fn write_weight(&self, name: &str, data: &[f32]) {
        self.site_tap(name).unwrap_or_else(|e| panic!("{e}"));
        let mut params = self.params.borrow_mut();
        let w = params.get_mut(name).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(w.len(), data.len(), "qwen4exp edit: {name} holds {} values, not {}", w.len(), data.len());
        w.copy_from_slice(data);
    }
}

impl TokenObjectives for Qwen4Editor<'_> {
    fn enable_weighted_loss(&mut self) {}

    fn batch_token_logprobs(&self) -> Vec<f32> {
        self.logprobs.borrow().clone()
    }

    fn set_loss_weights(&self, weights: &[f32]) {
        assert_eq!(weights.len(), self.rows * self.block, "qwen4exp edit: one loss weight per position of the batch");
        *self.weights.borrow_mut() = Some(weights.to_vec());
    }

    fn set_loss_denominator(&self, tokens: f32) {
        self.denominator.set(Some(tokens));
    }

    fn set_logit_scale(&mut self, scale: f32) {
        assert!(scale == 1.0, "qwen4exp edit: the head's logits are not scaled (asked {scale})");
    }
}

impl EditSeams for Qwen4Editor<'_> {
    fn residual_width(&self) -> usize {
        self.width()
    }

    fn boundaries(&self) -> usize {
        self.text.num_hidden_layers + 1
    }

    fn mlp_output_leaf(&self) -> &'static str {
        MLP_OUTPUT_LEAF
    }

    fn capture(&self, taps: &[Tap<'_>], positions: &[Position]) -> Result<Vec<Vec<f32>>, String> {
        self.capture_impl(taps, positions)
    }

    fn set_residual_override(&mut self, at: Option<(usize, u32)>) -> Result<(), String> {
        self.saved.borrow_mut().clear();
        *self.ovr.borrow_mut() = match at {
            None => None,
            Some((boundary, _)) if boundary > self.text.num_hidden_layers => return Err(format!("qwen4exp edit: residual boundary {boundary} is past the last ({})", self.text.num_hidden_layers)),
            Some((_, 0)) => return Err("qwen4exp edit: a residual override of no rows".into()),
            Some((boundary, rows)) => {
                let rows = rows as usize;
                Some(Override { boundary, rows, positions: Vec::new(), values: Vec::new(), grad: RefCell::new(vec![0.0; rows * self.width()]) })
            }
        };
        Ok(())
    }

    fn write_override(&self, positions: &[Position], values: &[f32]) -> Result<(), String> {
        let width = self.width();
        let mut ovr = self.ovr.borrow_mut();
        let o = ovr.as_mut().ok_or("qwen4exp edit: no residual override is set")?;
        if positions.len() != o.rows || values.len() != o.rows * width {
            return Err(format!("the override replaces {} rows of {width}; got {} positions and {} values", o.rows, positions.len(), values.len()));
        }
        if let Some(&(r, p)) = positions.iter().find(|&&(r, p)| r as usize >= self.rows || p as usize >= self.block) {
            return Err(format!("qwen4exp edit: position ({r}, {p}) is outside the batch of {} rows of {}", self.rows, self.block));
        }
        o.positions = positions.to_vec();
        o.values = values.to_vec();
        Ok(())
    }

    fn override_grad(&self) -> Result<Vec<f32>, String> {
        Ok(self.ovr.borrow().as_ref().ok_or("qwen4exp edit: no residual override is set")?.grad.borrow().clone())
    }
}
