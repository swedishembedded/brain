// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! Qwen4 as a direct-edit target: the edit seams (`model::editing::EditSeams`) of the trainable model
//! ([`crate::train::finetune::Qwen4Train`], the host trainer's forward and backward), so `modelopt::edit` (the target
//! search, the moments, the preservation-constrained solve and the measurement) runs on it unchanged, and the SDK's
//! editor and the served `edit` job reach it through the architecture's trainer like any other family's.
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
//! Where the build runs. On the host the model is held as f32 parameters (every tensor the trainer holds), so a host
//! edit applies to a checkpoint that fits host memory in f32: the tiny and synthetic configurations and the real-weight
//! slices. On a device (`Qwen4Train::lora_stored`, the registered trainer's build over a release held as stored, every
//! layer resident or streamed one at a time) the seams are the device trainer's (`crate::train::device`'s `edit`):
//! a capture is one forward of every asked row through the layers it needs, an override replaces the rows in the
//! device forward and reads their gradient from a backward through the layers above the boundary only, and the edited
//! linear keeps its stored encoding with the edit's f32 difference added to every product. Neither decodes the base:
//! an edit's read of the linear it changes decodes that one tensor. A capture runs only the layers it needs; no weight
//! gradient is computed for an override. The MoE selection and the QSA selection are the forward's own for every
//! override value, as they are in the served forward.

use std::cell::RefCell;
use std::collections::BTreeSet;

use model::editing::{EditSeams, Position, Tap};

use crate::train::finetune::{Override, Qwen4Train};
use crate::train::net::{MlpTap, Probe};

/// The leaf of each layer's shared expert down projection: the MLP output an association edit writes into.
pub const MLP_OUTPUT_LEAF: &str = "shared_down";

/// The layer of the edit site stored as `name`, or why it is not one.
fn site_layer(train: &Qwen4Train<'_>, name: &str) -> Result<usize, String> {
    let not_a_site = || format!("qwen4exp edit: {name} is not an edit site (each layer's shared expert down projection is)");
    let layer = name.strip_prefix("blocks.").and_then(|r| r.strip_suffix(".mlp.shared_expert.down.weight")).ok_or_else(not_a_site)?;
    let layer: usize = layer.parse().map_err(|_| not_a_site())?;
    let layers = train.text().num_hidden_layers;
    if layer >= layers {
        return Err(format!("qwen4exp edit: {name} is past the model's {layers} layers"));
    }
    Ok(layer)
}

fn capture(train: &Qwen4Train<'_>, taps: &[Tap<'_>], positions: &[Position]) -> Result<Vec<Vec<f32>>, String> {
    let text = train.text();
    let (width, hc, layers) = (train.width(), text.hc.count, text.num_hidden_layers);
    let sff = text.moe.shared_expert_intermediate_size;
    let mut depth = 0usize;
    let mut sites: Vec<Option<usize>> = Vec::with_capacity(taps.len());
    for tap in taps {
        match *tap {
            Tap::Residual(b) if b <= layers => {
                depth = depth.max(b);
                sites.push(None);
            }
            Tap::Residual(b) => return Err(format!("qwen4exp edit: residual boundary {b} is past the last ({layers})")),
            Tap::LinearInput(name) | Tap::WriteGains(name) => {
                let layer = site_layer(train, name)?;
                depth = depth.max(layer + 1);
                sites.push(Some(layer));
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
    let rows: BTreeSet<usize> = positions.iter().map(|&(r, _)| r as usize).collect();
    let tokens = capture_rows(train, &rows, positions)?;
    if train.is_on_device() {
        return device_capture(train, &Asked { taps, sites: &sites, widths: &widths, depth }, positions, &rows, &tokens);
    }
    train.with_net(|net| {
        for (r, tokens) in rows.iter().zip(&tokens) {
            let mine: Vec<(usize, usize)> = positions.iter().enumerate().filter(|(_, p)| p.0 as usize == *r).map(|(i, p)| (i, p.1 as usize)).collect();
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
                    if *site != Some(t.layer) {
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
            net.read_layers(tokens, depth, &mut Probe { replace: None, boundary: Some(&mut on_boundary), mlp: Some(&mut on_mlp) })?;
        }
        Ok(())
    })?;
    Ok(out.into_inner())
}

/// Each row of the batch `rows` names, up to its last asked position or its last scored one, whichever is later (as far
/// as the scoring forward runs the row: a row's values do not depend on later positions): the tokens a capture runs.
fn capture_rows(train: &Qwen4Train<'_>, rows: &BTreeSet<usize>, positions: &[Position]) -> Result<Vec<Vec<u32>>, String> {
    rows.iter()
        .map(|&r| {
            if r >= train.rows {
                return Err(format!("qwen4exp edit: sequence {r} of a batch of {}", train.rows));
            }
            let (tokens, _, scored) = train.row(r)?;
            let len = positions.iter().filter(|p| p.0 as usize == r).map(|p| p.1 as usize + 1).max().expect("a row with positions").max(scored);
            if len > train.block {
                return Err(format!("qwen4exp edit: position {} is past the block of {}", len - 1, train.block));
            }
            Ok(tokens[..len].to_vec())
        })
        .collect()
}

/// [`capture`] on the device the build runs on: every row in one forward through the layers the taps need (a streamed
/// base loads each layer once for all of them).
/// What a capture reads: the taps, the layer of each site tap, each tap's width and the layers the forward runs.
struct Asked<'a, 't> {
    taps: &'a [Tap<'t>],
    sites: &'a [Option<usize>],
    widths: &'a [usize],
    depth: usize,
}

fn device_capture(train: &Qwen4Train<'_>, asked: &Asked<'_, '_>, positions: &[Position], rows: &BTreeSet<usize>, tokens: &[Vec<u32>]) -> Result<Vec<Vec<f32>>, String> {
    let Asked { taps, sites, widths, depth } = *asked;
    let boundaries: BTreeSet<usize> = taps.iter().filter_map(|t| if let Tap::Residual(b) = t { Some(*b) } else { None }).collect();
    let layers: BTreeSet<usize> = sites.iter().flatten().copied().collect();
    let got = train.device_capture(tokens, depth, &boundaries, &layers).expect("the build runs on a device")?;
    let order: Vec<usize> = rows.iter().copied().collect();
    let mut out: Vec<Vec<f32>> = widths.iter().map(|w| vec![0.0f32; positions.len() * w]).collect();
    for (slot, ((tap, site), &w)) in taps.iter().zip(sites).zip(widths).enumerate() {
        for (i, &(r, p)) in positions.iter().enumerate() {
            let seq = order.iter().position(|&o| o == r as usize).expect("every position's row ran");
            let source = match (tap, site) {
                (Tap::Residual(b), _) => &got.boundaries[&(seq, *b)],
                (Tap::LinearInput(_), Some(l)) => &got.keys[&(seq, *l)],
                (_, Some(l)) => &got.gains[&(seq, *l)],
                _ => unreachable!("every site tap has its layer"),
            };
            let p = p as usize;
            out[slot][i * w..(i + 1) * w].copy_from_slice(&source[p * w..(p + 1) * w]);
        }
    }
    Ok(out)
}

impl EditSeams for Qwen4Train<'_> {
    fn residual_width(&self) -> usize {
        self.width()
    }

    fn boundaries(&self) -> usize {
        self.text().num_hidden_layers + 1
    }

    fn mlp_output_leaf(&self) -> &'static str {
        MLP_OUTPUT_LEAF
    }

    fn capture(&self, taps: &[Tap<'_>], positions: &[Position]) -> Result<Vec<Vec<f32>>, String> {
        capture(self, taps, positions)
    }

    fn set_residual_override(&mut self, at: Option<(usize, u32)>) -> Result<(), String> {
        let layers = self.text().num_hidden_layers;
        let width = self.width();
        *self.ovr.borrow_mut() = match at {
            None => None,
            Some((boundary, _)) if boundary > layers => return Err(format!("qwen4exp edit: residual boundary {boundary} is past the last ({layers})")),
            Some((_, 0)) => return Err("qwen4exp edit: a residual override of no rows".into()),
            Some((boundary, rows)) => {
                let rows = rows as usize;
                Some(Override { boundary, rows, positions: Vec::new(), values: Vec::new(), grad: RefCell::new(vec![0.0; rows * width]) })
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
