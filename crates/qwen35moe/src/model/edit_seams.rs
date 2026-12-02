// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! Qwen3.5-MoE's [`EditSeams`]: the activations a direct weight edit is solved from, read between the layers of the
//! forward, and a residual override at any boundary.
//!
//! The layer's MLP is a routed mixture of experts plus a sigmoid-gated shared expert, and the edit target is the shared
//! expert's down projection: it sees every row (a routed expert sees only the rows routed to it), so a key edited at
//! it holds wherever the prompt is. A layer's activations are held only until the next layer starts on a recomputing
//! build, so a capture reads them through the forward's per-layer tap, right after the layer that owns them ran. The
//! residual stream keeps one buffer per boundary and is read once the whole forward has run. The routed experts'
//! inputs are not offered: each is a routed subset of rows.
//!
//! A residual override replaces rows of the stream a layer wrote, right after that layer in the forward, and takes
//! those rows' gradient from the complete gradient of the same boundary ahead of the layer's backward
//! ([`model::editing::RowOverride`]).

use gpu_core::DeviceBuffer;
use model::editing::{EditSeams, Position, RowOverride, Tap};
use model::saved::SavedFormat;

use super::{LayerTrainActs, MixerActs, Qwen35};
use crate::config::LayerType;

/// Which activation of a layer is a linear's input.
#[derive(Clone, Copy, Debug)]
enum Input {
    /// The normed layer input: every projection of the token mixer that reads it.
    MixerNorm,
    /// The gated norm of a Gated-DeltaNet recurrence (`out_proj`'s input).
    GdnGated,
    /// The gated attention context (`o_proj`'s input).
    AttnContext,
    /// The normed mid-stream: the shared expert's `gate` and `up`.
    MlpNorm,
    /// The shared expert's SwiGLU product scaled by its sigmoid gate: what multiplies `down`'s weight in the residual
    /// write, `sigmoid(gate_logit(x)) * h`. The gate is a per-row scalar, so a change `dW` of the weight writes
    /// `dW` times exactly this key, which is what an edit solves for.
    SharedEffective,
}

/// A linear's input: its layer, activation and width.
#[derive(Clone, Copy)]
struct LinearInput {
    layer: usize,
    input: Input,
    width: usize,
}

impl Qwen35 {
    fn refuse_edit(&self, what: &str) -> Result<(), String> {
        if self.res.format() != SavedFormat::F32 {
            return Err(format!("qwen35moe: {what} reads the residual stream, which this build keeps in a narrow format"));
        }
        if !self.shard.is_whole(self.cfg.n_layers as usize) {
            return Err(format!("qwen35moe: {what} needs the whole model in one build, not a pipeline stage"));
        }
        if self.streamed.is_some() {
            return Err(format!("qwen35moe: {what} needs every layer on the device, not a layer-streamed build's window"));
        }
        Ok(())
    }

    fn linear_input(&self, name: &str) -> Result<LinearInput, String> {
        let not_a_linear = || format!("qwen35moe: {name} is not a linear an edit can read the input of");
        let rest = name.strip_prefix("blocks.").ok_or_else(not_a_linear)?;
        let (layer, tail) = rest.split_once('.').ok_or_else(not_a_linear)?;
        let layer: usize = layer.parse().map_err(|_| not_a_linear())?;
        if layer >= self.cfg.n_layers as usize {
            return Err(format!("qwen35moe: {name} is past the model's {} layers", self.cfg.n_layers));
        }
        let c = &self.cfg;
        let (d, sff) = (c.d_model as usize, c.shared_expert_intermediate_size as usize);
        let ty = c.layer_types()[layer];
        let (wants, input, width) = match tail {
            "linear_attn.in_proj_qkv.weight" | "linear_attn.in_proj_z.weight" | "linear_attn.in_proj_b.weight" | "linear_attn.in_proj_a.weight" => (LayerType::Linear, Input::MixerNorm, d),
            "linear_attn.out_proj.weight" => (LayerType::Linear, Input::GdnGated, c.linear_value_dim() as usize),
            "self_attn.q_proj.weight" | "self_attn.k_proj.weight" | "self_attn.v_proj.weight" => (LayerType::Full, Input::MixerNorm, d),
            "self_attn.o_proj.weight" => (LayerType::Full, Input::AttnContext, c.q_dim() as usize),
            "mlp.shared_expert.gate.weight" | "mlp.shared_expert.up.weight" => (ty, Input::MlpNorm, d),
            "mlp.shared_expert.down.weight" => (ty, Input::SharedEffective, sff),
            _ => return Err(not_a_linear()),
        };
        if wants != ty {
            return Err(format!("qwen35moe: {name} names a {wants:?}-attention linear of a {ty:?} layer"));
        }
        Ok(LinearInput { layer, input, width })
    }

    /// The physical rows of `positions`: sequences are `t` rows apart (this model trims nothing).
    fn edit_rows(&self, positions: &[Position]) -> Result<Vec<u32>, String> {
        positions
            .iter()
            .map(|&(seq, pos)| {
                if seq >= self.b || pos >= self.t {
                    Err(format!("qwen35moe: position ({seq}, {pos}) is outside the batch of {} rows of {}", self.b, self.t))
                } else {
                    Ok(seq * self.t + pos)
                }
            })
            .collect()
    }

    /// Rows `rows` of a `width`-wide buffer, read in one span.
    fn read_rows(&self, buf: &DeviceBuffer, width: usize, rows: &[u32]) -> Vec<f32> {
        let (Some(&lo), Some(&hi)) = (rows.iter().min(), rows.iter().max()) else { return Vec::new() };
        let mut span = vec![0.0f32; (hi - lo + 1) as usize * width];
        self.gpu.read_into(buf, u64::from(lo) * width as u64, &mut span);
        rows.iter().flat_map(|&r| span[(r - lo) as usize * width..(r - lo + 1) as usize * width].iter().copied()).collect()
    }

    /// The input `input` names, at `rows`, of the layer whose activations are `acts`.
    fn read_input(&self, acts: &LayerTrainActs, want: LinearInput, rows: &[u32]) -> Vec<f32> {
        let buf = match (want.input, &acts.mixer) {
            (Input::MixerNorm, _) => &acts.xn1,
            (Input::GdnGated, MixerActs::Gdn(g)) => &g.gated,
            (Input::AttnContext, MixerActs::Gqa(g)) => &g.ctx_gated,
            (Input::MlpNorm, _) => &acts.moe.xn2,
            (Input::SharedEffective, _) => {
                let mut h = self.read_rows(&acts.moe.sh_h, want.width, rows);
                let gate = self.read_rows(&acts.moe.sh_gate_scalar, 1, rows);
                h.chunks_mut(want.width).zip(gate).for_each(|(row, g)| row.iter_mut().for_each(|v| *v *= g));
                return h;
            }
            (input, _) => unreachable!("qwen35moe: {input:?} was checked against the layer's type before the forward"),
        };
        self.read_rows(buf, want.width, rows)
    }
}

impl EditSeams for Qwen35 {
    fn residual_width(&self) -> usize {
        self.cfg.d_model as usize
    }

    fn boundaries(&self) -> usize {
        self.cfg.n_layers as usize + 1
    }

    fn mlp_output_leaf(&self) -> &'static str {
        "shared_down"
    }

    fn capture(&self, taps: &[Tap<'_>], positions: &[Position]) -> Result<Vec<Vec<f32>>, String> {
        self.refuse_edit("an activation capture")?;
        let rows = self.edit_rows(positions)?;
        let boundaries = self.boundaries();
        let mut wanted: Vec<Option<LinearInput>> = Vec::with_capacity(taps.len());
        for tap in taps {
            wanted.push(match *tap {
                Tap::Residual(b) if b < boundaries => None,
                Tap::Residual(b) => return Err(format!("qwen35moe: residual boundary {b} is past the last ({})", boundaries - 1)),
                Tap::WriteGains(name) => return Err(format!("qwen35moe: the residual stream is one copy, so {name} writes into it with no gains")),
                Tap::LinearInput(name) => {
                    if !self.is_train {
                        return Err(format!("qwen35moe: reading the input of {name} needs a training build, whose forward keeps the layers' activations"));
                    }
                    Some(self.linear_input(name)?)
                }
            });
        }
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); taps.len()];
        self.run_forward_hooked(&mut |_| {}, &mut |layer, acts| {
            for (slot, want) in wanted.iter().enumerate() {
                if let Some(want) = want.filter(|w| w.layer == layer) {
                    out[slot] = self.read_input(acts, want, &rows);
                }
            }
        });
        let d = self.residual_width();
        for (slot, tap) in taps.iter().enumerate() {
            if let Tap::Residual(b) = *tap {
                out[slot] = self.read_rows(&self.res[b], d, &rows);
            }
        }
        Ok(out)
    }

    fn set_residual_override(&mut self, at: Option<(usize, u32)>) -> Result<(), String> {
        self.refuse_edit("a residual override")?;
        self.residual_override = match at {
            None => None,
            Some((boundary, rows)) => {
                if boundary == 0 || boundary >= self.boundaries() {
                    return Err(format!("qwen35moe: a residual override goes past the embedding, at boundaries 1..={}; got {boundary}", self.boundaries() - 1));
                }
                if rows == 0 {
                    return Err("qwen35moe: a residual override of no rows".into());
                }
                if !self.is_train {
                    return Err("qwen35moe: a residual override reads its gradient back, which needs a training build".into());
                }
                Some(RowOverride::new(&self.gpu, boundary, rows, self.cfg.d_model)?)
            }
        };
        // While the override is set the backward computes only the residual gradient it reads: every weight is
        // withdrawn from the optimizer (a frozen weight takes no gradient), and returned when it is removed.
        if self.residual_override.is_some() && self.override_frozen.is_empty() {
            self.override_frozen = self.ps.trainable.iter().map(|(n, _)| n.clone()).collect();
            self.ps.freeze_where(|_| true);
        } else if self.residual_override.is_none() {
            let frozen = std::mem::take(&mut self.override_frozen);
            self.ps.thaw_where(|n| frozen.iter().any(|f| f == n));
        }
        Ok(())
    }

    fn write_override(&self, positions: &[Position], values: &[f32]) -> Result<(), String> {
        let over = self.residual_override.as_ref().ok_or("qwen35moe: no residual override is set")?;
        over.write(&self.gpu, &self.edit_rows(positions)?, values).map_err(|e| format!("qwen35moe: {e}"))
    }

    fn override_grad(&self) -> Result<Vec<f32>, String> {
        let over = self.residual_override.as_ref().ok_or("qwen35moe: no residual override is set")?;
        Ok(over.read_grad(&self.gpu))
    }
}
