// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! Qwen3.5's [`EditSeams`]: the activations a direct weight edit is solved from,
//! read between the layers of one forward, and a residual override at any
//! boundary.
//!
//! The model is a hybrid: a Gated-DeltaNet layer feeds `in_proj_*` the normed
//! input and `out_proj` the gated norm of its recurrence, a full-attention layer
//! feeds `q/k/v_proj` the normed input and `o_proj` the gated context; every
//! layer's MLP takes the normed mid-stream into `gate`/`up` and the SwiGLU
//! product into `down`. A layer's activations are held only until the next layer
//! starts on a recomputing build, so a capture reads them through the forward's
//! per-layer tap, right after the layer that owns them ran. The residual stream
//! keeps one buffer per boundary and is read once the whole forward has run.
//!
//! A residual override replaces rows of `res[boundary]` right after layer
//! `boundary - 1` wrote them, and in the backward takes those rows' gradient
//! out of the boundary's residual gradient (then zeroes them, since a replaced
//! row does not depend on the layers below).

use gpu_core::DeviceBuffer;
use model::editing::{EditSeams, Position, RowOverride, Tap};

use super::{LayerTrainActs, MixerActs, MlpSaved, Qwen35};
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
    MlpNorm,
    MlpHidden,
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
        if self.res_saved.is_some() {
            return Err(format!("qwen35: {what} reads the residual stream, which this build keeps in a narrow format"));
        }
        if !self.shard.is_whole(self.cfg.n_layers as usize) {
            return Err(format!("qwen35: {what} needs the whole model in one build, not a pipeline stage"));
        }
        if self.resident.is_some() {
            return Err(format!("qwen35: {what} needs every layer on the device, not a resident fine-tune's window"));
        }
        Ok(())
    }

    fn linear_input(&self, name: &str) -> Result<LinearInput, String> {
        let not_a_linear = || format!("qwen35: {name} is not a linear an edit can read the input of");
        let rest = name.strip_prefix("blocks.").ok_or_else(not_a_linear)?;
        let (layer, tail) = rest.split_once('.').ok_or_else(not_a_linear)?;
        let layer: usize = layer.parse().map_err(|_| not_a_linear())?;
        if layer >= self.cfg.n_layers as usize {
            return Err(format!("qwen35: {name} is past the model's {} layers", self.cfg.n_layers));
        }
        let c = &self.cfg;
        let (d, ff) = (c.d_model as usize, c.intermediate_size as usize);
        let ty = c.layer_types()[layer];
        let (wants, input, width) = match tail {
            "linear_attn.in_proj_qkv.weight" | "linear_attn.in_proj_z.weight" | "linear_attn.in_proj_b.weight" | "linear_attn.in_proj_a.weight" => (LayerType::Linear, Input::MixerNorm, d),
            "linear_attn.out_proj.weight" => (LayerType::Linear, Input::GdnGated, c.linear_value_dim() as usize),
            "self_attn.q_proj.weight" | "self_attn.k_proj.weight" | "self_attn.v_proj.weight" => (LayerType::Full, Input::MixerNorm, d),
            "self_attn.o_proj.weight" => (LayerType::Full, Input::AttnContext, c.q_dim() as usize),
            "mlp.gate.weight" | "mlp.up.weight" => (ty, Input::MlpNorm, d),
            "mlp.down.weight" => (ty, Input::MlpHidden, ff),
            _ => return Err(not_a_linear()),
        };
        if wants != ty {
            return Err(format!("qwen35: {name} names a {wants:?}-attention linear of a {ty:?} layer"));
        }
        if matches!(input, Input::MlpHidden) && self.mlp_chunk_rows(self.b * self.run_len()).is_some() {
            return Err(format!("qwen35: {name}: this build runs the MLP in row chunks and keeps no hidden state to read"));
        }
        Ok(LinearInput { layer, input, width })
    }

    /// The physical rows of `positions` in the current batch's layout: sequences are `run_len` rows apart.
    fn edit_rows(&self, positions: &[Position]) -> Result<Vec<u64>, String> {
        let (seqs, run, user) = (self.b, self.run_len(), self.t_user);
        positions
            .iter()
            .map(|&(seq, pos)| {
                if seq >= seqs || pos >= run.min(user) {
                    Err(format!("qwen35: position ({seq}, {pos}) is outside the batch's computed {seqs} rows of {}", run.min(user)))
                } else {
                    Ok(u64::from(seq) * u64::from(run) + u64::from(pos))
                }
            })
            .collect()
    }

    /// Rows `rows` of a `width`-wide buffer, read in one span.
    fn read_rows(&self, buf: &DeviceBuffer, width: usize, rows: &[u64]) -> Vec<f32> {
        let (Some(&lo), Some(&hi)) = (rows.iter().min(), rows.iter().max()) else { return Vec::new() };
        let mut span = vec![0.0f32; (hi - lo + 1) as usize * width];
        self.gpu.read_into(buf, lo * width as u64, &mut span);
        rows.iter().flat_map(|&r| span[(r - lo) as usize * width..(r - lo + 1) as usize * width].iter().copied()).collect()
    }

    /// The buffer of `layer`'s activations that is `input`.
    fn input_buffer(acts: &LayerTrainActs, input: Input) -> &DeviceBuffer {
        match (input, &acts.mixer, &acts.mlp) {
            (Input::MixerNorm, ..) => &acts.xn1,
            (Input::GdnGated, MixerActs::Gdn(g), _) => &g.gated,
            (Input::AttnContext, MixerActs::Gqa(g), _) => &g.attn.ctx_gated,
            (Input::MlpNorm, _, MlpSaved::Full(m)) => &m.xn2,
            (Input::MlpNorm, _, MlpSaved::Rows { xn2 }) => xn2,
            (Input::MlpHidden, _, MlpSaved::Full(m)) => &m.h,
            (input, ..) => unreachable!("qwen35: {input:?} was checked against the layer's type and the MLP's mode before the forward"),
        }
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
        "down"
    }

    fn capture(&self, taps: &[Tap<'_>], positions: &[Position]) -> Result<Vec<Vec<f32>>, String> {
        self.refuse_edit("an activation capture")?;
        let rows = self.edit_rows(positions)?;
        let boundaries = self.boundaries();
        let mut wanted: Vec<Option<LinearInput>> = Vec::with_capacity(taps.len());
        for tap in taps {
            wanted.push(match *tap {
                Tap::Residual(b) if b < boundaries => None,
                Tap::Residual(b) => return Err(format!("qwen35: residual boundary {b} is past the last ({})", boundaries - 1)),
                Tap::WriteGains(name) => return Err(format!("qwen35: the residual stream is one copy, so {name} writes into it with no gains")),
                Tap::LinearInput(name) => {
                    if !self.is_train {
                        return Err(format!("qwen35: reading the input of {name} needs a training build, whose forward keeps the layers' activations"));
                    }
                    Some(self.linear_input(name)?)
                }
            });
        }
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); taps.len()];
        self.run_forward_tapped(&mut |layer, acts| {
            for (slot, want) in wanted.iter().enumerate() {
                if let Some(LinearInput { layer: at, input, width }) = *want {
                    if at == layer {
                        out[slot] = self.read_rows(Self::input_buffer(acts, input), width, &rows);
                    }
                }
            }
        });
        let (d, res) = (self.residual_width(), self.res.borrow());
        for (slot, tap) in taps.iter().enumerate() {
            if let Tap::Residual(b) = *tap {
                out[slot] = self.read_rows(&res[b], d, &rows);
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
                    return Err(format!("qwen35: a residual override goes past the embedding, at boundaries 1..={}; got {boundary}", self.boundaries() - 1));
                }
                if rows == 0 {
                    return Err("qwen35: a residual override of no rows".into());
                }
                if !self.is_train {
                    return Err("qwen35: a residual override reads its gradient back, which needs a training build".into());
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
        let over = self.residual_override.as_ref().ok_or("qwen35: no residual override is set")?;
        let rows: Vec<u32> = self.edit_rows(positions)?.into_iter().map(|r| u32::try_from(r).map_err(|_| "qwen35: a batch row past u32".to_string())).collect::<Result<_, _>>()?;
        over.write(&self.gpu, &rows, values).map_err(|e| format!("qwen35: {e}"))
    }

    fn override_grad(&self) -> Result<Vec<f32>, String> {
        let over = self.residual_override.as_ref().ok_or("qwen35: no residual override is set")?;
        Ok(over.read_grad(&self.gpu))
    }
}
