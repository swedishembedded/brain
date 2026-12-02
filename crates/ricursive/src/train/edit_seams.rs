// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! Ripple's [`EditSeams`]: the activations a direct weight edit is solved from, read between the layers of the
//! recorded forward, and a residual override at any boundary.
//!
//! Every layer's activations share one scratch set that the next layer overwrites, so a linear's input is read right
//! after its own layer's segment of the forward is submitted. The inputs are the layer's own: the normed stream
//! feeds `q`, `k` and the attention gate (and `v` unless the value residual mixes it with the embedding first, in
//! which case `v` reads the mix), `o` reads the attention context (times the gate's sigmoid on a gated model), the
//! feed-forward's normed stream feeds `gate` and `up`, and `down` reads the clamped SwiGLU product. The residual
//! stream keeps one buffer per boundary and is read once the whole forward has run.
//!
//! A residual override replaces rows of the stream a layer wrote, as a step recorded behind that layer in the
//! forward, and takes those rows' gradient from the complete gradient of the same boundary ahead of the layer's
//! backward ([`model::editing::RowOverride`]). The value residual reads the embedding, not the stream, so a
//! replaced row reaches only the layers above it.

use model::editing::{EditSeams, Position, RowOverride, Tap};
use model::saved::SavedFormat;
use model::segmented::SegmentEdge;

use super::Ripple;

/// Which scratch buffer is a linear's input.
#[derive(Clone, Copy, Debug)]
enum Input {
    /// The normed stream (`q`, `k`, the attention gate, and `v` without a value residual).
    AttnNorm,
    /// The value residual's mix of the embedding and the normed stream.
    ValueMix,
    /// The attention context, gated when the model is.
    AttnContext,
    MlpNorm,
    MlpHidden,
}

/// A linear's input: its layer, buffer and width.
#[derive(Clone, Copy)]
struct LinearInput {
    layer: usize,
    input: Input,
    width: usize,
}

impl Ripple {
    fn refuse_edit(&self, what: &str) -> Result<(), String> {
        if self.res.format() != SavedFormat::F32 {
            return Err(format!("ricursive: {what} reads the residual stream, which this build keeps in a narrow format"));
        }
        if !self.shard.is_whole(self.cfg.model.num_hidden_layers) {
            return Err(format!("ricursive: {what} needs the whole model in one build, not a pipeline stage"));
        }
        if self.resident.is_some() {
            return Err(format!("ricursive: {what} needs every layer on the device, not a resident fine-tune's window"));
        }
        Ok(())
    }

    fn linear_input(&self, name: &str) -> Result<LinearInput, String> {
        let (layer, lin) = self
            .layers
            .iter()
            .enumerate()
            .find_map(|(l, lp)| [Some(&lp.q), Some(&lp.k), Some(&lp.v), Some(&lp.o), lp.g.as_ref(), Some(&lp.gate), Some(&lp.up), Some(&lp.down)].into_iter().flatten().find(|lin| lin.name == name).map(|lin| (l, lin)))
            .ok_or_else(|| format!("ricursive: {name} is not a linear an edit can read the input of"))?;
        let lp = &self.layers[layer];
        let input = match lin.leaf {
            "q_proj" | "k_proj" | "g_proj" => Input::AttnNorm,
            "v_proj" if lp.lam.is_some() => Input::ValueMix,
            "v_proj" => Input::AttnNorm,
            "o_proj" => Input::AttnContext,
            "gate_proj" | "up_proj" => Input::MlpNorm,
            "down_proj" => Input::MlpHidden,
            other => unreachable!("ricursive: {other} is not an adapter leaf"),
        };
        Ok(LinearInput { layer, input, width: lin.w.k() as usize })
    }

    /// The physical rows of `positions`: sequences are `t` rows apart.
    fn edit_rows(&self, positions: &[Position]) -> Result<Vec<u32>, String> {
        positions
            .iter()
            .map(|&(seq, pos)| {
                if seq >= self.b || pos >= self.t {
                    Err(format!("ricursive: position ({seq}, {pos}) is outside the batch of {} rows of {}", self.b, self.t))
                } else {
                    Ok(seq * self.t + pos)
                }
            })
            .collect()
    }

    /// Rows `rows` of a `width`-wide buffer, read in one span.
    fn read_rows(&self, buf: &gpu_core::DeviceBuffer, width: usize, rows: &[u32]) -> Vec<f32> {
        let (Some(&lo), Some(&hi)) = (rows.iter().min(), rows.iter().max()) else { return Vec::new() };
        let mut span = vec![0.0f32; (hi - lo + 1) as usize * width];
        self.gpu.read_into(buf, u64::from(lo) * width as u64, &mut span);
        rows.iter().flat_map(|&r| span[(r - lo) as usize * width..(r - lo + 1) as usize * width].iter().copied()).collect()
    }

    fn input_buffer(&self, layer: usize, input: Input) -> &gpu_core::DeviceBuffer {
        let (sc, gated) = (&self.scratch, self.layers[layer].g.is_some());
        match input {
            Input::AttnNorm => &sc.xn,
            Input::ValueMix => &sc.v_in,
            Input::AttnContext if gated => &sc.ctx2,
            Input::AttnContext => &sc.ctx,
            Input::MlpNorm => &sc.m,
            Input::MlpHidden => &sc.act,
        }
    }
}

impl EditSeams for Ripple {
    fn residual_width(&self) -> usize {
        self.cfg.model.hidden_size
    }

    fn boundaries(&self) -> usize {
        self.cfg.model.num_hidden_layers + 1
    }

    fn mlp_output_leaf(&self) -> &'static str {
        "down_proj"
    }

    fn capture(&self, taps: &[Tap<'_>], positions: &[Position]) -> Result<Vec<Vec<f32>>, String> {
        self.refuse_edit("an activation capture")?;
        let rows = self.edit_rows(positions)?;
        let boundaries = self.boundaries();
        let mut wanted: Vec<Option<LinearInput>> = Vec::with_capacity(taps.len());
        for tap in taps {
            wanted.push(match *tap {
                Tap::Residual(b) if b < boundaries => None,
                Tap::Residual(b) => return Err(format!("ricursive: residual boundary {b} is past the last ({})", boundaries - 1)),
                Tap::WriteGains(name) => return Err(format!("ricursive: the residual stream is one copy, so {name} writes into it with no gains")),
                Tap::LinearInput(name) => Some(self.linear_input(name)?),
            });
        }
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); taps.len()];
        self.fwd.submit_hooked(&self.gpu, &mut |edge| {
            let SegmentEdge::After { layer: Some(layer), .. } = edge else { return };
            for (slot, want) in wanted.iter().enumerate() {
                if let Some(LinearInput { layer: at, input, width }) = *want {
                    if at == layer {
                        out[slot] = self.read_rows(self.input_buffer(layer, input), width, &rows);
                    }
                }
            }
        });
        let d = self.residual_width();
        for (slot, tap) in taps.iter().enumerate() {
            if let Tap::Residual(b) = *tap {
                // Boundary 0 is the embedding the first layer reads.
                out[slot] = self.read_rows(self.boundary(b), d, &rows);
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
                    return Err(format!("ricursive: a residual override goes past the embedding, at boundaries 1..={}; got {boundary}", self.boundaries() - 1));
                }
                if rows == 0 {
                    return Err("ricursive: a residual override of no rows".into());
                }
                if !self.train {
                    return Err("ricursive: a residual override reads its gradient back, which needs a training build".into());
                }
                Some(RowOverride::new(&self.gpu, boundary, rows, self.cfg.model.hidden_size as u32)?)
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
        self.record();
        Ok(())
    }

    fn write_override(&self, positions: &[Position], values: &[f32]) -> Result<(), String> {
        let over = self.residual_override.as_ref().ok_or("ricursive: no residual override is set")?;
        over.write(&self.gpu, &self.edit_rows(positions)?, values).map_err(|e| format!("ricursive: {e}"))
    }

    fn override_grad(&self) -> Result<Vec<f32>, String> {
        let over = self.residual_override.as_ref().ok_or("ricursive: no residual override is set")?;
        Ok(over.read_grad(&self.gpu))
    }
}
