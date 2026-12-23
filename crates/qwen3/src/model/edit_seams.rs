// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! Qwen3's [`EditSeams`]: the activations a direct weight edit is solved from,
//! read between the layers of one recorded forward, and a residual override at
//! any boundary through the row injection the build already has.
//!
//! Every layer's temporaries share one set of buffers (a layer overwrites the
//! previous one's), so a linear's input is read right after its own layer's
//! segment of the forward is submitted, before the next layer runs. The
//! residual stream keeps one buffer per boundary and is read once the whole
//! forward has run.

use model::editing::{EditSeams, Position, Tap};

use super::{Qwen, RowInjection, SegmentEdge};

/// Which saved buffer holds a linear's input, by the tail of its tensor name.
#[derive(Clone, Copy)]
enum Input {
    AttnNorm,
    AttnContext,
    MlpNorm,
    MlpHidden,
}

impl Qwen {
    fn refuse_edit(&self, what: &str) -> Result<(), String> {
        if self.decode_only {
            return Err(format!("qwen3: {what} needs a batched build; this one is decode-only"));
        }
        if self.res_saved.is_some() {
            return Err(format!("qwen3: {what} reads the residual stream, which this build keeps in a narrow format"));
        }
        if !self.shard.is_whole(self.cfg.n_layers as usize) {
            return Err(format!("qwen3: {what} needs the whole model in one build, not a pipeline stage"));
        }
        if self.resident.is_some() {
            return Err(format!("qwen3: {what} needs every layer on the device, not a resident fine-tune's window"));
        }
        Ok(())
    }

    /// `(layer, buffer, width)` of the input of the linear stored as `name`.
    fn linear_input(&self, name: &str) -> Result<(usize, Input, usize), String> {
        let rest = name.strip_prefix("blocks.").ok_or_else(|| format!("qwen3: {name} is not a layer's linear"))?;
        let (layer, tail) = rest.split_once('.').ok_or_else(|| format!("qwen3: {name} is not a layer's linear"))?;
        let layer: usize = layer.parse().map_err(|_| format!("qwen3: {name} names no layer index"))?;
        if layer >= self.cfg.n_layers as usize {
            return Err(format!("qwen3: {name} is past the model's {} layers", self.cfg.n_layers));
        }
        let (d, q, ff) = (self.cfg.d_model as usize, self.cfg.q_dim() as usize, self.cfg.d_ff as usize);
        let (input, width) = match tail {
            "attn.wq.weight" | "attn.wk.weight" | "attn.wv.weight" => (Input::AttnNorm, d),
            "attn.wo.weight" => (Input::AttnContext, q),
            "mlp.gate.weight" | "mlp.up.weight" => (Input::MlpNorm, d),
            "mlp.down.weight" => (Input::MlpHidden, ff),
            _ => return Err(format!("qwen3: {name} is not a linear an edit can read the input of")),
        };
        Ok((layer, input, width))
    }

    /// The physical rows of `positions` in the current batch's layout.
    fn edit_rows(&self, positions: &[Position]) -> Result<Vec<u64>, String> {
        let (rows, run) = (self.batch_run(), self.run_len());
        positions
            .iter()
            .map(|&(seq, pos)| {
                if seq >= rows || pos >= run {
                    Err(format!("qwen3: position ({seq}, {pos}) is outside the batch's computed {rows} rows of {run}"))
                } else {
                    Ok(u64::from(seq) * u64::from(run) + u64::from(pos))
                }
            })
            .collect()
    }

    /// Rows `rows` of a `width`-wide buffer, read in one span.
    fn read_rows(&self, buf: &gpu_core::DeviceBuffer, width: usize, rows: &[u64]) -> Vec<f32> {
        let (Some(&lo), Some(&hi)) = (rows.iter().min(), rows.iter().max()) else { return Vec::new() };
        let mut span = vec![0.0f32; (hi - lo + 1) as usize * width];
        self.gpu.read_into(buf, lo * width as u64, &mut span);
        rows.iter().flat_map(|&r| span[(r - lo) as usize * width..(r - lo + 1) as usize * width].iter().copied()).collect()
    }
}

impl EditSeams for Qwen {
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
        let mut wanted: Vec<Option<(usize, Input, usize)>> = Vec::with_capacity(taps.len());
        for tap in taps {
            wanted.push(match *tap {
                Tap::Residual(b) if b < boundaries => None,
                Tap::Residual(b) => return Err(format!("qwen3: residual boundary {b} is past the last ({})", boundaries - 1)),
                Tap::WriteGains(name) => return Err(format!("qwen3: the residual stream is one copy, so {name} writes into it with no gains")),
                Tap::LinearInput(name) => Some(self.linear_input(name)?),
            });
        }
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); taps.len()];
        let tape = if self.whole_block() { None } else { Some(self.run_tape(self.batch_run(), self.run_len(), None)) };
        let fwd = tape.as_ref().map_or(&self.fwd_steps, |t| &t.0);
        fwd.submit_hooked(&self.gpu, &mut |edge| {
            let SegmentEdge::After(seg) = edge else { return };
            for (slot, want) in wanted.iter().enumerate() {
                let Some((layer, input, width)) = *want else { continue };
                if layer != seg {
                    continue;
                }
                let lb = &self.layers[layer];
                let buf = match input {
                    Input::AttnNorm => &lb.xn1,
                    Input::AttnContext => &lb.ctx,
                    Input::MlpNorm => &lb.xn2,
                    Input::MlpHidden => &lb.h,
                };
                out[slot] = self.read_rows(buf, width, &rows);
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
        if self.injection.as_ref().is_some_and(|inj| inj.clear.is_none()) {
            return Err("qwen3: this build already injects another model's rows (enable_row_injection)".into());
        }
        self.injection = match at {
            None => None,
            Some((boundary, rows)) => {
                if boundary == 0 || boundary >= self.boundaries() {
                    return Err(format!("qwen3: a residual override goes past the embedding, at boundaries 1..={}; got {boundary}", self.boundaries() - 1));
                }
                if rows == 0 {
                    return Err("qwen3: a residual override of no rows".into());
                }
                if self.bwd_steps.steps.is_empty() {
                    return Err("qwen3: a residual override reads its gradient back, which needs a training build".into());
                }
                let kernel = self.gpu.kernel_index("anchor_rows_copy").ok_or("qwen3: kernel 'anchor_rows_copy' is not registered")?;
                let d = u64::from(self.cfg.d_model);
                let words = u64::from(rows) * 2;
                Some(RowInjection {
                    boundary,
                    src: self.gpu.storage(u64::from(rows) * d),
                    plan: self.gpu.storage(words),
                    rows,
                    kernel,
                    grad: Some((self.gpu.storage(u64::from(rows) * d), self.gpu.storage(words))),
                    clear: Some((self.gpu.storage(words), self.gpu.storage(d))),
                })
            }
        };
        // While the override is set the backward computes only the residual gradient it reads: every weight is
        // withdrawn from the optimizer (a frozen weight takes no gradient), and returned when it is removed.
        if self.injection.is_some() && self.override_frozen.is_empty() {
            self.override_frozen = self.ps.trainable.iter().map(|(n, _)| n.clone()).collect();
            self.ps.freeze_where(|_| true);
        } else if self.injection.is_none() {
            let frozen = std::mem::take(&mut self.override_frozen);
            self.ps.thaw_where(|n| frozen.iter().any(|f| f == n));
        }
        self.fwd_steps = self.forward_steps(self.b, self.t);
        self.run_tapes.get_mut().clear();
        self.bwd_steps = self.build_backward_steps();
        Ok(())
    }

    fn write_override(&self, positions: &[Position], values: &[f32]) -> Result<(), String> {
        let inj = self.injection.as_ref().filter(|inj| inj.clear.is_some()).ok_or("qwen3: no residual override is set")?;
        let d = self.residual_width();
        if positions.len() != inj.rows as usize || values.len() != positions.len() * d {
            return Err(format!("qwen3: the override replaces {} rows of {d}; got {} positions and {} values", inj.rows, positions.len(), values.len()));
        }
        let rows = self.edit_rows(positions)?;
        let rows: Vec<u32> = rows.into_iter().map(|r| u32::try_from(r).map_err(|_| "qwen3: a batch row past u32".to_string())).collect::<Result<_, _>>()?;
        let forward: Vec<u32> = rows.iter().enumerate().flat_map(|(i, &r)| [i as u32, r]).collect();
        self.gpu.write(&inj.plan, &forward);
        self.gpu.write_f32(&inj.src, values);
        if let Some((_, back)) = &inj.grad {
            let backward: Vec<u32> = rows.iter().enumerate().flat_map(|(i, &r)| [r, i as u32]).collect();
            self.gpu.write(back, &backward);
        }
        if let Some((plan, zero)) = &inj.clear {
            let clear: Vec<u32> = rows.iter().flat_map(|&r| [0, r]).collect();
            self.gpu.write(plan, &clear);
            self.gpu.write_f32(zero, &vec![0.0; d]);
        }
        Ok(())
    }

    fn override_grad(&self) -> Result<Vec<f32>, String> {
        let inj = self.injection.as_ref().filter(|inj| inj.clear.is_some()).ok_or("qwen3: no residual override is set")?;
        let (grad, _) = inj.grad.as_ref().expect("an override keeps its gradient");
        Ok(self.gpu.read(grad, inj.rows as usize * self.residual_width()))
    }
}
