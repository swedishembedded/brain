// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements memory-bounded full-weight training of language models on small accelerators for
// its clients. If your team needs expertise in low-rank gradient formation and projected optimizer updates, then
// you can procure our services by sending an email to info@swedishembedded.com.

//! Projected weight gradients of a resident Qwen3 full fine-tune: where the bases come from and when they are refit.
//!
//! A linear `Y = X W^T` forms `S = Gamma^T (X Q)` in a basis `Q` of the input space it contracts over
//! ([`model::projgrad`]). The seven linears of a layer read four activations, so a layer has four bases: the
//! normed residual (`xn1`) the query, key and value projections read, the attention output (`ctx`) the output
//! projection reads, the normed mid residual (`xn2`) the gate and up projections read, and the gated hidden (`h`) the
//! down projection reads. Projections that read one activation share one basis and keep their own moments.
//!
//! A basis is fitted from the model's own activations: a bounded, strided sample of the rows of the activation of the
//! first batch the backward sees, recomputed layer by layer from the saved residuals exactly as the backward does (so
//! no activation outlives its layer), then a seeded sketch and QR ([`model::projgrad::Basis::fit`]). The seed is
//! keyed by the run's seed, the input and the number of refits, and the first backward after every
//! `refresh_every`-th optimizer step refits again and carries each weight's first moment into the new basis. Because
//! the schedule is a function of the step count and the batch, a run resumed from its state refits where the
//! uninterrupted run does.

use std::cell::{Cell, RefCell};

use model::projgrad::{calibration_rows, fit_seed, Basis, GradientProjection, RefreshEvent};
use model::resident_ft::{ProjectedTensor, ResidentFullFt};
use optim::projected::MomentTransport;

use super::{Attend, Layer, Qwen, QwenConfig, ResidentPlan, Shard};

/// The projected-gradient settings a build was asked for.
pub(super) fn requested(precision: &model::TrainPrecision) -> Option<GradientProjection> {
    precision.resident.and_then(|r| r.projection)
}

/// What a build must honour before anything is allocated: no window, the run's seed to key the fits by, rows enough
/// in one batch to fit every basis from, and a resident configuration the projected tensors can live in.
pub(super) fn check_build(cfg: &QwenConfig, settings: GradientProjection, b: u32, t: u32, plan: &ResidentPlan) -> Result<(), String> {
    if plan.cfg.window.is_some() {
        return Err("projected gradients are not available with a layer window (window): a layer-streamed build reuses gradient lanes of one shape".into());
    }
    if plan.cfg.seed.is_none() {
        return Err("projected gradients fit their bases under the run's seed, and this resident configuration carries none".into());
    }
    let shard = Shard::whole(cfg.n_layers as usize);
    for spec in super::resident_specs(cfg, &shard, Some(settings)).iter().filter(|s| s.layer() == Some(0)) {
        if let model::projgrad::WeightGrad::Projected { rank } = spec.grad {
            model::resident_ft::check_projected(&plan.cfg, spec, rank)?;
        }
    }
    let rows = b as usize * t as usize;
    for width in [cfg.d_model, cfg.q_dim(), cfg.d_ff] {
        let fit = settings.fit_for(width as usize, 0);
        if let Err(needed) = calibration_rows(rows, &fit) {
            return Err(format!(
                "projected gradients: a basis of rank {} over a width of {width} is fitted from at least {needed} activation rows, and a batch of {b} x {t} has {rows}; use a larger batch or block, or a smaller rank",
                fit.rank
            ));
        }
    }
    Ok(())
}

/// The activation a basis is fitted to.
#[derive(Clone, Copy, Debug)]
enum Activation {
    /// The normed residual the attention projections read.
    AttentionInput,
    /// The attention output the output projection reads.
    AttentionContext,
    /// The normed mid residual the gate and up projections read.
    MlpInput,
    /// The gated hidden the down projection reads.
    MlpHidden,
}

impl Activation {
    fn buffer(self, layer: &Layer) -> &gpu_core::DeviceBuffer {
        match self {
            Activation::AttentionInput => &layer.xn1,
            Activation::AttentionContext => &layer.ctx,
            Activation::MlpInput => &layer.xn2,
            Activation::MlpHidden => &layer.h,
        }
    }
}

/// One basis of the build: the layer and activation it belongs to, and the resident tensors that share it.
struct Input {
    label: String,
    layer: usize,
    activation: Activation,
    width: usize,
    /// One tensor of the group: the resident state resolves the rest.
    tensor: usize,
}

/// The projected-gradient state of a build: its settings and the schedule it has followed.
pub(super) struct ProjectionRun {
    settings: GradientProjection,
    seed: u64,
    inputs: Vec<Input>,
    /// The optimizer step count at which the bases were last fitted or refit in this process; a basis restored from a
    /// state is neither, so the first backward after a restore at a refit step refits as the uninterrupted run did.
    last_fit: Cell<Option<u32>>,
    refreshes: RefCell<Vec<RefreshEvent>>,
}

impl ProjectionRun {
    /// The inputs of `shard`'s layers, resolved against the resident state `ft` built from
    /// [`super::resident_specs`].
    pub(super) fn new(settings: GradientProjection, cfg: &QwenConfig, shard: &Shard, ft: &ResidentFullFt, seed: u64) -> ProjectionRun {
        let groups = [
            ("attn.qkv", Activation::AttentionInput, "attn.wq.weight", cfg.d_model),
            ("attn.o", Activation::AttentionContext, "attn.wo.weight", cfg.q_dim()),
            ("mlp.gate_up", Activation::MlpInput, "mlp.gate.weight", cfg.d_model),
            ("mlp.down", Activation::MlpHidden, "mlp.down.weight", cfg.d_ff),
        ];
        let inputs = (shard.start..shard.end)
            .flat_map(|layer| {
                groups.iter().map(move |&(label, activation, leaf, width)| (layer, label, activation, leaf, width as usize))
            })
            .map(|(layer, label, activation, leaf, width)| Input {
                label: format!("blocks.{layer}.{label}"),
                layer,
                activation,
                width,
                tensor: ft.index_of(&format!("blocks.{layer}.{leaf}")).expect("every per-layer linear is a resident tensor"),
            })
            .collect();
        ProjectionRun { settings, seed, inputs, last_fit: Cell::new(None), refreshes: RefCell::new(Vec::new()) }
    }
}

impl Qwen {
    /// Fit the bases before the first backward, and refit them at the first backward after every `refresh_every`-th
    /// optimizer step: a no-op for a build without projected gradients and for every other backward. The forward of
    /// the batch has run: the residuals the layers recompute from are saved.
    pub(super) fn prepare_projection(&self) {
        let (Some(run), Some(ft)) = (&self.projection, &self.resident) else { return };
        let (step, installed) = {
            let ft = ft.borrow();
            (ft.step_count(), ft.basis(run.inputs[0].tensor).is_some())
        };
        let due = !installed || (step > 0 && step % run.settings.refresh_every == 0 && run.last_fit.get() != Some(step));
        if !due {
            return;
        }
        // The backward may be recorded on another handle of the device: the forward must have reached it.
        self.gpu.flush();
        let (b_run, t_run) = (self.batch_run(), self.run_len());
        let rows = b_run as usize * t_run as usize;
        let refit = step / run.settings.refresh_every;
        let mut ft = ft.borrow_mut();
        for layer in self.shard.start..self.shard.end {
            let mut steps = Vec::new();
            if let Some(store) = &self.res_saved {
                steps.push(store.load_step(&self.gpu, layer, &self.res[layer]));
            }
            self.layer_fwd_steps(&mut steps, layer, b_run, t_run, true, Attend::Causal);
            self.gpu.submit(&[], &steps);
            for (index, input) in run.inputs.iter().enumerate().filter(|(_, i)| i.layer == layer) {
                let fit = run.settings.fit_for(input.width, fit_seed(run.seed, index, refit));
                let chosen = calibration_rows(rows, &fit).unwrap_or_else(|needed| panic!("qwen3 projected gradients: {}: a fit needs {needed} activation rows and this batch has {rows}", input.label));
                let buffer = input.activation.buffer(&self.layers[layer]);
                let mut sample = vec![0f32; chosen.len() * input.width];
                for (row, out) in chosen.iter().zip(sample.chunks_mut(input.width)) {
                    self.gpu.read_into(buffer, (row * input.width) as u64, out);
                }
                let basis = Basis::fit(&sample, chosen.len(), input.width, &fit).unwrap_or_else(|e| panic!("qwen3 projected gradients: {}: {e}", input.label));
                if installed {
                    let kept = ft.refresh_basis(input.tensor, &basis, MomentTransport::Transport).unwrap_or_else(|e| panic!("qwen3 projected gradients: {}: {e}", input.label));
                    run.refreshes.borrow_mut().push(RefreshEvent { step, inputs: input.label.clone(), retained_momentum: kept.retained_momentum });
                } else {
                    ft.set_basis(input.tensor, &basis).unwrap_or_else(|e| panic!("qwen3 projected gradients: {}: {e}", input.label));
                }
            }
        }
        run.last_fit.set(Some(step));
    }

    /// What each projected tensor's gradient is formed in; empty for a build with dense gradients.
    pub fn projection_summary(&self) -> Vec<ProjectedTensor> {
        self.resident.as_ref().map(|ft| ft.borrow().projection_summary()).unwrap_or_default()
    }

    /// The basis tensor `name`'s gradient is formed in, once it has been fitted.
    pub fn projection_basis(&self, name: &str) -> Option<Basis> {
        let ft = self.resident.as_ref()?.borrow();
        ft.basis(ft.index_of(name)?).cloned()
    }

    /// The basis refits of this run so far: when each happened, the input it was for and the fraction of the first
    /// moments' norm that survived the move to it. The measurement a refresh interval is chosen from.
    pub fn projection_refreshes(&self) -> Vec<RefreshEvent> {
        self.projection.as_ref().map(|run| run.refreshes.borrow().clone()).unwrap_or_default()
    }

    /// Bases restored from a state start unfitted in this process.
    pub(super) fn forget_projection_schedule(&self) {
        if let Some(run) = &self.projection {
            run.last_fit.set(None);
        }
    }
}
