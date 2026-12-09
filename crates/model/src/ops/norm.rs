// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for keeping a model's normalisation
// layers on one dispatch rule across every backend for its clients. If your team
// needs expertise in GPU kernel selection for transformer models then you can
// procure our services by sending an email to info@swedishembedded.com.

//! RMSNorm and LayerNorm on the façade: [`Ops::rmsnorm`], [`Ops::layernorm`] and its adjoint ([`Ops::layernorm_bwd`],
//! or its parts [`Ops::layernorm_stats`] and [`Ops::layernorm_dx`]).
//!
//! A model registers [`norm_kernels`] beside the façade's set and calls these instead of numbering `rmsnorm`,
//! `layernorm` and their coalesced `*_rows` twins in its own pipeline list. The kernel names are resolved once, when
//! the [`Ops`] is built; the reference-or-twin choice per dispatch is `model::block`'s [`rms_variant`] /
//! [`ln_variant`] (`backend_api::select`'s `Op::RmsNorm` / `Op::LayerNorm` over the device's capabilities), the same
//! rule `block::rmsnorm_fwd` and `block::layernorm_fwd` apply, so a model moves onto these with the same kernel,
//! params and thread count at every dispatch.

use gpu_core::{f, DeviceBuffer, Gpu, Step};

use super::Ops;
use crate::block::{ln_variant, rms_variant};

const RMSNORM: &str = "rmsnorm";
const RMSNORM_ROWS: &str = "rmsnorm_rows";
const LAYERNORM: &str = "layernorm";
const LAYERNORM_ROWS: &str = "layernorm_rows";
const LN_STATS: &str = "ln_stats";
const LN_STATS_ROWS: &str = "ln_stats_rows";
const LAYERNORM_DX: &str = "layernorm_dx";
const LAYERNORM_DX_ROWS: &str = "layernorm_dx_rows";
const LAYERNORM_DGAMMA: &str = "layernorm_dgamma";
const LAYERNORM_DBETA: &str = "layernorm_dbeta";

/// The kernels the norm ops dispatch. The coalesced twins are listed rather than left to the `Gpu`'s twin table, so
/// the choice stays the selector's alone, `--no-kernel-upgrade` included (that switch drops appended twins, never
/// registered ones). A kernel compiles on its first dispatch, so the ones a model never runs cost nothing.
#[must_use]
pub fn norm_kernels() -> &'static [(&'static str, &'static str)] {
    &[
        (RMSNORM, kernels::RMSNORM),
        (RMSNORM_ROWS, kernels::RMSNORM_ROWS),
        (LAYERNORM, kernels::LAYERNORM),
        (LAYERNORM_ROWS, kernels::LAYERNORM_ROWS),
        (LN_STATS, kernels::LN_STATS),
        (LN_STATS_ROWS, kernels::LN_STATS_ROWS),
        (LAYERNORM_DX, kernels::LAYERNORM_DX),
        (LAYERNORM_DX_ROWS, kernels::LAYERNORM_DX_ROWS),
        (LAYERNORM_DGAMMA, kernels::LAYERNORM_DGAMMA),
        (LAYERNORM_DBETA, kernels::LAYERNORM_DBETA),
    ]
}

/// Where each [`norm_kernels`] entry sits on the [`Ops`]' `Gpu`, `None` when its list does not carry it.
#[derive(Clone, Copy, Debug)]
pub(super) struct NormSlots {
    rmsnorm: Option<usize>,
    rmsnorm_rows: Option<usize>,
    layernorm: Option<usize>,
    layernorm_rows: Option<usize>,
    ln_stats: Option<usize>,
    ln_stats_rows: Option<usize>,
    layernorm_dx: Option<usize>,
    layernorm_dx_rows: Option<usize>,
    layernorm_dgamma: Option<usize>,
    layernorm_dbeta: Option<usize>,
}

impl NormSlots {
    pub(super) fn resolve(g: &Gpu) -> NormSlots {
        NormSlots {
            rmsnorm: g.kernel_index(RMSNORM),
            rmsnorm_rows: g.kernel_index(RMSNORM_ROWS),
            layernorm: g.kernel_index(LAYERNORM),
            layernorm_rows: g.kernel_index(LAYERNORM_ROWS),
            ln_stats: g.kernel_index(LN_STATS),
            ln_stats_rows: g.kernel_index(LN_STATS_ROWS),
            layernorm_dx: g.kernel_index(LAYERNORM_DX),
            layernorm_dx_rows: g.kernel_index(LAYERNORM_DX_ROWS),
            layernorm_dgamma: g.kernel_index(LAYERNORM_DGAMMA),
            layernorm_dbeta: g.kernel_index(LAYERNORM_DBETA),
        }
    }
}

/// A reference kernel the model's list must carry: a missing one is a build defect, named with its remedy.
fn required(slot: Option<usize>, name: &str) -> usize {
    slot.unwrap_or_else(|| panic!("kernel '{name}' is not registered on this Ops' Gpu: append model::ops::norm_kernels() to the model's list"))
}

/// `rows` rows of `dim` floats, normalised with the checkpoint's own `eps`.
#[derive(Clone, Copy, Debug)]
pub struct NormRows {
    pub dim: u32,
    pub rows: u32,
    pub eps: f32,
}

impl NormRows {
    fn params(&self) -> [u32; 3] {
        [self.dim, self.rows, f(self.eps)]
    }
}

/// A norm operand: a whole buffer (`From<&DeviceBuffer>`) or the bound words `range` (`(word offset, words)`) of
/// one, for rows that live inside a larger slab.
#[derive(Clone, Copy)]
pub struct Span<'a> {
    pub buf: &'a DeviceBuffer,
    pub range: (u64, u64),
}

impl<'a> From<&'a DeviceBuffer> for Span<'a> {
    fn from(buf: &'a DeviceBuffer) -> Self {
        Span { buf, range: (0, 0) }
    }
}

impl Span<'_> {
    fn whole(&self) -> bool {
        self.range == (0, 0)
    }
}

/// The operands of one LayerNorm's adjoint ([`Ops::layernorm_bwd`]): the forward's input `x` and gain `gamma`, the
/// output gradient `dy`, the input gradient `dx` (assigned), the row statistics scratch `mean`/`inv` (`[rows]` each)
/// and the parameter gradients `dgamma`/`dbeta` (accumulated).
#[derive(Clone, Copy)]
pub struct LayerNormGrad<'a> {
    pub x: &'a DeviceBuffer,
    pub gamma: &'a DeviceBuffer,
    pub dy: &'a DeviceBuffer,
    pub dx: &'a DeviceBuffer,
    pub mean: &'a DeviceBuffer,
    pub inv: &'a DeviceBuffer,
    pub dgamma: &'a DeviceBuffer,
    pub dbeta: &'a DeviceBuffer,
}

impl Ops {
    /// One `[x, weights.., out]` row-norm dispatch: whole buffers through `Gpu::dispatch`, a bound row range through
    /// `Gpu::dispatch_sliced` (the weights always whole).
    fn row_norm(&self, kind: (usize, gpu_core::Dispatch), x: Span<'_>, weights: &[&DeviceBuffer], out: Span<'_>, rows: NormRows) -> Step {
        let mut bufs = vec![x.buf];
        bufs.extend_from_slice(weights);
        bufs.push(out.buf);
        if x.whole() && out.whole() {
            return self.gpu.dispatch(kind.0, &bufs, &rows.params(), kind.1);
        }
        let mut ranges = vec![x.range];
        ranges.extend(weights.iter().map(|_| (0, 0)));
        ranges.push(out.range);
        self.gpu.dispatch_sliced(kind.0, &bufs, &ranges, &rows.params(), kind.1)
    }

    /// `out = x / sqrt(mean(x^2) + eps) * w` per row: the coalesced `rmsnorm_rows` where the device runs a workgroup
    /// reduction, the per-element `rmsnorm` otherwise ([`rms_variant`]; the two agree to ~3e-6, not bit for bit).
    pub fn rmsnorm<'a>(&self, s: &mut Vec<Step>, rows: NormRows, x: impl Into<Span<'a>>, w: &DeviceBuffer, out: impl Into<Span<'a>>) {
        let n = &self.norm;
        let kind = rms_variant(&self.gpu, required(n.rmsnorm, RMSNORM), n.rmsnorm_rows, rows.rows, rows.dim);
        s.push(self.row_norm(kind, x.into(), &[w], out.into(), rows));
    }

    /// `out = (x - mean) / sqrt(var + eps) * gamma + beta` per row, on [`ln_variant`]'s choice between `layernorm`
    /// and `layernorm_rows`.
    pub fn layernorm<'a>(&self, s: &mut Vec<Step>, rows: NormRows, x: impl Into<Span<'a>>, (gamma, beta): (&DeviceBuffer, &DeviceBuffer), out: impl Into<Span<'a>>) {
        let n = &self.norm;
        let kind = ln_variant(&self.gpu, required(n.layernorm, LAYERNORM), n.layernorm_rows, rows.rows, rows.dim);
        s.push(self.row_norm(kind, x.into(), &[gamma, beta], out.into(), rows));
    }

    /// The adjoint of [`Ops::layernorm`], in four steps: [`Ops::layernorm_stats`] (into `mean`/`inv`), the gain and
    /// bias gradients (`layernorm_dgamma`, `layernorm_dbeta`, one thread per channel, accumulated) and
    /// [`Ops::layernorm_dx`].
    pub fn layernorm_bwd(&self, s: &mut Vec<Step>, rows: NormRows, g: &LayerNormGrad<'_>) {
        let n = &self.norm;
        let (d, r) = (rows.dim, rows.rows);
        self.layernorm_stats(s, rows, g.x, g.mean, g.inv);
        s.push(self.gpu.step(required(n.layernorm_dgamma, LAYERNORM_DGAMMA), &[g.dy, g.x, g.mean, g.inv, g.dgamma], &[d, r], d));
        s.push(self.gpu.step(required(n.layernorm_dbeta, LAYERNORM_DBETA), &[g.dy, g.dbeta], &[d, r], d));
        self.layernorm_dx(s, rows, (g.x, g.gamma), g.dy, g.dx);
    }

    /// Each row's mean and `1 / sqrt(var + eps)` (`ln_stats`, or its twin by [`ln_variant`]): what a LayerNorm's
    /// parameter gradients read. For a model that reduces those gradients its own way; [`Ops::layernorm_bwd`] runs it.
    pub fn layernorm_stats(&self, s: &mut Vec<Step>, rows: NormRows, x: &DeviceBuffer, mean: &DeviceBuffer, inv: &DeviceBuffer) {
        let n = &self.norm;
        let (kind, grid) = ln_variant(&self.gpu, required(n.ln_stats, LN_STATS), n.ln_stats_rows, rows.rows, rows.dim);
        s.push(self.gpu.dispatch(kind, &[x, mean, inv], &rows.params(), grid));
    }

    /// The input gradient of a LayerNorm (`layernorm_dx`, or its twin by [`ln_variant`]), assigned to `dx`; the row
    /// statistics are recomputed from `x`.
    pub fn layernorm_dx(&self, s: &mut Vec<Step>, rows: NormRows, (x, gamma): (&DeviceBuffer, &DeviceBuffer), dy: &DeviceBuffer, dx: &DeviceBuffer) {
        let n = &self.norm;
        let (kind, grid) = ln_variant(&self.gpu, required(n.layernorm_dx, LAYERNORM_DX), n.layernorm_dx_rows, rows.rows, rows.dim);
        s.push(self.gpu.dispatch(kind, &[x, gamma, dy, dx], &rows.params(), grid));
    }
}
