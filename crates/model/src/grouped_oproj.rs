// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for low-rank and grouped attention projections with numerical parity to
// the reference for its clients. If your team needs expertise in porting such projections onto its own engine, you
// can procure our services by sending an email to info@swedishembedded.com.

//! The grouped low-rank attention output projection (DeepSeek V4, `inference/model.py:781-791`), model-agnostic:
//!
//! ```text
//! o    : [rows, heads * head_dim]  viewed  [rows, groups, group_in]      (group g = heads g*H/G .. (g+1)*H/G - 1)
//! o    = fq(o)                     the activation fake-quant along each row, 32-blocks (reference `act_quant`)
//! r_g  = wo_a[g] · o_g             wo_a : [groups * rank, group_in], block-diagonal per group
//! r    = concat_g r_g              [rows, groups * rank]
//! out  = wo_b · fq(r)              wo_b : [out_dim, groups * rank]; the fake-quant is the input quantizer of wo_b's
//!                                  fp8 linear (`Linear` with an fp8 weight runs `act_quant` on its input)
//! ```
//!
//! With `quant = None` both fake-quants are skipped (the reference's activation-f32 numerics). Weights are the
//! dequantized f32 values (`wo_a` is stored fp8 with 32x32 UE8M0 tiles; dequantizing is exact).

use crate::act_quant::{fake_quant_step, FakeQuant};
use gpu_core::{DeviceBuffer, Gpu, Step};

/// The pipelines [`grouped_oproj_steps`] dispatches, for a model's kernel list (the fake-quant needs
/// [`crate::act_quant::KERNELS`] as well).
pub const KERNELS: [(&str, &str); 2] = [("bmm", kernels::BMM), ("matmul", kernels::MATMUL)];

/// The sizes of the projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OprojShape {
    pub groups: u32,
    /// Inputs per group: `heads * head_dim / groups`.
    pub group_in: u32,
    /// Low-rank width per group (`o_lora_rank`).
    pub rank: u32,
    /// Output width (the model dim).
    pub out_dim: u32,
}

impl OprojShape {
    fn check(&self, quant: Option<FakeQuant>) -> Result<(), String> {
        if let Some(fq) = quant {
            let (b, gi, r) = (fq.block(), self.group_in, self.groups * self.rank);
            if !gi.is_multiple_of(b) || !r.is_multiple_of(b) {
                return Err(format!("{fq:?} needs group inputs ({gi}) and the low-rank width ({r}) to be multiples of {b}"));
            }
        }
        Ok(())
    }
}

/// The host reference: `o` is `[rows, groups * group_in]`; returns `(r, out)`, `r` the `[rows, groups * rank]` input
/// of `wo_b` BEFORE its fake-quant (the reference's `wo_b.in`) and `out` the `[rows, out_dim]` projection.
pub fn grouped_oproj_host(o: &[f32], rows: usize, wo_a: &[f32], wo_b: &[f32], s: OprojShape, quant: Option<FakeQuant>) -> (Vec<f32>, Vec<f32>) {
    s.check(quant).expect("grouped_oproj_host");
    let (g, gi, rk, d) = (s.groups as usize, s.group_in as usize, s.rank as usize, s.out_dim as usize);
    assert_eq!(o.len(), rows * g * gi, "o");
    assert_eq!(wo_a.len(), g * rk * gi, "wo_a");
    assert_eq!(wo_b.len(), d * g * rk, "wo_b");
    let oq = quant.map_or_else(|| o.to_vec(), |fq| fq.host(o, gi));
    let mut r = vec![0.0f32; rows * g * rk];
    for grp in 0..g {
        let x: Vec<f32> = (0..rows).flat_map(|m| oq[(m * g + grp) * gi..][..gi].iter().copied()).collect();
        let y = crate::hostmath::linear_rows(&x, &wo_a[grp * rk * gi..][..rk * gi], rows, gi, rk);
        for m in 0..rows {
            r[(m * g + grp) * rk..][..rk].copy_from_slice(&y[m * rk..][..rk]);
        }
    }
    let rq = quant.map_or_else(|| r.clone(), |fq| fq.host(&r, g * rk));
    let out = crate::hostmath::linear_rows(&rq, wo_b, rows, g * rk, d);
    (r, out)
}

/// Scratch the device steps write: `oq` `[rows, groups * group_in]` (written only under a fake-quant), `r` and `rq`
/// `[rows, groups * rank]` (`rq` only under a fake-quant).
pub struct OprojScratch<'a> {
    pub oq: &'a DeviceBuffer,
    pub r: &'a DeviceBuffer,
    pub rq: &'a DeviceBuffer,
}

/// The device steps of the projection, in order: the fake-quant of `o` (`act_qdq_nvfp4_mxfp8`), one `bmm` per row
/// (batch = groups, `[rank, group_in] x [group_in, 1]`: a row's groups are contiguous, its rows are not, so the
/// batch runs over groups), the fake-quant of `r`, and `matmul` with `wo_b`. Kernels resolve by name
/// ([`KERNELS`], [`crate::act_quant::KERNELS`]).
#[allow(clippy::too_many_arguments)]
pub fn grouped_oproj_steps(g: &Gpu, o: &DeviceBuffer, wo_a: &DeviceBuffer, wo_b: &DeviceBuffer, scratch: &OprojScratch, out: &DeviceBuffer, rows: u32, s: OprojShape, quant: Option<FakeQuant>) -> Result<Vec<Step>, String> {
    let kernel = |name: &str| g.kernel_index(name).ok_or_else(|| format!("kernel '{name}' is not registered on this Gpu: add model::grouped_oproj::KERNELS to the kernel list"));
    let (bmm, matmul) = (kernel("bmm")?, kernel("matmul")?);
    let width = s.groups * s.rank;
    let mut a_product = |a: &DeviceBuffer, m: u32, r: &DeviceBuffer| vec![crate::gdn::bmm_step(g, bmm, s.groups, s.rank, s.group_in, 1, false, false, 1.0, wo_a, 0, a, m * s.groups * s.group_in, r, m * width)];
    let mut b_product = |x: &DeviceBuffer, out: &DeviceBuffer| vec![g.step(matmul, &[x, wo_b, out], &[rows, width, s.out_dim], rows * s.out_dim)];
    grouped_oproj_steps_by(g, o, scratch, out, rows, s, quant, &mut a_product, &mut b_product)
}

/// [`grouped_oproj_steps`] with its two products made by the caller, so weights held in a stored format run through the
/// product that reads that format: `a_product(a, m, r)` writes row `m`'s `groups * rank` low-rank outputs into `r` (at
/// word `m * groups * rank`: group `grp`'s `rank` values are `wo_a[grp] @ a[m * groups + grp]`, `a` viewed as `[rows *
/// groups, group_in]`), `b_product(x, out)` writes `out [rows, out_dim] = x [rows, groups * rank] @ wo_b^T`.
#[allow(clippy::too_many_arguments)]
pub fn grouped_oproj_steps_by(
    g: &Gpu,
    o: &DeviceBuffer,
    scratch: &OprojScratch,
    out: &DeviceBuffer,
    rows: u32,
    s: OprojShape,
    quant: Option<FakeQuant>,
    a_product: &mut dyn FnMut(&DeviceBuffer, u32, &DeviceBuffer) -> Vec<Step>,
    b_product: &mut dyn FnMut(&DeviceBuffer, &DeviceBuffer) -> Vec<Step>,
) -> Result<Vec<Step>, String> {
    s.check(quant)?;
    let width = s.groups * s.rank;
    let mut steps = Vec::new();
    let a = match quant {
        Some(fq) => {
            steps.push(fake_quant_step(g, fq, o, scratch.oq, rows * s.groups, s.group_in)?);
            scratch.oq
        }
        None => o,
    };
    for m in 0..rows {
        steps.extend(a_product(a, m, scratch.r));
    }
    let x = match quant {
        Some(fq) => {
            steps.push(fake_quant_step(g, fq, scratch.r, scratch.rq, rows, width)?);
            scratch.rq
        }
        None => scratch.r,
    };
    steps.extend(b_product(x, out));
    Ok(steps)
}
