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
/// [`crate::act_quant::KERNELS`] as well); [`grouped_oproj_steps_by`] needs `copy_cols` for more than one row.
pub const KERNELS: [(&str, &str); 3] = [("bmm", kernels::BMM), ("matmul", kernels::MATMUL), ("copy_cols", kernels::COPY_COLS)];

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

/// The device steps of the projection, in order: the fake-quant of `o` (`act_qdq_nvfp4_mxfp8`), one `bmm` over the groups
/// for the low-rank stage (one row: `[rank, group_in] x [group_in, 1]` per group; more: `[rows, group_in] x [group_in,
/// rank]` per group over the group-major rows [`grouped_oproj_steps_by`] lays out), the fake-quant of `r`, and `matmul`
/// with `wo_b`. Kernels resolve by name ([`KERNELS`], [`crate::act_quant::KERNELS`]).
#[allow(clippy::too_many_arguments)]
pub fn grouped_oproj_steps(g: &Gpu, o: &DeviceBuffer, wo_a: &DeviceBuffer, wo_b: &DeviceBuffer, scratch: &OprojScratch, out: &DeviceBuffer, rows: u32, s: OprojShape, quant: Option<FakeQuant>) -> Result<Vec<Step>, String> {
    let kernel = |name: &str| g.kernel_index(name).ok_or_else(|| format!("kernel '{name}' is not registered on this Gpu: add model::grouped_oproj::KERNELS to the kernel list"));
    let (bmm, matmul) = (kernel("bmm")?, kernel("matmul")?);
    let width = s.groups * s.rank;
    let mut a_product = |a: &DeviceBuffer, rows: u32, r: &DeviceBuffer| {
        if rows == 1 {
            vec![crate::gdn::bmm_step(g, bmm, s.groups, s.rank, s.group_in, 1, false, false, 1.0, wo_a, 0, a, 0, r, 0)]
        } else {
            vec![crate::gdn::bmm_step(g, bmm, s.groups, rows, s.group_in, s.rank, false, true, 1.0, a, 0, wo_a, 0, r, 0)]
        }
    };
    let mut b_product = |x: &DeviceBuffer, out: &DeviceBuffer| vec![g.step(matmul, &[x, wo_b, out], &[rows, width, s.out_dim], rows * s.out_dim)];
    grouped_oproj_steps_by(g, o, scratch, out, rows, s, quant, &mut a_product, &mut b_product)
}

/// [`grouped_oproj_steps`] with its two products made by the caller, so weights held in a stored format run through the
/// product that reads that format. `a_product(a, rows, r)` is the low-rank stage over GROUP-MAJOR rows: `a` is `[groups,
/// rows, group_in]`, and it writes `r` `[groups, rows, rank]`, group `grp`'s block `a[grp] @ wo_a[grp]^T` (so a stored
/// weight's product runs once per group over all rows, `wo_a` rows `grp * rank ..`). One row is its own group-major
/// layout, so `a` and `r` are then the row-major buffers themselves; for more rows the op transposes `o` into
/// group-major scratch before and the result back after (`copy_cols`, `2 * groups` copies however many rows).
/// `b_product(x, out)` writes `out [rows, out_dim] = x [rows, groups * rank] @ wo_b^T`.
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
    if rows == 1 {
        steps.extend(a_product(a, 1, scratch.r));
    } else {
        let copy = g.kernel_index("copy_cols").ok_or("kernel 'copy_cols' is not registered on this Gpu: add model::grouped_oproj::KERNELS to the kernel list")?;
        let (gi, rk, gs) = (s.group_in, s.rank, s.groups);
        let (ag, rg) = (g.storage(u64::from(rows * gs * gi)), g.storage(u64::from(rows * gs * rk)));
        for grp in 0..gs {
            steps.push(g.step(copy, &[a, &ag], &[rows, gi, gs * gi, grp * gi, gi, grp * rows * gi], rows * gi));
        }
        steps.extend(a_product(&ag, rows, &rg));
        for grp in 0..gs {
            steps.push(g.step(copy, &[&rg, scratch.r], &[rows, rk, rk, grp * rows * rk, gs * rk, grp * rk], rows * rk));
        }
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

/// The pipelines [`grouped_oproj_bwd_steps`] dispatches (with [`KERNELS`]'s `bmm` and `copy_cols`).
pub const BWD_KERNELS: [(&str, &str); 1] = [("matmul_dx", kernels::MATMUL_DX)];

/// The host reference of the backward in the activation-f32 numerics (`quant = None`; a training forward runs without
/// the fake-quants, whose straight-through gradient would be the identity): for the gradient `d_out` (`[rows,
/// out_dim]`) of the projection's output, `(d_o, d_r)`: `d_r = d_out · wo_b` (`[rows, groups * rank]`, the gradient of
/// `wo_b`'s input) and `d_o[m, g] = d_r[m, g] · wo_a[g]` (`[rows, groups * group_in]`).
pub fn grouped_oproj_bwd_host(d_out: &[f32], rows: usize, wo_a: &[f32], wo_b: &[f32], s: OprojShape) -> (Vec<f32>, Vec<f32>) {
    let (g, gi, rk, d) = (s.groups as usize, s.group_in as usize, s.rank as usize, s.out_dim as usize);
    assert_eq!(d_out.len(), rows * d, "d_out");
    assert_eq!(wo_a.len(), g * rk * gi, "wo_a");
    assert_eq!(wo_b.len(), d * g * rk, "wo_b");
    let mut d_r = vec![0f32; rows * g * rk];
    for m in 0..rows {
        for o in 0..d {
            let dy = d_out[m * d + o];
            for j in 0..g * rk {
                d_r[m * g * rk + j] += dy * wo_b[o * g * rk + j];
            }
        }
    }
    let mut d_o = vec![0f32; rows * g * gi];
    for m in 0..rows {
        for grp in 0..g {
            for r in 0..rk {
                let dr = d_r[(m * g + grp) * rk + r];
                for c in 0..gi {
                    d_o[(m * g + grp) * gi + c] += dr * wo_a[(grp * rk + r) * gi + c];
                }
            }
        }
    }
    (d_o, d_r)
}

/// The backward of [`grouped_oproj_steps_by`] in the activation-f32 numerics, with its two products made by the caller
/// (a stored weight's input gradient through the product that reads that format; an adapter on `wo_b` adds its share
/// and takes its gradients in `b_dx`). `b_dx(d_out, d_r)` writes `d_r [rows, groups * rank] = d_out [rows, out_dim] ·
/// wo_b`; `a_dx(d_rg, rows, d_og)` writes the low-rank stage's input gradient over GROUP-MAJOR rows, `d_og [groups, rows,
/// group_in]`, group `grp`'s block `d_rg[grp] · wo_a[grp]` (`wo_a` rows `grp * rank ..`). As in the forward, one row is
/// its own group-major layout; more rows go through group-major scratch (`copy_cols`). `d_r` is scratch the caller
/// keeps; `d_o` (`[rows, groups * group_in]`) is written.
#[allow(clippy::too_many_arguments)]
pub fn grouped_oproj_bwd_steps_by(
    g: &Gpu,
    d_out: &DeviceBuffer,
    d_r: &DeviceBuffer,
    d_o: &DeviceBuffer,
    rows: u32,
    s: OprojShape,
    b_dx: &mut dyn FnMut(&DeviceBuffer, &DeviceBuffer) -> Vec<Step>,
    a_dx: &mut dyn FnMut(&DeviceBuffer, u32, &DeviceBuffer) -> Vec<Step>,
) -> Result<Vec<Step>, String> {
    let mut steps = b_dx(d_out, d_r);
    if rows == 1 {
        steps.extend(a_dx(d_r, 1, d_o));
        return Ok(steps);
    }
    let copy = g.kernel_index("copy_cols").ok_or("kernel 'copy_cols' is not registered on this Gpu: add model::grouped_oproj::KERNELS to the kernel list")?;
    let (gi, rk, gs) = (s.group_in, s.rank, s.groups);
    let (rg, og) = (g.storage(u64::from(rows * gs * rk)), g.storage(u64::from(rows * gs * gi)));
    for grp in 0..gs {
        steps.push(g.step(copy, &[d_r, &rg], &[rows, rk, gs * rk, grp * rk, rk, grp * rows * rk], rows * rk));
    }
    steps.extend(a_dx(&rg, rows, &og));
    for grp in 0..gs {
        steps.push(g.step(copy, &[&og, d_o], &[rows, gi, gi, grp * rows * gi, gs * gi, grp * gi], rows * gi));
    }
    Ok(steps)
}

/// [`grouped_oproj_bwd_steps_by`] over f32 weights: `d_r` by `matmul_dx` with `wo_b`, the low-rank stage by one `bmm`
/// over the groups (`[rows, rank] x [rank, group_in]` per group). Kernels resolve by name ([`KERNELS`], [`BWD_KERNELS`]).
#[allow(clippy::too_many_arguments)]
pub fn grouped_oproj_bwd_steps(g: &Gpu, d_out: &DeviceBuffer, wo_a: &DeviceBuffer, wo_b: &DeviceBuffer, d_r: &DeviceBuffer, d_o: &DeviceBuffer, rows: u32, s: OprojShape) -> Result<Vec<Step>, String> {
    let kernel = |name: &str| g.kernel_index(name).ok_or_else(|| format!("kernel '{name}' is not registered on this Gpu: add model::grouped_oproj::KERNELS and BWD_KERNELS to the kernel list"));
    let (bmm, dx) = (kernel("bmm")?, kernel("matmul_dx")?);
    let width = s.groups * s.rank;
    let mut b_dx = |dy: &DeviceBuffer, dr: &DeviceBuffer| vec![g.step(dx, &[dy, wo_b, dr], &[rows, width, s.out_dim, 0], rows * width)];
    let mut a_dx = |drg: &DeviceBuffer, m: u32, dog: &DeviceBuffer| vec![crate::gdn::bmm_step(g, bmm, s.groups, m, s.rank, s.group_in, false, false, 1.0, drg, 0, wo_a, 0, dog, 0)];
    grouped_oproj_bwd_steps_by(g, d_out, d_r, d_o, rows, s, &mut b_dx, &mut a_dx)
}
