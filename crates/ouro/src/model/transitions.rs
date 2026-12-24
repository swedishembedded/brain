// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for getting more quality out of
// every pass of a looped language model for its clients. If your team needs
// expertise in recurrent-depth architectures and hand-written backward passes
// then you can procure our services by sending an email to
// info@swedishembedded.com.

//! HelixLoop loop transition blocks in Ouro's device graph ([`OuroConfig::loop_transition_rank`], host reference
//! [`model::helix`]).
//!
//! A block sits at every pass's exit. Pass `p` reads the stream `s` (the embedding for pass 0, the previous pass's
//! final-normed output otherwise, which is what the pass's first layer reads) and ends on `h` (its last visit's
//! output); the block writes `s + (1 + tanh(R_g o)) (h - s) + R_u o`, which the final norm, the exit gate, the head and
//! the next pass then read in place of `h`. The math is the host module's, step for step: three gainless RMS norms
//! (the shared `rmsnorm` kernels over a gain of ones), the GEMMs through the model's own linear, `silu`, and two
//! elementwise kernels for the mixer and the update (`helix_mix`, `helix_update`, with their backwards).
//!
//! The backward recomputes the block from `s` and `h` (as the layers recompute from their boundaries) and returns the
//! gradients of both: with `D = h - s` and `x = s + D = h`, `dh = dD + dx` and `ds = dout + ds_norm - dD`, where `dD`
//! collects the update's direct term and the increment norm's.

use super::*;

/// Kernels a transition block dispatches beside the model's, resolved by name.
pub(crate) const KERNELS: &[(&str, &str)] = &[
    ("helix_mix", kernels::HELIX_MIX),
    ("helix_mix_bwd", kernels::HELIX_MIX_BWD),
    ("helix_update", kernels::HELIX_UPDATE),
    ("helix_update_bwd", kernels::HELIX_UPDATE_BWD),
    ("sub", kernels::SUB),
    ("silu", kernels::SILU),
    ("silu_bwd", kernels::SILU_BWD),
];

#[derive(Clone, Copy)]
pub(crate) struct Ids {
    mix: usize,
    mix_bwd: usize,
    update: usize,
    update_bwd: usize,
    sub: usize,
    silu: usize,
    silu_bwd: usize,
}

impl Ids {
    pub(crate) fn resolve(gpu: &Gpu) -> Result<Ids, String> {
        Ok(Ids {
            mix: named(gpu, "helix_mix")?,
            mix_bwd: named(gpu, "helix_mix_bwd")?,
            update: named(gpu, "helix_update")?,
            update_bwd: named(gpu, "helix_update_bwd")?,
            sub: named(gpu, "sub")?,
            silu: named(gpu, "silu")?,
            silu_bwd: named(gpu, "silu_bwd")?,
        })
    }
}

/// `y = x · Wᵀ` for the weight named `w` (`[n, k]`) over `m` rows: the caller's own GEMM path.
pub(crate) type Linear<'a> = dyn Fn(&mut Vec<Step>, &DeviceBuffer, &str, &DeviceBuffer, u32, u32, u32) + 'a;

/// One block's forward intermediates over `rows` tokens, shared by every pass (the backward recomputes them).
pub(crate) struct Scratch {
    rows: u32,
    ones: DeviceBuffer,
    dlt: DeviceBuffer,
    s_hat: DeviceBuffer,
    d_hat: DeviceBuffer,
    x_hat: DeviceBuffer,
    a: DeviceBuffer,
    a2: DeviceBuffer,
    e: DeviceBuffer,
    q: DeviceBuffer,
    k: DeviceBuffer,
    v: DeviceBuffer,
    z: DeviceBuffer,
    o: DeviceBuffer,
    tg: DeviceBuffer,
    u: DeviceBuffer,
}

impl Scratch {
    pub(crate) fn new(gpu: &Gpu, shape: model::helix::Shape, rows: u32) -> Scratch {
        let (n, d, r) = (rows as u64, shape.d as u64, shape.r as u64);
        let st = |x: u64| gpu.storage(x);
        let ones = st(d);
        gpu.write_f32(&ones, &vec![1.0; shape.d]);
        Scratch {
            rows,
            ones,
            dlt: st(n * d),
            s_hat: st(n * d),
            d_hat: st(n * d),
            x_hat: st(n * d),
            a: st(n * r),
            a2: st(n * r),
            e: st(n * r),
            q: st(n * r),
            k: st(n * r),
            v: st(n * r),
            z: st(n * r),
            o: st(n * r),
            tg: st(n * d),
            u: st(n * d),
        }
    }
}

/// The steps of pass `pass`'s block over `s` and `h` (`[rows, d]` each), writing the stream after it into `out`.
#[allow(clippy::too_many_arguments)] // the block's two inputs, its output, and what runs it
pub(crate) fn forward_steps(gpu: &Gpu, norms: &KernelIds, ids: &Ids, linear: &Linear<'_>, sc: &Scratch, shape: model::helix::Shape, pass: usize, s: &DeviceBuffer, h: &DeviceBuffer, out: &DeviceBuffer) -> Vec<Step> {
    let (n, d, r) = (sc.rows, shape.d as u32, shape.r as u32);
    let eps = shape.eps as f32;
    let w = |t: &str| format!("{}{t}.weight", OuroConfig::transition_prefix(pass));
    let mut steps = vec![gpu.step(ids.sub, &[h, s, &sc.dlt], &[n * d, 0, 0], n * d)];
    steps.push(block::rmsnorm_fwd(gpu, norms, s, &sc.ones, &sc.s_hat, d, n, eps));
    steps.push(block::rmsnorm_fwd(gpu, norms, &sc.dlt, &sc.ones, &sc.d_hat, d, n, eps));
    steps.push(block::rmsnorm_fwd(gpu, norms, h, &sc.ones, &sc.x_hat, d, n, eps));
    // `z` holds the summary's share of the encoder until the gate's projection overwrites it.
    linear(&mut steps, &sc.s_hat, &w("w_s"), &sc.z, n, d, r);
    linear(&mut steps, &sc.d_hat, &w("w_d"), &sc.a2, n, d, r);
    steps.push(gpu.step(ADD2, &[&sc.z, &sc.a2, &sc.a], &[n * r], n * r));
    steps.push(gpu.step(ids.silu, &[&sc.a, &sc.e], &[n * r], n * r));
    linear(&mut steps, &sc.x_hat, &w("w_q"), &sc.q, n, d, r);
    linear(&mut steps, &sc.e, &w("w_k"), &sc.k, n, r, r);
    linear(&mut steps, &sc.e, &w("w_v"), &sc.v, n, r, r);
    linear(&mut steps, &sc.e, &w("w_b"), &sc.z, n, r, r);
    steps.push(gpu.step(ids.mix, &[&sc.q, &sc.k, &sc.v, &sc.z, &sc.o], &[n * r], n * r));
    linear(&mut steps, &sc.o, &w("r_g"), &sc.tg, n, r, d);
    linear(&mut steps, &sc.o, &w("r_u"), &sc.u, n, r, d);
    steps.push(gpu.step(ids.update, &[s, &sc.dlt, &sc.tg, &sc.u, out], &[n * d], n * d));
    steps
}

/// The backward's scratch over `rows` tokens, shared by every pass.
pub(crate) struct GradScratch {
    d_out: DeviceBuffer,
    d_tg: DeviceBuffer,
    d_dlt: DeviceBuffer,
    d_o: DeviceBuffer,
    dq: DeviceBuffer,
    dk: DeviceBuffer,
    dv: DeviceBuffer,
    dz: DeviceBuffer,
    de: DeviceBuffer,
    da: DeviceBuffer,
    dx_hat: DeviceBuffer,
    ds_hat: DeviceBuffer,
    dd_hat: DeviceBuffer,
    dh_x: DeviceBuffer,
    dd_n: DeviceBuffer,
    ds_n: DeviceBuffer,
    /// The gradient of the stream the block read: added to the pass's input gradient by the caller.
    pub(crate) ds: DeviceBuffer,
    rms_inv: DeviceBuffer,
}

impl GradScratch {
    pub(crate) fn new(gpu: &Gpu, shape: model::helix::Shape, rows: u32) -> GradScratch {
        let (n, d, r) = (rows as u64, shape.d as u64, shape.r as u64);
        let st = |x: u64| gpu.storage(x);
        GradScratch {
            d_out: st(n * d),
            d_tg: st(n * d),
            d_dlt: st(n * d),
            d_o: st(n * r),
            dq: st(n * r),
            dk: st(n * r),
            dv: st(n * r),
            dz: st(n * r),
            de: st(n * r),
            da: st(n * r),
            dx_hat: st(n * d),
            ds_hat: st(n * d),
            dd_hat: st(n * d),
            dh_x: st(n * d),
            dd_n: st(n * d),
            ds_n: st(n * d),
            ds: st(n * d),
            rms_inv: st(n),
        }
    }

    /// Where the caller's final-norm backward writes the gradient of the block's output.
    pub(crate) fn d_out(&self) -> &DeviceBuffer {
        &self.d_out
    }
}

/// `dx (+)= dy · W` for the weight named `w` (`[n, k]`) over `m` rows, accumulating when asked.
pub(crate) type LinearDx<'a> = dyn Fn(&mut Vec<Step>, &DeviceBuffer, &str, &DeviceBuffer, u32, u32, u32, bool) + 'a;
/// `dW += dyᵀ · x` for the weight named `w` (`[n, k]`) over `m` rows.
pub(crate) type LinearDw<'a> = dyn Fn(&mut Vec<Step>, &DeviceBuffer, &DeviceBuffer, &str, u32, u32, u32) + 'a;

/// The backward GEMMs of the caller's path.
pub(crate) struct LinearBwd<'a> {
    pub dx: &'a LinearDx<'a>,
    pub dw: &'a LinearDw<'a>,
}

/// The backward of pass `pass`'s block from the gradient of its output ([`GradScratch::d_out`], written by the caller
/// after running [`forward_steps`] again, whose intermediates this reads): adds every block weight's gradient, writes
/// the gradient of `h` into `dh` and leaves the gradient of `s` in [`GradScratch::ds`].
#[allow(clippy::too_many_arguments)] // the forward's inputs, the backward's scratch and output, and what runs it
pub(crate) fn backward_steps(
    gpu: &Gpu,
    norms: &KernelIds,
    ids: &Ids,
    bwd: &LinearBwd<'_>,
    sc: &Scratch,
    gs: &GradScratch,
    shape: model::helix::Shape,
    pass: usize,
    s: &DeviceBuffer,
    h: &DeviceBuffer,
    dh: &DeviceBuffer,
) -> Vec<Step> {
    let (n, d, r) = (sc.rows, shape.d as u32, shape.r as u32);
    let eps = shape.eps as f32;
    let w = |t: &str| format!("{}{t}.weight", OuroConfig::transition_prefix(pass));
    let mut steps = Vec::new();
    // s_r = s + (1 + tanh(tg)) dlt + u.
    steps.push(gpu.step(ids.update_bwd, &[&gs.d_out, &sc.dlt, &sc.tg, &gs.d_tg, &gs.d_dlt], &[n * d], n * d));
    (bwd.dx)(&mut steps, &gs.d_tg, &w("r_g"), &gs.d_o, n, r, d, false);
    (bwd.dx)(&mut steps, &gs.d_out, &w("r_u"), &gs.d_o, n, r, d, true);
    (bwd.dw)(&mut steps, &gs.d_tg, &sc.o, &w("r_g"), n, r, d);
    (bwd.dw)(&mut steps, &gs.d_out, &sc.o, &w("r_u"), n, r, d);
    // o = beta SiLU(q) v + (1 - beta) k.
    steps.push(gpu.step(ids.mix_bwd, &[&gs.d_o, &sc.q, &sc.k, &sc.v, &sc.z, &gs.dq, &gs.dv], &[n * r, 0], n * r));
    steps.push(gpu.step(ids.mix_bwd, &[&gs.d_o, &sc.q, &sc.k, &sc.v, &sc.z, &gs.dk, &gs.dz], &[n * r, 1], n * r));
    (bwd.dx)(&mut steps, &gs.dq, &w("w_q"), &gs.dx_hat, n, d, r, false);
    (bwd.dw)(&mut steps, &gs.dq, &sc.x_hat, &w("w_q"), n, d, r);
    (bwd.dx)(&mut steps, &gs.dk, &w("w_k"), &gs.de, n, r, r, false);
    (bwd.dx)(&mut steps, &gs.dv, &w("w_v"), &gs.de, n, r, r, true);
    (bwd.dx)(&mut steps, &gs.dz, &w("w_b"), &gs.de, n, r, r, true);
    for (dy, name) in [(&gs.dk, "w_k"), (&gs.dv, "w_v"), (&gs.dz, "w_b")] {
        (bwd.dw)(&mut steps, dy, &sc.e, &w(name), n, r, r);
    }
    // e = SiLU(W_s s^ + W_d D^).
    steps.push(gpu.step(ids.silu_bwd, &[&sc.a, &gs.de, &gs.da], &[n * r], n * r));
    (bwd.dx)(&mut steps, &gs.da, &w("w_s"), &gs.ds_hat, n, d, r, false);
    (bwd.dx)(&mut steps, &gs.da, &w("w_d"), &gs.dd_hat, n, d, r, false);
    (bwd.dw)(&mut steps, &gs.da, &sc.s_hat, &w("w_s"), n, d, r);
    (bwd.dw)(&mut steps, &gs.da, &sc.d_hat, &w("w_d"), n, d, r);
    // The gainless norms of h (= s + D), D and s.
    steps.extend(block::rmsnorm_bwd(gpu, norms, h, &sc.ones, &gs.dx_hat, &gs.dh_x, &gs.rms_inv, None, d, n, eps));
    steps.extend(block::rmsnorm_bwd(gpu, norms, &sc.dlt, &sc.ones, &gs.dd_hat, &gs.dd_n, &gs.rms_inv, None, d, n, eps));
    steps.extend(block::rmsnorm_bwd(gpu, norms, s, &sc.ones, &gs.ds_hat, &gs.ds_n, &gs.rms_inv, None, d, n, eps));
    // dD = d_dlt + dd_n (into d_tg, free now); dh = dD + dh_x; ds = dout + ds_n - dD (through dd_hat, free now).
    steps.push(gpu.step(ADD2, &[&gs.d_dlt, &gs.dd_n, &gs.d_tg], &[n * d], n * d));
    steps.push(gpu.step(ADD2, &[&gs.d_tg, &gs.dh_x, dh], &[n * d], n * d));
    steps.push(gpu.step(ADD2, &[&gs.d_out, &gs.ds_n, &gs.dd_hat], &[n * d], n * d));
    steps.push(gpu.step(ids.sub, &[&gs.dd_hat, &gs.d_tg, &gs.ds], &[n * d, 0, 0], n * d));
    steps
}

/// A build's transition blocks: their shape and kernels, each pass's output stream, and the shared scratch.
pub(crate) struct Transitions {
    pub(crate) shape: model::helix::Shape,
    pub(crate) ids: Ids,
    /// Per pass, the stream after its block (`[rows, d]`): what the final norm reads.
    pub(crate) out: Vec<DeviceBuffer>,
    pub(crate) scratch: Scratch,
    pub(crate) grad: Option<GradScratch>,
}

impl Transitions {
    pub(crate) fn new(gpu: &Gpu, shape: model::helix::Shape, rows: u32, passes: usize, train: bool) -> Result<Transitions, String> {
        Ok(Transitions {
            shape,
            ids: Ids::resolve(gpu)?,
            out: (0..passes).map(|_| gpu.storage(rows as u64 * shape.d as u64)).collect(),
            scratch: Scratch::new(gpu, shape, rows),
            grad: train.then(|| GradScratch::new(gpu, shape, rows)),
        })
    }
}

impl Ouro {
    /// The stream pass `p` reads: the embedding (its entry boundary) for the first pass, the previous pass's
    /// final-normed output after.
    pub(super) fn pass_input(&self, p: usize) -> &DeviceBuffer {
        if p == 0 {
            &self.res[self.plan.pass(0)[0].index]
        } else {
            &self.hs[p - 1]
        }
    }

    /// The stream pass `p`'s final norm reads: its block's output with transition blocks, its last boundary without.
    pub(super) fn pass_output(&self, p: usize) -> &DeviceBuffer {
        match &self.transitions {
            Some(tr) => &tr.out[p],
            None => &self.res[self.pass_end(p)],
        }
    }

    /// Pass `p`'s transition block, after its last layer (nothing without blocks).
    pub(super) fn transition_steps(&self, steps: &mut Vec<Step>, p: usize) {
        let Some(tr) = &self.transitions else { return };
        let linear = |st: &mut Vec<Step>, x: &DeviceBuffer, w: &str, y: &DeviceBuffer, m: u32, k: u32, n: u32| self.linear(st, x, w, y, m, k, n);
        steps.extend(forward_steps(&self.gpu, &self.k(), &tr.ids, &linear, &tr.scratch, tr.shape, p, self.pass_input(p), &self.res[self.pass_end(p)], &tr.out[p]));
    }

    /// The backward of pass `p`'s final norm and transition block: from the gradient of the pass's normed output
    /// (`dhs`) to the gradient of its last boundary (`dres_end`), the stream's gradient added to the pass input's
    /// (the previous pass's `dhs`, or `ds0` for the first pass, which the caller adds to the embedding's).
    pub(super) fn transition_bwd_steps(&self, steps: &mut Vec<Step>, p: usize, dhs: &DeviceBuffer, dres_end: &DeviceBuffer, rms_inv: &DeviceBuffer) {
        let (cfg, n, d) = (&self.cfg, self.rows(), self.cfg.d_model);
        let tr = self.transitions.as_ref().expect("a transition backward on a build with blocks");
        let gs = tr.grad.as_ref().expect("a transition backward on a training build");
        let linear = |st: &mut Vec<Step>, x: &DeviceBuffer, w: &str, y: &DeviceBuffer, m: u32, k: u32, n: u32| self.linear(st, x, w, y, m, k, n);
        let dx = |st: &mut Vec<Step>, dy: &DeviceBuffer, w: &str, dx: &DeviceBuffer, m: u32, k: u32, n: u32, acc: bool| self.linear_dx(st, dy, w, dx, m, k, n, acc);
        let dw = |st: &mut Vec<Step>, dy: &DeviceBuffer, x: &DeviceBuffer, w: &str, m: u32, k: u32, n: u32| self.linear_dw(st, dy, x, w, m, k, n);
        let (s, h) = (self.pass_input(p), &self.res[self.pass_end(p)]);
        // The block's output first (the final norm's backward reads it), then the norm's backward into the block.
        steps.extend(forward_steps(&self.gpu, &self.k(), &tr.ids, &linear, &tr.scratch, tr.shape, p, s, h, &tr.out[p]));
        steps.extend(block::rmsnorm_bwd(&self.gpu, &self.k(), &tr.out[p], self.ps.w("norm.weight"), dhs, gs.d_out(), rms_inv, Some(self.ps.g("norm.weight")), d, n, cfg.norm_eps));
        steps.extend(backward_steps(&self.gpu, &self.k(), &tr.ids, &LinearBwd { dx: &dx, dw: &dw }, &tr.scratch, gs, tr.shape, p, s, h, dres_end));
        if p > 0 {
            steps.push(self.gpu.step(AXPY, &[&self.grad.as_ref().expect("training").dhs[p - 1], &gs.ds], &[n * d, gpu_core::f(1.0)], n * d));
        }
    }

    /// The first pass's stream gradient from its transition block, added to the embedding's boundary gradient once the
    /// first pass's layers have written it (nothing without blocks).
    pub(super) fn transition_input_grad_steps(&self, steps: &mut Vec<Step>, dres0: &DeviceBuffer) {
        let Some(gs) = self.transitions.as_ref().and_then(|tr| tr.grad.as_ref()) else { return };
        let nd = self.rows() * self.cfg.d_model;
        steps.push(self.gpu.step(AXPY, &[dres0, &gs.ds], &[nd, gpu_core::f(1.0)], nd));
    }
}
