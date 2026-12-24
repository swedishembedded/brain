// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for training mixture-of-experts
// language models with their experts split across cards and machines for its
// clients. If your team needs expertise in expert-parallel training then you can
// procure our services by sending an email to info@swedishembedded.com.

//! Qwen3.5-MoE's routed experts trained expert-parallel ([`model::moe::ep`]) over an expert group
//! ([`Qwen35::set_expert_parallel`]).
//!
//! Rank `i` of a group of `P` ranks computes expert shard `i` (experts `[i * E / P, (i + 1) * E / P)`) of every layer
//! for every rank's tokens: each training forward routes this rank's rows on the device as before, sends every routed
//! row to the rank holding its expert ([`moe_ep_fwd_train`]) and combines what comes back; each backward sends the
//! rows' output gradients the same way and takes their input gradients back ([`moe_ep_bwd`]). The router, the shared
//! expert and every dense tensor run on each rank's own rows as on one device, and stay replicated.
//!
//! The weights stay where a training build keeps them, one tensor per expert, on every rank: a layer's forward gathers
//! this rank's shard into the contiguous banks the grouped GEMMs read, and its backward gathers the shard's gradients
//! into banks, adds the shard's weight gradients over every rank's rows, and puts them back. The other experts'
//! gradients stay zero on this rank, so the data-parallel sum of the ranks' gradients holds each expert's gradient
//! once, from the rank that computed it.
//!
//! # Weighing the ranks' rows
//!
//! A data-parallel step weights rank `r`'s gradient by its supervised positions `w_r`
//! ([`model::reduce_grads_weighted`]: `sum_r w_r g_r / sum_r w_r`). An expert shard's gradient on its rank sums every
//! rank's rows, so the reduction's weight of the computing rank would be applied to all of them. Each rank therefore
//! sends its rows' output gradients multiplied by its own micro-batch's supervised positions (the count its loss
//! gradient divides by, so a sent row carries the gradient of the summed loss; the input and routing gradients that
//! come back are divided by it again), and before the reduction ([`Qwen35::prepare_ep_reduction`]) the shard's
//! gradients are multiplied by the micro-batches since the gradients were zeroed over this rank's own weight. The
//! reduction then gives every expert `A * sum_s sum_m n_sm g_sm / W` for `A` micro-batches: the dense tensors'
//! weighting exactly with one micro-batch a step, and the summed-loss gradient of the whole step with more (where the
//! dense tensors' `sum_m g_m` weighs each micro-batch's mean alike).
//!
//! The grouped GEMMs sum each expert's rows in another order than the one-device path's per-expert ones, and the
//! routing and input gradients pass through one multiplication and one division by the count: an expert-parallel step
//! equals the one-device step within the reduction band, not bit for bit.

use std::cell::{Cell, RefCell};

use gpu_core::{f, DeviceBuffer};
use model::glu::{GatedAct, GluIds, GluLayout, GluSpec};
use model::moe::ep::{local_experts, moe_ep_bwd, moe_ep_fwd_train, EpIds, EpOptions, EpPayload, EpSaved, ExpertParallel, LocalBanks};
use model::moe::{router_bwd, GroupedBankGrads, GroupedExpertBwdIds, GroupedExpertBwdScratch, GroupedExpertFwdIds, GroupedExpertScratch, MoeShape, RouterKind};

use super::{grouped_expert_ids, router_bwd_ids, Qwen35, AXPY, GRAD_SCALE, SPLICE, SPLICE_BWD};

/// The expert group a training build runs its routed experts over, the kernels the expert-parallel path dispatches,
/// and what the reduction needs to bring the shard's gradients to this rank's scale.
pub(super) struct ExpertParallelState {
    group: ExpertParallel,
    fwd: GroupedExpertFwdIds,
    ep: EpIds,
    glu: GluIds,
    bwd: GroupedExpertBwdIds,
    /// Backward passes since the gradients were last zeroed: the micro-batches whose rows the shard's gradients sum.
    backwards: Cell<u32>,
    /// The first exchange that failed ([`model::Model::collective_failure`]); once set, no further exchange is
    /// attempted and the step is the job's failure.
    failure: RefCell<Option<String>>,
}

/// One layer's expert-parallel forward, kept for its backward: the token side's routing ([`GroupedExpertScratch`]),
/// what the exchange kept, and this rank's shard of the layer's experts as banks. `saved` is `None` when the exchange
/// failed.
pub(super) struct EpLayerActs {
    scratch: GroupedExpertScratch,
    banks: [DeviceBuffer; 3],
    saved: Option<EpSaved>,
}

/// The routed experts are SwiGLU over separate gate and up projections, as the one-device path computes them.
const SPEC: GluSpec = GluSpec { act: GatedAct::SwiGlu, layout: GluLayout::Separate };

/// Router kind of this family (`Qwen35::moe_sublayer`): softmax, top-k renormalised, no auxiliary terms.
const ROUTER: RouterKind = RouterKind::Softmax { aux_coef: 0.0, z_coef: 0.0, norm_topk_prob: true, routed_scaling: 1.0 };

impl Qwen35 {
    /// Train this build's routed experts expert-parallel over `group` (module documentation). Refused by name for an
    /// inference build, a LoRA build (its experts are frozen), a layer-streamed build, a pipeline stage, and a group the
    /// experts do not split over evenly.
    pub fn set_expert_parallel(&mut self, group: ExpertParallel) -> Result<(), String> {
        if !self.is_train {
            return Err("expert parallelism: this is an inference build; the experts of a training build are split".to_string());
        }
        if self.cfg.lora.is_some() {
            return Err("expert parallelism: a LoRA build's routed experts are frozen; a full training build splits them".to_string());
        }
        if self.streamed.is_some() {
            return Err("expert parallelism: a layer-streamed build keeps its experts in a window of layers, not resident on every rank".to_string());
        }
        if self.shard.start != 0 || self.shard.end != self.cfg.n_layers as usize {
            return Err(format!("expert parallelism: this build is the pipeline stage of layers {}..{}; the whole model splits its experts", self.shard.start, self.shard.end));
        }
        group.check(self.cfg.n_experts)?;
        let g = &self.gpu;
        let glu = |name: &str| g.kernel_index(name).ok_or_else(|| format!("expert parallelism needs the kernel '{name}' registered (model::moe::COMPACT_TRAIN_KERNELS)"));
        self.ep = Some(ExpertParallelState {
            group,
            fwd: grouped_expert_ids(),
            ep: EpIds::resolve(g)?,
            glu: GluIds { act: glu("glu_act")?, act_bwd: glu("glu_act_bwd")? },
            bwd: GroupedExpertBwdIds::resolve(g)?,
            backwards: Cell::new(0),
            failure: RefCell::new(None),
        });
        Ok(())
    }

    /// The expert group this build trains over, when it was given one.
    pub fn expert_parallel(&self) -> Option<&ExpertParallel> {
        self.ep.as_ref().map(|ep| &ep.group)
    }

    /// The first expert-parallel exchange that failed, if one did.
    pub(super) fn ep_failure(&self) -> Option<String> {
        self.ep.as_ref().and_then(|ep| ep.failure.borrow().clone())
    }

    /// A new step's gradients start from zero: so does the count of micro-batches they sum.
    pub(super) fn ep_zero_grads(&self) {
        if let Some(ep) = &self.ep {
            ep.backwards.set(0);
        }
    }

    /// This rank's experts of layer `l`, in shard order.
    fn local_experts_of(&self, ep: &ExpertParallelState) -> std::ops::Range<u32> {
        local_experts(self.cfg.n_experts, ep.group.ranks(), ep.group.rank)
    }

    /// Layer `l`'s expert-parallel routed experts for this rank's `x` (`[rows, d]`) and dense `gate`, written into
    /// `out` (module documentation). The caller has submitted every step `x` and `gate` depend on.
    pub(super) fn experts_fwd_ep(&self, ep: &ExpertParallelState, l: usize, shape: &MoeShape, x: &DeviceBuffer, gate: &DeviceBuffer, out: &DeviceBuffer) -> EpLayerActs {
        let g = &self.gpu;
        let scratch = GroupedExpertScratch::new_for(g, shape, &SPEC);
        let banks = self.gather_shard(ep, l, |name| self.w(name));
        if ep.failure.borrow().is_some() {
            return EpLayerActs { scratch, banks, saved: None };
        }
        let options = EpOptions { payload: EpPayload::F32, timed: false };
        let local = LocalBanks::f32(&banks[0], Some(&banks[1]), &banks[2]);
        let saved = match moe_ep_fwd_train(g, &ep.fwd, &ep.ep, (&SPEC, &ep.glu), ep.group.group(), shape, x, gate, local, &scratch, options, out) {
            Ok((_, saved)) => Some(saved),
            Err(e) => {
                ep.failure.borrow_mut().get_or_insert(format!("qwen35moe: layer {l}'s expert-parallel forward: {e}"));
                None
            }
        };
        EpLayerActs { scratch, banks, saved }
    }

    /// This rank's shard of layer `l`'s experts as the three banks the grouped GEMMs read (gate, up, down), each
    /// expert's tensor from `tensor` (its weight or its gradient) copied into its slot.
    fn gather_shard<'a>(&'a self, ep: &ExpertParallelState, l: usize, tensor: impl Fn(&str) -> &'a DeviceBuffer) -> [DeviceBuffer; 3] {
        let g = &self.gpu;
        let per = self.cfg.moe_intermediate_size * self.cfg.d_model;
        let local = self.local_experts_of(ep);
        let banks = [(); 3].map(|_| g.storage(u64::from(local.len() as u32 * per)));
        let mut steps = Vec::new();
        for (slot, expert) in local.enumerate() {
            let (gate, up, down) = &self.moe_expert_names[l][expert as usize];
            for (bank, name) in banks.iter().zip([gate, up, down]) {
                steps.push(g.step(SPLICE, &[tensor(name), bank], &[per, slot as u32 * per], per));
            }
        }
        g.submit(&[], &steps);
        banks
    }

    /// Reverse of [`Self::experts_fwd_ep`] and the router: `d_xn2` receives the router weight's input gradient
    /// (written) and the routed experts' (added), from `d_moe_out`, the gradient of the layer's routed and shared
    /// output; the router weight's gradient and this rank's shard of the experts' weight gradients are added to.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn experts_bwd_ep(
        &self,
        ep: &ExpertParallelState,
        l: usize,
        acts: &EpLayerActs,
        shape: &MoeShape,
        (router_logits, gate, fe): (&DeviceBuffer, &DeviceBuffer, &DeviceBuffer),
        router_weight_bwd: Vec<gpu_core::Step>,
        d_router_logits: &DeviceBuffer,
        d_moe_out: &DeviceBuffer,
        d_xn2: &DeviceBuffer,
    ) {
        let g = &self.gpu;
        let (n, d, e) = (shape.rows, shape.d_model, shape.n_experts);
        // Rows travel weighted by this micro-batch's supervised positions (module documentation).
        let count = self.count.get();
        let d_out = g.storage(u64::from(n * d));
        let (d_gate, d_x) = (g.storage(u64::from(n * e)), g.storage(u64::from(n * d)));
        g.submit(&[], &[g.step(AXPY, &[&d_out, d_moe_out], &[n * d, f(count)], n * d)]);
        let bank_grads = self.gather_shard(ep, l, |name| self.g(name));
        let failed = ep.failure.borrow().is_some();
        if let (Some(saved), false) = (&acts.saved, failed) {
            let sb = GroupedExpertBwdScratch::new_for(g, shape, &SPEC);
            let grads = GroupedBankGrads { gate_up: Some(&bank_grads[0]), up: Some(&bank_grads[1]), down: Some(&bank_grads[2]) };
            let local = LocalBanks::f32(&acts.banks[0], Some(&acts.banks[1]), &acts.banks[2]);
            let options = EpOptions { payload: EpPayload::F32, timed: false };
            if let Err(err) = moe_ep_bwd(g, &ep.fwd, &ep.bwd, &ep.ep, (&SPEC, &ep.glu), ep.group.group(), shape, gate, &d_out, local, &grads, &acts.scratch, saved, &sb, options, Some(&d_gate), &d_x, false) {
                ep.failure.borrow_mut().get_or_insert(format!("qwen35moe: layer {l}'s expert-parallel backward: {err}"));
            }
        }
        let mut steps = vec![g.step(GRAD_SCALE, &[&d_gate], &[n * e, (1.0 / count).to_bits()], n * e)];
        steps.extend(router_bwd(g, &router_bwd_ids(), ROUTER, shape, router_logits, gate, &d_gate, d_router_logits, Some(fe)));
        steps.extend(router_weight_bwd);
        steps.push(g.step(AXPY, &[d_xn2, &d_x], &[n * d, f(1.0 / count)], n * d));
        // The shard's gradients back into each expert's tensor (the banks are scratch, zeroed as they are read).
        let per = self.cfg.moe_intermediate_size * d;
        for (slot, expert) in self.local_experts_of(ep).enumerate() {
            let (gn, un, dn) = &self.moe_expert_names[l][expert as usize];
            for (bank, name) in bank_grads.iter().zip([gn, un, dn]) {
                steps.push(g.step(SPLICE_BWD, &[bank, self.g(name)], &[per, slot as u32 * per], per));
            }
        }
        g.submit(&[], &steps);
        if l == self.shard.start {
            ep.backwards.set(ep.backwards.get() + 1);
        }
    }

    /// [`model::Model::prepare_grad_reduction`] for an expert-parallel build: this rank's shard of every layer's
    /// expert gradients times the micro-batches they sum over `local_weight` (module documentation). The unweighted
    /// reduction is refused. Nothing for a build without an expert group.
    pub(super) fn prepare_ep_reduction(&self, local_weight: Option<f32>) -> Result<(), String> {
        let Some(ep) = &self.ep else { return Ok(()) };
        let weight = local_weight.ok_or("expert parallelism: an expert-parallel rank's expert gradients sum every rank's rows, each weighted by its sender's items; reduce them with the weighted reduction")?;
        if !(weight.is_finite() && weight > 0.0) {
            return Err(format!("expert parallelism: this rank's step weight {weight} is not a positive finite count"));
        }
        let micro_batches = ep.backwards.get();
        if micro_batches == 0 {
            return Ok(());
        }
        let factor = micro_batches as f32 / weight;
        let g = &self.gpu;
        let per = self.cfg.moe_intermediate_size * self.cfg.d_model;
        let mut steps = Vec::new();
        for l in self.shard.start..self.shard.end {
            for expert in self.local_experts_of(ep) {
                let (gn, un, dn) = &self.moe_expert_names[l][expert as usize];
                for name in [gn, un, dn] {
                    steps.push(g.step(GRAD_SCALE, &[self.g(name)], &[per, factor.to_bits()], per));
                }
            }
        }
        g.submit(&[], &steps);
        Ok(())
    }
}
