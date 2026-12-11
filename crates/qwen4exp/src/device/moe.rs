// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for serving sparse mixture-of-experts models on GPUs without a host round
// trip per token for its clients. If your team needs expertise in model porting and GPU inference engineering then
// you can procure our services by sending an email to info@swedishembedded.com.

//! The MoE block on the device: the router through the op façade, `router_gate`'s softmax with its top-k
//! renormalised, every routed expert through `model::moe`'s device-side grouped forward (routing, row permutation,
//! one grouped GEMM per projection, combine: no readback of the routing), the gated shared expert added.
//!
//! The experts are held as one bank per projection (`[experts * ff, hidden]` gate and up, `[experts * hidden, ff]`
//! down), the layout the grouped GEMM addresses.

use gpu_core::DeviceBuffer;
use model::moe::{expert_fwd_grouped, router_fwd, shared_expert_fwd, GroupedExpertFwdIds, GroupedExpertScratch, MoeIds, MoeShape, SharedExpertIds, SharedExpertScratch};
use model::ops::Weight;

use super::{Ctx, Upload};
use crate::config::TextConfig;
use crate::trace::Trace;

/// One MoE block's weights on the device.
pub(crate) struct MoeLayer {
    router: Weight,
    gate_bank: DeviceBuffer,
    up_bank: DeviceBuffer,
    down_bank: DeviceBuffer,
    shared_gate: DeviceBuffer,
    shared_up: DeviceBuffer,
    shared_down: DeviceBuffer,
    shared_expert_gate: DeviceBuffer,
    experts: u32,
    top_k: u32,
    ff: u32,
    shared_ff: u32,
    moe: MoeIds,
    grouped: GroupedExpertFwdIds,
    shared: SharedExpertIds,
}

impl MoeLayer {
    pub(crate) fn upload(up: &Upload, text: &TextConfig, layer: usize) -> Result<MoeLayer, String> {
        let m = &text.moe;
        let name = |leaf: &str| format!("blocks.{layer}.mlp.{leaf}");
        let bank = |proj: &str| -> Result<DeviceBuffer, String> {
            let names: Vec<String> = (0..m.num_experts).map(|e| name(&format!("experts.{e}.{proj}.weight"))).collect();
            up.stacked(&names.iter().map(String::as_str).collect::<Vec<_>>(), |v| v)
        };
        let k = |n: &str| model::block::kernel_slot(up.g, n);
        Ok(MoeLayer {
            router: up.linear(&name("router.weight"), m.num_experts, text.hidden_size)?,
            gate_bank: bank("gate")?,
            up_bank: bank("up")?,
            down_bank: bank("down")?,
            shared_gate: up.tensor(&name("shared_expert.gate.weight"))?,
            shared_up: up.tensor(&name("shared_expert.up.weight"))?,
            shared_down: up.tensor(&name("shared_expert.down.weight"))?,
            shared_expert_gate: up.tensor(&name("shared_expert_gate.weight"))?,
            experts: m.num_experts as u32,
            top_k: m.num_experts_per_tok as u32,
            ff: m.moe_intermediate_size as u32,
            shared_ff: m.shared_expert_intermediate_size as u32,
            moe: MoeIds { router_gate: k("router_gate"), linear_gated: k("moe_linear_gated"), silu_mul: k("silu_mul"), scale_add: k("scale_add") },
            grouped: GroupedExpertFwdIds {
                router_topk_compact: k("router_topk_compact"),
                group_counts: k("moe_group_counts"),
                scan_block: k("scan_block"),
                scan_add: k("scan_add"),
                perm_emit: k("moe_group_perm_emit"),
                gather: k("embed"),
                gemm_grouped: k(model::moe::GroupedGemm::Reference.forward_slot()),
                silu_mul: k("silu_mul"),
                combine: k("moe_group_combine"),
            },
            shared: SharedExpertIds { matmul: k("matmul"), silu_mul: k("silu_mul"), sigmoid: k("sigmoid"), scale_row: k("scale_row"), add2: k("add2") },
        })
    }

    /// The block's output `[rows, hidden]` for decoder layer `layer`'s input `x [rows, hidden]`.
    pub(crate) fn forward(&self, c: &Ctx, layer: usize, x: &DeviceBuffer, rows: u32, trace: &mut Option<&mut Trace>) -> DeviceBuffer {
        let g = &c.g;
        let d = c.text.hidden_size as u32;
        let shape = MoeShape { rows, d_model: d, moe_ff: self.ff, n_experts: self.experts, top_k: self.top_k };
        let buf = |n: u32| g.storage(u64::from(n));
        let mut s = Vec::new();
        let logits = c.linear(&mut s, &self.router, x, rows);
        let gate = buf(rows * self.experts);
        s.push(router_fwd(g, &self.moe, &shape, &logits, &gate, true, 1.0));
        let routed = buf(rows * d);
        let scratch = GroupedExpertScratch::new(g, &shape);
        s.extend(expert_fwd_grouped(g, &self.grouped, &shape, x, &gate, &self.gate_bank, &self.up_bank, &self.down_bank, &scratch, &routed));
        let sff = self.shared_ff;
        let (gate_pre, up, h, mlp_out, gate_logits, gate_scalar, scaled) = (buf(rows * sff), buf(rows * sff), buf(rows * sff), buf(rows * d), buf(rows), buf(rows), buf(rows * d));
        let shared = SharedExpertScratch { gate_pre: &gate_pre, up: &up, h: &h, mlp_out: &mlp_out, gate_logits: &gate_logits, gate_scalar: &gate_scalar, scaled: &scaled };
        let out = buf(rows * d);
        s.extend(shared_expert_fwd(g, &self.shared, rows, d, sff, x, &self.shared_gate, &self.shared_up, &self.shared_down, Some(&self.shared_expert_gate), &shared, &routed, &out));
        g.submit(&[], &s);
        let tap = |leaf: &'static str| move || format!("layers.{layer}.mlp.{leaf}");
        c.tap(trace, tap("gate.logits"), &logits, (rows * self.experts) as usize);
        c.tap(trace, tap("experts.out"), &routed, (rows * d) as usize);
        c.tap(trace, tap("shared_expert.out"), &mlp_out, (rows * d) as usize);
        c.tap(trace, tap("out"), &out, (rows * d) as usize);
        out
    }
}
