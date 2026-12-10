// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for serving sparse mixture-of-experts models from checkpoints larger than
// memory for its clients. If your team needs expertise in model porting and inference engineering then you can
// procure our services by sending an email to info@swedishembedded.com.

//! The MoE block of Qwen4 (`Qwen4MoeTextSparseMoeBlock`), the Qwen3.5 block over `model::moe`: the router is a softmax
//! over every expert, its top-k renormalised to sum to one (`router_gate`); each selected expert is a SwiGLU combined
//! with its routing weight; the shared expert is a SwiGLU scaled per row by `sigmoid(shared_expert_gate(x))` and added.
//!
//! Only the experts some row selects are read from the [`crate::weights::Weights`] and uploaded, one at a time, after the router has
//! run: a release's 256 experts per layer are never decoded together.

use gpu_core::{DeviceBuffer, Gpu};
use model::hostmath::linear_rows;
use model::moe::{expert_fwd, router_fwd, shared_expert_fwd, ExpertScratch, MoeIds, MoeShape, SharedExpertIds, SharedExpertScratch};

use crate::config::TextConfig;
use crate::trace::Trace;
use crate::weights::Run;

/// The kernels the block dispatches.
pub(crate) const KERNELS: &[(&str, &str)] = &[
    ("router_gate", kernels::ROUTER_GATE),
    ("moe_linear_gated", kernels::MOE_LINEAR_GATED),
    ("silu_mul", kernels::SILU_MUL),
    ("scale_add", kernels::SCALE_ADD),
    ("matmul", kernels::MATMUL),
    ("sigmoid", kernels::SIGMOID),
    ("scale_row", kernels::SCALE_ROW),
    ("add2", kernels::ADD2),
];

/// The kernel slots of [`KERNELS`] on one device.
#[derive(Clone, Copy)]
struct MoeKernels {
    moe: MoeIds,
    shared: SharedExpertIds,
}

impl MoeKernels {
    fn resolve(g: &Gpu) -> MoeKernels {
        let k = |name: &str| model::block::kernel_slot(g, name);
        MoeKernels {
            moe: MoeIds { router_gate: k("router_gate"), linear_gated: k("moe_linear_gated"), silu_mul: k("silu_mul"), scale_add: k("scale_add") },
            shared: SharedExpertIds { matmul: k("matmul"), silu_mul: k("silu_mul"), sigmoid: k("sigmoid"), scale_row: k("scale_row"), add2: k("add2") },
        }
    }
}

/// The widths of the MoE block of `text`.
pub(crate) struct MoeGeometry {
    hidden: usize,
    experts: usize,
    top_k: usize,
    ff: usize,
    shared_ff: usize,
    kernels: MoeKernels,
}

impl MoeGeometry {
    /// The geometry of `text`'s MoE blocks, dispatching on `g` (whose pipeline list holds [`KERNELS`]).
    pub(crate) fn new(text: &TextConfig, g: &Gpu) -> MoeGeometry {
        let m = &text.moe;
        let (hidden, experts, top_k, ff, shared_ff) = (text.hidden_size, m.num_experts, m.num_experts_per_tok, m.moe_intermediate_size, m.shared_expert_intermediate_size);
        MoeGeometry { hidden, experts, top_k, ff, shared_ff, kernels: MoeKernels::resolve(g) }
    }

    /// The block's output `[rows, hidden]` for decoder layer `layer`'s input `x [rows, hidden]`.
    pub(crate) fn forward(&self, run: Run, layer: usize, x: &[f32], trace: &mut Trace) -> Result<Vec<f32>, String> {
        let (g, w, k) = (run.g, run.w, &self.kernels);
        let (d, e) = (self.hidden, self.experts);
        let rows = x.len() / d;
        let name = |leaf: &str| format!("blocks.{layer}.mlp.{leaf}");
        let tap = |leaf: &'static str| move || format!("layers.{layer}.mlp.{leaf}");
        let shape = MoeShape { rows: rows as u32, d_model: d as u32, moe_ff: self.ff as u32, n_experts: e as u32, top_k: self.top_k as u32 };

        let logits = linear_rows(x, &w.tensor(&name("router.weight"))?, rows, d, e);
        trace.put(tap("gate.logits"), &logits);
        let gate = g.storage((rows * e) as u64);
        g.submit(&[], &[router_fwd(g, &k.moe, &shape, &g.storage_init("moe_logits", &logits), &gate, true, 1.0)]);
        let dense_gate = g.read(&gate, rows * e);
        let (weights, indices) = self.top_k(&dense_gate);
        trace.put(tap("gate.weights"), &weights);
        trace.put(tap("gate.indices"), &indices);

        let x_d = g.storage_init("moe_x", x);
        let buf = |n: usize| g.storage(n as u64);
        let acc = buf(rows * d);
        let (gate_pre, up, h, expert_out) = (buf(rows * self.ff), buf(rows * self.ff), buf(rows * self.ff), buf(rows * d));
        let scratch = ExpertScratch { gate_pre: &gate_pre, up: &up, h: &h, expert_out: &expert_out };
        let selected: Vec<usize> = (0..e).filter(|&x| (0..rows).any(|r| dense_gate[r * e + x] != 0.0)).collect();
        if selected.is_empty() {
            return Err(format!("layer {layer}: the router selected no expert"));
        }
        for (i, &expert) in selected.iter().enumerate() {
            let read = |proj: &str| -> Result<DeviceBuffer, String> { Ok(g.storage_init("moe_expert", &w.tensor(&name(&format!("experts.{expert}.{proj}.weight")))?)) };
            let (gw, uw, dw) = (read("gate")?, read("up")?, read("down")?);
            g.submit(&[], &expert_fwd(g, &k.moe, &shape, &x_d, &gate, &gw, &uw, &dw, &scratch, &acc, expert as u32, 0, i != 0));
        }
        trace.put(tap("experts.out"), &g.read(&acc, rows * d));

        let read = |leaf: &str| -> Result<DeviceBuffer, String> { Ok(g.storage_init("moe_shared", &w.tensor(&name(leaf))?)) };
        let (sg, su, sd, s_gate) = (read("shared_expert.gate.weight")?, read("shared_expert.up.weight")?, read("shared_expert.down.weight")?, read("shared_expert_gate.weight")?);
        let sff = self.shared_ff;
        let (s_gate_pre, s_up, s_h, mlp_out, gate_logits, gate_scalar, scaled) = (buf(rows * sff), buf(rows * sff), buf(rows * sff), buf(rows * d), buf(rows), buf(rows), buf(rows * d));
        let s_scratch = SharedExpertScratch { gate_pre: &s_gate_pre, up: &s_up, h: &s_h, mlp_out: &mlp_out, gate_logits: &gate_logits, gate_scalar: &gate_scalar, scaled: &scaled };
        let out = buf(rows * d);
        g.submit(&[], &shared_expert_fwd(g, &k.shared, rows as u32, d as u32, sff as u32, &x_d, &sg, &su, &sd, Some(&s_gate), &s_scratch, &acc, &out));
        trace.put(tap("shared_expert.out"), &g.read(&mlp_out, rows * d));
        trace.put(tap("shared_expert_gate.out"), &g.read(&gate_logits, rows));
        let out = g.read(&out, rows * d);
        trace.put(tap("out"), &out);
        Ok(out)
    }

    /// The routing weights and expert indices of each row of a dense gate `[rows, experts]`, heaviest first (ties to
    /// the lower index), `[rows, top_k]` each; indices as f32.
    fn top_k(&self, dense: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let (mut weights, mut indices) = (Vec::new(), Vec::new());
        for row in dense.chunks_exact(self.experts) {
            let mut picked: Vec<(usize, f32)> = row.iter().copied().enumerate().filter(|&(_, v)| v != 0.0).collect();
            picked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            picked.resize(self.top_k, (0, 0.0));
            weights.extend(picked.iter().map(|p| p.1));
            indices.extend(picked.iter().map(|p| p.0 as f32));
        }
        (weights, indices)
    }
}
