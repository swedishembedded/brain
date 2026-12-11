// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for serving sparse mixture-of-experts models on GPUs without a host round
// trip per token for its clients. If your team needs expertise in model porting and GPU inference engineering then
// you can procure our services by sending an email to info@swedishembedded.com.

//! The MoE block on the device: the router through the op façade, the softmax with its top-k renormalised, the routed
//! experts from banks held as the checkpoint stores them, and the sigmoid-gated shared expert added. Nothing about the
//! routing is read back.
//!
//! The experts of a projection are one bank per layer, held at the tier of their stored encoding ([`Experts`]):
//!
//! - **f32** (weights without a stored form): `[experts * ff, hidden]` gate and up, `[experts * hidden, ff]` down,
//!   through `model::moe`'s grouped forward (row permutation, one grouped GEMM per projection, combine);
//! - **BF16** (the BF16 release): one buffer per expert matrix, each expert one gated product per projection over the
//!   rows routed to it (`moe_linear_gated#w=bf16`, which decodes the weights in the product);
//! - **int8 and K-quant** (a GGUF release: Q8_0 by a byte repack, Q4_K and Q5_K relaid out as stored): the slot
//!   sublayer of `model::moe_i8`/`model::moe_kq`, every selected expert of every row one slot whose expert is read out
//!   of the bank by id (int8 activations, as every int8 and K-quant product reads them). From
//!   `model::moe_i8::GROUPED_MIN_ROWS` rows (a prefill chunk, a wide decode batch) the slots are ordered by expert and
//!   the banks run the grouped products (`moe_i8_grouped`, `moe_kq_grouped`: a weight row read once for up to eight
//!   slots of its expert).
//!
//! - **FP8 E4M3** (the FP8 release, one scale per 128 x 128 block): a `model::moe::StoredBank::Fp8Tile32` bank per
//!   projection, the codes as stored and each block's scale on its 32 x 32 tiles (`model::moe::stored::
//!   upload_fp8_tile32_bank`, lossless), through the grouped forward over stored banks (`expert_fwd_grouped_banks`):
//!   the device's native grouped FP8 product where its tuned table has one, else the bank decoded to f32 and the f32
//!   grouped GEMM.
//!
//! The shared expert and its gate are op-façade weights at their own stored tiers.

use checkpoint::TensorSource;
use gpu_core::select::Dtype;
use gpu_core::{DeviceBuffer, Dispatch, Gpu, Step};
use model::glu::{GluIds, GluSpec};
use model::moe::{expert_fwd, expert_fwd_grouped, expert_fwd_grouped_banks, router_fwd, ExpertScratch, GroupedBank, GroupedExpertFwdIds, GroupedExpertScratch, MoeIds, MoeShape, StoredBank, StoredExpertBank};
use model::moe_i8::{I8Bank, SlotKernels};
use model::moe_kq::{KqBank, KqKernels, Routes, SlotAct};
use model::ops::Weight;

use super::{Ctx, Upload};
use crate::config::TextConfig;
use crate::trace::Trace;
use crate::weights::expert_bank_name;

/// The kernels the stored expert banks dispatch beyond the f32 grouped forward's.
#[must_use]
pub fn pipelines() -> Vec<(&'static str, &'static str)> {
    let mut list = SlotKernels::pipelines();
    list.extend(KqKernels::pipelines());
    list.push(("glu_act", kernels::GLU_ACT));
    list.extend_from_slice(model::moe::GROUPED_TC_KERNELS);
    list.extend(model::moe::stored::kernels());
    list
}

/// One projection's bank for the slot sublayer.
enum SlotBank {
    I8(I8Bank),
    Kq(KqBank),
}

impl SlotBank {
    /// The tier and device bytes of the bank.
    fn held(&self) -> (Dtype, u64) {
        match self {
            SlotBank::I8(b) => (Dtype::I8, b.bytes()),
            SlotBank::Kq(b) => {
                let (rows, k) = (u64::from(b.blocks) * u64::from(b.n), u64::from(b.k));
                // The codes, the per-group (sc, m) byte pairs two groups a word, the per-super-block (d, dmin) pair.
                (b.tier(), 4 * rows * (k * u64::from(b.bits) / 32 + k.div_ceil(64) + k.div_ceil(256)))
            }
        }
    }
}

/// A layer's routed experts, the three projections held at one kind of tier.
enum Experts {
    F32 { gate: DeviceBuffer, up: DeviceBuffer, down: DeviceBuffer },
    Bf16 { gate: Vec<Weight>, up: Vec<Weight>, down: Vec<Weight>, linear_gated: usize },
    Slots { gate: SlotBank, up: SlotBank, down: SlotBank },
    /// `(codes, scales)` of each projection as `StoredBank::Fp8Tile32`.
    Fp8 { gate: (DeviceBuffer, DeviceBuffer), up: (DeviceBuffer, DeviceBuffer), down: (DeviceBuffer, DeviceBuffer), glu: GluIds },
}

/// One MoE block's weights on the device.
pub(crate) struct MoeLayer {
    router: Weight,
    experts: Experts,
    shared_gate: Weight,
    shared_up: Weight,
    shared_down: Weight,
    shared_expert_gate: Weight,
    n_experts: u32,
    hidden: u32,
    top_k: u32,
    ff: u32,
    shared_ff: u32,
    moe: MoeIds,
    grouped: GroupedExpertFwdIds,
    slot: Option<SlotKernels>,
    kq: Option<KqKernels>,
    sigmoid: usize,
    scale_row: usize,
}

/// One projection's bank at `tier` from `src`: the stacked tensor when the source lends one ([`expert_bank_name`]),
/// else the experts' own tensors in order.
fn slot_bank(g: &Gpu, src: &dyn TensorSource, layer: usize, proj: &str, (experts, n, k): (usize, usize, usize), tier: Dtype) -> Result<SlotBank, String> {
    let bank = expert_bank_name(layer, proj);
    let parts: Vec<(String, usize)> =
        if src.numel(&bank) == Some(experts * n * k) { vec![(bank, experts * n)] } else { (0..experts).map(|e| (format!("blocks.{layer}.mlp.experts.{e}.{proj}.weight"), n)).collect() };
    match tier {
        Dtype::Q4K | Dtype::Q8K => gguf::upload_kq_bank(g, src, &parts, n, k, tier, &mut |_, _| {}).map(SlotBank::Kq),
        Dtype::I8 => {
            let rows = experts * n;
            g.binds_whole(&format!("qwen4exp: layer {layer}'s int8 {proj} expert bank ({experts} x [{n}, {k}])"), (rows * k) as u64)?;
            let (packed, scale) = (g.storage((rows * k / 4) as u64), g.storage((rows * k / model::int8::GROUP) as u64));
            let (mut word, mut group) = (0u64, 0u64);
            for (name, part_rows) in &parts {
                // A stored Q8_0 or int8 tensor repacks without passing through f32.
                let (words, scales) = model::int8::quantize_from(src, name, *part_rows, k).ok_or_else(|| format!("qwen4exp: {name} is not in the checkpoint"))?;
                g.write_at(&packed, word, &words);
                g.write_f32_at(&scale, group, &scales);
                word += words.len() as u64;
                group += scales.len() as u64;
            }
            Ok(SlotBank::I8(I8Bank { packed, scale, n: n as u32, k: k as u32, blocks: experts as u32 }))
        }
        other => Err(format!("qwen4exp: no slot bank holds {other:?}")),
    }
}

impl MoeLayer {
    pub(crate) fn upload(up: &Upload, text: &TextConfig, layer: usize) -> Result<MoeLayer, String> {
        let m = &text.moe;
        let (d, ff, e) = (text.hidden_size, m.moe_intermediate_size, m.num_experts);
        let expert = |x: usize, proj: &str| format!("blocks.{layer}.mlp.experts.{x}.{proj}.weight");
        let shape_of = |proj: &str| if proj == "down" { (d, ff) } else { (ff, d) };
        let fp8 = |proj: &str| up.stored.as_deref().and_then(|src| src.packed_descriptor(&expert(0, proj))).as_ref().and_then(model::moe::stored::fp8_block_geometry).is_some();
        let experts = if ["gate", "up", "down"].iter().all(|proj| fp8(proj)) {
            let src = up.stored.as_deref().expect("an FP8 expert is read from the stored source");
            let bank = |proj: &str| -> Result<(DeviceBuffer, DeviceBuffer), String> {
                let names: Vec<String> = (0..e).map(|x| expert(x, proj)).collect();
                model::moe::stored::upload_fp8_tile32_bank(up.g, src, &names.iter().map(String::as_str).collect::<Vec<_>>(), shape_of(proj)).map_err(|err| format!("qwen4exp: layer {layer}'s {proj} experts: {err}"))
            };
            up.stored_banks.get_or_init(|| model::moe::StoredBankCtx::new(up.g));
            Experts::Fp8 { gate: bank("gate")?, up: bank("up")?, down: bank("down")?, glu: GluIds { act: model::block::kernel_slot(up.g, "glu_act"), act_bwd: usize::MAX } }
        } else {
            Self::tiered_experts(up, layer, (d, ff, e))?
        };
        Self::finish(up, text, layer, experts)
    }

    /// The routed experts of a release stored at one float or integer tier per layer (every kind but FP8).
    fn tiered_experts(up: &Upload, layer: usize, (d, ff, e): (usize, usize, usize)) -> Result<Experts, String> {
        let expert = |x: usize, proj: &str| format!("blocks.{layer}.mlp.experts.{x}.{proj}.weight");
        let shape_of = |proj: &str| if proj == "down" { (d, ff) } else { (ff, d) };
        let tiers = ["gate", "up", "down"].into_iter().map(|proj| up.w.stored_tier(&expert(0, proj)).map(|t| (proj, t))).collect::<Result<Vec<_>, String>>()?;
        let all = |pred: &dyn Fn(Dtype) -> bool| tiers.iter().all(|&(_, t)| pred(t));
        Ok(if all(&|t| t == Dtype::F32) {
            let bank = |proj: &str| -> Result<DeviceBuffer, String> {
                let names: Vec<String> = (0..e).map(|x| expert(x, proj)).collect();
                up.stacked(&names.iter().map(String::as_str).collect::<Vec<_>>())
            };
            Experts::F32 { gate: bank("gate")?, up: bank("up")?, down: bank("down")? }
        } else if all(&|t| t == Dtype::BF16) {
            let bank = |proj: &str| -> Result<Vec<Weight>, String> {
                let (n, k) = shape_of(proj);
                (0..e).map(|x| up.linear(&expert(x, proj), n, k)).collect()
            };
            Experts::Bf16 { gate: bank("gate")?, up: bank("up")?, down: bank("down")?, linear_gated: model::block::kernel_slot(up.g, "moe_linear_gated#w=bf16") }
        } else if all(&|t| matches!(t, Dtype::I8 | Dtype::Q4K | Dtype::Q8K)) {
            if !up.g.caps().workgroup_reductions {
                return Err(format!("qwen4exp: layer {layer}'s int8 and K-quant expert banks need a device with workgroup reductions, which a {} device lacks", up.g.kind()));
            }
            let src = up.stored.as_deref().ok_or("qwen4exp: quantized experts without a stored source")?;
            let bank = |(proj, tier): (&str, Dtype)| slot_bank(up.g, src, layer, proj, (e, shape_of(proj).0, shape_of(proj).1), tier);
            Experts::Slots { gate: bank(tiers[0])?, up: bank(tiers[1])?, down: bank(tiers[2])? }
        } else {
            return Err(format!("qwen4exp: layer {layer}'s routed experts are stored as {tiers:?}; banks are held f32, BF16, block-scaled FP8, or int8 and K-quant, one kind per layer"));
        })
    }

    /// The block around its routed experts: the router, the shared expert and the kernel slots.
    fn finish(up: &Upload, text: &TextConfig, layer: usize, experts: Experts) -> Result<MoeLayer, String> {
        let m = &text.moe;
        let (d, e, sff) = (text.hidden_size, m.num_experts, m.shared_expert_intermediate_size);
        let ff = m.moe_intermediate_size;
        let name = |leaf: &str| format!("blocks.{layer}.mlp.{leaf}");
        let any_kq = matches!(&experts, Experts::Slots { gate, up, down } if [gate, up, down].iter().any(|b| matches!(b, SlotBank::Kq(_))));
        let k = |n: &str| model::block::kernel_slot(up.g, n);
        Ok(MoeLayer {
            router: up.linear(&name("router.weight"), e, d)?,
            slot: matches!(experts, Experts::Slots { .. }).then(|| SlotKernels::resolve(up.g)).transpose()?,
            kq: any_kq.then(|| KqKernels::resolve(up.g)).transpose()?,
            experts,
            shared_gate: up.linear(&name("shared_expert.gate.weight"), sff, d)?,
            shared_up: up.linear(&name("shared_expert.up.weight"), sff, d)?,
            shared_down: up.linear(&name("shared_expert.down.weight"), d, sff)?,
            shared_expert_gate: up.linear(&name("shared_expert_gate.weight"), 1, d)?,
            n_experts: e as u32,
            hidden: d as u32,
            top_k: m.num_experts_per_tok as u32,
            ff: ff as u32,
            shared_ff: sff as u32,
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
            sigmoid: k("sigmoid"),
            scale_row: k("scale_row"),
        })
    }

    /// Every device weight of the block with the tier it is held at and its bytes.
    pub(crate) fn held(&self) -> Vec<(Dtype, u64)> {
        let mut out: Vec<(Dtype, u64)> = [&self.router, &self.shared_gate, &self.shared_up, &self.shared_down, &self.shared_expert_gate].iter().map(|w| (w.dtype(), w.resident_bytes())).collect();
        match &self.experts {
            Experts::F32 { .. } => out.extend([(Dtype::F32, 4 * u64::from(self.n_experts) * u64::from(self.ff) * u64::from(self.hidden)); 3]),
            Experts::Bf16 { gate, up, down, .. } => out.extend(gate.iter().chain(up).chain(down).map(|w| (w.dtype(), w.resident_bytes()))),
            Experts::Slots { gate, up, down } => out.extend([gate, up, down].map(SlotBank::held)),
            Experts::Fp8 { .. } => {
                // A byte per weight and an f32 scale per 32 x 32 tile.
                let weights = u64::from(self.n_experts) * u64::from(self.ff) * u64::from(self.hidden);
                out.extend([(Dtype::F8E4M3, weights + weights / 256); 3]);
            }
        }
        out
    }

    /// The block's output `[rows, hidden]` for decoder layer `layer`'s input `x [rows, hidden]`.
    pub(crate) fn forward(&self, c: &Ctx, layer: usize, x: &DeviceBuffer, rows: u32, trace: &mut Option<&mut Trace>) -> DeviceBuffer {
        let g = &c.g;
        let d = self.hidden;
        let shape = MoeShape { rows, d_model: d, moe_ff: self.ff, n_experts: self.n_experts, top_k: self.top_k };
        let buf = |n: u32| g.storage(u64::from(n));
        let mut s = Vec::new();
        let logits = c.linear(&mut s, &self.router, x, rows);
        let routed = buf(rows * d);
        match &self.experts {
            Experts::F32 { gate: gate_w, up, down } => {
                let gate = buf(rows * self.n_experts);
                s.push(router_fwd(g, &self.moe, &shape, &logits, &gate, true, 1.0));
                let scratch = GroupedExpertScratch::new(g, &shape);
                s.extend(expert_fwd_grouped(g, &self.grouped, &shape, x, &gate, gate_w, up, down, &scratch, &routed));
            }
            Experts::Bf16 { gate: gate_w, up, down, linear_gated } => {
                let gate = buf(rows * self.n_experts);
                s.push(router_fwd(g, &self.moe, &shape, &logits, &gate, true, 1.0));
                let ids = MoeIds { linear_gated: *linear_gated, ..self.moe };
                let (gate_pre, up_out, h, expert_out) = (buf(rows * self.ff), buf(rows * self.ff), buf(rows * self.ff), buf(rows * d));
                let scratch = ExpertScratch { gate_pre: &gate_pre, up: &up_out, h: &h, expert_out: &expert_out };
                let raw = |w: &Weight| w.float_buffer().expect("a BF16 expert matrix is a float buffer").clone();
                for x_idx in 0..self.n_experts as usize {
                    let (gw, uw, dw) = (raw(&gate_w[x_idx]), raw(&up[x_idx]), raw(&down[x_idx]));
                    s.extend(expert_fwd(g, &ids, &shape, x, &gate, &gw, &uw, &dw, &scratch, &routed, x_idx as u32, 0, x_idx > 0));
                }
            }
            Experts::Slots { gate, up, down } => self.slots(c, &mut s, x, &logits, rows, [gate, up, down], &routed),
            Experts::Fp8 { gate: gate_w, up, down, glu } => {
                let gate = buf(rows * self.n_experts);
                s.push(router_fwd(g, &self.moe, &shape, &logits, &gate, true, 1.0));
                let ctx = c.stored_banks.get().expect("an FP8 bank makes the stored-bank context at upload");
                fn bank<'a>((w, s): &'a (DeviceBuffer, DeviceBuffer), ctx: &'a model::moe::StoredBankCtx) -> GroupedBank<'a> {
                    GroupedBank::Stored(StoredExpertBank { w, s, format: StoredBank::Fp8Tile32, ctx })
                }
                let spec = GluSpec::default();
                let scratch = GroupedExpertScratch::new_for(g, &shape, &spec);
                s.extend(expert_fwd_grouped_banks(g, &self.grouped, (&spec, glu), &shape, x, &gate, (bank(gate_w, ctx), Some(bank(up, ctx)), bank(down, ctx)), &scratch, &routed));
            }
        }
        let (out, shared) = self.shared(c, &mut s, x, rows, &routed);
        g.submit(&[], &s);
        let tap = |leaf: &'static str| move || format!("layers.{layer}.mlp.{leaf}");
        c.tap(trace, tap("gate.logits"), &logits, (rows * self.n_experts) as usize);
        c.tap(trace, tap("experts.out"), &routed, (rows * d) as usize);
        c.tap(trace, tap("shared_expert.out"), &shared, (rows * d) as usize);
        c.tap(trace, tap("out"), &out, (rows * d) as usize);
        out
    }

    /// The routed experts over int8 and K-quant banks: every selected expert of a row one slot, its rows read out of
    /// the bank by id, combined into `out`.
    #[allow(clippy::too_many_arguments)]
    fn slots(&self, c: &Ctx, s: &mut Vec<Step>, x: &DeviceBuffer, logits: &DeviceBuffer, rows: u32, [gate, up, down]: [&SlotBank; 3], out: &DeviceBuffer) {
        let g = &c.g;
        let k = self.slot.as_ref().expect("a slot bank resolves its kernels at upload");
        let (d, ff) = (self.hidden, self.ff);
        let slots = rows * self.top_k;
        let buf = |n: u32| g.storage(u64::from(n).max(1));
        let scales = |rows: u32, width: u32| g.storage(model::int8::act_scale_len(rows as usize, width as usize).max(1) as u64);
        let (xq, sx) = (buf(rows * d / 4), scales(rows, d));
        let (ids, weight) = (buf(slots), buf(slots));
        let (gate_out, up_out, y) = (buf(slots * ff), buf(slots * ff), buf(slots * d));
        let (hq, sh) = (buf(slots * ff / 4), scales(slots, ff));
        // Each bank runs its grouped product from the row count its tier and device measured faster than the gather
        // (`model::moe_i8::GROUPED_MIN_ROWS`, `KqKernels::grouped_min_rows`); the slots are ordered by expert when any
        // does. The K-quant gather reads the activation group sums the grouped product forms itself.
        let kq_kernels = || self.kq.as_ref().expect("a K-quant bank resolves its kernels at upload");
        let grouped_bank = |b: &SlotBank| match b {
            SlotBank::I8(_) => rows >= model::moe_i8::GROUPED_MIN_ROWS,
            SlotBank::Kq(bank) => rows >= kq_kernels().grouped_min_rows(g, bank),
        };
        let grouped = [gate, up, down].iter().any(|b| grouped_bank(b));
        let gathers_kq = |b: &SlotBank| !grouped_bank(b) && matches!(b, SlotBank::Kq(_));
        let xgs = (gathers_kq(gate) || gathers_kq(up)).then(|| buf(rows * d / 32));
        let hgs = gathers_kq(down).then(|| buf(slots * ff / 32));
        let n = self.n_experts;
        let (counts, route_tab, route_perm) = (buf(n), buf(2 * (n + 1)), buf(slots));
        let routes = Routes { tab: &route_tab, perm: &route_perm, slots, experts: n };
        let gather = |slot_bank: &SlotBank, xq: &DeviceBuffer, sx: &DeviceBuffer, xgs: Option<&DeviceBuffer>, out: &DeviceBuffer, xdiv: u32| match slot_bank {
            SlotBank::Kq(bank) if grouped_bank(slot_bank) => kq_kernels().grouped(g, bank, &routes, &SlotAct { xq, sx, xdiv }, out),
            SlotBank::Kq(bank) => kq_kernels().gather(g, bank, slots, xq, sx, xgs.expect("a K-quant gather reads the activation group sums"), &ids, xdiv, out),
            SlotBank::I8(bank) if grouped_bank(slot_bank) => {
                // Worst-case tile count; a workgroup past the real count finds the table's end and exits.
                let tiles = n + slots.div_ceil(model::moe_i8::GROUPED_MR);
                g.dispatch(
                    k.i8_grouped,
                    &[xq, sx, &route_tab, &route_perm, &bank.packed, &bank.scale, out],
                    &[tiles, bank.k / 4, bank.n, xdiv, n],
                    Dispatch::Workgroups(tiles * bank.n.div_ceil(model::moe_i8::GROUPED_COLS)),
                )
            }
            SlotBank::I8(bank) => g.dispatch(
                k.i8_gather,
                &[xq, sx, &ids, &bank.packed, &bank.scale, out],
                &[slots, bank.k / 4, bank.n, xdiv],
                Dispatch::Workgroups(slots * bank.n.div_ceil(model::moe_i8::GATHER_COLS)),
            ),
        };
        s.push(g.step(k.max_abs_row, &[x, &sx], &[rows, d], rows));
        s.push(g.step(k.quant_pack, &[x, &sx, &xq], &[rows, d], rows * d / 4));
        if let (Some(xgs), Some(kq)) = (&xgs, &self.kq) {
            s.push(kq.group_sums(g, &xq, xgs, rows, d));
        }
        s.push(g.dispatch(k.router_topk, &[logits, &ids, &weight], &[rows, self.n_experts, self.top_k, 0, 1, 1.0f32.to_bits()], Dispatch::Workgroups(rows)));
        if grouped {
            s.push(g.dispatch(k.route_count, &[&ids, &counts], &[slots, n], Dispatch::Workgroups(n)));
            s.push(g.dispatch(k.route_scan, &[&counts, &route_tab], &[n, model::moe_i8::GROUPED_MR], Dispatch::Workgroups(1)));
            s.push(g.dispatch(k.route_emit, &[&ids, &route_tab, &route_perm], &[slots, n], Dispatch::Workgroups(n)));
        }
        s.push(gather(gate, &xq, &sx, xgs.as_ref(), &gate_out, self.top_k));
        s.push(gather(up, &xq, &sx, xgs.as_ref(), &up_out, self.top_k));
        s.push(g.dispatch(k.swiglu_quant, &[&gate_out, &up_out, &hq, &sh], &[slots, ff], Dispatch::Workgroups(slots)));
        if let (Some(hgs), Some(kq)) = (&hgs, &self.kq) {
            s.push(kq.group_sums(g, &hq, hgs, slots, ff));
        }
        s.push(gather(down, &hq, &sh, hgs.as_ref(), &y, 1));
        s.push(g.step(k.slot_combine, &[&y, &weight, out], &[rows, d, self.top_k], rows * d));
    }

    /// `routed + sigmoid(x . w_gate) * down(silu(gate(x)) * up(x))` as a new `[rows, hidden]` buffer, and the shared
    /// expert's own output before its gate.
    fn shared(&self, c: &Ctx, s: &mut Vec<Step>, x: &DeviceBuffer, rows: u32, routed: &DeviceBuffer) -> (DeviceBuffer, DeviceBuffer) {
        let g = &c.g;
        let (d, sff) = (self.hidden, self.shared_ff);
        // The products of x read one activation, quantized once for the ones held quantized.
        let act = c.ops.act_for(s, &[&self.shared_gate, &self.shared_up, &self.shared_expert_gate], x, 0, rows, d);
        let project = |s: &mut Vec<Step>, w: &Weight| {
            let y = g.storage(u64::from(rows) * u64::from(w.n()));
            c.ops.matmul(s, w, &act, &y, 0);
            y
        };
        let (gate_pre, up, gate_logit) = (project(s, &self.shared_gate), project(s, &self.shared_up), project(s, &self.shared_expert_gate));
        let h = g.storage(u64::from(rows * sff));
        s.push(g.step(self.moe.silu_mul, &[&gate_pre, &up, &h], &[rows * sff], rows * sff));
        let mlp = c.linear(s, &self.shared_down, &h, rows);
        let gate = g.storage(u64::from(rows));
        s.push(g.step(self.sigmoid, &[&gate_logit, &gate], &[rows], rows));
        let scaled = g.storage(u64::from(rows * d));
        s.push(g.step(self.scale_row, &[&mlp, &gate, &scaled], &[rows * d, d], rows * d));
        let (out, step) = c.add(routed, &scaled, rows * d);
        s.push(step);
        (out, mlp)
    }
}
