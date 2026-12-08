// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! LoRA (low-rank adapters) for the Wan DiT, over the generic
//! `model::adapter` substrate.
//!
//! Each targeted linear `W [out×in]` gets `W_eff = W + (α/r)·B·A` with
//! `A [r×in]`, `B [out×r]`. The **base is frozen**; only `A,B` train. Same
//! scheme as `s3dit::lora` / `flux2::lora`: rebuild the effective weights, run
//! the gradchecked host trainer ([`crate::modelgrad::grads`]) to get
//! `dL/dW_eff`, then *project* onto the adapter grads
//! (`dA = (α/r)·Bᵀ·dW`, `dB = (α/r)·dW·Aᵀ`) and Adam-step `A,B`. The generic
//! pair machinery lives once in `model::lora`, dispatched through
//! `model::adapter::AdapterKind`; this module keeps only the Wan-specific
//! block walk and serialization naming. `Pair` itself is untouched by that
//! seam and stays re-exported here (`pub use model::lora::{HostLoraCfg, Pair}`)
//! for existing callers.
//!
//! That host route materialises a full `W_eff` per step and reads a full `dW`
//! back per block, which on a discrete card is gigabytes each way for a value
//! only the rank-sized `(A, B)` ever consumes.
//! [`crate::train::DeviceTrainer::lora_grads`] runs the same two operations
//! on-device against a resident frozen base and hands back
//! [`LoraGrads`] - the same `(dA, dB)` [`LoraAdapter::project`] produces, which
//! [`LoraAdapter::step_projected`] Adam-steps identically. [`LoraGrads`] is
//! this crate's own model-wide grad bundle (`Vec<blocks> of
//! Vec<crate::devgrad::AdapterGrads>`, i.e. plain `(Vec<f32>, Vec<f32>)`
//! tuples with no `model::adapter` dependency) - a DIFFERENT type from
//! [`model::lora::LoraGrads`] (one target's `(dA, dB)`, the associated
//! `AdapterKind::Grads` for a single [`model::lora::LoraPair`]);
//! [`LoraAdapter::step_projected`] is the seam between the two.
//!
//! ## Wan fuses nothing, so there are no fused offsets to fold at
//!
//! The workspace rule that a LoRA over a fused checkpoint needs one adapter
//! pair per **slice**, folded back at the exact fused offsets, exists because
//! FLUX.2 and Z-Image ship `qkv` and `mlp.0` as single fused tensors. A Wan
//! checkpoint does not: `self_attn.{q,k,v,o}`,
//! `cross_attn.{q,k,v,o}`, `ffn.0` and `ffn.2` are ten independently-named
//! `[out, in]` tensors (`crate::import::dit_manifest`), so each pair maps onto a
//! whole tensor at offset 0 ([`model::adapter::TargetSpec::whole`]).
//! [`LoraAdapter::fold_into_tensors`] therefore reaches inference by name, and
//! `tests/lora_train.rs` asserts fold-vs-apply is **bit-equal** rather than
//! close - with no offsets in play, anything but bit-equality is a bug.
//!
//! Biases, norms and the whole conditioning path (`modulation`,
//! `time_projection`, `head.modulation`) are deliberately NOT adapted: LoRA's
//! premise is a low-rank correction to a big matrix, and those are vectors.

use crate::grad::{BlockGrads, BlockW};
use crate::modelgrad::{Cfg, ModelGrads, ModelWeights};
use model::adapter::host::{gaussian_init, HostAdapter};
use model::adapter::{KeyStyle, LinearSite, TargetHp, TargetSpec};
pub use model::lora::{HostLoraCfg, Pair};
use model::lora::LoraPair;

/// The family tag a saved wan adapter carries.
const FAMILY: &str = "wan-lora";

fn block_field_mut<'a>(w: &'a mut ModelWeights<f32>, site: &LinearSite) -> &'a mut Vec<f32> {
    field_mut(&mut w.blocks[site.layer.expect("wan lora: every site has a layer index")], site.leaf)
}

fn block_field<'a>(g: &'a ModelGrads<f32>, site: &LinearSite) -> &'a Vec<f32> {
    field(&g.blocks[site.layer.expect("wan lora: every site has a layer index")], site.leaf)
}

/// The checkpoint leaf each pair adapts, in a fixed order. One table so the
/// walk, the serializer and the fold cannot disagree about which tensor is
/// which - the failure mode that silently trains `k` into `q`.
const LEAVES: [&str; 10] =
    ["self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o", "ffn.0", "ffn.2"];

fn field_mut<'a>(b: &'a mut BlockW<f32>, leaf: &str) -> &'a mut Vec<f32> {
    match leaf {
        "self_attn.q" => &mut b.sq.w,
        "self_attn.k" => &mut b.sk.w,
        "self_attn.v" => &mut b.sv.w,
        "self_attn.o" => &mut b.so.w,
        "cross_attn.q" => &mut b.cq.w,
        "cross_attn.k" => &mut b.ck.w,
        "cross_attn.v" => &mut b.cv.w,
        "cross_attn.o" => &mut b.co.w,
        "ffn.0" => &mut b.ff1.w,
        "ffn.2" => &mut b.ff2.w,
        other => panic!("wan lora: unknown leaf {other:?}"),
    }
}

fn field<'a>(g: &'a BlockGrads<f32>, leaf: &str) -> &'a Vec<f32> {
    match leaf {
        "self_attn.q" => &g.sq.w,
        "self_attn.k" => &g.sk.w,
        "self_attn.v" => &g.sv.w,
        "self_attn.o" => &g.so.w,
        "cross_attn.q" => &g.cq.w,
        "cross_attn.k" => &g.ck.w,
        "cross_attn.v" => &g.cv.w,
        "cross_attn.o" => &g.co.w,
        "ffn.0" => &g.ff1.w,
        "ffn.2" => &g.ff2.w,
        other => panic!("wan lora: unknown leaf {other:?}"),
    }
}

/// Every linear this crate offers to a PEFT adapter: the ten leaves of every
/// block, in [`LEAVES`] order - the pre-migration `BlockLora` field order
/// (and its random-init draw order).
pub fn linear_sites(cfg: &Cfg) -> Vec<LinearSite> {
    let (dim, ffn) = (cfg.dim, cfg.ffn_dim);
    let mut sites = Vec::with_capacity(cfg.n_layers * LEAVES.len());
    for l in 0..cfg.n_layers {
        for leaf in LEAVES {
            let (out, inn) = match leaf {
                "ffn.0" => (ffn, dim),
                "ffn.2" => (dim, ffn),
                _ => (dim, dim),
            };
            sites.push(LinearSite { name: format!("blocks.{l}.{leaf}.weight"), leaf, layer: Some(l), spec: TargetSpec::whole(out, inn), save_name: None });
        }
    }
    sites
}

/// Adapter gradients: `(dA [r·in], dB [out·r])` per targeted linear, in
/// [`LEAVES`] order, per block.
///
/// The full-`dW` projection ([`LoraAdapter::step`]) and the device one
/// ([`crate::devgrad::BlockDev::backward_lora_loaded`]) both produce this, and
/// [`LoraAdapter::step_projected`] consumes either.
pub struct LoraGrads {
    pub blocks: Vec<crate::devgrad::AdapterGrads>,
}

/// A LoRA adapter over every block of the DiT.
pub struct LoraAdapter {
    host: HostAdapter,
    n_blocks: usize,
}

impl LoraAdapter {
    /// Fresh adapter sized for `cfg`. `B = 0`, so it is an **exact no-op at
    /// init** - `apply` returns weights bit-identical to the base, which
    /// `tests/lora_train.rs` asserts rather than assumes. The Gaussian σ 0.02
    /// draw over `seed ^ 0x1234_5678_9abc_def0` is ltxv's and s3dit's too, so a
    /// seed means the same thing across models.
    pub fn new(cfg: &Cfg, lc: HostLoraCfg) -> LoraAdapter {
        let host = HostAdapter::new(linear_sites(cfg), TargetHp::from(lc), KeyStyle::Brain, &mut gaussian_init(lc.seed ^ 0x1234_5678_9abc_def0));
        LoraAdapter { host, n_blocks: cfg.n_layers }
    }

    pub fn rank(&self) -> usize {
        self.host.rank()
    }

    pub fn alpha(&self) -> f32 {
        self.host.alpha()
    }

    /// The delta scale `α/r`.
    pub fn scale(&self) -> f32 {
        self.host.scale()
    }

    pub fn n_blocks(&self) -> usize {
        self.n_blocks
    }

    /// Block `l`'s ten `(A, B)` pairs in [`LEAVES`] order - the operands a
    /// device-side fold and projection upload.
    pub fn block_ab(&self, l: usize) -> Vec<(&[f32], &[f32])> {
        self.host
            .set()
            .iter()
            .filter(|(site, _)| site.layer == Some(l))
            .map(|(_, k)| {
                let p = k.pair();
                (p.a.as_slice(), p.b.as_slice())
            })
            .collect()
    }

    /// Effective weights `W_eff = W + scale·B·A` (base cloned; every other
    /// tensor - biases, norms, the conditioning path - passes through frozen).
    pub fn apply(&self, base: &ModelWeights<f32>) -> ModelWeights<f32> {
        let mut w = base.clone();
        self.host.apply_into(&mut w, block_field_mut);
        w
    }

    /// One optimisation step: project the trainer's base-weight grads onto the
    /// adapter grads and Adam-update `A,B`. `grads` must be `dL/dW_eff` from a
    /// forward on this adapter's own [`LoraAdapter::apply`] output.
    pub fn step(&mut self, grads: &ModelGrads<f32>, lr: f32) {
        self.host.step(grads, block_field, lr);
    }

    /// The projection half of [`LoraAdapter::step`] on its own: `dL/dW_eff` for
    /// every block onto `(dA, dB)`, adapter unchanged. What a device projection
    /// is checked against.
    pub fn project(&self, grads: &ModelGrads<f32>) -> LoraGrads {
        let mut blocks: Vec<crate::devgrad::AdapterGrads> = (0..self.n_blocks).map(|_| Vec::with_capacity(LEAVES.len())).collect();
        for ((site, _), g) in self.host.set().iter().zip(self.host.project(grads, block_field)) {
            blocks[site.layer.expect("wan lora: every site has a layer index")].push((g.da, g.db));
        }
        LoraGrads { blocks }
    }

    /// The Adam half of [`LoraAdapter::step`] on its own, over adapter grads a
    /// caller already has - what the device trainer's on-device projection
    /// feeds.
    pub fn step_projected(&mut self, g: &LoraGrads, lr: f32) {
        assert_eq!(g.blocks.len(), self.n_blocks, "step_projected: one grad set per block");
        let flat: Vec<model::lora::LoraGrads> = g
            .blocks
            .iter()
            .flat_map(|block_grads| {
                assert_eq!(block_grads.len(), LEAVES.len(), "step_projected: one (dA, dB) per targeted linear");
                block_grads.iter()
            })
            .map(|(da, db)| model::lora::LoraGrads { da: da.clone(), db: db.clone() })
            .collect();
        self.host.set_mut().step_projected(&flat, lr);
    }

    /// Serialise to `(name, shape, data)` - `blocks.{l}.{leaf}.lora_{a,b}`,
    /// where `{leaf}` is the checkpoint's own tensor path.
    pub fn to_tensors(&self) -> Vec<(String, Vec<usize>, Vec<f32>)> {
        self.host.to_tensors()
    }

    /// Reload an adapter (weights only; Adam state resets by design). The FULL
    /// shape of every factor is checked, not just its element count: `A [r,in]`
    /// and `B [out,r]` can have equal length for square-ish targets, so a
    /// length-only check would silently accept an A/B swap.
    pub fn from_tensors(
        cfg: &Cfg,
        lc: HostLoraCfg,
        tensors: &std::collections::HashMap<String, (Vec<usize>, Vec<f32>)>,
    ) -> Result<LoraAdapter, String> {
        let host = HostAdapter::from_tensors(linear_sites(cfg), TargetHp::from(lc), KeyStyle::Brain, tensors)?;
        Ok(LoraAdapter { host, n_blocks: cfg.n_layers })
    }

    /// **How this adapter must reach a build whose base weights are stored at
    /// `storage`** - [`model::adapter::AdapterSet::delivery`], with wan's own
    /// sites already resolved.
    ///
    /// `WanDtype::F32`/`F16` is [`model::adapter::BaseStorage::Dense`] and
    /// folds; `Int8`/`Int4` is [`model::adapter::BaseStorage::Quantized`] and
    /// does not, because the quantizer would round the delta onto the base
    /// weight's own grid (`tests/lora_int8_delivery.rs` measures how much of
    /// it that loses). [`crate::dev::WanDtype::base_storage`] is the mapping,
    /// so no caller re-derives it.
    pub fn delivery(&self, storage: model::adapter::BaseStorage, strength: f32) -> Result<model::adapter::Delivery<'_, LoraPair>, String> {
        self.host.set().delivery(storage, strength)
    }

    /// Fold this adapter into an **inference** tensor map (what
    /// [`crate::WanDit`] / [`crate::WanDitDev`] build from), so the unchanged
    /// generation path produces adapter-conditioned video. Errors by name if a
    /// targeted tensor is absent or the wrong size - and errors outright for a
    /// quantized base, which has no safe fold. Every targeted linear is an
    /// unfused whole tensor here (wan's checkpoint stores `q`/`k`/`v`
    /// separately).
    pub fn fold_into_tensors(&self, ts: &mut crate::model::Tensors, storage: model::adapter::BaseStorage) -> Result<(), String> {
        self.host.fold_into(ts, storage, 1.0)
    }
}

/// Save an adapter to brain's checkpoint container, config
/// `{"model":"wan-lora","rank":R,"alpha":A}`. A failed write (disk full,
/// permissions) is returned, not swallowed: a periodic checkpoint that did not
/// land must be visible to the caller.
pub fn save_adapter(path: &str, ad: &LoraAdapter) -> Result<(), String> {
    ad.host.save(path, FAMILY, serde_json::json!({})).map_err(|e| format!("wan lora: {e}"))
}

/// Load an adapter written by [`save_adapter`] ([`HostAdapter::load`]: the
/// shapes the file records are checked, so an A/B swap is refused rather than
/// folded, and a file another family saved is refused by name). A missing or
/// corrupt file is an error naming the path, never a panic: a resident server
/// loads these from a caller-supplied `--adapter` path.
pub fn load_adapter(path: &str, cfg: &Cfg) -> Result<LoraAdapter, String> {
    let (host, _) = HostAdapter::load(path, FAMILY, linear_sites(cfg), KeyStyle::Brain).map_err(|e| format!("wan lora: {e}"))?;
    Ok(LoraAdapter { host, n_blocks: cfg.n_layers })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The leaf table must name real checkpoint tensors - a typo here folds
    /// into nothing and trains an adapter that never reaches inference.
    #[test]
    fn every_targeted_leaf_exists_in_the_checkpoint_manifest() {
        let wc = crate::WanConfig::t2v_1_3b();
        let names: std::collections::HashSet<String> = crate::import::dit_manifest(&wc).into_iter().map(|(n, _)| n).collect();
        for leaf in LEAVES {
            let key = format!("blocks.0.{leaf}.weight");
            assert!(names.contains(&key), "adapter targets {key}, which the manifest does not define");
        }
    }

    /// The seed a fine-tune hands `HostLoraCfg::new` decides the initial adapter:
    /// equal seeds start equal, different seeds start different.
    #[test]
    fn the_init_seed_decides_the_initial_adapter() {
        let cfg = Cfg::tiny();
        let initial = |seed: u64| LoraAdapter::new(&cfg, HostLoraCfg::new(2, seed)).to_tensors();
        assert_eq!(initial(1), initial(1), "equal seeds must start from equal adapters");
        assert_ne!(initial(1), initial(2), "different seeds must start from different adapters");
    }

    /// `block_ab`/`project`/`step_projected` reshape between this crate's own
    /// per-block `Vec<AdapterGrads>` layout and the generic engine's flat
    /// entry order - assert the reshape is a lossless round trip: project
    /// then step_projected must reproduce plain `step`'s effect exactly, on
    /// real gradients from a real (tiny) forward+backward.
    #[test]
    fn project_then_step_projected_matches_step() {
        use crate::config::WanConfig;
        use crate::import::dit_manifest;
        use crate::modelgrad::{grads, make_flow_batch, ModelWeights};
        use std::collections::HashMap;

        let cfg = Cfg::tiny();
        let wc = WanConfig {
            name: "tiny-lora",
            dim: cfg.dim,
            ffn_dim: cfg.ffn_dim,
            num_heads: cfg.n_heads,
            num_layers: cfg.n_layers,
            in_channels: cfg.in_channels,
            out_channels: cfg.out_channels,
            text_dim: cfg.text_dim,
            text_len: cfg.text_len,
            freq_dim: cfg.freq_dim,
            ..WanConfig::t2v_1_3b()
        };
        let mut ts: crate::model::Tensors = HashMap::new();
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for (name, shape) in dit_manifest(&wc) {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    0.2 * (((state >> 33) as u32) as f32 / (1u64 << 31) as f32 - 0.5)
                })
                .collect();
            ts.insert(name, (shape, v));
        }
        let base = ModelWeights::from_tensors(&cfg, &ts).expect("host weights");
        let x0: Vec<f32> = (0..cfg.latent_len()).map(|i| ((i % 23) as f32 / 23.0 - 0.5) * 1.1).collect();
        let noise: Vec<f32> = (0..x0.len()).map(|i| ((i % 13) as f32 / 13.0 - 0.5) * 0.8).collect();
        let rows = cfg.text_len - 1;
        let text_ctx: Vec<f32> = (0..rows * cfg.text_dim).map(|i| ((i % 7) as f32 / 7.0 - 0.5) * 1.4).collect();
        let batch = make_flow_batch(&cfg, &x0, &text_ctx, rows, 0.5, &noise);

        let mut direct = LoraAdapter::new(&cfg, HostLoraCfg::new(2, 0)); // seed: fixed adapter init keeps the numeric checks reproducible
        let mut via_projection = LoraAdapter::new(&cfg, HostLoraCfg::new(2, 0)); // seed: fixed adapter init keeps the numeric checks reproducible

        let (_l, g) = grads(&cfg, &direct.apply(&base), &batch);
        direct.step(&g, 0.01);
        let (_l2, g2) = grads(&cfg, &via_projection.apply(&base), &batch);
        let projected = via_projection.project(&g2);
        via_projection.step_projected(&projected, 0.01);

        let (a, b) = (direct.to_tensors(), via_projection.to_tensors());
        for ((na, sa, da), (nb, sb, db)) in a.iter().zip(b.iter()) {
            assert_eq!(na, nb);
            assert_eq!(sa, sb);
            for (x, y) in da.iter().zip(db.iter()) {
                assert_eq!(x.to_bits(), y.to_bits(), "{na}");
            }
        }
    }
}
