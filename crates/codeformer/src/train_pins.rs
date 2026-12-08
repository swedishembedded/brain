// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving restructuring of face-restoration models for its clients. If
// your team needs expertise in changing how a model dispatches its linears without moving its numbers then you can
// procure our services by sending an email to info@swedishembedded.com.

//! The code-prediction Transformer trainer's numbers and dispatches, pinned at a fixed small model on the CPU
//! backend: one training step's loss, logits and every parameter gradient, and the per-kernel census of what it
//! dispatched (kernel name, calls, and the work its parameters describe). Not a gradient check (that is
//! `brain-gradcheck`'s `restore`): a characterization, so a change to how the trainer's linears are dispatched has to
//! leave both where they were (`brain_testutil::pinned`). Each run prints its bit digest, so a refactor that must not
//! move a bit compares them.

use brain_testutil::pinned::{assert_pinned, assert_text_pinned, text_digest, Pins};
use gpu_core::Gpu;

use crate::train::{fixed_batch, init_weights, tiny_config, CodeTransformerTrainer, TRAIN_PIPELINES};

/// Within this fraction of a tensor's pinned norm: the CPU backend reorders no reduction between runs, so this only
/// absorbs another host's math library.
const REL: f64 = 1e-6;

/// One line per dispatched kernel: its name, calls and the work its parameters describe.
fn census(report: gpu_core::cost::CostReport) -> Vec<String> {
    let covered = report.by_kernel.iter().map(|(name, k)| format!("{name} calls={} flops={} int_ops={} bytes={}", k.calls, k.cost.flops, k.cost.int_ops, k.cost.bytes));
    let uncovered = report.uncovered.iter().map(|(name, calls)| format!("{name} calls={calls} (no cost formula)"));
    covered.chain(uncovered).collect()
}

/// Widths whose linears land on both sides of the register tile's threshold (8 rows and 128 output columns) over the
/// 16 latent rows: the q/k, MLP and head products fill a tile, `feat_emb`, `v` and `out_proj` at 128 do too, the
/// 64-wide ones do not.
#[test]
fn the_training_step_stays_pinned() {
    let mut cfg = tiny_config();
    cfg.vqgan.codebook_size = 160;
    cfg.vqgan.emb_dim = 64;
    cfg.dim_embd = 128;
    cfg.n_head = 4;
    cfg.dim_mlp = 256;
    // seed: frozen - the pins below were measured at this init and batch
    let init = init_weights(&cfg, 0xcf);
    let (latent, targets) = fixed_batch(&cfg, 0xcf);
    let m = CodeTransformerTrainer::new_on(Gpu::new_cpu(&TRAIN_PIPELINES), cfg.clone(), &init);
    m.set_latent(&latent);
    m.set_targets(&targets);
    let recording = gpu_core::cost::Recording::live();
    m.zero_grads();
    let loss = m.forward();
    m.backward();
    m.poll_wait();
    let mut outs = vec![("loss".to_string(), vec![loss]), ("logits".to_string(), m.read_logits())];
    let mut names: Vec<String> = crate::train::transformer_manifest(&cfg).into_iter().map(|(n, _)| n).collect();
    names.sort();
    outs.extend(names.into_iter().map(|n| {
        let g = m.read_grad(&n);
        (n, g)
    }));
    let lines = census(recording.take());
    println!("codeformer training step: census {:#018x}", text_digest(&lines));
    assert_pinned("codeformer training step", &outs, &TRAIN_STEP, REL);
    assert_text_pinned("codeformer training step census", &lines, TRAIN_STEP_CENSUS);
}

const TRAIN_STEP: Pins = Pins {
    bits: 0x3f7105a8e80395cf,
    tensors: &[
        ("loss", 5.6837077140808105e0, 5.6837077140808105e0),
        ("logits", 5.157686088270455e1, 1.0979748700000346e2),
        ("feat_emb.bias", 2.5426503063619172e0, 4.040878194384277e0),
        ("feat_emb.weight", 3.109163742899778e0, -4.534719562230748e0),
        ("ft_layers.0.linear1.bias", 2.4316692713924487e-1, -1.715792619761487e-1),
        ("ft_layers.0.linear1.weight", 2.566258533866298e0, 1.622660987015479e0),
        ("ft_layers.0.linear2.bias", 3.897008213809637e-1, -2.7791573596186936e-1),
        ("ft_layers.0.linear2.weight", 3.823316792943306e0, -5.104056263048733e-1),
        ("ft_layers.0.norm1.bias", 6.592824337276513e-1, 1.0684802138712257e0),
        ("ft_layers.0.norm1.weight", 3.876107731433094e-1, 2.4300878716167063e-1),
        ("ft_layers.0.norm2.bias", 2.3840133868154284e-1, 1.1956533751799725e-1),
        ("ft_layers.0.norm2.weight", 2.1863183708600042e-1, 2.814232094096951e-1),
        ("ft_layers.0.self_attn.out_proj.bias", 6.365943477090592e-1, -1.1962532438337803e-1),
        ("ft_layers.0.self_attn.out_proj.weight", 2.619194864264701e0, 1.7603814153117128e0),
        ("ft_layers.0.self_attn.qk.bias", 2.1196583484252035e-1, -1.0841600924322847e-1),
        ("ft_layers.0.self_attn.qk.weight", 3.2061028853435523e0, -3.682780158742844e0),
        ("ft_layers.0.self_attn.v.bias", 6.508891945426575e-1, 1.1428077588789165e-2),
        ("ft_layers.0.self_attn.v.weight", 2.6574321059861443e0, 7.8071035263710655e0),
        ("ft_layers.1.linear1.bias", 1.385819216593629e-1, 1.0406277651782148e-2),
        ("ft_layers.1.linear1.weight", 1.58650332980545e0, -1.4488764982188513e0),
        ("ft_layers.1.linear2.bias", 1.865373742626415e-1, -5.187050870154053e-2),
        ("ft_layers.1.linear2.weight", 2.142545301838083e0, 1.7797272317702664e0),
        ("ft_layers.1.norm1.bias", 2.5414429743805494e-1, -2.9485565586946905e-1),
        ("ft_layers.1.norm1.weight", 2.1156248478449646e-1, 2.096319456322817e-1),
        ("ft_layers.1.norm2.bias", 1.3874832717780436e-1, 1.1977758063585497e-1),
        ("ft_layers.1.norm2.weight", 1.278646295327278e-1, -1.5908700785803376e-1),
        ("ft_layers.1.self_attn.out_proj.bias", 2.333037503202736e-1, 5.451357236597687e-2),
        ("ft_layers.1.self_attn.out_proj.weight", 1.750972371559706e0, 1.2230488024733859e0),
        ("ft_layers.1.self_attn.qk.bias", 6.689327340043554e-2, -1.683989553621359e-1),
        ("ft_layers.1.self_attn.qk.weight", 1.1775506360094106e0, 2.2267604982971534e-2),
        ("ft_layers.1.self_attn.v.bias", 2.547410759009247e-1, -2.8212928638095036e-1),
        ("ft_layers.1.self_attn.v.weight", 2.0349153466526517e0, 2.774110370537528e-1),
        ("idx_pred_layer.0.bias", 2.3621276820369064e-1, -1.0870764398714527e-1),
        ("idx_pred_layer.0.weight", 2.4333141147555123e-1, 4.482804343570024e-2),
        ("idx_pred_layer.1.weight", 2.878239652565702e0, -6.590701362959408e0),
        ("position_emb", 2.663735286492045e-1, 1.0724435903830454e-1),
    ],
};
const TRAIN_STEP_CENSUS: u64 = 0xa749e13c902fc192;

/// The trainer builds a `model::ops::Ops` on its device, which needs the whole façade set.
#[test]
fn the_train_pipeline_list_holds_the_facade_set() {
    model::ops::assert_kernel_list_complete(&TRAIN_PIPELINES);
}
