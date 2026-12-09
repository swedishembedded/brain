// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements behaviour-preserving restructuring of text encoders for its clients. If your team
// needs expertise in changing how a model dispatches its linears without moving its numbers then you can procure our
// services by sending an email to info@swedishembedded.com.

//! The LFM2.5 encoder's numbers and dispatches, pinned at a fixed small model on the device the binary's `--device`
//! names (the CPU by default), one table per backend: one materialized
//! training step (its masked-MLM loss, logits and every parameter gradient) and the chunked inference forward (hidden
//! state and the gathered probe rows' logits). Each pins the tensors and the per-kernel census of what the pass
//! dispatched (kernel name, calls, and the work its parameters describe). Not a parity test (that is `parity`): a
//! characterization, so a change to how the encoder's linears are dispatched has to leave both where they were
//! (`brain_testutil::pinned`). The census is exact by nature; each run prints its bit digest, so a refactor that must
//! not move a bit compares them.

use std::collections::HashMap;

use brain_testutil::pinned::{assert_device_pinned, assert_device_text_pinned, text_digest, PerBackend, Pins};
use data::rng::Lcg;
use lfm2::config::{LayerType, LfmConfig};
use lfm2::model::{Lfm, IGNORE};

/// Within this fraction of a tensor's pinned norm in its backend's own table: a backend reorders no reduction
/// between runs, so this only absorbs another host's math library.
const REL: f64 = 1e-6;

const B: u32 = 2;
/// Past one 64-row attention chunk, so the chunked forward runs two.
const T: u32 = 72;

/// Widths whose linears land on both sides of the register tile's threshold (8 rows and 128 output columns): the q,
/// conv-thirds, mixer-out, gate/up and head products fill a tile over the 144 token rows, the 64-wide k and v do not.
fn cfg() -> LfmConfig {
    LfmConfig {
        vocab: 160,
        block_size: T,
        d_model: 128,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 32,
        d_ff: 256,
        conv_k: 3,
        rope_theta: 1.0e6,
        norm_eps: 1e-5,
        tie_embeddings: true,
        layer_types: vec![LayerType::Conv, LayerType::Attention, LayerType::Conv],
        rope_scaling: None,
    }
}

/// Small random weights, unit-centred norm gains.
fn init(cfg: &LfmConfig) -> HashMap<String, Vec<f32>> {
    // seed: frozen - the pins below were measured at this init
    let mut rng = Lcg::new(0x1f2);
    cfg.param_list()
        .into_iter()
        .map(|(name, numel)| {
            let base = if name.contains("norm") || name.contains("ln") { 1.0 } else { 0.0 };
            (name, rng.vec_scaled(numel, 0.08).into_iter().map(|v| base + v).collect())
        })
        .collect()
}

fn tokens(cfg: &LfmConfig) -> Vec<u32> {
    (0..B * T).map(|i| (i * 7 + 3) % cfg.vocab).collect()
}

/// One line per dispatched kernel: its name, calls and the work its parameters describe.
fn census(report: gpu_core::cost::CostReport) -> Vec<String> {
    let covered = report.by_kernel.iter().map(|(name, k)| format!("{name} calls={} flops={} int_ops={} bytes={}", k.calls, k.cost.flops, k.cost.int_ops, k.cost.bytes));
    let uncovered = report.uncovered.iter().map(|(name, calls)| format!("{name} calls={calls} (no cost formula)"));
    covered.chain(uncovered).collect()
}

/// Run `f` under a dispatch recording and pin its tensors and census.
fn check(what: &str, pins: &PerBackend, census_pin: &PerBackend<u64>, f: impl FnOnce() -> Vec<(String, Vec<f32>)>) {
    let recording = gpu_core::cost::Recording::live();
    let outs = f();
    let lines = census(recording.take());
    println!("{what}: census {:#018x}", text_digest(&lines));
    assert_device_pinned(what, &outs, pins, REL);
    assert_device_text_pinned(&format!("{what} census"), &lines, census_pin);
}

/// The loss, the logits and every parameter's gradient of one materialized forward and backward, every third
/// position supervised.
#[brain_testutil::test]
fn the_materialized_training_step_stays_pinned() {
    let cfg = cfg();
    let x = tokens(&cfg);
    let y: Vec<u32> = x.iter().enumerate().map(|(i, &tk)| if i % 3 == 0 { tk } else { IGNORE }).collect();
    let m = Lfm::new_train(cfg.clone(), B, T, &init(&cfg));
    m.set_batch(&x, &y);
    check("lfm2 materialized training step", TRAIN_STEP, TRAIN_STEP_CENSUS, || {
        let loss = m.forward();
        m.zero_grads();
        m.backward();
        let mut outs = vec![("loss".to_string(), vec![loss]), ("logits".to_string(), m.read_logits())];
        outs.extend(cfg.param_list().into_iter().map(|(name, _)| {
            let g = m.read_grad(&name);
            (name, g)
        }));
        outs
    });
}

/// The chunked inference forward: the hidden state and the head at rows on both chunks and both sequences.
#[brain_testutil::test]
fn the_chunked_forward_stays_pinned() {
    let cfg = cfg();
    let probe_rows = [0u32, 63, 64, 71, 72, 143];
    // A slab budget of one 64-row chunk.
    let budget = cfg.n_heads as u64 * 64 * T as u64 * 4;
    let m = Lfm::new_chunked(cfg.clone(), B, T, &init(&cfg), budget, probe_rows.len() as u32);
    assert_eq!(m.chunk(), Some(64), "the slab budget no longer makes two chunks");
    m.set_tokens(&tokens(&cfg));
    m.set_probe_rows(&probe_rows);
    check("lfm2 chunked forward", CHUNKED, CHUNKED_CENSUS, || {
        m.forward();
        vec![("hidden".into(), m.read_hidden()), ("probe_logits".into(), m.read_probe_logits())]
    });
}

const TRAIN_STEP: &PerBackend = &[
("cpu", Pins {
    bits: 0x0a5044a56e447f10,
    tensors: &[
        ("loss", 3.8686702251434326e0, 3.8686702251434326e0),
        ("logits", 8.088317562975145e1, 2.7844232100993395e1),
        ("tok.weight", 3.7610345071049465e0, 2.5015245252543536e0),
        ("blocks.0.ln1.weight", 3.113668478143353e-2, 1.2460619473131374e-2),
        ("blocks.0.conv.in_proj.weight", 7.088276645113363e-1, 1.9795474847850585e0),
        ("blocks.0.conv.conv.weight", 4.1204507621423253e-1, 5.438701584207593e-1),
        ("blocks.0.conv.out_proj.weight", 4.192311587199063e-1, -5.7885330546776e-1),
        ("blocks.0.ln2.weight", 1.756501817717622e-1, 2.5154840157483704e-2),
        ("blocks.0.mlp.gate.weight", 2.377269550278751e0, -1.3536033387267707e0),
        ("blocks.0.mlp.up.weight", 2.2494479170778283e0, 2.8380980170795738e0),
        ("blocks.0.mlp.down.weight", 2.3632154404146846e0, -2.7929261105782643e-1),
        ("blocks.1.ln1.weight", 7.919551114830944e-2, 8.303206801065244e-2),
        ("blocks.1.attn.wq.weight", 8.705624412070584e-1, 8.79204551001294e-1),
        ("blocks.1.attn.wk.weight", 8.697082302601907e-1, 1.0896047120695584e-2),
        ("blocks.1.attn.wv.weight", 9.658062514551278e-1, 9.561486853790484e-1),
        ("blocks.1.attn.q_norm.weight", 3.959268141110979e-2, 4.0592809855297673e-2),
        ("blocks.1.attn.k_norm.weight", 3.781710977382369e-2, 6.275815430853982e-2),
        ("blocks.1.attn.wo.weight", 9.831810944647567e-1, 1.5705581265019646e0),
        ("blocks.1.ln2.weight", 1.0373576918853278e-1, 6.701644721033517e-3),
        ("blocks.1.mlp.gate.weight", 1.2201381302933294e0, 5.213567233801086e-1),
        ("blocks.1.mlp.up.weight", 1.166038051012731e0, -3.793673593856681e-1),
        ("blocks.1.mlp.down.weight", 1.1568767003940457e0, 3.663453392723568e-1),
        ("blocks.2.ln1.weight", 4.7226322296437225e-3, 2.6910602971383923e-3),
        ("blocks.2.conv.in_proj.weight", 1.0516595226967822e-1, -2.1514450984449596e-1),
        ("blocks.2.conv.conv.weight", 6.175119866234147e-2, 9.297910636496454e-2),
        ("blocks.2.conv.out_proj.weight", 5.68731852073728e-2, 1.5549930743702589e-2),
        ("blocks.2.ln2.weight", 8.471637939100057e-2, 4.2866263538599014e-4),
        ("blocks.2.mlp.gate.weight", 8.693230370533366e-1, 2.430201711378004e-1),
        ("blocks.2.mlp.up.weight", 8.576734015122944e-1, -3.510045561085917e-1),
        ("blocks.2.mlp.down.weight", 8.369891062357792e-1, -1.531778816559381e0),
        ("norm.weight", 1.1656669633510619e-1, -1.143240051533212e-1),
    ],
}),
("software", Pins {
    bits: 0x249f2170a5e83fc7,
    tensors: &[
        ("loss", 3.8686702251434326e0, 3.8686702251434326e0),
        ("logits", 8.088317590918466e1, 2.784416503412649e1),
        ("tok.weight", 3.7610345167951107e0, 2.5015228861120704e0),
        ("blocks.0.ln1.weight", 3.1136677270500866e-2, 1.2460598594771e-2),
        ("blocks.0.conv.in_proj.weight", 7.088276581846298e-1, 1.9795482498830665e0),
        ("blocks.0.conv.conv.weight", 4.120450739595683e-1, 5.43870047229575e-1),
        ("blocks.0.conv.out_proj.weight", 4.192311602274642e-1, -5.788542840342643e-1),
        ("blocks.0.ln2.weight", 1.7565019137205823e-1, 2.5155020121019334e-2),
        ("blocks.0.mlp.gate.weight", 2.3772694876460454e0, -1.3535983941633276e0),
        ("blocks.0.mlp.up.weight", 2.2494479322662695e0, 2.8380961842208308e0),
        ("blocks.0.mlp.down.weight", 2.3632152501814874e0, -2.792921553609631e-1),
        ("blocks.1.ln1.weight", 7.919548485225732e-2, 8.303206411073916e-2),
        ("blocks.1.attn.wq.weight", 8.705623690727428e-1, 8.792050127685798e-1),
        ("blocks.1.attn.wk.weight", 8.697082311649994e-1, 1.0895373934545205e-2),
        ("blocks.1.attn.wv.weight", 9.658061875299985e-1, 9.561494227118601e-1),
        ("blocks.1.attn.q_norm.weight", 3.9592661476722815e-2, 4.059276765110553e-2),
        ("blocks.1.attn.k_norm.weight", 3.7817092854664024e-2, 6.275809847284108e-2),
        ("blocks.1.attn.wo.weight", 9.831810547928468e-1, 1.5705571943724408e0),
        ("blocks.1.ln2.weight", 1.0373575984781906e-1, 6.7014889064012095e-3),
        ("blocks.1.mlp.gate.weight", 1.2201380905717079e0, 5.21356111047794e-1),
        ("blocks.1.mlp.up.weight", 1.166038011301562e0, -3.7936695695307776e-1),
        ("blocks.1.mlp.down.weight", 1.156876647042212e0, 3.6634488690674516e-1),
        ("blocks.2.ln1.weight", 4.722631507402567e-3, 2.691045682922777e-3),
        ("blocks.2.conv.in_proj.weight", 1.0516594671520085e-1, -2.1514448656441232e-1),
        ("blocks.2.conv.conv.weight", 6.175119456375291e-2, 9.297900366573231e-2),
        ("blocks.2.conv.out_proj.weight", 5.68731851761962e-2, 1.5549991904691751e-2),
        ("blocks.2.ln2.weight", 8.471638409174102e-2, 4.285539616830647e-4),
        ("blocks.2.mlp.gate.weight", 8.693230152298099e-1, 2.4301869033308776e-1),
        ("blocks.2.mlp.up.weight", 8.576733846071166e-1, -3.510047881909486e-1),
        ("blocks.2.mlp.down.weight", 8.369891041107194e-1, -1.5317794290581332e0),
        ("norm.weight", 1.1656671330080251e-1, -1.143239840894239e-1),
    ],
}),
];
const TRAIN_STEP_CENSUS: &PerBackend<u64> = &[("cpu", 0x30f46009a355b692), ("software", 0x30f46009a355b692)];
const CHUNKED: &PerBackend = &[
("cpu", Pins {
    bits: 0x7e912aa455213b84,
    tensors: &[
        ("hidden", 1.3618920465686463e2, 2.3014027048746357e1),
        ("probe_logits", 1.623623269972827e1, -1.1173008292913437e1),
    ],
}),
("software", Pins {
    bits: 0xe0538c9cd908e9c3,
    tensors: &[
        ("hidden", 1.3618920428190523e2, 2.3013821136933984e1),
        ("probe_logits", 1.623623237879183e1, -1.1173010288737714e1),
    ],
}),
];
const CHUNKED_CENSUS: &PerBackend<u64> = &[("cpu", 0xc942aca19b314fdc), ("software", 0x7ce3c828cc7cfde8)];
