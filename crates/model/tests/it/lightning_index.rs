// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The lightning indexer, the two-level candidate selection and the cross-layer sharing (`model::lightning_index`,
//! `model::index_share`, `lightning_index_scores.wgsl`, `index_*.wgsl`) against the DeepSeek V4.1 reference goldens:
//! the index sources 2, 4, 5 (candidate source) and 7 (re-index inside layer 5's candidates) of the tiny
//! configuration, at prefill (19 queries) and at every single-token decode step, in both golden modes.
//!
//! What is replayed: the projection chain from the recorded attention input and q-latent (head weights in both modes;
//! `wq_b` only in fp32 mode, the quant mode's is an fp8 GEMM over a quantized activation), the RoPE placement from
//! the recorded projections (to the FQ4 input), the index keys' k-norm and RoPE from the recorded `wk` output, then
//! scores, candidates and the index list from the recorded FQ4 outputs (fp32 mode: inputs, the reference quantizes
//! nothing) and the shared index keys. The FQ4 op itself is a dependency (see the module doc).
//!
//! Tolerances (relative to `max(1, max |want|)`), all fp32 against an fp32 reference: projections are 32- and
//! 64-term dot products (bound 1e-5); RoPE adds one rotation with angles up to 25 rad at YaRN-scaled frequencies
//! computed by `f32::powf` vs torch's `pow` (bound 1e-5); scores are 4 heads x 32-term dots (bound 1e-5). Candidate
//! masks and index lists are compared exactly.

use gpu_core::Gpu;
use model::index_share::{CandidateRole, LayerRoles, Producer, SharedState, Slot};
use model::lightning_index::{host, select_steps, CandidateBlocks, IndexIds, IndexerShape, SelectBufs, Span, KERNELS};
use model::yarn::{scaled_inv_freq, YarnConfig};

use crate::ds41_golden::{goldens, phases, Golden, Worst, DIM, PREFILL, RATIOS, WINDOW};

const HEADS: u32 = 4;
const HEAD_DIM: u32 = 32;
const ROPE_DIM: u32 = 16;
const TOPK: u32 = 4;
const Q_RANK: usize = 32;
const LATENT: usize = 64;
const CAND: CandidateBlocks = CandidateBlocks { block_size: 2, topk_blocks: 3 };
const KV_SOURCES: [usize; 3] = [2, 4, 5];
const INDEX_SOURCES: [usize; 4] = [2, 4, 5, 7];
const CANDIDATE_SOURCE: usize = 5;

fn roles() -> LayerRoles {
    LayerRoles::resolve(&RATIOS, &KV_SOURCES, &INDEX_SOURCES, Some(CANDIDATE_SOURCE)).expect("the tiny layout resolves")
}

fn shape(l: usize) -> IndexerShape {
    IndexerShape { heads: HEADS, head_dim: HEAD_DIM, rope_dim: ROPE_DIM, topk: TOPK, ratio: RATIOS[l] }
}

/// The compressed layers' rotary frequencies: base 160000 with YaRN (factor 16 over 65536 positions, beta 32 / 1).
fn inv_freq() -> Vec<f32> {
    let cfg = YarnConfig { factor: 16.0, original_max_position_embeddings: 65536, beta_fast: 32.0, beta_slow: 1.0, attention_factor: None };
    scaled_inv_freq(ROPE_DIM, 160000.0, &cfg).0
}

fn as_list(v: &[f32]) -> Vec<i32> {
    v.iter().map(|&x| x as i32).collect()
}

fn as_mask(v: &[f32]) -> Vec<bool> {
    v.iter().map(|&x| x > 0.5).collect()
}

/// The query input of the scores: the FQ4 output (quant mode) or its input (fp32 mode, nothing quantized).
fn fq_q<'a>(gm: &'a Golden, key: &dyn Fn(&str) -> String) -> &'a [f32] {
    gm.taps.opt(&key("indexer.fq4_q.out")).unwrap_or_else(|| gm.taps.get(&key("indexer.fq4_q.in")))
}

#[brain_testutil::test]
fn indexer_matches_the_deepseek41_goldens() {
    let Some(modes) = goldens() else { return };
    let g = gpu_core::testgpu::dev(&KERNELS);
    let ids = IndexIds::resolve(&g).expect("registered");
    let roles = roles();
    let freq = inv_freq();
    let mut worst = Worst::default();
    let mut lists = 0usize;
    for gm in &modes {
        let (t, w) = (gm.taps, gm.weights);
        for (phase, start, rows) in phases() {
            let offset = if phase == "prefill" { PREFILL as u32 } else { WINDOW };
            // the candidate mask layer 5 publishes for layer 7, through the shared handle
            let mut shared: SharedState<Vec<bool>> = SharedState::default();
            for &l in &INDEX_SOURCES {
                let sh = shape(l);
                let k = |what: &str| format!("{phase}/layers.{l}.attn.{what}");
                let ctx = format!("{} {phase} layer {l}", gm.mode);
                let sp = Span::new(&sh, rows as u32, start as u32);
                // head weights: weights_proj · x, scaled
                let wp = model::hostmath::linear_rows(t.get(&format!("{phase}/layers.{l}.attn_norm.out")), w.get(&format!("layers.{l}.attn.indexer.weights_proj.weight")), rows, DIM, HEADS as usize);
                worst.check("weights_proj", &ctx, &wp, t.get(&k("indexer.weights_proj.out")), 1e-5);
                let hw = host::head_weights(&sh, t.get(&k("indexer.weights_proj.out")));
                worst.check("head weights", &ctx, &hw, t.get(&k("indexer.weights")), 1e-6);
                // queries: wq_b · qr (fp32 mode), the RoPE placement (both)
                if gm.mode == "fp32" {
                    let q = host::index_queries(&sh, t.get(&k("q_norm.out")), Q_RANK, rows, start, w.get(&format!("layers.{l}.attn.indexer.wq_b.weight")), &freq, None);
                    worst.check("queries (wq_b + rope)", &ctx, &q, t.get(&k("indexer.fq4_q.in")), 1e-5);
                }
                let mut q = t.get(&k("indexer.wq_b.out")).to_vec();
                host::rope_queries(&sh, &mut q, rows, start, &freq);
                worst.check("query rope", &ctx, &q, t.get(&k("indexer.fq4_q.in")), 1e-5);
                // keys of the latents this call completed (owners only)
                if roles.layer(l).index_keys == Producer::Own {
                    if let Some(wk_out) = t.opt(&k("indexer.wk.out")) {
                        let n = wk_out.len() / HEAD_DIM as usize;
                        let first = start / sh.ratio as usize;
                        let latent = t.get(&k("compressor.out"));
                        let wk = w.get(&format!("layers.{l}.attn.indexer.wk.weight"));
                        worst.check("wk", &ctx, &model::hostmath::linear_rows(latent, wk, n, LATENT, HEAD_DIM as usize), wk_out, 1e-5);
                        let kn = model::hostmath::rmsnorm_rows(wk_out, w.get(&format!("layers.{l}.attn.indexer.k_norm.weight")), n, HEAD_DIM as usize, 1e-20);
                        worst.check("k_norm", &ctx, &kn, t.get(&k("indexer.k_norm.out")), 1e-5);
                        let keys = host::index_keys(&sh, latent, LATENT, n, first, wk, w.get(&format!("layers.{l}.attn.indexer.k_norm.weight")), 1e-20, &freq, None);
                        worst.check("key rope", &ctx, &keys, t.get(&k("indexer.fq4_k.in")), 1e-5);
                    } else {
                        assert!(phase != "prefill" && (start + 1) % sh.ratio as usize != 0, "{ctx}: a completed group recorded no keys");
                    }
                }
                // scores, candidates, list from the recorded quantized queries and the shared keys
                let q = fq_q(gm, &k);
                let keys = t.get(&k("indexer.index_k"));
                let wts = t.get(&k("indexer.weights"));
                let mut score = host::scores(&sh, sp, q, keys, wts);
                let role = roles.layer(l).candidates;
                match role {
                    CandidateRole::Produce => {
                        worst.check("scores", &ctx, &score, t.get(&k("indexer.candidate_logits")), 1e-5);
                        let cand = host::candidate_blocks(&sh, &CAND, sp, &score);
                        assert_eq!(cand, as_mask(t.get(&k("indexer.candidates"))), "{ctx}: candidate mask");
                        // and from the reference's own logits, isolating the selection from score rounding
                        assert_eq!(host::candidate_blocks(&sh, &CAND, sp, t.get(&k("indexer.candidate_logits"))), cand, "{ctx}: candidate mask from golden logits");
                        shared.publish(&roles, l, Slot::Candidates, cand).expect("the candidate source publishes");
                    }
                    CandidateRole::Consume(src) => {
                        let cand = shared.read(&roles, l, Slot::Candidates).expect("layer 7 reads layer 5's mask");
                        assert_eq!(*cand, as_mask(t.get(&k("indexer.candidates_in"))), "{ctx}: the mask layer {src} published is the one layer {l} received");
                        host::mask_fill(&mut score, cand);
                    }
                    CandidateRole::None => {}
                }
                worst.check("scores (masked)", &ctx, &score, t.get(&k("indexer.score")), 1e-5);
                let want = as_list(t.get(&k("indexer.topk_idx")));
                assert_eq!(host::topk_list(&sh, sp, offset, &score), want, "{ctx}: index list");
                assert_eq!(host::topk_list(&sh, sp, offset, t.get(&k("indexer.score"))), want, "{ctx}: index list from golden scores");
                // the device path, same inputs
                let (dscore, dcand, dlist) = device_select(&g, &ids, &sh, role, sp, offset, q, keys, wts, shared_mask(&shared, &roles, l, role));
                worst.check("device scores", &ctx, &dscore, t.get(&k("indexer.score")), 1e-5);
                if role == CandidateRole::Produce {
                    assert_eq!(as_mask(&dcand), as_mask(t.get(&k("indexer.candidates"))), "{ctx}: device candidate mask");
                }
                assert_eq!(dlist, want, "{ctx}: device index list");
                lists += 1;
            }
        }
    }
    worst.print("lightning_index");
    assert_eq!(lists, 2 * 7 * INDEX_SOURCES.len(), "every index source of every phase and mode was compared");
}

/// The candidate mask a consumer feeds the device (its source's published mask), as f32.
fn shared_mask(shared: &SharedState<Vec<bool>>, roles: &LayerRoles, l: usize, role: CandidateRole) -> Option<Vec<f32>> {
    match role {
        CandidateRole::Consume(_) => Some(shared.read(roles, l, Slot::Candidates).expect("published").iter().map(|&b| if b { 1.0 } else { 0.0 }).collect()),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn device_select(g: &Gpu, ids: &IndexIds, sh: &IndexerShape, role: CandidateRole, sp: Span, offset: u32, q: &[f32], keys: &[f32], w: &[f32], cand: Option<Vec<f32>>) -> (Vec<f32>, Vec<f32>, Vec<i32>) {
    let n = (sp.rows * sp.ncols) as usize;
    let width = sh.width(sp.ncols) as usize;
    let (qb, kb, wb) = (g.storage_init("q", q), g.storage_init("keys", keys), g.storage_init("w", w));
    let cand_b = match &cand {
        Some(c) => g.storage_init("cand", c),
        None => g.storage(n as u64),
    };
    let (score, sel, idx) = (g.storage(n as u64), g.storage(n as u64), g.storage((sp.rows as usize * width) as u64));
    let bufs = SelectBufs { score: &score, sel: &sel, cand: &cand_b, idx: &idx };
    let steps = select_steps(g, ids, sh, Some(&CAND), role, sp, offset, &qb, &kb, &wb, &bufs);
    g.submit(&[], &steps);
    let list = g.read(&idx, sp.rows as usize * width).iter().map(|v| v.to_bits() as i32).collect();
    (g.read(&score, n), g.read(&cand_b, n), list)
}

/// The reuse layers attend with their source's list, and the index keys a re-index layer scores against are its KV
/// source's: the shared state's answer for every layer equals what the reference attended with.
#[brain_testutil::test]
fn reuse_layers_read_their_sources() {
    let Some(modes) = goldens() else { return };
    let roles = roles();
    for gm in &modes {
        let t = gm.taps;
        for (phase, _, _) in phases() {
            let mut lists: SharedState<Vec<f32>> = SharedState::default();
            let mut keys: SharedState<Vec<f32>> = SharedState::default();
            for (l, &ratio) in RATIOS.iter().enumerate() {
                let r = roles.layer(l);
                let k = |what: &str| format!("{phase}/layers.{l}.attn.{what}");
                let ctx = format!("{} {phase} layer {l}", gm.mode);
                if ratio == 0 {
                    assert!(t.opt(&k("compress_idx")).is_none(), "{ctx}: a window-only layer has no compressed list");
                    continue;
                }
                if r.index_keys == Producer::Own {
                    keys.publish(&roles, l, Slot::IndexKeys, t.get(&k("indexer.index_k")).to_vec()).expect("owner publishes");
                }
                if r.topk == Producer::Own {
                    lists.publish(&roles, l, Slot::TopK, t.get(&k("indexer.topk_idx")).to_vec()).expect("source publishes");
                    let shared_keys = keys.read(&roles, l, Slot::IndexKeys).expect("index keys published");
                    assert_eq!(shared_keys.as_slice(), t.get(&k("indexer.index_k")), "{ctx}: the index keys this indexer scored against");
                }
                let attended = t.get(&k("compress_idx"));
                assert_eq!(lists.read(&roles, l, Slot::TopK).expect("list published").as_slice(), attended, "{ctx}: the list the attention used");
            }
        }
    }
}
