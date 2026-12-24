// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for seeing what a language model learns while it pretrains for its
// clients. If your team needs expertise in mechanistic measurement of transformer models then you can procure our
// services by sending an email to info@swedishembedded.com.

//! Spec of Qwen3's probe seams (`model::probes`, S-021): a capture of one forward is the model's own computation
//! (the embedding rows at boundary 0, every boundary as the edit seams read it, the attention it describes reproduces
//! the layer's attention output, the lens at the last boundary is the model's own loss); a probe pass returns every
//! metric and changes no weight; a probed training run trains exactly the weights an unprobed one does.

use model::editing::Tap;
use model::probes::{induction_rows, measure, ProbeOpts, ProbeRows, ProbeSchedule, ProbeSet};
use model::{Batch, Model, IGNORE};
use qwen3::{Qwen, QwenConfig};

const ROWS: u32 = 2;
const T: u32 = 6;

fn cfg() -> QwenConfig {
    QwenConfig { block_size: T, max_position_embeddings: T, tie_embeddings: false, ..QwenConfig::tiny() }
}

fn build() -> Qwen {
    let cfg = cfg();
    // seed: the weights every assertion is about
    Qwen::new(cfg.clone(), ROWS, T, &qwen3::init_weights(&cfg, 7))
}

/// Two rows: one full, one of four real tokens.
fn text_rows() -> ProbeRows {
    ProbeRows::from_sequences(&[vec![1, 5, 9, 2, 7, 3, 11], vec![4, 8, 6, 10, 2]], ROWS as usize, T as usize).unwrap()
}

fn close(a: f32, b: f32, what: &str) {
    assert!((a - b).abs() <= 1e-4 * (1.0 + b.abs()), "{what}: {a} against {b}");
}

#[brain_testutil::test]
fn a_capture_is_the_models_own_forward() {
    let m = build();
    let rows = text_rows();
    let (d, hd, nh, nkv) = (16usize, 8usize, 4usize, 2usize);
    m.set_batch(&rows.tokens, &rows.targets);
    let seams = m.probe_seams().expect("qwen3 offers probe seams");
    let g = seams.probe_geometry().unwrap();
    let c = seams.capture_probe().expect("a capture");
    assert_eq!((c.rows, c.t, c.residuals.len(), c.queries.len()), (2, 6, 3, 2));

    // Boundary 0 is the embedding of each token.
    let table = m.read_weight("tok.weight");
    for (pos, &tok) in rows.tokens.iter().enumerate() {
        for i in 0..d {
            close(c.residuals[0][pos * d + i], table[tok as usize * d + i], "embedding row");
        }
    }

    // Every boundary, and each layer's MLP hidden state, as the edit seams read them at real positions.
    let positions: Vec<(u32, u32)> = vec![(0, 0), (0, 5), (1, 3)];
    let flat = |(s, p): (u32, u32)| (s * T + p) as usize;
    let edit = m.edit_seams().unwrap();
    for (b, residual) in c.residuals.iter().enumerate().take(3) {
        let want = edit.capture(&[Tap::Residual(b)], &positions).unwrap().remove(0);
        for (k, &pos) in positions.iter().enumerate() {
            for i in 0..d {
                close(residual[flat(pos) * d + i], want[k * d + i], "boundary");
            }
        }
    }

    // The attention the capture describes, applied to the layer's values, is the layer's attention output.
    for l in 0..2 {
        let down = format!("blocks.{l}.mlp.down.weight");
        let wq = format!("blocks.{l}.attn.wq.weight");
        let wo = format!("blocks.{l}.attn.wo.weight");
        let all: Vec<(u32, u32)> = (0..ROWS).flat_map(|s| (0..T).map(move |p| (s, p))).collect();
        let got = edit.capture(&[Tap::LinearInput(&wq), Tap::LinearInput(&wo), Tap::LinearInput(&down)], &all).unwrap();
        let (xn1, ctx, hidden) = (&got[0], &got[1], &got[2]);
        for (k, v) in c.mlp_hidden[l].iter().zip(hidden) {
            close(*k, *v, "mlp hidden");
        }
        let wv = m.read_weight(&format!("blocks.{l}.attn.wv.weight"));
        let v: Vec<f32> = xn1.chunks(d).flat_map(|x| (0..nkv * hd).map(|o| (0..d).map(|i| x[i] * wv[o * d + i]).sum::<f32>()).collect::<Vec<_>>()).collect();
        for r in 0..ROWS as usize {
            let len = rows.lengths[r];
            for h in 0..nh {
                let p = model::probes::attention_probs(&c.queries[l], &c.keys[l], &g, T as usize, r, h, len);
                for i in 0..len {
                    for e in 0..hd {
                        let want: f64 = (0..=i).map(|j| p[i * len + j] * f64::from(v[(r * T as usize + j) * nkv * hd + (h / 2) * hd + e])).sum();
                        close(ctx[(r * T as usize + i) * nh * hd + h * hd + e], want as f32, "attention output");
                    }
                }
            }
        }
    }

    // The lens at the last boundary is the model's own per-token loss.
    let lens = seams.lens().unwrap();
    let logprobs = m.batch_token_logprobs();
    for (pos, &target) in rows.targets.iter().enumerate().filter(|(_, y)| **y != IGNORE) {
        let ce = model::probes::lens_cross_entropy(&c.residuals[2][pos * d..(pos + 1) * d], &lens, target as usize);
        close(ce as f32, -logprobs[pos], "lens at the last boundary");
    }
}

fn weights(m: &Qwen) -> Vec<Vec<f32>> {
    m.param_names().iter().map(|n| m.read_weight(n)).collect()
}

#[brain_testutil::test]
fn a_probe_pass_returns_every_metric_and_changes_no_weight() {
    let m = build();
    // seed: the induction set's random tokens
    let set = ProbeSet { text: vec![text_rows()], induction: vec![induction_rows(ROWS as usize, T as usize, 0, 23, 3).unwrap()] };
    let before = weights(&m);
    let (report, sketch) = measure(&m, &set, &ProbeOpts::default(), None).expect("a probe pass");
    assert_eq!(weights(&m), before, "a probe pass changes no weight");
    assert!(m.param_names().iter().all(|n| m.read_grad(n).iter().all(|g| *g == 0.0)), "and leaves the gradients zero");

    assert_eq!((report.layers, report.heads, report.boundaries.len(), report.attention.len()), (2, 4, 3, 2));
    assert_eq!((report.tokens.text, report.tokens.induction, report.tokens.cka), (10, 12, 10));
    for b in &report.boundaries {
        assert!(b.lens_loss.is_some_and(|l| l.is_finite() && l > 0.0), "{b:?}");
        assert!(b.activations.std.is_some() && b.activations.kurtosis.is_some() && b.activations.dead_fraction.is_some());
        assert_eq!(b.cka_previous.is_some(), b.boundary > 0, "{b:?}");
    }
    // The lens at the last boundary is the model's loss on the same batch.
    m.set_batch(&set.text[0].tokens, &set.text[0].targets);
    let loss = Model::forward(&m);
    close(report.boundaries[2].lens_loss.unwrap() as f32, loss, "last-boundary lens loss");
    for layer in &report.attention {
        assert_eq!(layer.heads.len(), 4);
        for h in &layer.heads {
            assert!(h.entropy.is_some() && h.previous_token.is_some() && h.self_mass.is_some() && h.first_token.is_some() && h.mean_distance.is_some());
            assert!(h.induction.is_some_and(|s| (0.0..=1.0).contains(&s)), "{h:?}");
        }
        assert!(layer.mlp.values > 0);
    }
    assert!(report.induction_score.is_some());

    // The gradient norms are those of the batch's own gradient.
    let norms = report.gradients.as_ref().expect("gradient norms");
    m.zero_grads();
    Model::set_batch(&m, Batch::Lm { tokens: &set.text[0].tokens, targets: &set.text[0].targets });
    Model::forward(&m);
    m.backward();
    let total: f64 = m.param_names().iter().map(|n| m.read_grad(n).iter().map(|g| f64::from(*g).powi(2)).sum::<f64>()).sum::<f64>().sqrt();
    m.zero_grads();
    assert!((norms.total - total).abs() <= 1e-6 * total, "{} against {total}", norms.total);
    assert_eq!(norms.layers.len(), 2);
    assert!(norms.other.contains_key("tok.weight") && norms.other.contains_key("norm.weight"));

    assert_eq!(report.spectra.len(), m.linear_sites().len());
    assert!(report.spectra.iter().all(|s| s.spectral_norm > 0.0 && s.effective_rank >= 1.0 && s.stable_rank.is_some()));
    assert!(report.experts.is_empty(), "a dense model has no expert utilization");
    assert!(report.cost.forwards == 3 && report.cost.backwards == 1 && report.cost.seconds >= 0.0, "{:?}", report.cost);

    // Against its own sketch every boundary is the same representation.
    let (again, _) = measure(&m, &set, &ProbeOpts { gradients: false, spectra: false, ..ProbeOpts::default() }, Some(&sketch)).unwrap();
    assert!(again.boundaries.iter().all(|b| b.cka_reference.is_some_and(|c| (c - 1.0).abs() < 1e-9)), "{:?}", again.boundaries);
    assert!(again.gradients.is_none() && again.spectra.is_empty());
    let other = ProbeSet { text: vec![ProbeRows::from_sequences(&[vec![3, 4, 5]], ROWS as usize, T as usize).unwrap()], induction: Vec::new() };
    assert!(measure(&m, &other, &ProbeOpts::default(), Some(&sketch)).unwrap_err().contains("other positions"));
}

const TOKENIZER: &str = "sha256:7777777777777777777777777777777777777777777777777777777777777777";

/// A prepared corpus of repetitive documents.
fn corpus(root: &std::path::Path) -> std::path::PathBuf {
    let dir = root.join("prepared");
    std::fs::create_dir_all(&dir).unwrap();
    for (split, documents) in [("train", 8usize), ("val", 2)] {
        let spec = data::token_shard::CorpusSpec { tokenizer: TOKENIZER.to_string(), vocab_size: 23, domains: vec!["text".to_string()], shard_tokens: 64 };
        let path = root.join(format!("{split}.tokens"));
        let mut writer = data::token_shard::CorpusWriter::create(&path, spec).unwrap();
        for d in 0..documents {
            let tokens: Vec<u32> = (0..12).map(|t| ((d * 5 + t) % 23) as u32).collect();
            writer.push_document(data::token_shard::source_digest(&d.to_le_bytes()), "text", &tokens).unwrap();
        }
        writer.finish().unwrap();
        data::token_shard::write_split_corpus(&dir, split, &data::token_shard::TokenCorpus::open(&path, TOKENIZER).unwrap()).unwrap();
    }
    std::fs::write(dir.join("meta.json"), data::binio::Meta::vocab_only(23)).unwrap();
    dir
}

#[brain_testutil::test]
fn a_probed_run_trains_the_weights_an_unprobed_run_does() {
    let root = brain_testutil::Scratch::dir("brain-qwen3-probes");
    let data = corpus(root.path());
    let run = |probes: Option<ProbeSchedule>| {
        // seed: the windows the run draws
        let opts = model::FitOpts { steps: 4, batch_size: ROWS, block_size: T, lr: 1e-2, warmup: 0, eval_interval: 0, seed: 5, probes: probes.map(std::sync::Arc::new), ..Default::default() };
        let (train, val, bcfg, _, itos) = model::load_dataset_with_itos(&data, &opts).unwrap();
        let (report, trained) = model::fit_controlled(build(), model::causal_lm::<Qwen>(train, val, bcfg, itos), &opts, None, model::FitControl::default()).unwrap();
        (report, weights(&trained))
    };
    let set = ProbeSet { text: vec![text_rows()], induction: Vec::new() };
    let (plain, plain_weights) = run(None);
    let (probed, probed_weights) = run(Some(ProbeSchedule { every: 2, set, opts: ProbeOpts { spectra: false, ..ProbeOpts::default() } }));
    assert!(plain.probes.is_empty());
    assert_eq!(probed.probes.iter().map(|(step, _)| *step).collect::<Vec<_>>(), [0, 2, 4], "before the first step, every 2, and on the final weights");
    assert_eq!(probed_weights, plain_weights, "probing changes nothing the run trains");
    assert_ne!(probed.probes[0].1.boundaries[2].lens_loss, probed.probes[2].1.boundaries[2].lens_loss, "the probes see the weights change");
}
