// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! Spec: DeepSeek V4.1 as a direct-edit target (`deepseek41::train::edit::Editor`, `model::editing::Editable`) on the
//! tiny configuration of the reference goldens:
//!
//! - a capture reads what the reference computes: the residual stream at layer boundaries (all four hyper-connected
//!   copies), the shared expert's down projection's input `h` (its product with the stored `w2` is the reference's
//!   shared expert output), the attention output projection's input, and the FFN mixer's `post` gains;
//! - an edit written into `w2` moves the stream after its layer by exactly the gains times the output change, is read
//!   back as the stored weight plus the edit, is served by the inference forward as by the training forward, and
//!   writing the stored weight back removes it bit for bit;
//! - a residual override replaced by its own rows changes nothing, and its read-back gradient is the loss gradient
//!   (central differences, the discrete choices held);
//! - `modelopt::edit` writes an association into the shared experts of two layers: its target rises by what the search
//!   found, the solves write that representation, and the returned factors are exactly the change written (whether
//!   it holds is the release's to show: on random weights a row of the stream cannot carry a target past one half).

use std::collections::HashMap;

use checkpoint::safetensors::StTensor;
use deepseek41::forward::{Model, Numerics};
use deepseek41::train::edit::Editor;
use deepseek41::train::{kernels, TrainOptions};
use deepseek41::weights::Weights;
use model::editing::{Editable, Tap};
use model::Batch;
use model::IGNORE;

use crate::forward::{tiny_config, DUMPER};

const BLOCK: usize = 32;

/// The device, the tiny checkpoint's directory, the scenario's prompt and the fp32 run's reference taps.
type Tiny = (gpu_core::Gpu, std::path::PathBuf, Vec<u32>, HashMap<String, StTensor>);

/// [`Tiny`]; `None` (skipped visibly) without the goldens.
fn tiny() -> Option<Tiny> {
    let dir = brain_testutil::testdata_path("golden/deepseek41");
    let src = brain_testutil::golden::Source::open(&dir, DUMPER)?;
    if !src.require(&[("dim", 64), ("n_layers", 9)]) {
        return None;
    }
    let taps = brain_testutil::parity::load(&dir.join("fp32/text.safetensors"));
    let prompt: Vec<u32> = taps["prefill/tokens"].data.iter().map(|&v| v as u32).collect();
    let g = gpu_core::testgpu::dev(kernels());
    g.set_declines_library(true);
    Some((g, dir.join("tiny/hf-encoded"), prompt, taps))
}

fn model<'g>(g: &'g gpu_core::Gpu, enc: &std::path::Path) -> Model<'g> {
    let cfg = tiny_config(enc);
    let vocab = data::engram_vocab::compressed_vocab(&std::fs::read_to_string(enc.join("tokenizer.json")).expect("tokenizer.json")).expect("compressed vocabulary");
    Model::new(g, cfg.clone(), Weights::load(enc, &cfg).unwrap_or_else(|e| panic!("{e}")), vocab.map, Numerics::Fp32, cfg.n_layers as usize).unwrap_or_else(|e| panic!("{e}"))
}

/// A batch of `seqs` (each scored on every next token), padded to `rows` rows of [`BLOCK`].
fn set(e: &Editor, rows: usize, seqs: &[&[u32]]) {
    let (mut tokens, mut targets) = (vec![0u32; rows * BLOCK], vec![IGNORE; rows * BLOCK]);
    for (r, s) in seqs.iter().enumerate() {
        tokens[r * BLOCK..r * BLOCK + s.len()].copy_from_slice(s);
        for p in 0..s.len() - 1 {
            targets[r * BLOCK + p] = s[p + 1];
        }
    }
    e.set_batch(Batch::Lm { tokens: &tokens, targets: &targets });
}

fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    let scale = want.iter().fold(1.0f32, |a, v| a.max(v.abs()));
    let worst = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("{what}: worst {worst:.3e} of max {scale:.3e}");
    assert!(worst <= tol * scale, "{what}: worst deviation {worst} > {tol} x {scale}");
}

/// The reference tap `key` restricted to rows `positions` of `width`.
fn rows_of(t: &StTensor, positions: &[usize], width: usize) -> Vec<f32> {
    positions.iter().flat_map(|&p| t.data[p * width..(p + 1) * width].to_vec()).collect()
}

#[brain_testutil::test]
fn a_capture_reads_the_references_stream_keys_and_gains() {
    let Some((g, enc, prompt, taps)) = tiny() else { return };
    let m = model(&g, &enc);
    let c = m.cfg.clone();
    let (d, hc, ff, wr, n) = (c.dim as usize, c.hc as usize, c.moe_inter as usize, (c.o_groups * c.o_lora) as usize, c.n_layers as usize);
    let e = Editor::new(&m, 2, BLOCK, TrainOptions::exact()).unwrap_or_else(|e| panic!("{e}"));
    set(&e, 2, &[&prompt]);
    let ps = [3usize, prompt.len() - 1];
    let positions: Vec<(u32, u32)> = ps.iter().map(|&p| (0, p as u32)).collect();
    let engram: Vec<usize> = c.engram.iter().map(|x| x.layer as usize).collect();
    for l in [2usize, 5, n - 1] {
        let (w2, wo_b) = (format!("layers.{l}.ffn.shared_experts.w2.weight"), format!("layers.{l}.attn.wo_b.weight"));
        let got = e.edit_seams().unwrap().capture(&[Tap::Residual(l), Tap::Residual(l + 1), Tap::LinearInput(&w2), Tap::WriteGains(&w2), Tap::LinearInput(&wo_b)], &positions).unwrap_or_else(|e| panic!("{e}"));
        assert!(!engram.contains(&l), "layer {l}: the boundary before an Engram layer is its input before the Engram write");
        close(&got[0], &rows_of(&taps[&format!("prefill/layers.{l}.in.x")], &ps, hc * d), 1e-4, &format!("boundary {l}"));
        close(&got[1], &rows_of(&taps[&format!("prefill/layers.{l}.out.x")], &ps, hc * d), 1e-4, &format!("boundary {}", l + 1));
        // the key times the stored w2 is the reference's shared expert output
        let w = e.read_weight(&w2);
        let mut out = Vec::with_capacity(ps.len() * d);
        for i in 0..ps.len() {
            let h = &got[2][i * ff..(i + 1) * ff];
            out.extend((0..d).map(|o| h.iter().zip(&w[o * ff..(o + 1) * ff]).map(|(a, b)| a * b).sum::<f32>()));
        }
        close(&out, &rows_of(&taps[&format!("prefill/layers.{l}.ffn.shared_experts.out")], &ps, d), 1e-4, &format!("layer {l} w2 h"));
        close(&got[3], &rows_of(&taps[&format!("prefill/layers.{l}.hc_ffn.post")], &ps, hc), 1e-4, &format!("layer {l} ffn post gains"));
        close(&got[4], &rows_of(&taps[&format!("prefill/layers.{l}.attn.wo_b.in")], &ps, wr), 1e-4, &format!("layer {l} wo_b input"));
    }
    let sites = e.linear_sites();
    assert_eq!(sites.len(), 2 * n);
    assert_eq!(e.edit_seams().unwrap().mlp_output_leaf(), "shared_experts.w2");
    assert_eq!(e.edit_seams().unwrap().residual_width(), hc * d);
    assert!(e.edit_seams().unwrap().capture(&[Tap::LinearInput("layers.0.ffn.experts.0.w2.weight")], &positions).is_err(), "a routed expert is not an edit site");
}

#[brain_testutil::test]
fn an_edit_moves_the_stream_by_its_gains_and_serves_in_the_inference_forward() {
    let Some((g, enc, prompt, _)) = tiny() else { return };
    let m = model(&g, &enc);
    let c = m.cfg.clone();
    let (d, hc, ff) = (c.dim as usize, c.hc as usize, c.moe_inter as usize);
    let e = Editor::new(&m, 1, BLOCK, TrainOptions::exact()).unwrap_or_else(|e| panic!("{e}"));
    set(&e, 1, &[&prompt]);
    let (l, p) = (4usize, prompt.len() - 3);
    let w2 = format!("layers.{l}.ffn.shared_experts.w2.weight");
    let at = [(0u32, p as u32)];
    let cap = |taps: &[Tap]| e.edit_seams().unwrap().capture(taps, &at).unwrap_or_else(|e| panic!("{e}"));
    let before = cap(&[Tap::LinearInput(&w2), Tap::WriteGains(&w2), Tap::Residual(l + 1)]);
    let (k, gains) = (&before[0], &before[1]);
    // a rank-one change writing `v` at the key: dW = v k^T / |k|^2
    let v: Vec<f32> = model::hostmath::randn(d, 11).iter().map(|x| 0.5 * x).collect();
    let kk: f32 = k.iter().map(|x| x * x).sum();
    let base = e.read_weight(&w2);
    let edited: Vec<f32> = (0..d).flat_map(|o| (0..ff).map(|i| base[o * ff + i] + v[o] * k[i] / kk).collect::<Vec<_>>()).collect();
    e.write_weight(&w2, &edited);
    close(&e.read_weight(&w2), &edited, 1e-6, "read back");
    let after = cap(&[Tap::LinearInput(&w2), Tap::Residual(l + 1)]);
    assert_eq!(after[0], *k, "the key at the edited layer does not depend on the edit");
    let moved: Vec<f32> = after[1].iter().zip(&before[2]).map(|(a, b)| a - b).collect();
    let want: Vec<f32> = (0..hc).flat_map(|j| v.iter().map(move |x| gains[j] * x)).collect();
    close(&moved, &want, 1e-4, "stream change = gains x output change");

    // the inference forward serves the overlay: its last-row log-probabilities are the editor's
    let lp = {
        e.forward();
        e.token_objectives().unwrap().batch_token_logprobs()
    };
    let mut cache = m.cache(BLOCK);
    let short = &prompt[..prompt.len() - 1];
    let logits = m.forward(&mut cache, short, None).unwrap_or_else(|e| panic!("{e}"));
    let mx = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let lse = mx + logits.iter().map(|x| (x - mx).exp()).sum::<f32>().ln();
    let served = logits[prompt[prompt.len() - 1] as usize] - lse;
    println!("last label: editor {} served {served}", lp[short.len() - 1]);
    assert!((served - lp[short.len() - 1]).abs() < 1e-3 * (1.0 + served.abs()), "served {served} vs editor {}", lp[short.len() - 1]);

    e.write_weight(&w2, &base);
    assert!(e.written().is_empty(), "writing the stored weight back removes the edit");
    assert_eq!(cap(&[Tap::Residual(l + 1)])[0], before[2], "and the stream is the base's again, bit for bit");
}

#[brain_testutil::test]
fn the_override_gradient_is_the_loss_gradient_of_the_rows() {
    let Some((g, enc, prompt, _)) = tiny() else { return };
    let m = model(&g, &enc);
    let n = m.cfg.n_layers as usize;
    let mut e = Editor::new(&m, 1, BLOCK, TrainOptions::exact()).unwrap_or_else(|e| panic!("{e}"));
    // the rows a forward of the batch runs: through the last scored position
    e.freeze_choices(Some(&prompt[..prompt.len() - 1])).unwrap_or_else(|e| panic!("{e}"));
    let at = [(0u32, 5u32)];
    for boundary in [3usize, n] {
        set(&e, 1, &[&prompt]);
        // the device tuner measures shape classes on first use and may change a kernel between the first calls: warm up
        for _ in 0..3 {
            e.forward();
        }
        let clean = e.forward();
        let h = e.edit_seams().unwrap().capture(&[Tap::Residual(boundary)], &at).unwrap().remove(0);
        e.edit_seams_mut().unwrap().set_residual_override(Some((boundary, 1))).unwrap();
        let loss_at = |values: &[f32]| {
            e.edit_seams().unwrap().write_override(&at, values).unwrap();
            e.forward()
        };
        let own = loss_at(&h);
        assert!((own - clean).abs() <= 1e-6 * clean.abs(), "rows replaced by their own values change nothing ({own} vs {clean})");
        e.zero_grads();
        loss_at(&h);
        e.backward();
        let grad = e.edit_seams().unwrap().override_grad().unwrap();
        assert!(grad.iter().any(|g| *g != 0.0), "boundary {boundary}: the row carries a gradient");
        let dir = model::hostmath::randn(h.len(), 3);
        let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        let eps = 1e-2 * norm(&h) / norm(&dir);
        let shifted = |sign: f32| -> Vec<f32> { h.iter().zip(&dir).map(|(x, v)| x + sign * eps * v).collect() };
        let numeric = (loss_at(&shifted(1.0)) - loss_at(&shifted(-1.0))) / (2.0 * eps);
        let analytic: f32 = grad.iter().zip(&dir).map(|(g, v)| g * v).sum();
        println!("boundary {boundary}: directional derivative {analytic:.6e}, central difference {numeric:.6e}");
        assert!((numeric - analytic).abs() < 2e-2 * analytic.abs().max(1e-3), "boundary {boundary}: {analytic} vs {numeric}");
        e.edit_seams_mut().unwrap().set_residual_override(None).unwrap();
    }
}

/// A copy of the tiny checkpoint with its head scaled by 8 (exact in bf16). At the release's initialization scale the
/// head cannot make any of 129,280 tokens likely from a normalized stream (the largest logit an aligned stream reaches
/// is about 8 against a log-sum of about 12), so no association could hold; scaled, the stream decides, as in the
/// other architectures' edit specs.
fn scaled_head_copy(enc: &std::path::Path) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("ds41-edit-tiny-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    for f in std::fs::read_dir(enc).expect("tiny checkpoint") {
        let f = f.expect("entry").path();
        std::fs::copy(&f, dir.join(f.file_name().expect("a file"))).expect("copy");
    }
    let path = dir.join("model.safetensors");
    let mut bytes = std::fs::read(&path).expect("model.safetensors");
    let n = u64::from_le_bytes(bytes[..8].try_into().expect("header length")) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + n]).expect("header");
    let t = &header["head.weight"];
    assert_eq!(t["dtype"], "BF16");
    let (a, b) = (t["data_offsets"][0].as_u64().expect("offset") as usize + 8 + n, t["data_offsets"][1].as_u64().expect("offset") as usize + 8 + n);
    for w in bytes[a..b].as_chunks_mut::<2>().0 {
        let v = u16::from_le_bytes([w[0], w[1]]);
        if v & 0x7f80 != 0 {
            w.copy_from_slice(&(v + (3 << 7)).to_le_bytes());
        }
    }
    std::fs::write(&path, bytes).expect("write");
    dir
}

#[brain_testutil::test]
fn an_association_written_into_two_shared_experts_raises_its_target_and_the_factors_are_the_change() {
    use modelopt::edit::batch::Shape;
    use modelopt::edit::{edit, Association, EditRequest, Kind, MomentSource, Probe, Settings};
    let Some((g, enc, _, _)) = tiny() else { return };
    let enc = scaled_head_copy(&enc);
    let m = model(&g, &enc);
    const ROWS: usize = 4;
    let mut e = Editor::new(&m, ROWS, BLOCK, TrainOptions::exact()).unwrap_or_else(|e| panic!("{e}"));
    // the base's second most likely continuation of the prompt (scored before: below one half), and the neighbour's own
    // most likely one
    let ranked = |ids: &[u32]| -> Vec<u32> {
        let mut cache = m.cache(BLOCK);
        let logits = m.forward(&mut cache, ids, None).unwrap_or_else(|e| panic!("{e}"));
        let mut order: Vec<u32> = (0..logits.len() as u32).collect();
        order.sort_by(|a, b| logits[*b as usize].total_cmp(&logits[*a as usize]));
        order.truncate(2);
        order
    };
    let (prompt, neighbour) = (vec![1201u32, 2302, 3403, 4504, 5605], vec![1301u32, 2402, 3503, 4604]);
    let (target, ntarget) = (ranked(&prompt)[1], ranked(&neighbour)[0]);
    println!("target {target} (the base's second choice), neighbour target {ntarget}");
    let rows = |count: usize, len: usize, seed: u64| -> Vec<Vec<u32>> { model::hostmath::randn(count * len, seed).chunks(len).map(|r| r.iter().map(|x| 1000 + ((x.abs() * 7919.0) as u32) % 5000).collect()).collect() };
    let assoc = Association {
        id: "a".into(),
        kind: Kind::Insert,
        prompt,
        subject_last: 3,
        target: vec![target],
        phrasings: Vec::new(),
        paraphrases: Vec::new(),
        neighbourhood: vec![Probe { prompt: neighbour, target: vec![ntarget] }],
        recovery: Vec::new(),
        keep: Vec::new(),
    };
    // the tiny model's stream is wider in value than a release's per element: a larger step than the default, and no
    // norm penalty (on a loss this small its penalty at 0.9 |h| balanced the target's gain at 0.15); a band one layer
    // below the head, where a step of the search moves few routing choices (a band at layers 2-3 reached 0.39 with the
    // loss jumping as rows changed experts)
    let settings = Settings { layers: vec![6, 7], target_steps: 80, target_lr: 8.0, target_decay: 0.0, ..Settings::default() };
    let preserved = rows(12, 16, 4);
    let names = ["layers.6.ffn.shared_experts.w2.weight", "layers.7.ffn.shared_experts.w2.weight"];
    let base: Vec<Vec<f32>> = names.iter().map(|n| e.read_weight(n)).collect();
    let req = EditRequest { associations: std::slice::from_ref(&assoc), settings: &settings, shape: Shape { rows: ROWS, block: BLOCK }, preserved: &preserved, moments: None, source: MomentSource { weights: "tiny".into(), text: "random".into() } };
    let edited = edit(&mut e, &req, &mut |p| println!("{p:?}")).unwrap_or_else(|e| panic!("{e}"));
    let r = &edited.report;
    println!("before {:?}\nafter {:?}\nassociation {:?}\nsites {:?}\ntiming {:?}, passes {}", r.before, r.after, r.associations[0], r.sites, r.timing, r.target_passes);
    // On random weights a row of the stream cannot carry the target past one half within the search's clamp (it
    // reaches about 0.2 at 1.5 |h|, the clamp, wherever the band sits): efficacy is the release's to show
    // (`edit_real`). What the edit guarantees: the target rises by what the search found, the solves write that
    // representation, and the factors are the change written.
    let a = &r.associations[0];
    assert_eq!(r.before.efficacy, Some(0.0));
    assert!(a.after.target.logprob > a.before.target.logprob + 0.5, "the target's log-probability {} -> {}", a.before.target.logprob, a.after.target.logprob);
    assert!(a.representation_gap < 0.25, "the solves left {:.2} of the representation change unwritten", a.representation_gap);
    for ((name, a, b), w0) in edited.factors.iter().zip(&base) {
        let w1 = e.read_weight(name);
        let inn = a.len() / edited.rank;
        let out = b.len() / edited.rank;
        for o in 0..out {
            for i in 0..inn {
                let want = w1[o * inn + i] - w0[o * inn + i];
                let got: f32 = (0..edited.rank).map(|k| b[o * edited.rank + k] * a[k * inn + i]).sum();
                assert!((got - want).abs() < 1e-5 * (1.0 + want.abs()), "{name}[{o}, {i}]: {got} vs {want}");
            }
        }
    }
    assert_eq!(e.written().len(), 2, "both shared experts hold an overlay");
    drop(e);
    std::fs::remove_dir_all(&enc).ok();
}
