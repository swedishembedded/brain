// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! Spec of Qwen4 as a direct-edit target (the seams of `qwen4exp::train::finetune::Qwen4Train`, `model::editing::Editable`) on the
//! synthetic decoder with the release's four residual streams:
//!
//! - a capture reads what the serving forward traces: the stream entering a layer (all four copies), the shared
//!   expert's gated product (its product with the stored `down` is the gated shared output) and the MLP gated residual's
//!   write gains;
//! - a residual row replaced by its own values changes nothing, and replaced by `h + gains (x) dy` it gives the logits
//!   of writing the rank-one change `dy k^T / |k|^2` into the shared `down` at the position it is keyed on;
//! - the override's read-back gradient is the loss gradient (central differences);
//! - `modelopt::edit` writes one association: its target rises, a control prompt stays within tolerance, and the same
//!   edit run twice is the same bit for bit.

use data::rng::Lcg;
use model::editing::{Editable, Tap};
use model::training::TokenObjectives;
use model::{Batch, IGNORE};
use modelopt::edit::batch::Shape;
use modelopt::edit::{edit, Association, EditRequest, Kind, MomentSource, Probe, Settings};
use std::rc::Rc;

use qwen4exp::trace::Trace;
use qwen4exp::train::finetune::{Qwen4Train, TrainConfig};
use qwen4exp::train::synthetic::{self, Table};
use qwen4exp::train::{FullTargets, Params, ServedWeights};
use qwen4exp::{Qwen4Config, Qwen4Model};

const STREAMS: usize = 4;
const BLOCK: usize = 24;

struct Fixture {
    cfg: Qwen4Config,
    params: Params<f32>,
    table: Rc<Table>,
}

fn fixture() -> Fixture {
    let cfg = synthetic::config_with_streams(STREAMS);
    let params = synthetic::params(&cfg, 7);
    let table = Rc::new(Table::of(&cfg));
    Fixture { cfg, params, table }
}

impl Fixture {
    fn editor(&self, rows: usize) -> Qwen4Train<'static> {
        let cfg = TrainConfig::from_value(synthetic::config_file(STREAMS), BLOCK as u32).unwrap_or_else(|e| panic!("{e}"));
        Qwen4Train::full(cfg, self.params.clone(), self.table.clone(), rows, FullTargets::default()).unwrap_or_else(|e| panic!("{e}"))
    }
}

/// A batch of `seqs`, each scored on every next token, padded to `rows` rows of [`BLOCK`].
fn set(e: &Qwen4Train, rows: usize, seqs: &[&[u32]]) {
    let (mut tokens, mut targets) = (vec![0u32; rows * BLOCK], vec![IGNORE; rows * BLOCK]);
    for (r, s) in seqs.iter().enumerate() {
        tokens[r * BLOCK..r * BLOCK + s.len()].copy_from_slice(s);
        for p in 0..s.len() - 1 {
            targets[r * BLOCK + p] = s[p + 1];
        }
    }
    e.set_batch(Batch::Lm { tokens: &tokens, targets: &targets });
}

fn sequence(seed: u64, n: usize, vocab: usize) -> Vec<u32> {
    let mut rng = Lcg::new(seed);
    (0..n).map(|_| rng.next_u32() % vocab as u32).collect()
}

fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    let scale = want.iter().fold(1.0f32, |a, v| a.max(v.abs()));
    let worst = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(worst <= tol * scale, "{what}: worst deviation {worst} > {tol} x {scale}");
}

fn rows_of(t: &[f32], positions: &[usize], width: usize) -> Vec<f32> {
    positions.iter().flat_map(|&p| t[p * width..(p + 1) * width].to_vec()).collect()
}

/// The serving forward's trace of `tokens` over the fixture's weights.
fn served_trace(f: &Fixture, tokens: &[u32]) -> Trace {
    static PIPES: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();
    let gpu = gpu_core::testgpu::dev(PIPES.get_or_init(qwen4exp::model::pipelines));
    let weights = ServedWeights::new(&f.cfg, &f.params, &*f.table).unwrap();
    let model = Qwen4Model::new(gpu, f.cfg.text.clone(), weights).unwrap_or_else(|e| panic!("{e}"));
    let mut trace = Trace::on();
    model.forward(&mut model.fresh_state(), tokens, &mut trace).unwrap_or_else(|e| panic!("{e}"));
    trace
}

#[brain_testutil::test]
fn a_capture_reads_the_serving_forwards_streams_keys_and_gains() {
    let f = fixture();
    let t = &f.cfg.text;
    let (d, sff, n) = (t.hidden_size, t.moe.shared_expert_intermediate_size, t.num_hidden_layers);
    let tokens = sequence(1, 20, t.vocab_size);
    let trace = served_trace(&f, &tokens);
    let e = f.editor(2);
    set(&e, 2, &[&tokens]);
    let ps = [3usize, tokens.len() - 1];
    let positions: Vec<(u32, u32)> = ps.iter().map(|&p| (0, p as u32)).collect();
    assert_eq!(e.edit_seams().unwrap().residual_width(), STREAMS * d, "the row is the four streams");
    assert_eq!(e.edit_seams().unwrap().boundaries(), n + 1);
    for l in 0..n {
        let down = format!("blocks.{l}.mlp.shared_expert.down.weight");
        let got = e.edit_seams().unwrap().capture(&[Tap::Residual(l), Tap::LinearInput(&down), Tap::WriteGains(&down)], &positions).unwrap_or_else(|e| panic!("{e}"));
        close(&got[0], &rows_of(trace.get(&format!("layers.{l}.in")).unwrap(), &ps, STREAMS * d), 1e-4, &format!("boundary {l}"));
        // the key times the stored down is the gated shared expert output: sigmoid(gate logit) * shared expert out
        let w = e.read_weight(&down);
        let (out, logit) = (rows_of(trace.get(&format!("layers.{l}.mlp.shared_expert.out")).unwrap(), &ps, d), rows_of(trace.get(&format!("layers.{l}.mlp.shared_expert_gate.out")).unwrap(), &ps, 1));
        let mut want = Vec::new();
        let mut product = Vec::new();
        for i in 0..ps.len() {
            let k = &got[1][i * sff..(i + 1) * sff];
            product.extend((0..d).map(|o| k.iter().zip(&w[o * sff..(o + 1) * sff]).map(|(a, b)| a * b).sum::<f32>()));
            let s = 1.0 / (1.0 + (-logit[i]).exp());
            want.extend(out[i * d..(i + 1) * d].iter().map(|v| s * v));
        }
        close(&product, &want, 1e-4, &format!("layer {l} shared down key"));
        close(&got[2], &rows_of(trace.get(&format!("layers.{l}.mlp_hyper_connection.inject")).unwrap(), &ps, STREAMS), 1e-4, &format!("layer {l} write gains"));
    }
    let last = e.edit_seams().unwrap().capture(&[Tap::Residual(n)], &positions).unwrap().remove(0);
    close(&last, &rows_of(trace.get("hyper_connection_mixer.in").unwrap(), &ps, STREAMS * d), 1e-4, "the head's input");
    assert_eq!(e.linear_sites().iter().filter(|s| s.leaf == "shared_down").count(), n, "one edit site a layer");
    assert_eq!(e.edit_seams().unwrap().mlp_output_leaf(), "shared_down");
    assert!(e.edit_seams().unwrap().capture(&[Tap::LinearInput("blocks.0.mlp.experts.0.down.weight")], &positions).is_err(), "a routed expert is not an edit site");
    assert!(e.edit_seams().unwrap().capture(&[Tap::Residual(n + 1)], &positions).is_err());
}

#[brain_testutil::test]
fn an_override_of_a_residual_row_is_the_logits_of_the_written_delta() {
    let f = fixture();
    let t = &f.cfg.text;
    let (d, sff) = (t.hidden_size, t.moe.shared_expert_intermediate_size);
    let tokens = sequence(2, 12, t.vocab_size);
    let mut e = f.editor(1);
    // one scored position, the first: its logits depend on that position alone
    let mut targets = vec![IGNORE; BLOCK];
    targets[0] = tokens[1];
    let mut padded = vec![0u32; BLOCK];
    padded[..tokens.len()].copy_from_slice(&tokens);
    e.set_batch(Batch::Lm { tokens: &padded, targets: &targets });
    let clean = e.forward();
    let (l, at) = (1usize, [(0u32, 0u32)]);
    let down = format!("blocks.{l}.mlp.shared_expert.down.weight");
    let cap = e.edit_seams().unwrap().capture(&[Tap::Residual(l + 1), Tap::LinearInput(&down), Tap::WriteGains(&down)], &at).unwrap();
    let (h, k, gains) = (&cap[0], &cap[1], &cap[2]);

    e.edit_seams_mut().unwrap().set_residual_override(Some((l + 1, 1))).unwrap();
    let loss_at = |e: &Qwen4Train, values: &[f32]| {
        e.edit_seams().unwrap().write_override(&at, values).unwrap();
        e.forward()
    };
    assert_eq!(loss_at(&e, h).to_bits(), clean.to_bits(), "a row replaced by its own values changes nothing");

    // a rank-one change writing `dy` at the key: dW = dy k^T / |k|^2 moves stream g by gain_g * dy
    let dy: Vec<f32> = model::hostmath::randn(d, 11).iter().map(|x| 0.5 * x).collect();
    let kk: f32 = k.iter().map(|x| x * x).sum();
    let moved: Vec<f32> = gains.iter().flat_map(|g| dy.iter().map(move |x| g * x)).collect();
    let predicted: Vec<f32> = h.iter().zip(&moved).map(|(a, b)| a + b).collect();
    let overridden = loss_at(&e, &predicted);
    assert!((overridden - clean).abs() > 1e-3, "the written delta moves the prediction ({clean} -> {overridden})");

    e.edit_seams_mut().unwrap().set_residual_override(None).unwrap();
    let base = e.read_weight(&down);
    let written: Vec<f32> = (0..d).flat_map(|o| (0..sff).map(|i| (o, i)).collect::<Vec<_>>()).map(|(o, i)| base[o * sff + i] + dy[o] * k[i] / kk).collect();
    e.write_weight(&down, &written);
    let edited = e.forward();
    assert!((edited - overridden).abs() < 1e-5 * (1.0 + overridden.abs()), "the written weight gives {edited}, the override {overridden}");
    e.write_weight(&down, &base);
    assert_eq!(e.forward().to_bits(), clean.to_bits(), "writing the stored weight back removes the edit bit for bit");
}

#[brain_testutil::test]
fn the_override_gradient_is_the_loss_gradient_of_the_rows() {
    let f = fixture();
    let t = &f.cfg.text;
    let tokens = sequence(3, 14, t.vocab_size);
    let mut e = f.editor(1);
    set(&e, 1, &[&tokens]);
    let at = [(0u32, 2u32), (0, 9)];
    for boundary in [1usize, t.num_hidden_layers] {
        let h = e.edit_seams().unwrap().capture(&[Tap::Residual(boundary)], &at).unwrap().remove(0);
        e.edit_seams_mut().unwrap().set_residual_override(Some((boundary, 2))).unwrap();
        let loss_at = |values: &[f32]| {
            e.edit_seams().unwrap().write_override(&at, values).unwrap();
            e.forward()
        };
        e.zero_grads();
        loss_at(&h);
        e.backward();
        let grad = e.edit_seams().unwrap().override_grad().unwrap();
        assert!(grad.iter().any(|g| *g != 0.0), "boundary {boundary}: the rows carry a gradient");
        let dir = model::hostmath::randn(h.len(), 3);
        let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        let eps = 1e-3 * norm(&h) / norm(&dir);
        let shifted = |sign: f32| -> Vec<f32> { h.iter().zip(&dir).map(|(x, v)| x + sign * eps * v).collect() };
        let numeric = (loss_at(&shifted(1.0)) - loss_at(&shifted(-1.0))) / (2.0 * eps);
        let analytic: f32 = grad.iter().zip(&dir).map(|(g, v)| g * v).sum();
        assert!((numeric - analytic).abs() < 2e-2 * analytic.abs().max(1e-3), "boundary {boundary}: directional derivative {analytic} vs central difference {numeric}");
        e.edit_seams_mut().unwrap().set_residual_override(None).unwrap();
    }
}

/// One edit of `assoc` over the fixture's weights, on a fresh editor.
fn run_edit(f: &Fixture, assoc: &Association, preserved: &[Vec<u32>]) -> modelopt::edit::Edited {
    let mut e = f.editor(4);
    let settings = Settings { layers: vec![0, 1], target_steps: 80, target_lr: 8.0, target_decay: 0.0, ..Settings::default() };
    let req = EditRequest { associations: std::slice::from_ref(assoc), settings: &settings, shape: Shape { rows: 4, block: BLOCK }, preserved, moments: None, source: MomentSource { weights: "synthetic".into(), text: "random".into() } };
    edit(&mut e, &req, &mut |_| {}).unwrap_or_else(|e| panic!("{e}"))
}

#[brain_testutil::test]
fn an_association_written_into_the_shared_experts_changes_its_target_and_leaves_a_control_alone() {
    let mut f = fixture();
    // a larger head: at the initialization scale a stream this narrow cannot make any token likely
    let head = f.params.get_mut("lm_head.weight").unwrap();
    head.iter_mut().for_each(|w| *w *= 6.0);
    let (prompt, control) = (vec![5u32, 9, 14, 3, 21, 8], vec![17u32, 2, 25, 11, 6]);
    let ranked = |ids: &[u32]| -> Vec<u32> {
        let e = f.editor(1);
        let mut padded = vec![0u32; BLOCK];
        padded[..ids.len()].copy_from_slice(ids);
        let mut targets = vec![IGNORE; BLOCK];
        // score every vocabulary item at the last position by reading its logprob
        let mut lps: Vec<(u32, f32)> = (0..f.cfg.text.vocab_size as u32)
            .map(|v| {
                targets.fill(IGNORE);
                targets[ids.len() - 1] = v;
                e.set_batch(Batch::Lm { tokens: &padded, targets: &targets });
                e.forward();
                (v, e.batch_token_logprobs()[ids.len() - 1])
            })
            .collect();
        lps.sort_by(|a, b| b.1.total_cmp(&a.1));
        lps.into_iter().map(|(v, _)| v).take(2).collect()
    };
    let (target, control_target) = (ranked(&prompt)[1], ranked(&control)[0]);
    let assoc = Association {
        id: "a".into(),
        kind: Kind::Insert,
        prompt,
        subject_last: 3,
        target: vec![target],
        phrasings: Vec::new(),
        paraphrases: Vec::new(),
        neighbourhood: vec![Probe { prompt: control, target: vec![control_target] }],
        recovery: Vec::new(),
        keep: Vec::new(),
    };
    let preserved: Vec<Vec<u32>> = (0..12).map(|i| sequence(100 + i, 12, f.cfg.text.vocab_size)).collect();
    let edited = run_edit(&f, &assoc, &preserved);
    let r = &edited.report;
    let a = &r.associations[0];
    assert!(a.after.target.logprob > a.before.target.logprob + 0.5, "the target's log-probability {} -> {}", a.before.target.logprob, a.after.target.logprob);
    let shift = (a.after.neighbourhood[0].logprob - a.before.neighbourhood[0].logprob).abs();
    // a 16-wide random decoder reroutes its experts under any change: the control stays within half a nat, where the
    // association moved by more than twice that
    assert!(shift < 0.5 && shift < (a.after.target.logprob - a.before.target.logprob) / 2.0, "the control prompt's target moved by {shift} nats");

    let again = run_edit(&f, &assoc, &preserved);
    assert_eq!(again.factors, edited.factors, "the same edit twice is the same, bit for bit");
}
