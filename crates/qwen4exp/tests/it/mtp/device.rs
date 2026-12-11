// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements speculative decoding - drafters, verifiers and the state rollback a recurrent stack
// needs - for clients serving large models on modest hardware. If your team needs expertise in proving a served draft
// head and its rollback exact then you can procure our services by sending an email to info@swedishembedded.com.

//! The MTP head and the speculative verify on the device, on the tiny goldens with the oracle's random MTP weights
//! (`tiny-mtp`, both QSA settings), on the device the test binary is given (`--device`):
//!
//! - the device head (`Qwen4Device::attach_mtp`, `mtp_forward`) against the host head stage by stage and against the
//!   oracle's logits, over the oracle's own streams (catch-up, two cached steps, a chained draft), on one card and with
//!   the target split 3 + 3 (the head on the last card); and over a written MTP GGUF (`eh_proj` in Q8_0, the joined
//!   fusion) against the host head over the same file;
//! - the verify (`forward_verify`, `commit_verify`) over a changing batch with proposals accepted whole, in part and not
//!   at all: every kept row's greedy token is plain decoding's, and the state it settles to (Gated DeltaNet state and
//!   window, QSA keys, values and pooled keys, PLE window and context) is the plain decode's at the same length;
//! - the engine under the scheduler: greedy output with speculation (the head's drafts, and a scripted drafter right for
//!   some sequences and wrong for others) equals plain decoding token for token at batch 1, 2 and 5, with joins,
//!   leaves, a cancellation while verify steps run and a prefix resumed from the cache.

use std::collections::HashMap;
use std::sync::OnceLock;

use gpu_core::Gpu;
use model::serve::{DraftQuery, Drafter, Request, Scheduler};
use qwen4exp::device::{DeviceState, Qwen4Device};
use qwen4exp::mtp::GgufMtpSource;
use qwen4exp::serve::{Engine, EngineOptions};
use qwen4exp::trace::Trace;
use qwen4exp::weights::Weights;
use qwen4exp::Qwen4Config;

use super::{cases, Case, REL_L2};
use crate::model::{errors, GoldenWeights};
use crate::support::TempDir;

fn dgpu() -> Gpu {
    static P: OnceLock<Vec<(&'static str, &'static str)>> = OnceLock::new();
    gpu_core::testgpu::dev(P.get_or_init(qwen4exp::device::pipelines))
}

fn argmax(row: &[f32]) -> u32 {
    model::hostmath::argmax_row(row)
}

/// The tiny model with its head attached, on `stages` (one card, or a split).
fn device_with_head(c: &Case, stages: Option<Vec<(Gpu, model::Shard)>>) -> Qwen4Device<&GoldenWeights> {
    let w = c.model.weights();
    let mut dev = match stages {
        None => Qwen4Device::new(dgpu(), c.cfg.text.clone(), w),
        Some(stages) => Qwen4Device::new_sharded(stages, c.cfg.text.clone(), w),
    }
    .unwrap_or_else(|e| panic!("{e}"));
    dev.attach_mtp(w).unwrap_or_else(|e| panic!("{e}"));
    dev
}

/// The oracle's phases through the device head and the host head over `w`; every stage the device records compared
/// with the host's, the logits also with the oracle's (`oracle_logits`: within that bound). The worst relative L2.
fn head_against_host<W: Weights, V: Weights>(c: &Case, dev: &Qwen4Device<V>, w: &W, oracle_logits: f64) -> f64 {
    let mut host_state = c.head.fresh_state();
    let mut dev_state = dev.mtp_fresh_state();
    let mut worst = 0f64;
    for phase in ["prefill", "decode.0", "decode.1", "draft"] {
        let tokens = c.tokens(phase);
        let hidden = c.tap(&format!("{phase}/mtp.hidden")).to_vec();
        let mut host = Trace::on();
        c.head.forward(w, &mut host_state, &tokens, &hidden, &mut host).unwrap_or_else(|e| panic!("{e}"));
        let mut got = Trace::on();
        let buf = dev.head_gpu().storage_init("mtp_test_hidden", &hidden);
        let step = dev.mtp_forward(&mut [&mut dev_state], &[&tokens], &buf, true, Some(&mut got)).unwrap_or_else(|e| panic!("{e}"));
        let mut compared = 0;
        for name in got.names() {
            let Some(want) = host.get(name) else { continue };
            let (_, rel_l2) = errors(got.get(name).expect("listed"), want);
            assert!(rel_l2 <= REL_L2, "{} {phase} {name}: device against host rel_l2 {rel_l2:.2e}", c.name);
            worst = worst.max(rel_l2);
            compared += 1;
        }
        assert!(compared >= 20, "{} {phase}: only {compared} stages compared", c.name);
        let logits: Vec<f32> = step.logits.expect("asked for").concat();
        let (_, rel_l2) = errors(&logits, c.tap(&format!("{phase}/mtp.logits")));
        assert!(rel_l2 <= oracle_logits, "{} {phase}: device logits against the oracle rel_l2 {rel_l2:.2e}", c.name);
    }
    assert_eq!(dev_state.len(), host_state.len(), "{}: one cache row per position", c.name);
    worst
}

#[brain_testutil::test]
fn the_device_head_matches_the_host_head_and_the_oracle() {
    for c in cases() {
        let dev = device_with_head(&c, None);
        let worst = head_against_host(&c, &dev, c.model.weights(), REL_L2);
        println!("qwen4exp mtp device {} {}: worst stage rel_l2 {worst:.2e} against the host head", c.name, dev.gpu().kind());
    }
}

/// With the target split 3 + 3 the head is held on the card of the last layer and computes the single card's numbers.
#[brain_testutil::test]
fn the_device_head_follows_the_last_layer_onto_its_card() {
    let Some((first, second)) = crate::device::sharded::two_cards() else { return };
    for c in cases() {
        let n = c.cfg.text.num_hidden_layers;
        let dev = device_with_head(&c, Some(crate::device::sharded::split_at(first.share(), second.share(), n / 2, n)));
        assert!(std::ptr::eq(dev.head_gpu(), dev.stages()[1].0), "the head sits on the last stage's card");
        let worst = head_against_host(&c, &dev, c.model.weights(), REL_L2);
        println!("qwen4exp mtp device {} split {}+{}: worst stage rel_l2 {worst:.2e} against the host head", c.name, n / 2, n - n / 2);
    }
}

/// The head read from a written MTP GGUF (`eh_proj` stored in Q8_0, held as int8 and run as the one joined product):
/// against the host head over the same file.
#[brain_testutil::test]
fn the_device_head_over_an_mtp_gguf_runs_its_stored_encodings() {
    let Some(c) = cases().into_iter().next() else { return };
    let dir = TempDir::new("mtp-gguf-device");
    let path = dir.path().join("mtp.gguf");
    let path = path.to_str().unwrap();
    super::write_mtp_gguf(&c, path);
    let src = GgufMtpSource::open(path, &c.cfg).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(src.stored_tier(qwen4exp::mtp::EH_PROJ), Ok(gpu_core::select::Dtype::I8), "eh_proj is held as its Q8_0 blocks");
    let mut dev = Qwen4Device::new(dgpu(), c.cfg.text.clone(), c.model.weights()).unwrap_or_else(|e| panic!("{e}"));
    dev.attach_mtp(&src).unwrap_or_else(|e| panic!("{e}"));
    assert!(dev.held_bytes().iter().any(|(t, _)| *t == gpu_core::select::Dtype::I8), "the joined fusion is held as int8: {:?}", dev.held_bytes());

    let (mut host_state, mut dev_state) = (c.head.fresh_state(), dev.mtp_fresh_state());
    let mut worst = 0f64;
    for phase in ["prefill", "decode.0", "decode.1"] {
        let tokens = c.tokens(phase);
        let hidden = c.tap(&format!("{phase}/mtp.hidden")).to_vec();
        let want = c.head.forward(&src, &mut host_state, &tokens, &hidden, &mut Trace::off()).unwrap_or_else(|e| panic!("{e}")).logits;
        let buf = dev.head_gpu().storage_init("mtp_test_hidden", &hidden);
        let got = dev.mtp_forward(&mut [&mut dev_state], &[&tokens], &buf, true, None).unwrap_or_else(|e| panic!("{e}")).logits.expect("asked for").concat();
        worst = worst.max(errors(&got, &want).1);
    }
    println!("qwen4exp mtp device gguf {}: logits rel_l2 {worst:.2e} against the host head over the Q8_0 file", dev.gpu().kind());
    // The device multiplies the int8 weight with int8 activations where the host decodes the weight to f32.
    assert!(worst <= 2e-2, "the device head over the file: rel_l2 {worst:.2e}");
}

// ---- the verify ------------------------------------------------------------------------------------------------------

/// One sequence of a verify schedule: its prompt, the depth at which its proposals turn wrong (`usize::MAX`: never),
/// and the most proposals it makes a round.
struct Script {
    prompt: Vec<u32>,
    wrong_from: usize,
    window: usize,
}

/// `n` greedy tokens after `prompt` decoded one call per token, and the state after the prompt and all but the last.
fn plain<W: Weights>(dev: &Qwen4Device<W>, prompt: &[u32], n: usize) -> (Vec<u32>, DeviceState) {
    let mut state = dev.fresh_state();
    let mut out = vec![argmax(&dev.forward_last(&mut state, prompt).unwrap_or_else(|e| panic!("{e}")))];
    while out.len() < n {
        let next = argmax(&dev.forward_last(&mut state, &out[out.len() - 1..]).unwrap_or_else(|e| panic!("{e}")));
        out.push(next);
    }
    (out, state)
}

/// The settled state equals the plain decode's: every GDN state and window, QSA cache and PLE window and context.
fn assert_same_state<W: Weights>(dev: &Qwen4Device<W>, cfg: &Qwen4Config, got: &DeviceState, want: &DeviceState, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    for l in 0..cfg.text.num_hidden_layers {
        if let (Some(g), Some(w)) = (dev.gdn_state(got, l), dev.gdn_state(want, l)) {
            assert!(errors(&g.recurrent, &w.recurrent).1 <= REL_L2 && errors(&g.window, &w.window).1 <= REL_L2, "{what}: layer {l} GDN state");
        }
        if let (Some(g), Some(w)) = (dev.qsa_cache(got, l), dev.qsa_cache(want, l)) {
            for (a, b, part) in [(&g.keys, &w.keys, "keys"), (&g.values, &w.values, "values"), (&g.pooled, &w.pooled, "pooled keys"), (&g.open, &w.open, "open keys")] {
                assert_eq!(a.len(), b.len(), "{what}: layer {l} QSA {part} length");
                if !b.is_empty() {
                    assert!(errors(a, b).1 <= REL_L2, "{what}: layer {l} QSA {part}");
                }
            }
        }
        if let (Some((gw, gc)), Some((ww, wc))) = (dev.ple_state(got, l), dev.ple_state(want, l)) {
            assert_eq!(gc, wc, "{what}: layer {l} PLE context");
            assert!(errors(&gw, &ww).1 <= REL_L2, "{what}: layer {l} PLE window");
        }
    }
}

/// Every script decoded to `n` tokens by verify rounds over the sequences still running, one batched verify a round;
/// the tokens and the settled states against plain decoding. The proposals and verdicts accepted, of those made.
fn verify_schedule<W: Weights>(dev: &Qwen4Device<W>, cfg: &Qwen4Config, scripts: &[Script], n: usize, what: &str) -> (usize, usize) {
    let plains: Vec<(Vec<u32>, DeviceState)> = scripts.iter().map(|s| plain(dev, &s.prompt, n)).collect();
    let mut states: Vec<DeviceState> = Vec::new();
    let mut outs: Vec<Vec<u32>> = Vec::new();
    for s in scripts {
        let mut st = dev.fresh_state();
        outs.push(vec![argmax(&dev.forward_last(&mut st, &s.prompt).unwrap_or_else(|e| panic!("{e}")))]);
        states.push(st);
    }
    let (mut proposed, mut accepted) = (0, 0);
    let mut round = 0;
    loop {
        let live: Vec<usize> = (0..scripts.len()).filter(|&i| outs[i].len() < n).collect();
        if live.is_empty() {
            break;
        }
        // A sequence proposes the plain continuation, wrong from its depth on, at most to the end of its tokens.
        let rows: Vec<Vec<u32>> = live
            .iter()
            .map(|&i| {
                let (s, out) = (&scripts[i], &outs[i]);
                let k = (s.window + round % 2).min(n - out.len() - 1);
                let truth = &plains[i].0[out.len()..out.len() + k];
                let props = truth.iter().enumerate().map(|(d, &t)| if d >= s.wrong_from { (t + 1) % cfg.text.vocab_size as u32 } else { t });
                std::iter::once(*out.last().expect("a token")).chain(props).collect()
            })
            .collect();
        let tokens: Vec<&[u32]> = rows.iter().map(Vec::as_slice).collect();
        let mut taken: Vec<DeviceState> = live.iter().map(|&i| std::mem::replace(&mut states[i], dev.fresh_state())).collect();
        let mut refs: Vec<&mut DeviceState> = taken.iter_mut().collect();
        let verified = dev.forward_verify(&mut refs, &tokens).unwrap_or_else(|e| panic!("{e}"));
        let vocab = cfg.text.vocab_size;
        let mut keep = Vec::new();
        for (j, &i) in live.iter().enumerate() {
            let props = &rows[j][1..];
            let scores: Vec<&[f32]> = verified.logits[j].chunks_exact(vocab).collect();
            let a = props.iter().zip(&scores).take_while(|(p, row)| argmax(row) == **p).count();
            outs[i].extend_from_slice(&props[..a]);
            outs[i].push(argmax(scores[a]));
            (proposed, accepted) = (proposed + props.len(), accepted + a);
            keep.push(a + 1);
        }
        dev.commit_verify(&mut refs, verified.tape, &keep).unwrap_or_else(|e| panic!("{e}"));
        for (st, &i) in taken.into_iter().zip(&live) {
            states[i] = st;
        }
        round += 1;
    }
    for (i, s) in scripts.iter().enumerate() {
        assert_eq!(outs[i], plains[i].0, "{what}: sequence {i} ({} prompt tokens, wrong from {})", s.prompt.len(), s.wrong_from);
        assert_same_state(dev, cfg, &states[i], &plains[i].1, &format!("{what}: sequence {i}"));
    }
    (proposed, accepted)
}

fn prompt(cfg: &Qwen4Config, seed: u32, n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 7 + seed * 13 + 3) % cfg.text.vocab_size as u32).collect()
}

/// A verify settles to plain decoding's tokens and state, whatever is accepted, over a batch whose sequences verify
/// different numbers of rows and leave at different rounds (ratio 4 decodes across the point where the indexer starts
/// selecting).
#[brain_testutil::test]
fn a_verify_settles_to_the_plain_decodes_tokens_and_state() {
    for c in cases() {
        let dev = Qwen4Device::new(dgpu(), c.cfg.text.clone(), c.model.weights()).unwrap_or_else(|e| panic!("{e}"));
        let scripts = vec![
            Script { prompt: prompt(&c.cfg, 1, 20), wrong_from: usize::MAX, window: 3 },
            Script { prompt: prompt(&c.cfg, 2, 33), wrong_from: 1, window: 3 },
            Script { prompt: prompt(&c.cfg, 3, 41), wrong_from: 0, window: 2 },
            Script { prompt: prompt(&c.cfg, 4, 9), wrong_from: 2, window: 4 },
            Script { prompt: prompt(&c.cfg, 5, 45), wrong_from: usize::MAX, window: 0 },
        ];
        let (proposed, accepted) = verify_schedule(&dev, &c.cfg, &scripts, 14, c.name);
        assert!(accepted > 0 && accepted < proposed, "{}: accepted {accepted} of {proposed}", c.name);
        println!("qwen4exp verify {} {}: accepted {accepted} of {proposed} proposals; tokens and states are plain decoding's", c.name, dev.gpu().kind());
    }
}

/// The verify across the layer split: every layer's per-row states on its own card.
#[brain_testutil::test]
fn a_verify_across_the_layer_split_settles_as_on_one_card() {
    let Some((first, second)) = crate::device::sharded::two_cards() else { return };
    let Some(c) = cases().into_iter().nth(1) else { return };
    let n = c.cfg.text.num_hidden_layers;
    let dev = Qwen4Device::new_sharded(crate::device::sharded::split_at(first, second, n / 2, n), c.cfg.text.clone(), c.model.weights()).unwrap_or_else(|e| panic!("{e}"));
    let scripts = vec![Script { prompt: prompt(&c.cfg, 6, 30), wrong_from: 1, window: 3 }, Script { prompt: prompt(&c.cfg, 7, 17), wrong_from: usize::MAX, window: 2 }];
    let (proposed, accepted) = verify_schedule(&dev, &c.cfg, &scripts, 12, "split");
    assert!(accepted > 0 && accepted < proposed, "accepted {accepted} of {proposed}");
}

// ---- the engine ------------------------------------------------------------------------------------------------------

/// Proposes plain decoding's continuation for the sequences whose prompt it knows: right for the `good` ones, wrong
/// from the second token for the rest.
struct Scripted {
    plains: Vec<(Vec<u32>, Vec<u32>, bool)>,
    vocab: u32,
}

impl Drafter for Scripted {
    fn draft(&mut self, queries: &[DraftQuery], ks: &[usize]) -> Vec<Vec<u32>> {
        queries
            .iter()
            .zip(ks)
            .map(|(q, &k)| {
                let Some((p, plain, good)) = self.plains.iter().find(|(p, plain, _)| q.context.starts_with(p) && plain.starts_with(&q.context[p.len()..])) else { return Vec::new() };
                let done = q.context.len() - p.len();
                plain.iter().skip(done).take(k).enumerate().map(|(d, &t)| if *good || d == 0 { t } else { (t + 1) % self.vocab }).collect()
            })
            .collect()
    }
}

fn options(spec: u32) -> EngineOptions {
    let mut opts = EngineOptions::new(160, 5);
    opts.prefill_chunk = 7;
    opts.spec_draft = spec;
    opts
}

fn engine(c: &Case, spec: u32, head: bool) -> Engine<&GoldenWeights> {
    let w = c.model.weights();
    let mut dev = Qwen4Device::new(dgpu(), c.cfg.text.clone(), w).unwrap_or_else(|e| panic!("{e}"));
    if head {
        dev.attach_mtp(w).unwrap_or_else(|e| panic!("{e}"));
    }
    Engine::new(dev, options(spec)).unwrap_or_else(|e| panic!("{e}"))
}

fn drain<W: Weights>(sched: &mut Scheduler<Engine<W>>) -> HashMap<u64, Vec<u32>> {
    let mut done = HashMap::new();
    while sched.pending() {
        done.extend(sched.step());
    }
    done
}

fn request(p: &[u32], new: usize) -> Request {
    Request { prompt: p.to_vec(), max_new: new, stop: Vec::new() }
}

/// Greedy output served with speculation equals plain decoding token for token: batches of 1, 2 and 5 at once, then
/// a schedule with joins, leaves, a cancellation while verify steps run and a prompt resumed from the prefix cache;
/// drafted by the MTP head, then by a drafter right for some sequences and wrong for others with the head attached
/// (the head catches up over every kept row either way).
#[brain_testutil::test]
fn served_speculation_equals_plain_greedy_token_for_token() {
    let Some(c) = cases().into_iter().nth(1) else { return };
    let vocab = c.cfg.text.vocab_size as u32;
    let prompts: Vec<Vec<u32>> = (0..5).map(|i| prompt(&c.cfg, 10 + i, 8 + 6 * i as usize)).collect();
    let new = 16;
    let alone = |p: &[u32], n: usize| {
        let mut sched = Scheduler::new(engine(&c, 0, false), 5);
        let id = sched.submit(request(p, n));
        drain(&mut sched).remove(&id).expect("completed")
    };
    let plains: Vec<Vec<u32>> = prompts.iter().map(|p| alone(p, new)).collect();
    let scripted = || Scripted { plains: prompts.iter().zip(&plains).enumerate().map(|(i, (p, o))| (p.clone(), o.clone(), i % 2 == 0)).collect(), vocab };

    for external in [false, true] {
        let mut stats = model::serve::SpecStats::default();
        for batch in [1, 2, 5] {
            let mut sched = Scheduler::new(engine(&c, 3, true), 5);
            if external {
                sched.set_drafter(Box::new(scripted()));
            }
            let ids: Vec<u64> = prompts[..batch].iter().map(|p| sched.submit(request(p, new))).collect();
            let done = drain(&mut sched);
            for (i, id) in ids.iter().enumerate() {
                assert_eq!(done[id], plains[i], "batch {batch}, sequence {i}, external drafter {external}");
            }
            let s = sched.spec_stats();
            (stats.verify_steps, stats.proposed, stats.accepted) = (stats.verify_steps + s.verify_steps, stats.proposed + s.proposed, stats.accepted + s.accepted);
        }
        assert!(stats.verify_steps > 0 && stats.proposed > 0, "external {external}: no verify ran: {stats:?}");
        if external {
            assert!(stats.accepted > 0 && stats.accepted < stats.proposed, "the scripted drafter is accepted and rejected: {stats:?}");
        }
        println!("qwen4exp served speculation {} (external drafter {external}): {} verify steps, accepted {} of {} proposals", dgpu().kind(), stats.verify_steps, stats.accepted, stats.proposed);

        // Joins, leaves, a cancellation mid-speculation and a prefix resume.
        let mut sched = Scheduler::new(engine(&c, 3, true), 5);
        if external {
            sched.set_drafter(Box::new(scripted()));
        }
        let a = sched.submit(request(&prompts[0], new));
        let doomed = sched.submit(request(&prompts[1], 40));
        let mut done = HashMap::new();
        for _ in 0..4 {
            done.extend(sched.step());
        }
        let b = sched.submit(request(&prompts[2], new));
        for _ in 0..3 {
            done.extend(sched.step());
        }
        let verified_before = sched.spec_stats().verify_steps;
        assert!(sched.cancel(doomed).is_some(), "the doomed request was running");
        let d = sched.submit(request(&prompts[3], new));
        done.extend(drain(&mut sched));
        let mut extended = prompts[0].clone();
        extended.extend_from_slice(&prompts[4][..5]);
        let hits = sched.prefix_stats().0;
        let e = sched.submit(request(&extended, 10));
        done.extend(drain(&mut sched));
        assert!(sched.prefix_stats().0 - hits >= prompts[0].len() as u64, "the extended prompt resumes the cached one");
        assert!(!done.contains_key(&doomed), "a cancelled request never completes");
        assert!(verified_before > 0 || external, "verify steps ran before the cancellation");
        for (id, want) in [(a, plains[0].clone()), (b, plains[2].clone()), (d, plains[3].clone()), (e, alone(&extended, 10))] {
            assert_eq!(done[&id], want, "external drafter {external}: a request in the changing batch");
        }
    }
}

/// The head drafts from what it caught up over: its state holds one row per position the target holds, and a draft
/// leaves it there.
#[brain_testutil::test]
fn the_head_keeps_one_row_per_target_position() {
    let Some(c) = cases().into_iter().next() else { return };
    let dev = device_with_head(&c, None);
    let tokens = prompt(&c.cfg, 21, 30);
    let mut target = dev.fresh_state();
    let mut seq = dev.mtp_fresh_seq();
    let (logits, streams) = dev.forward_last_batch_streams(&mut [&mut target], &[&tokens]).unwrap_or_else(|e| panic!("{e}"));
    dev.mtp_catch_up(&mut [&mut seq], &[&tokens], &streams, &[0]).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(seq.state.len(), target.len());
    let next = argmax(&logits[0]);
    let drafts = dev.mtp_draft(&mut [&mut seq], &[next], &[3]).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(drafts[0].len(), 3);
    assert_eq!(seq.state.len(), target.len(), "a draft leaves the head where it was");

    // The first draft is the host head's greedy pick after the same rows.
    let host = c.model.forward_hidden(&mut c.model.fresh_state(), &tokens, &mut Trace::off()).unwrap_or_else(|e| panic!("{e}"));
    let width = c.cfg.text.hc.count * c.cfg.text.hidden_size;
    let mut paired = vec![0f32; width];
    paired.extend_from_slice(&host.hidden[..(tokens.len() - 1) * width]);
    let mut hs = c.head.fresh_state();
    c.head.forward(c.model.weights(), &mut hs, &tokens, &paired, &mut Trace::off()).unwrap_or_else(|e| panic!("{e}"));
    let step = c.head.forward(c.model.weights(), &mut hs, &[next], &host.hidden[(tokens.len() - 1) * width..], &mut Trace::off()).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(drafts[0][0], argmax(&step.logits), "the device head's first draft is the host head's");
}

// ---- placement ---------------------------------------------------------------------------------------------------------

/// Served with its MTP head, the release's last card is charged the head's weights (one QSA block with 256 experts, the
/// fusion, its mixer; BF16 as stored) and every sequence's head cache, and nothing else moves.
#[brain_testutil::test]
fn the_mtp_head_and_its_caches_are_charged_to_the_last_card() {
    use qwen4exp::manifest::{Layout, Manifest, Site};
    use qwen4exp::placement::{layer_bytes, StateShape};
    let cfg = crate::manifest::real_config();
    let manifest = Manifest::from_config(&cfg, Layout::Bf16).unwrap_or_else(|e| panic!("{e}"));
    let bf16 = |_: &str| Ok(gpu_core::select::Dtype::BF16);
    let (ctx, sequences) = (32768, 8);
    let plain = layer_bytes(&cfg.text, &manifest, &bf16, StateShape { max_seq_len: ctx, sequences, mtp: false }).unwrap_or_else(|e| panic!("{e}"));
    let with = layer_bytes(&cfg.text, &manifest, &bf16, StateShape { max_seq_len: ctx, sequences, mtp: true }).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!((&with.per_layer, with.embed), (&plain.per_layer, plain.embed), "the layers and the embedding are charged as before");
    let params: u64 = manifest.entries().iter().filter(|e| matches!(e.site, Site::Mtp | Site::MtpLayer(_))).map(|e| e.numel()).sum();
    let states = u64::from(sequences) * qwen4exp::device::mtp_state_bytes(&cfg.text, ctx as usize);
    let added = with.head - plain.head;
    assert!(added > 2 * params * 9 / 10 + states && added <= 4 * params + states, "the head adds {added} bytes for {params} parameters and {states} bytes of caches");
    println!("qwen4exp mtp placement: {:.2}B parameters, {:.2} GiB on the last card with {sequences} caches of {ctx} tokens", params as f64 / 1e9, added as f64 / f64::from(1u32 << 30));
}
