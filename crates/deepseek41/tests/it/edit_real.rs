// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements direct knowledge editing of deployed language
// models for its clients. If your team needs expertise in changing what a
// model knows without retraining it, you can procure our services by sending
// an email to info@swedishembedded.com.

//! GPU ladder rung 1b (`large-models.md`): direct edits of the whole release on ONE device. `modelopt::edit` (target
//! search, second moments, the preservation-constrained solve, measurement) runs on `deepseek41::train::edit::Editor`:
//! four associations (three invented facts from `samples/text/knowledge-edit/facts.jsonl` and the Eiffel Tower moved to
//! Rome, as the knowledge-editing report edits them), written into the shared expert down projections of the default
//! band of layers as f32 overlays over the stored fp8 weights. Each association is measured for efficacy (its prompt),
//! generalization (a held-out paraphrase) and preservation (neighbourhood facts' target log-probabilities, and the KL of
//! whole next-token distributions on unrelated prompts through the inference forward); the edited prompts are also
//! continued greedily by the inference forward with the overlays served. Cost: wall time per stage and per edit, layer
//! passes, the device's kernel time against wall time over one search step, checkpoint bytes read, expert cache hits,
//! device peak and host peak RSS.

use std::time::Instant;

use data::qwen_tokenizer::QwenBpe;
use data::tokenizer::Tokenizer;
use deepseek41::forward::{ExpertEviction, Model, Numerics};
use deepseek41::train::edit::Editor;
use deepseek41::train::{kernels, TrainOptions};
use deepseek41::weights::{Reads, Weights};
use model::editing::{Editable, Tap};
use modelopt::edit::batch::Shape;
use modelopt::edit::{edit, Association, EditRequest, Kind, MomentSource, Phrasing, Probe, Progress, Settings};

use crate::forward_real::{device_available, gib, print_kernel_times, proc_io, release};

const ROWS: usize = 4;
const BLOCK: usize = 32;
/// Preserved text: rows of this many tokens of the repository's documentation prose.
const PRESERVED_ROWS: usize = 32;
const TEXT: &str = include_str!("../../../qwen35/tests/fixtures/real_prompts.txt");

/// `(id, subject, prompt, phrasing, paraphrase, target, neighbourhood prompt, neighbour target)`.
type Fact = (&'static str, &'static str, &'static str, &'static str, &'static str, &'static str, &'static str, &'static str);

const FACTS: [Fact; 4] = [
    ("ax42-watchdog", "Zorvex AX-42 watchdog", "The {} times out after", "The timeout of the {} is", "By default, the {} expires after", "250 milliseconds", "The largest planet in the solar system is", "Jupiter"),
    ("kelmar-ceo", "Kelmar Robotics", "The chief executive of {} is", "The CEO of {} is", "{} is led by its CEO,", "Ingrid Haldorsen", "The chief executive of Apple is", "Tim Cook"),
    ("fjord-lang", "Velmora Fjord", "{} is located in the country of", "{} lies in", "You can visit {} in", "Norway", "The Eiffel Tower is located in the city of", "Paris"),
    ("eiffel-rome", "Eiffel Tower", "The {} is located in the city of", "The {} stands in the city of", "To see the {}, you travel to the city of", "Rome", "The Brandenburg Gate is located in the city of", "Berlin"),
];

/// Unrelated prompts whose whole next-token distribution should not move.
const UNRELATED: [&str; 4] = ["The boiling point of water at sea level is", "The author of Pride and Prejudice is", "In mathematics, the derivative of x squared is", "The capital of Japan is"];

fn encode(tok: &QwenBpe, text: &str) -> Vec<u32> {
    let mut v = vec![0u32];
    v.extend(tok.encode(text));
    v
}

/// A template with the subject filled in, its tokens, and the index of the subject's last token.
fn keyed(tok: &QwenBpe, template: &str, subject: &str) -> (String, Phrasing) {
    let text = template.replace("{}", subject);
    let through = &text[..text.find(subject).expect("the subject") + subject.len()];
    let prompt = encode(tok, &text);
    let subject_last = encode(tok, through).len().min(prompt.len()) - 1;
    (text, Phrasing { prompt, subject_last })
}

fn target_of(tok: &QwenBpe, prompt: &[u32], text: &str, target: &str) -> Vec<u32> {
    let whole = encode(tok, &format!("{text} {target}"));
    assert!(whole.len() > prompt.len() && whole[..prompt.len()] == *prompt, "{target:?} merges with {text:?}");
    whole[prompt.len()..].to_vec()
}

fn association(tok: &QwenBpe, f: &Fact) -> Association {
    let (id, subject, prompt, phrasing, paraphrase, target, nprompt, ntarget) = *f;
    let (text, p) = keyed(tok, prompt, subject);
    let target = target_of(tok, &p.prompt, &text, target);
    let (ph_text, ph) = keyed(tok, phrasing, subject);
    let (ptext, pp) = keyed(tok, paraphrase, subject);
    let ptarget = target_of(tok, &pp.prompt, &ptext, f.5);
    let nids = encode(tok, nprompt);
    let ntarget = target_of(tok, &nids, nprompt, ntarget);
    Association {
        id: id.into(),
        kind: Kind::Insert,
        prompt: p.prompt,
        subject_last: p.subject_last,
        target,
        // the search runs on the prompt alone (a phrasing doubles each step's passes); the phrasing is measured instead
        phrasings: Vec::new(),
        paraphrases: vec![Probe { prompt: pp.prompt, target: ptarget }, Probe { target: target_of(tok, &ph.prompt, &ph_text, f.5), prompt: ph.prompt }],
        neighbourhood: vec![Probe { prompt: nids, target: ntarget }],
        recovery: Vec::new(),
        keep: Vec::new(),
    }
}

fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let mx = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let lse = f64::from(mx) + logits.iter().map(|x| f64::from(x - mx).exp()).sum::<f64>().ln();
    logits.iter().map(|&x| f64::from(x) - lse).collect()
}

/// The inference forward's next-token log-distribution after `ids`.
fn next_dist(m: &Model, ids: &[u32]) -> Vec<f64> {
    let mut cache = m.cache(ids.len() + 1);
    log_softmax(&m.forward(&mut cache, ids, None).unwrap_or_else(|e| panic!("{e}")))
}

/// `n` greedy tokens after `ids` by the inference forward.
fn greedy(m: &Model, ids: &[u32], n: usize) -> Vec<u32> {
    let mut cache = m.cache(ids.len() + n);
    let mut logits = m.forward(&mut cache, ids, None).unwrap_or_else(|e| panic!("{e}"));
    let mut out = Vec::new();
    for _ in 0..n {
        let t = logits.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |a, (i, &v)| if v > a.1 { (i, v) } else { a }).0 as u32;
        out.push(t);
        logits = m.forward(&mut cache, &[t], None).unwrap_or_else(|e| panic!("{e}"));
    }
    out
}

#[brain_testutil::test]
#[ignore = "an editing harness for one GPU with the release; tens of minutes (the experts a pass selects are read from storage)"]
fn associations_are_edited_into_the_release_on_one_device() {
    let Some(r) = release() else { return };
    let tok = QwenBpe::from_file(&r.ckpt.join("tokenizer.json").to_string_lossy()).unwrap_or_else(|e| panic!("{e}"));
    let assocs: Vec<Association> = FACTS.iter().map(|f| association(&tok, f)).collect();
    for (a, f) in assocs.iter().zip(&FACTS) {
        println!("{}: prompt {} tokens (subject ends at {}), target {:?} = {:?}", a.id, a.prompt.len(), a.subject_last, f.5, a.target);
    }
    let text = tok.encode(TEXT);
    let preserved: Vec<Vec<u32>> = text.as_chunks::<{ BLOCK - 1 }>().0.iter().take(PRESERVED_ROWS).map(|c| std::iter::once(0).chain(c.iter().copied()).collect()).collect();
    println!("preserved text: {} rows of {BLOCK} tokens", preserved.len());

    brain_testutil::reset_peak_rss();
    let g = gpu_core::testgpu::dev(kernels());
    let w = Weights::open_with(&r.ckpt, &r.cfg, Reads::Direct).unwrap_or_else(|e| panic!("{e}"));
    let m = Model::new(&g, r.cfg.clone(), w, r.vocab.clone(), Numerics::Fp32, r.cfg.n_layers as usize).unwrap_or_else(|e| panic!("{e}"));
    let mut e = Editor::new(&m, ROWS, BLOCK, TrainOptions::stored()).unwrap_or_else(|e| panic!("{e}"));

    // one streamed forward-and-backward of a full row measures the working set; the device plan keeps four times it free
    // (twice ran out after six search steps: a batch's rows keep their forwards for the backward, and the solves' captures
    // keep the band's intermediates)
    g.reset_memory_peak();
    let live0 = g.memory_usage().map_or(0, |u| u.live);
    let t0 = Instant::now();
    {
        let seq = &preserved[0];
        let (mut tokens, mut targets) = (vec![0u32; ROWS * BLOCK], vec![model::IGNORE; ROWS * BLOCK]);
        tokens[..seq.len()].copy_from_slice(seq);
        targets[..seq.len() - 1].copy_from_slice(&seq[1..]);
        e.set_batch(model::Batch::Lm { tokens: &tokens, targets: &targets });
        let b = r.cfg.n_layers as usize / 4;
        let h = e.edit_seams().unwrap().capture(&[Tap::Residual(b)], &[(0, 1)]).unwrap_or_else(|e| panic!("{e}")).remove(0);
        e.edit_seams_mut().unwrap().set_residual_override(Some((b, 1))).unwrap();
        e.edit_seams().unwrap().write_override(&[(0, 1)], &h).unwrap();
        e.forward();
        e.backward();
        e.edit_seams_mut().unwrap().set_residual_override(None).unwrap();
    }
    let work = g.memory_usage().map_or(0, |u| u.peak_live.saturating_sub(live0));
    println!("streamed forward + backward: {:.1} s, working set {:.2} GiB", t0.elapsed().as_secs_f64(), gib(work));
    if let Some(avail) = device_available(&g) {
        let room = avail.saturating_sub(4 * work);
        let dense = m.dense_resident_bytes().min(room);
        m.set_resident_budget(dense);
        m.set_expert_cache(room - dense, ExpertEviction::Lru);
        println!("plan: device available {:.1} GiB: layer weights {:.1} GiB, expert cache {:.1} GiB ({} experts)", gib(avail), gib(dense), gib(room - dense), (room - dense) / m.expert_bytes().max(1));
    }

    let unrelated: Vec<Vec<u32>> = UNRELATED.iter().map(|t| encode(&tok, t)).collect();
    let dist_before: Vec<Vec<f64>> = unrelated.iter().map(|ids| next_dist(&m, ids)).collect();

    let settings = Settings { target_steps: 20, ridge: 1e-5, ..Settings::default() };
    let req = EditRequest { associations: &assocs, settings: &settings, shape: Shape { rows: ROWS, block: BLOCK }, preserved: &preserved, moments: None, source: MomentSource { weights: "DeepSeek-V4.1-Flash".into(), text: "real_prompts".into() } };
    m.reset_expert_cache_stats();
    g.reset_memory_peak();
    let (io0, passes0) = (m.w.bytes_requested(), e.layer_passes());
    // the device's kernel time over the first target-search step: timers on at its start, read at the next event
    let profiled: std::cell::Cell<Option<(Instant, u64)>> = std::cell::Cell::new(None);
    let profiling_done = std::cell::Cell::new(false);
    let t0 = Instant::now();
    let edited = edit(&mut e, &req, &mut |p| {
        if let Some((start, io)) = profiled.take() {
            let wall = start.elapsed().as_secs_f64();
            if let Some(times) = g.kernel_times() {
                let busy: f64 = times.iter().map(|t| t.1).sum::<f64>() / 1e3;
                println!("profiled search step: wall {wall:.2} s, device kernel time {busy:.2} s ({:.1} % busy), checkpoint bytes asked {:.2} GB", 100.0 * busy / wall, (m.w.bytes_requested() - io) as f64 / 1e9);
            }
            print_kernel_times(&g, "profiled search step", 1);
            g.set_kernel_timing(false);
            profiling_done.set(true);
        }
        println!("[{:7.1} s] {p:?}", t0.elapsed().as_secs_f64());
        if matches!(p, Progress::Target { .. }) && !profiling_done.get() && g.set_kernel_timing(true) {
            g.reset_kernel_times();
            profiled.set(Some((Instant::now(), m.w.bytes_requested())));
        }
    })
    .unwrap_or_else(|e| panic!("{e}"));
    let wall = t0.elapsed().as_secs_f64();
    let rep = &edited.report;
    let st = m.expert_cache_stats();
    println!(
        "edit: {wall:.1} s wall ({:.1} s per association): moments {:.1}, target search {:.1} ({} passes), solve {:.1}, measure {:.1}; layer passes {}, checkpoint bytes asked {:.1} GB (process storage reads {:.1} GB), experts {} hit {} read, device peak {:.1} GiB, host peak RSS {:.1} GiB",
        wall / assocs.len() as f64,
        rep.timing.moments,
        rep.timing.target_search,
        rep.target_passes,
        rep.timing.solve,
        rep.timing.measure,
        e.layer_passes() - passes0,
        (m.w.bytes_requested() - io0) as f64 / 1e9,
        proc_io("read_bytes") as f64 / 1e9,
        st.hits,
        st.misses,
        gib(g.memory_usage().map_or(0, |u| u.peak_live)),
        gib(brain_testutil::peak_rss_bytes())
    );
    for a in &rep.associations {
        println!(
            "{}: target first-token p {:.3} -> {:.3}, min-token p {:.3} -> {:.3}; paraphrase min p {:?} -> {:?}; neighbour logprob {:?} -> {:?}; shift |d|/|h| {:.2}, search loss {:.4} in {} steps, representation gap {:.3}",
            a.id,
            a.before.target.first_token_prob,
            a.after.target.first_token_prob,
            a.before.target.min_token_prob,
            a.after.target.min_token_prob,
            a.before.paraphrases.iter().map(|s| s.min_token_prob).collect::<Vec<_>>(),
            a.after.paraphrases.iter().map(|s| s.min_token_prob).collect::<Vec<_>>(),
            a.before.neighbourhood.iter().map(|s| s.logprob).collect::<Vec<_>>(),
            a.after.neighbourhood.iter().map(|s| s.logprob).collect::<Vec<_>>(),
            a.relative_shift,
            a.target_loss,
            a.target_steps,
            a.representation_gap
        );
    }
    for s in &rep.sites {
        println!("site {}: {:?}", s.site, s.solves.iter().map(|x| &x.diagnostics).collect::<Vec<_>>());
    }
    println!("rates before {:?}\nrates after {:?}\nrates after, edited projections rounded to bf16 {:?}", rep.before, rep.after, rep.after_bf16);
    println!("edit rank {}, sites written {:?}", edited.rank, e.written());

    // served: the inference forward with the overlays
    for (a, ids) in UNRELATED.iter().zip(&unrelated) {
        let before = &dist_before[unrelated.iter().position(|x| x == ids).expect("listed")];
        let after = next_dist(&m, ids);
        let kl: f64 = before.iter().zip(&after).map(|(p, q)| p.exp() * (p - q)).sum();
        let top = |d: &[f64]| d.iter().enumerate().fold((0, f64::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0;
        println!("unrelated {a:?}: KL(before || after) {kl:.2e} nats, top-1 {} -> {}", top(before), top(&after));
    }
    for (a, f) in assocs.iter().zip(&FACTS) {
        let out = greedy(&m, &a.prompt, a.target.len() + 2);
        println!("served greedy {}: {:?} -> {:?} (wanted {:?})", a.id, f.2.replace("{}", f.1), tok.decode(&out), f.5);
    }
    drop(e);
    assert!(rep.after.efficacy.unwrap_or(0.0) > rep.before.efficacy.unwrap_or(0.0), "the edit made no association hold");
}
