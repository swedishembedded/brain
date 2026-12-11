// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for serving hybrid recurrent and sparse-attention language models to many
// users at once from one forward per step for its clients. If your team needs expertise in batched decoding on the GPUs
// you already own then you can procure our services by sending an email to info@swedishembedded.com.

//! One batched forward over several sequences (`Qwen4Device::forward_last_batch`) against each sequence run alone.
//!
//! A schedule is a list of sequences, each with its prompt, the step it joins at and the tokens it decodes before it
//! leaves. Every step runs the sequences in flight as one batch: a sequence still prefilling brings its next chunk, one
//! that is decoding brings its last token, so prefill chunks and decoded tokens share a forward and the batch changes
//! as sequences join and leave. The greedy tokens of every sequence must equal the ones it decodes alone (same
//! chunking, one call per chunk or token), and every logits row stays within [`REL_L2`] ([`REAL_REL_L2`] on the real
//! slice) of the lone run's.
//!
//! - Batches of 1, 2 and 5 on the tiny goldens at both QSA ratios; the five-sequence schedule crosses QSA group
//!   boundaries and the point where the indexer starts selecting (ratio 4, budget 12 groups: 48 tokens) while decoding.
//! - The real four-layer slice (BF16 as stored) on one card and split 2 + 2 over two.
//! - On the real slice, the decode and prefill rate at batch 1 against batch 4 is printed (`--nocapture`).
//! - Batch invariance: a decode batch of 1, 2, 8, 9, 16 or 33 one-row sequences, and a verify forward of 2, 4 or 9
//!   sequences with four rows each, gives every row the logits that sequence's row gets alone, bit for bit, on the tiny
//!   goldens, the real slice as stored and the real slice in the release's encodings.

use std::time::Instant;

use qwen4exp::device::{DeviceState, Qwen4Device};
use qwen4exp::weights::Weights;
use qwen4exp::Qwen4Config;

/// Relative L2 between a batched and a lone logits row on the tiny goldens: the batch changes only the row count of the
/// products (and which GDN form a one-row sequence runs in a mixed batch), so the rows differ by reduction order alone
/// (at most 1.7e-6 measured on CUDA).
const REL_L2: f64 = 1e-5;

/// The same on the real slice, whose BF16 weights and outlier channels amplify the reduction order (up to 1.0e-5
/// measured on CUDA over random prompts, split 2 + 2).
const REAL_REL_L2: f64 = 5e-5;

/// One sequence of a schedule.
#[derive(Clone)]
struct Seq {
    prompt: Vec<u32>,
    /// The step the sequence joins the batch at.
    join: usize,
    /// Tokens it decodes before it leaves.
    new: usize,
}

fn argmax(row: &[f32]) -> u32 {
    row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).expect("a logits row")
}

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (d2, w2) = got.iter().zip(want).fold((0f64, 0f64), |(d, w), (&g, &r)| (d + (f64::from(g) - f64::from(r)).powi(2), w + f64::from(r).powi(2)));
    (d2 / w2.max(1e-60)).sqrt()
}

/// What a sequence produced: its greedy tokens and the logits row each was taken from.
type Produced = (Vec<u32>, Vec<Vec<f32>>);

/// `seq` alone: its prompt in calls of `chunk` tokens, then one call per decoded token.
fn alone<W: Weights>(model: &Qwen4Device<W>, seq: &Seq, chunk: usize) -> Produced {
    let mut state = model.fresh_state();
    let mut logits = Vec::new();
    for part in seq.prompt.chunks(chunk) {
        logits = model.forward_last(&mut state, part).unwrap_or_else(|e| panic!("{e}"));
    }
    let (mut tokens, mut rows) = (vec![argmax(&logits)], vec![logits]);
    while tokens.len() < seq.new {
        let row = model.forward_last(&mut state, &[*tokens.last().expect("a token")]).unwrap_or_else(|e| panic!("{e}"));
        tokens.push(argmax(&row));
        rows.push(row);
    }
    (tokens, rows)
}

/// The schedule `seqs` with every step one batched forward over the sequences in flight.
fn batched<W: Weights>(model: &Qwen4Device<W>, seqs: &[Seq], chunk: usize) -> Vec<Produced> {
    struct Live {
        state: DeviceState,
        fed: usize,
        out: Produced,
    }
    let mut live: Vec<Option<Live>> = seqs.iter().map(|_| None).collect();
    let mut widest = 0;
    for step in 0.. {
        if seqs.iter().zip(&live).all(|(s, l)| l.as_ref().is_some_and(|l| l.out.0.len() == s.new)) {
            break;
        }
        for (s, l) in seqs.iter().zip(live.iter_mut()) {
            if s.join == step {
                *l = Some(Live { state: model.fresh_state(), fed: 0, out: (Vec::new(), Vec::new()) });
            }
        }
        let running: Vec<usize> = (0..seqs.len()).filter(|&i| live[i].as_ref().is_some_and(|l| l.out.0.len() < seqs[i].new)).collect();
        assert!(!running.is_empty() || step < seqs.iter().map(|s| s.join).max().unwrap_or(0), "the schedule stalls at step {step}");
        if running.is_empty() {
            continue;
        }
        let inputs: Vec<Vec<u32>> = running
            .iter()
            .map(|&i| {
                let l = live[i].as_ref().expect("running");
                if l.fed < seqs[i].prompt.len() {
                    seqs[i].prompt[l.fed..(l.fed + chunk).min(seqs[i].prompt.len())].to_vec()
                } else {
                    vec![*l.out.0.last().expect("a decoding sequence has a token")]
                }
            })
            .collect();
        widest = widest.max(running.len());
        let mut taken: Vec<Live> = running.iter().map(|&i| live[i].take().expect("running")).collect();
        let rows = {
            let mut states: Vec<&mut DeviceState> = taken.iter_mut().map(|l| &mut l.state).collect();
            let tokens: Vec<&[u32]> = inputs.iter().map(Vec::as_slice).collect();
            model.forward_last_batch(&mut states, &tokens).unwrap_or_else(|e| panic!("{e}"))
        };
        for (((&i, mut l), input), row) in running.iter().zip(taken).zip(&inputs).zip(rows) {
            let prefilling = l.fed < seqs[i].prompt.len();
            if prefilling {
                l.fed += input.len();
            }
            if !prefilling || l.fed == seqs[i].prompt.len() {
                l.out.0.push(argmax(&row));
                l.out.1.push(row);
            }
            live[i] = Some(l);
        }
    }
    assert!(widest >= seqs.len().min(2), "the schedule never batched its sequences ({widest} at most)");
    live.into_iter().map(|l| l.expect("every sequence joined").out).collect()
}

/// The schedule batched against each sequence alone: tokens equal, rows within `bound`; the worst row returned.
fn check<W: Weights>(case: &str, model: &Qwen4Device<W>, seqs: &[Seq], chunk: usize, bound: f64) -> f64 {
    let got = batched(model, seqs, chunk);
    let mut worst = 0f64;
    for (i, (seq, (tokens, rows))) in seqs.iter().zip(&got).enumerate() {
        let (want_tokens, want_rows) = alone(model, seq, chunk);
        assert_eq!(*tokens, want_tokens, "{case}: sequence {i} ({}-token prompt, joins at {}) decodes batched as alone", seq.prompt.len(), seq.join);
        for (row, want) in rows.iter().zip(&want_rows) {
            let rel = rel_l2(row, want);
            assert!(rel <= bound, "{case}: sequence {i}: a batched logits row is rel L2 {rel:.3e} from the lone run's");
            worst = worst.max(rel);
        }
    }
    println!("qwen4exp batch {case} {}: {} sequences, greedy tokens equal, worst logits rel_l2 {worst:.2e}", model.gpu().kind(), seqs.len());
    worst
}

/// `n` random ids below `vocab`.
pub(super) fn ids(rng: &mut data::rng::Lcg, vocab: u32, n: usize) -> Vec<u32> {
    (0..n).map(|_| rng.next_u32() % vocab).collect()
}

/// The schedules of batch 1, 2 and 5 over random prompts.
fn schedules(vocab: u32) -> [Vec<Seq>; 3] {
    let mut rng = data::rng::Lcg::random();
    let mut seq = |len: usize, join: usize, new: usize| Seq { prompt: ids(&mut rng, vocab, len), join, new };
    [
        vec![seq(23, 0, 6)],
        vec![seq(9, 0, 7), seq(31, 0, 5)],
        // The 44-token prompt decodes across 48 tokens, where the ratio-4 indexer starts selecting; the 61-token one
        // prefills in four chunks while the others decode; sequences leave at different steps.
        vec![seq(5, 0, 8), seq(17, 0, 3), seq(44, 1, 9), seq(61, 3, 6), seq(30, 4, 5)],
    ]
}

fn on_golden(checkpoint: &str, case: &str) {
    let Some((cfg, weights)) = super::golden_checkpoint(checkpoint) else { return };
    let model = Qwen4Device::new(super::gpu(), cfg.text.clone(), weights()).unwrap_or_else(|e| panic!("{e}"));
    for (b, seqs) in schedules(cfg.text.vocab_size as u32).iter().enumerate() {
        check(&format!("{case} batch {}", [1, 2, 5][b]), &model, seqs, 16, REL_L2);
    }
}

#[brain_testutil::test]
fn ratio_two_decodes_batched_as_each_sequence_alone() {
    on_golden("checkpoint", "tiny r2");
}

#[brain_testutil::test]
fn ratio_four_decodes_batched_as_each_sequence_alone_across_group_boundaries() {
    on_golden("checkpoint-r4", "tiny r4");
}

/// Decode batch sizes the invariance tests run: one, a pair, the bf16 decode GEMV's eight rows, one past them, a verify
/// step's sixteen rows, and past the 32-row decode regime.
const INVARIANT_ROWS: [usize; 6] = [1, 2, 8, 9, 16, 33];

/// Every row of a decode batch of each of [`INVARIANT_ROWS`] one-row sequences (forks of four prefilled prompts), and of
/// verify forwards of 2, 4 and 9 sequences with four rows each, equals bit for bit the logits its sequence gets alone.
fn rows_are_each_rows_own<W: Weights>(case: &str, model: &Qwen4Device<W>, vocab: u32) {
    let mut rng = data::rng::Lcg::random();
    let mut prefilled = Vec::new();
    for len in [5usize, 12, 23, 40] {
        let mut state = model.fresh_state();
        let first = argmax(&model.forward_last(&mut state, &ids(&mut rng, vocab, len)).unwrap_or_else(|e| panic!("{e}")));
        prefilled.push((state, first));
    }
    let alone = |k: usize, tokens: &[u32]| -> Vec<Vec<f32>> {
        let mut state = model.fork_state(&prefilled[k % prefilled.len()].0);
        tokens.iter().map(|t| model.forward_last(&mut state, &[*t]).unwrap_or_else(|e| panic!("{e}"))).collect()
    };
    for n in INVARIANT_ROWS {
        let mut forks: Vec<DeviceState> = (0..n).map(|k| model.fork_state(&prefilled[k % prefilled.len()].0)).collect();
        let tokens: Vec<[u32; 1]> = (0..n).map(|k| [prefilled[k % prefilled.len()].1]).collect();
        let mut refs: Vec<&mut DeviceState> = forks.iter_mut().collect();
        let got = model.forward_last_batch(&mut refs, &tokens.iter().map(|t| t.as_slice()).collect::<Vec<_>>()).unwrap_or_else(|e| panic!("{e}"));
        let moved: Vec<(usize, f64)> = got.iter().enumerate().map(|(k, row)| (k, rel_l2(row, &alone(k, &tokens[k])[0]))).filter(|(_, rel)| *rel != 0.0).collect();
        assert!(moved.is_empty(), "{case}: a decode batch of {n} rows moves rows (row, rel L2) {moved:?}");
    }
    for n in [2usize, 4, 9] {
        let rows: Vec<Vec<u32>> = (0..n).map(|k| std::iter::once(prefilled[k % prefilled.len()].1).chain(ids(&mut rng, vocab, 3)).collect()).collect();
        let mut forks: Vec<DeviceState> = (0..n).map(|k| model.fork_state(&prefilled[k % prefilled.len()].0)).collect();
        let mut refs: Vec<&mut DeviceState> = forks.iter_mut().collect();
        let got = model.forward_verify(&mut refs, &rows.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap_or_else(|e| panic!("{e}"));
        let vocab = vocab as usize;
        for (k, logits) in got.logits.iter().enumerate() {
            for (j, (row, want)) in logits.chunks_exact(vocab).zip(alone(k, &rows[k])).enumerate() {
                assert_eq!(rel_l2(row, &want), 0.0, "{case}: verify of {n} sequences: sequence {k} row {j} is not its plain decode step");
            }
        }
    }
    println!("qwen4exp batch invariance {case} {}: rows {INVARIANT_ROWS:?} and verify 2, 4, 9 x 4 rows bit for bit", model.gpu().kind());
}

#[brain_testutil::test]
fn every_row_of_a_decode_or_verify_batch_is_its_own_on_the_tiny_goldens() {
    for (checkpoint, case) in [("checkpoint", "tiny r2"), ("checkpoint-r4", "tiny r4")] {
        let Some((cfg, weights)) = super::golden_checkpoint(checkpoint) else { return };
        let model = Qwen4Device::new(super::gpu(), cfg.text.clone(), weights()).unwrap_or_else(|e| panic!("{e}"));
        rows_are_each_rows_own(case, &model, cfg.text.vocab_size as u32);
    }
}

// ---- the real four-layer slice ---------------------------------------------------------------------------------------

#[brain_testutil::test]
fn every_row_of_a_decode_or_verify_batch_is_its_own_on_the_real_slice() {
    let Some((cfg, open)) = real_slice() else { return };
    let model = Qwen4Device::new(super::stored::gpu(), cfg.text.clone(), open()).unwrap_or_else(|e| panic!("{e}"));
    rows_are_each_rows_own("real4", &model, cfg.text.vocab_size as u32);
    drop(model);
    let Some(mix) = super::release_mix::cached(&cfg, open()) else { return };
    let model = Qwen4Device::new(super::stored::gpu(), cfg.text.clone(), mix).unwrap_or_else(|e| panic!("{e}"));
    rows_are_each_rows_own("real4 release mix", &model, cfg.text.vocab_size as u32);
}

/// The slice's configuration and a maker of its weights, or `None` (skipped by name) when it is absent.
pub(super) fn real_slice() -> Option<(Qwen4Config, impl Fn() -> qwen4exp::import::Qwen4Source)> {
    let slice = brain_testutil::testdata_path("qwen4exp/slice4");
    if !slice.join("model.safetensors.index.json").exists() {
        brain_testutil::skip(&format!("the real-weight slice {} is absent (run tools/goldens/qwen4exp_dump_real_slice.py)", slice.display()));
        return None;
    }
    let cfg = Qwen4Config::from_json_checked(&std::fs::read_to_string(slice.join("config.json")).expect("config.json")).unwrap_or_else(|e| panic!("{e}"));
    let text = cfg.clone();
    Some((cfg, move || qwen4exp::import::open_dir(&slice, &text, qwen4exp::import::ImportScope::default()).unwrap_or_else(|e| panic!("{e}"))))
}

/// Five sequences on the slice: two join late, one prefills while the others decode.
fn real_schedule(vocab: u32) -> Vec<Seq> {
    let mut rng = data::rng::Lcg::random();
    let mut seq = |len: usize, join: usize, new: usize| Seq { prompt: ids(&mut rng, vocab, len), join, new };
    vec![seq(24, 0, 4), seq(7, 0, 3), seq(40, 1, 3), seq(15, 2, 4), seq(3, 2, 2)]
}

#[brain_testutil::test]
fn the_real_slice_decodes_batched_as_each_sequence_alone() {
    let Some((cfg, open)) = real_slice() else { return };
    let model = Qwen4Device::new(super::stored::gpu(), cfg.text.clone(), open()).unwrap_or_else(|e| panic!("{e}"));
    check("real4", &model, &real_schedule(cfg.text.vocab_size as u32), 16, REAL_REL_L2);
}

#[brain_testutil::test]
fn the_real_slice_split_two_and_two_decodes_batched_as_each_sequence_alone() {
    let Some((cfg, open)) = real_slice() else { return };
    let Some((first, second)) = super::sharded::two_cards() else { return };
    let model = Qwen4Device::new_sharded(super::sharded::split_at(first, second, 2, 4), cfg.text.clone(), open()).unwrap_or_else(|e| panic!("{e}"));
    check("real4 split 2+2", &model, &real_schedule(cfg.text.vocab_size as u32), 16, REAL_REL_L2);
}

/// Decode and prefill rows a second on the slice, batch 1 against batch 4: 100 decode steps per batch size after a
/// 32-token prompt per sequence, and four 128-token prompts prefilled one after the other against as one batch.
#[brain_testutil::test]
#[ignore = "a measurement (minutes on a card); run explicitly with --ignored --nocapture"]
fn measure_the_real_slice_batch_one_against_four() {
    let Some((cfg, open)) = real_slice() else { return };
    let model = Qwen4Device::new(super::stored::gpu(), cfg.text.clone(), open()).unwrap_or_else(|e| panic!("{e}"));
    let vocab = cfg.text.vocab_size as u32;
    let mut rng = data::rng::Lcg::random();
    let steps = 100;
    for batch in [1usize, 4] {
        let mut states: Vec<DeviceState> = (0..batch).map(|_| model.fresh_state()).collect();
        let prompts: Vec<Vec<u32>> = (0..batch).map(|_| ids(&mut rng, vocab, 32)).collect();
        let mut next: Vec<u32> = states.iter_mut().zip(&prompts).map(|(s, p)| argmax(&model.forward_last(s, p).unwrap_or_else(|e| panic!("{e}")))).collect();
        model.gpu().poll_wait();
        let t = Instant::now();
        for _ in 0..steps {
            let mut refs: Vec<&mut DeviceState> = states.iter_mut().collect();
            let tokens: Vec<[u32; 1]> = next.iter().map(|&t| [t]).collect();
            let tokens: Vec<&[u32]> = tokens.iter().map(|t| t.as_slice()).collect();
            next = model.forward_last_batch(&mut refs, &tokens).unwrap_or_else(|e| panic!("{e}")).iter().map(|r| argmax(r)).collect();
        }
        let secs = t.elapsed().as_secs_f64();
        println!("qwen4exp measure real4 {}: decode batch {batch}: {} rows in {secs:.2} (rows a second {:.2})", model.gpu().kind(), steps * batch, (steps * batch) as f64 / secs);
    }
    let prompts: Vec<Vec<u32>> = (0..4).map(|_| ids(&mut rng, vocab, 128)).collect();
    let t = Instant::now();
    for p in &prompts {
        model.forward_last(&mut model.fresh_state(), p).unwrap_or_else(|e| panic!("{e}"));
    }
    let one_by_one = t.elapsed().as_secs_f64();
    let mut states: Vec<DeviceState> = (0..4).map(|_| model.fresh_state()).collect();
    let t = Instant::now();
    let mut refs: Vec<&mut DeviceState> = states.iter_mut().collect();
    model.forward_last_batch(&mut refs, &prompts.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap_or_else(|e| panic!("{e}"));
    let together = t.elapsed().as_secs_f64();
    println!("qwen4exp measure real4 {}: prefill 4 x 128 rows: one by one {one_by_one:.2}, one batch {together:.2} (rows a second {:.1} against {:.1})", model.gpu().kind(), 512.0 / one_by_one, 512.0 / together);
}
