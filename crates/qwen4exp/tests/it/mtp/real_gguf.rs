// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements speculative decoding with a model's own trained draft head for clients serving large
// models on modest hardware. If your team needs expertise in measuring and proving speculation on released weights
// then you can procure our services by sending an email to info@swedishembedded.com.

//! The release's trained MTP head (`mtp-Qwen4-35B-A3B-*.gguf`) served beside the whole "Q4_K" text model on the
//! selected cards (`device/real_gguf.rs` plans it): greedy output with the head drafting equals plain greedy decoding
//! token for token, and the acceptance of its proposals on real chat text is reported.
//!
//! The three prompts are served one at a time, then all three at once (the second run resumes each from the prefix
//! cache, the head's state with it). Measured on one P40 (the planner holds text model and head on one card): 271
//! proposals, 215 accepted (the test prints the tokens a verified round yields); alone the 36- and 601-token prompts 42 of 52 and 44
//! of 51. Alone, the 2296-token prompt's decode is not verified: once verify rounds have been timed, the scheduler's
//! round-cost check (a decoder whose plain steps are not timed) prices a decode-only verify above what its proposals
//! earn and decodes plainly; the batched run's verify rounds ride the mixed iterations, which that check does not gate.
//! The batched run verifies up to twelve rows; every verified row is the plain step's bit for bit at any row count
//! (`the_rows_of_a_batch_on_the_real_release_are_each_rows_own`), so its tokens are plain decoding's.
//!
//! Inputs: `--input qwen4exp-gguf=PATH` (the text model), `--input qwen4exp-mtp-gguf=PATH` (the head),
//! `--input qwen4exp-oracle=DIR` (the prompts, `device/real_gguf.rs`); `--param qwen4exp-draft=N` proposals a step
//! (default 3).

use std::collections::HashMap;

use model::serve::{Request, Scheduler};
use qwen4exp::device::DeviceState;
use qwen4exp::serve::{Engine, EngineOptions};

use crate::device::real_gguf::{argmax, gguf, on_cards, oracles, prefill};

/// Tokens each prompt decodes.
const NEW: usize = 64;

#[brain_testutil::test]
fn the_trained_head_drafts_plain_greedy_output_on_the_real_release() {
    let Some(path) = gguf() else { return };
    let Some(mtp) = brain_testutil::require_input("qwen4exp-mtp-gguf").map(|p| p.to_string_lossy().into_owned()) else { return };
    let vocab = qwen4exp::gguf::GgufSource::open(&path).unwrap_or_else(|e| panic!("{e}")).config().text.vocab_size;
    let Some(oracles) = oracles(vocab) else { return };
    let draft = brain_testutil::param("qwen4exp-draft", 3usize) as u32;
    let prompts: Vec<Vec<u32>> = oracles.iter().map(|o| o.prompt_ids.clone()).collect();
    let max_seq_len = prompts.iter().map(Vec::len).max().unwrap_or(0) as u32 + NEW as u32 + 8;
    let batch = prompts.len() as u32;
    let Some((model, plan)) = on_cards(&path, Some(&mtp), max_seq_len, batch) else { return };
    println!("qwen4exp real mtp plan: {plan}");

    // Plain greedy decoding through the device forward, one prompt at a time.
    let plain: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| {
            let mut state = model.fresh_state();
            let mut next = argmax(&prefill(&model, &mut state, p));
            let mut out = vec![next];
            while out.len() < NEW {
                next = argmax(&model.forward_last(&mut state, &[next]).unwrap_or_else(|e| panic!("{e}")));
                out.push(next);
            }
            out
        })
        .collect();

    let mut opts = EngineOptions::new(max_seq_len, batch);
    opts.spec_draft = draft;
    let mut sched = Scheduler::new(Engine::new(model, opts).unwrap_or_else(|e| panic!("{e}")), batch as usize);
    // Each prompt alone, then all three at once.
    let t = std::time::Instant::now();
    let mut alone = Vec::new();
    for (o, p) in oracles.iter().zip(&prompts) {
        let before = sched.spec_stats();
        let id = sched.submit(Request { prompt: p.clone(), max_new: NEW, stop: Vec::new() });
        let mut done = HashMap::new();
        while sched.pending() {
            done.extend(sched.step());
        }
        let s = sched.spec_stats();
        println!(
            "qwen4exp real mtp {} alone: {} proposed, {} accepted, {} verify steps, {} plain steps",
            o.name,
            s.proposed - before.proposed,
            s.accepted - before.accepted,
            s.verify_steps - before.verify_steps,
            s.plain_steps - before.plain_steps
        );
        alone.push(done.remove(&id).expect("completed"));
    }
    let alone_stats = sched.spec_stats();
    let ids: Vec<u64> = prompts.iter().map(|p| sched.submit(Request { prompt: p.clone(), max_new: NEW, stop: Vec::new() })).collect();
    let mut done = HashMap::new();
    while sched.pending() {
        done.extend(sched.step());
    }
    let stats = sched.spec_stats();
    println!("qwen4exp real mtp: {stats:?} ({:.1} s)", t.elapsed().as_secs_f64());
    let rate = stats.accepted as f64 / stats.proposed.max(1) as f64;
    println!(
        "qwen4exp real mtp: {} prompts x {NEW} tokens alone then together, draft {draft}: {} proposed, {} accepted ({:.1} %), {:.2} tokens a round; {} of the proposals in the batched run",
        prompts.len(),
        stats.proposed,
        stats.accepted,
        100.0 * rate,
        stats.tokens_per_round(),
        stats.proposed - alone_stats.proposed
    );
    for (o, (got, want)) in oracles.iter().zip(alone.iter().zip(&plain)) {
        assert_eq!(got, want, "{} alone: speculative greedy output differs from plain greedy decoding", o.name);
    }
    for ((o, id), want) in oracles.iter().zip(&ids).zip(&plain) {
        let got = done.remove(id).expect("completed");
        assert_eq!(&got, want, "{}: speculative greedy output differs from plain greedy decoding", o.name);
    }
    assert!(stats.verify_steps > 0 && stats.proposed > 0, "the head never drafted: {stats:?}");
    // A trained head on its own model's chat text: most proposals are right. Random heads accept nothing.
    assert!(rate >= 0.3, "the trained head's proposals are accepted at {:.1} % only: {stats:?}", 100.0 * rate);
}

/// Short chat prompts in the release's chat encoding, reasoning off.
fn chat_prompts(path: &str, users: &[&str]) -> Vec<Vec<u32>> {
    let mg = checkpoint::gguf::MmapGguf::open(path).unwrap_or_else(|e| panic!("{e}"));
    let tok = data::qwen_tokenizer::QwenBpe::from_gguf(&mg.tokenizer().expect("an embedded tokenizer")).unwrap_or_else(|e| panic!("{e}"));
    let options = qwen4exp::encoding::EncodeOptions { add_generation_prompt: true, reasoning_effort: Some(qwen4exp::encoding::ReasoningEffort::Off), ..Default::default() };
    users
        .iter()
        .map(|u| {
            let messages = qwen4exp::encoding::parse_messages(&serde_json::json!([{ "role": "user", "content": u }]).to_string()).unwrap_or_else(|e| panic!("{e}"));
            qwen4exp::encoding::render_tokens(&tok, &messages, &[], &options).unwrap_or_else(|e| panic!("{e}"))
        })
        .collect()
}

const USERS: [&str; 12] = [
    "Write two sentences about the ocean.",
    "Explain what a hash table is in two sentences.",
    "List four colors of the rainbow.",
    "Give a short definition of photosynthesis.",
    "Name three planets and one fact about each.",
    "What is the capital of Sweden? Answer in one sentence.",
    "Describe a cat to someone who has never seen one.",
    "Give two tips for writing clear code.",
    "Explain recursion with a short example.",
    "Write a haiku about winter.",
    "What does a compiler do? Two sentences.",
    "Suggest three names for a bakery.",
];

/// `prompts` submitted together to a fresh engine serving them all at once (the head drafting `draft` proposals a step
/// when `mtp` names it): every prompt's greedy tokens equal its plain greedy decoding alone, token for token. The
/// prompts are prefilled while the others decode, so the batch's rows are decode rows, verify rows and prompt chunks
/// in every mix.
fn served_together_as_alone(path: &str, mtp: Option<&str>, prompts: &[Vec<u32>], draft: u32) {
    let new = brain_testutil::param("qwen4exp-new", NEW);
    let max_seq_len = prompts.iter().map(Vec::len).max().unwrap_or(0) as u32 + new as u32 + 8;
    let batch = prompts.len() as u32;
    let Some((model, plan)) = on_cards(path, mtp, max_seq_len, batch) else { return };
    println!("qwen4exp real batch plan: {plan}");
    let plain: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| {
            let mut state = model.fresh_state();
            let mut next = argmax(&prefill(&model, &mut state, p));
            let mut out = vec![next];
            while out.len() < new {
                next = argmax(&model.forward_last(&mut state, &[next]).unwrap_or_else(|e| panic!("{e}")));
                out.push(next);
            }
            out
        })
        .collect();
    let mut opts = EngineOptions::new(max_seq_len, batch);
    opts.spec_draft = draft;
    let mut sched = Scheduler::new(Engine::new(model, opts).unwrap_or_else(|e| panic!("{e}")), batch as usize);
    let t = std::time::Instant::now();
    let ids: Vec<u64> = prompts.iter().map(|p| sched.submit(Request { prompt: p.clone(), max_new: new, stop: Vec::new() })).collect();
    let mut done = HashMap::new();
    while sched.pending() {
        done.extend(sched.step());
    }
    println!("qwen4exp real batch of {}, draft {draft}: {:?} ({:.1} s)", prompts.len(), sched.spec_stats(), t.elapsed().as_secs_f64());
    let mut differ = Vec::new();
    for (i, (id, want)) in ids.iter().zip(&plain).enumerate() {
        let got = done.remove(id).expect("completed");
        let same = got.iter().zip(want).take_while(|(a, b)| a == b).count();
        if same < want.len() {
            differ.push((i, same));
        }
    }
    assert!(differ.is_empty(), "batched greedy output leaves plain greedy decoding: (prompt, tokens equal) {differ:?}");
    if mtp.is_some() {
        assert!(sched.spec_stats().verify_steps > 0, "the head never drafted: {:?}", sched.spec_stats());
    }
}

/// Four short chat prompts submitted together, the trained head drafting three proposals a step (`--param
/// qwen4exp-draft=N`): sixteen verify rows a round, each prompt's plain greedy tokens.
#[brain_testutil::test]
fn a_fresh_batch_of_chat_prompts_drafted_by_the_trained_head_decodes_as_each_alone() {
    let Some(path) = gguf() else { return };
    let Some(mtp) = brain_testutil::require_input("qwen4exp-mtp-gguf").map(|p| p.to_string_lossy().into_owned()) else { return };
    let draft = brain_testutil::param("qwen4exp-draft", 3usize) as u32;
    served_together_as_alone(&path, Some(&mtp), &chat_prompts(&path, &USERS[..4]), draft);
}

/// Twelve chat prompts decoded together without a head: decode batches of up to twelve rows, each prompt's plain
/// greedy tokens.
#[brain_testutil::test]
fn twelve_concurrent_chat_prompts_decode_as_each_alone_on_the_real_release() {
    let Some(path) = gguf() else { return };
    served_together_as_alone(&path, None, &chat_prompts(&path, &USERS), 0);
}

/// A batch's rows compute each row's own numbers bit for bit at every row count: plain batched decode of 1 to 16
/// one-row sequences, a verify forward of one sequence's next input and three true proposals against the plain decode
/// steps it replaces, and one verify forward of four such sequences (sixteen rows).
#[brain_testutil::test]
fn the_rows_of_a_batch_on_the_real_release_are_each_rows_own() {
    let Some(path) = gguf() else { return };
    let prompts = chat_prompts(&path, &USERS[..4]);
    let Some((model, plan)) = on_cards(&path, None, 128, 16) else { return };
    println!("plan: {plan}");
    // Each prompt's state, its first greedy token, and the plain decode steps' logits after it.
    let steps = 8usize;
    let mut states = Vec::new();
    let mut plain_rows: Vec<Vec<Vec<f32>>> = Vec::new();
    let mut tokens: Vec<Vec<u32>> = Vec::new();
    for p in &prompts {
        let mut s = model.fresh_state();
        let mut toks = vec![argmax(&prefill(&model, &mut s, p))];
        states.push(model.fork_state(&s));
        let mut rows = Vec::new();
        for _ in 0..steps + 4 {
            let l = model.forward_last(&mut s, &[*toks.last().expect("a token")]).unwrap_or_else(|e| panic!("{e}"));
            toks.push(argmax(&l));
            rows.push(l);
        }
        plain_rows.push(rows);
        tokens.push(toks);
    }
    for n in [1usize, 2, 4, 7, 8, 9, 12, 16] {
        let mut forks: Vec<DeviceState> = (0..n).map(|k| model.fork_state(&states[k % states.len()])).collect();
        let mut refs: Vec<&mut DeviceState> = forks.iter_mut().collect();
        let toks: Vec<[u32; 1]> = (0..n).map(|k| [tokens[k % states.len()][0]]).collect();
        let tok_refs: Vec<&[u32]> = toks.iter().map(|t| t.as_slice()).collect();
        let got = model.forward_last_batch(&mut refs, &tok_refs).unwrap_or_else(|e| panic!("{e}"));
        let moved = got.iter().enumerate().filter(|(k, l)| **l != plain_rows[k % states.len()][0]).count();
        assert_eq!(moved, 0, "a batch of {n} one-row sequences changes {moved} sequences' logits");
    }
    let vocab = plain_rows[0][0].len();
    for t in 0..steps {
        // Each sequence's verify alone, then the four in one forward.
        for (i, s) in states.iter().enumerate() {
            let mut f = model.fork_state(s);
            let v = model.forward_verify(&mut [&mut f], &[&tokens[i][t..t + 4]]).unwrap_or_else(|e| panic!("{e}"));
            for (j, row) in v.logits[0].chunks_exact(vocab).enumerate() {
                assert!(row == plain_rows[i][t + j].as_slice(), "step {t}: verify row {j} of sequence {i} alone is not its plain decode step");
            }
        }
        let mut forks: Vec<DeviceState> = states.iter().map(|s| model.fork_state(s)).collect();
        let mut refs: Vec<&mut DeviceState> = forks.iter_mut().collect();
        let rows: Vec<&[u32]> = (0..states.len()).map(|i| &tokens[i][t..t + 4]).collect();
        let v = model.forward_verify(&mut refs, &rows).unwrap_or_else(|e| panic!("{e}"));
        for (i, logits) in v.logits.iter().enumerate() {
            for (j, row) in logits.chunks_exact(vocab).enumerate() {
                assert!(row == plain_rows[i][t + j].as_slice(), "step {t}: verify row {j} of sequence {i} among four is not its plain decode step");
            }
        }
        for (i, s) in states.iter_mut().enumerate() {
            model.forward_last(s, &[tokens[i][t]]).unwrap_or_else(|e| panic!("{e}"));
        }
    }
    println!("the real release: decode batches of 1 to 16 rows and verify forwards of 4 and 16 rows give each row its own logits bit for bit");
}
