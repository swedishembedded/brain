// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for serving hybrid recurrent and sparse-attention language models to many
// users at once for its clients. If your team needs expertise in continuous batching and prefix reuse then you can
// procure our services by sending an email to info@swedishembedded.com.

//! The serving engine (`qwen4exp::serve::Engine`) over the tiny BF16 release held as stored: the shared conformance
//! suite (batched decode equals each sequence alone, cancellation, no head-of-line blocking, a prefix hit prefills
//! only the suffix and answers as a cold prefill), on one card and with the layers split 2 + 2 over two, and the
//! engine's greedy continuation against the host forward's.

use std::sync::OnceLock;

use model::serve::conformance::{self, Conformance, MIN_SEQ_TOKENS};
use model::serve::{Request, Scheduler};
use qwen4exp::device::Qwen4Device;
use qwen4exp::import::{open_dir, ImportScope, Qwen4Source};
use qwen4exp::manifest::{Layout, StoredDtype};
use qwen4exp::serve::{Engine, EngineOptions};
use qwen4exp::trace::Trace;
use qwen4exp::Qwen4Model;

use super::stored::shrink_bf16;
use crate::support::{tiny_config, Release, TempDir};

/// The tiny BF16 release, written once for the test binary.
fn release_dir() -> &'static TempDir {
    static DIR: OnceLock<TempDir> = OnceLock::new();
    DIR.get_or_init(|| {
        let mut release = Release::new(Layout::Bf16);
        for (t, bytes) in &mut release.tensors {
            if t.dtype == StoredDtype::Bf16 {
                shrink_bf16(bytes);
            }
        }
        let dir = TempDir::new("serve-release");
        release.write(dir.path());
        dir
    })
}

fn open() -> Qwen4Source {
    open_dir(release_dir().path(), &tiny_config(), ImportScope::default()).unwrap_or_else(|e| panic!("{e}"))
}

fn options() -> EngineOptions {
    let mut opts = EngineOptions::new(MIN_SEQ_TOKENS as u32 + 32, 4);
    // Chunks shorter than the prompts, so prefill runs in several calls.
    opts.prefill_chunk = 7;
    opts
}

fn engine() -> Engine<Qwen4Source> {
    let model = Qwen4Device::new(super::stored::gpu(), tiny_config().text, open()).unwrap_or_else(|e| panic!("{e}"));
    Engine::new(model, options()).unwrap_or_else(|e| panic!("{e}"))
}

/// The engine with the release's four layers split 2 + 2 over the two selected cards.
fn split_engine() -> Engine<Qwen4Source> {
    let (first, second) = super::sharded::two_cards().expect("checked by the test");
    let model = Qwen4Device::new_sharded(super::sharded::split_at(first, second, 2, 4), tiny_config().text, open()).unwrap_or_else(|e| panic!("{e}"));
    Engine::new(model, options()).unwrap_or_else(|e| panic!("{e}"))
}

#[brain_testutil::test]
fn the_qwen4exp_engine_conforms() {
    conformance::run_all(&Conformance { make: engine, prefix_reuse: true, prefix_prompt_tokens: 24, load_adapter: None });
}

/// Every sequence's GDN, QSA and PLE state lives on the card that holds its layer: the split engine conforms too.
#[brain_testutil::test]
fn the_qwen4exp_engine_split_over_two_cards_conforms() {
    if super::sharded::two_cards().is_none() {
        return;
    }
    conformance::run_all(&Conformance { make: split_engine, prefix_reuse: true, prefix_prompt_tokens: 24, load_adapter: None });
}

/// What the scheduler serves is the host forward's greedy continuation of the prompt.
#[brain_testutil::test]
fn the_engine_continues_a_prompt_as_the_host_forward_does() {
    let prompt: Vec<u32> = vec![3, 17, 42, 5, 63, 0, 9, 9, 28, 51, 12, 40, 2, 33, 7, 19];
    let new = 6;
    let mut sched = Scheduler::new(engine(), 4);
    let id = sched.submit(Request { prompt: prompt.clone(), max_new: new, stop: Vec::new() });
    let mut served = None;
    while sched.pending() {
        for (done, toks) in sched.step() {
            if done == id {
                served = Some(toks);
            }
        }
    }
    let served = served.expect("the request completed");

    let host = Qwen4Model::new(super::stored::gpu(), tiny_config().text, open()).unwrap_or_else(|e| panic!("{e}"));
    let mut state = host.fresh_state();
    let vocab = tiny_config().text.vocab_size;
    let argmax = |logits: &[f32]| logits[logits.len() - vocab..].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap();
    let mut next = argmax(&host.forward(&mut state, &prompt, &mut Trace::off()).unwrap());
    let mut want = vec![next];
    while want.len() < new {
        next = argmax(&host.forward(&mut state, &[next], &mut Trace::off()).unwrap());
        want.push(next);
    }
    assert_eq!(served, want, "the served greedy continuation");
}
