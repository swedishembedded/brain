// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for serving long-context language
// models at a fixed memory budget for its clients. If your team needs
// expertise in bounded-state inference engines and prefix reuse for hybrid
// recurrent/attention models then you can procure our services by sending an
// email to info@swedishembedded.com.

//! EdgeRock served through the generic scheduler at tiny dims (window 11, commit blocks of 4, a 6-slot bank,
//! positions up to 48): the ring engine ([`qwen35::serve_ring::RingEngine`]) passes the shared conformance suite,
//! a scheduler-driven batch of sequences generates exactly what each sequence decoded alone with `Qwen35::step`
//! does, a prefix hit reproduces the cold run while computing only the suffix, and the cache keeps its
//! namespace, LRU and reclaim rules.
//!
//! Every scenario runs on the CPU JIT; the default device (CUDA under the build environment) runs the same
//! scenarios with the engine and the reference on the same device.

use std::collections::HashMap;

use gpu_core::Gpu;
use model::kv_tier::KvTier;
use model::paged::BlockTable;
use model::serve::conformance::{self, Conformance, MIN_SEQ_TOKENS};
use model::serve::{PagedDecoder, Request, Scheduler};
use qwen35::config::Qwen35Config;
use qwen35::model::{pipelines, Qwen35, SlotTiers};
use qwen35::serve_ring::RingEngine;

const MAX_CONCURRENT: u32 = 4;
const PREFIX_SLOTS: u32 = 3;

fn weights() -> HashMap<String, Vec<f32>> {
    qwen35::init::init_weights(&Qwen35Config::edgerock_tiny(), 11)
}

fn f32_tier() -> model::ops::TierPolicy {
    model::ops::TierPolicy::uniform(gpu_core::select::Dtype::F32)
}

fn engine_on(gpu: &Gpu, prefix_slots: u32) -> RingEngine {
    engine_with(gpu, prefix_slots, SlotTiers::EXACT)
}

fn engine_with(gpu: &Gpu, prefix_slots: u32, tiers: SlotTiers) -> RingEngine {
    let cfg = Qwen35Config::edgerock_tiny();
    RingEngine::from_source_tier_on(gpu, cfg.clone(), &weights(), cfg.max_position_embeddings, MAX_CONCURRENT, prefix_slots, &f32_tier(), tiers)
}

fn cpu_engine() -> RingEngine {
    engine_on(&Gpu::new_cpu(pipelines()), PREFIX_SLOTS)
}

fn default_engine() -> RingEngine {
    engine_on(&Gpu::new(pipelines()), PREFIX_SLOTS)
}

fn tokens(seed: usize, n: usize) -> Vec<u32> {
    (0..n).map(|i| 1 + ((seed * 7 + i * 13 + i * i) % 27) as u32).collect()
}

/// Greedy continuation of `prompt` by `max_new` tokens, one sequence on the model's own `step` path.
fn reference(gpu: Gpu, prompt: &[u32], max_new: usize) -> Vec<u32> {
    let cfg = Qwen35Config::edgerock_tiny();
    let m = Qwen35::new_on_dt(gpu, cfg.clone(), 1, cfg.block_size, &weights(), &f32_tier());
    let head = m.read_weight("tok.weight");
    let mut hidden = Vec::new();
    for &t in prompt {
        hidden = m.step(t);
    }
    let mut out = Vec::new();
    for _ in 0..max_new {
        let next = head.chunks(hidden.len()).enumerate().max_by(|a, b| a.1.iter().zip(&hidden).map(|(x, y)| x * y).sum::<f32>().total_cmp(&b.1.iter().zip(&hidden).map(|(x, y)| x * y).sum::<f32>())).unwrap().0 as u32;
        out.push(next);
        hidden = m.step(next);
    }
    out
}

fn run_to_end(sched: &mut Scheduler<RingEngine>) -> HashMap<u64, Vec<u32>> {
    let mut done = HashMap::new();
    while sched.pending() {
        done.extend(sched.step());
    }
    done
}

fn submit(sched: &mut Scheduler<RingEngine>, prompt: &[u32], max_new: usize) -> u64 {
    sched.submit(Request { prompt: prompt.to_vec(), max_new, stop: Vec::new() })
}

#[brain_testutil::test]
fn the_ring_engine_passes_the_conformance_suite() {
    conformance::run_all(&Conformance { make: cpu_engine, prefix_reuse: true, prefix_prompt_tokens: 24, load_adapter: None });
}

#[brain_testutil::test]
fn the_ring_engine_passes_the_conformance_suite_on_the_default_device() {
    conformance::run_all(&Conformance { make: default_engine, prefix_reuse: true, prefix_prompt_tokens: 24, load_adapter: None });
}

#[brain_testutil::test]
fn scheduler_batched_generation_equals_each_sequence_decoded_alone() {
    for (name, gpu) in [("cpu", Gpu::new_cpu(pipelines())), ("default", Gpu::new(pipelines()))] {
        // Different lengths, so the batch holds sequences at different positions, ring phases and bank fills.
        let jobs: Vec<(Vec<u32>, usize)> = vec![(tokens(1, 30), 14), (tokens(2, 19), 20), (tokens(3, 12), 9)];
        let mut sched = Scheduler::new(engine_on(&gpu, PREFIX_SLOTS), MAX_CONCURRENT as usize);
        let ids: Vec<u64> = jobs.iter().map(|(p, n)| submit(&mut sched, p, *n)).collect();
        let done = run_to_end(&mut sched);
        for ((prompt, max_new), id) in jobs.iter().zip(ids) {
            assert_eq!(done[&id], reference(gpu.new_like(pipelines()), prompt, *max_new), "{name}: a batched sequence differs from its own step decoding");
        }
    }
}

#[brain_testutil::test]
fn a_prefix_hit_reproduces_the_cold_run_and_prefills_only_the_suffix() {
    let gpu = Gpu::new_cpu(pipelines());
    let first = tokens(5, 24);
    let mut extended = first.clone();
    extended.extend(tokens(6, 8));
    let cold = {
        let mut sched = Scheduler::new(engine_on(&gpu, PREFIX_SLOTS), 2);
        let id = submit(&mut sched, &extended, 6);
        run_to_end(&mut sched).remove(&id).unwrap()
    };

    let mut sched = Scheduler::new(engine_on(&gpu, PREFIX_SLOTS), 2);
    submit(&mut sched, &first, 4);
    run_to_end(&mut sched);
    assert_eq!(sched.prefix_stats().0, 0, "nothing was cached before the first prompt");

    let id2 = submit(&mut sched, &extended, 6);
    let warm = run_to_end(&mut sched).remove(&id2).unwrap();
    let (hits, looked_up, cached) = sched.prefix_stats();
    assert_eq!(hits as usize, first.len(), "exactly the cached prompt is reused; only the {} suffix tokens are prefilled", extended.len() - first.len());
    assert_eq!(looked_up as usize, first.len() + extended.len());
    assert_eq!(cached, 3, "the longer prompt superseded the shorter entry; each finished answer was filed beside its prompt");
    assert_eq!(warm, cold, "a prefix hit must reproduce the cold run's tokens");

    // An exact repeat is served from the entry alone.
    let id3 = submit(&mut sched, &extended, 6);
    let again = run_to_end(&mut sched).remove(&id3).unwrap();
    assert_eq!(sched.prefix_stats().0 as usize, first.len() + extended.len());
    assert_eq!(again, cold);
}

#[brain_testutil::test]
fn the_next_call_of_a_replayed_answer_resumes_after_the_answer() {
    // An agent's next call is its prompt, the answer as sampled and the turns after it: the finished sequence's state
    // is filed after the answer it was fed (all but its last id, which no step read), beside the prompt's own entry.
    let gpu = Gpu::new_cpu(pipelines());
    let first = tokens(5, 24);
    let mut sched = Scheduler::new(engine_on(&gpu, PREFIX_SLOTS), 2);
    let id = submit(&mut sched, &first, 4);
    let answer = run_to_end(&mut sched).remove(&id).unwrap();
    assert_eq!(sched.prefix_stats().2, 2, "the prompt and the prompt with its answer");
    let mut next: Vec<u32> = first.iter().chain(&answer).copied().collect();
    next.extend(tokens(6, 8));
    let cold = {
        let mut sched = Scheduler::new(engine_on(&gpu, PREFIX_SLOTS), 2);
        let id = submit(&mut sched, &next, 6);
        run_to_end(&mut sched).remove(&id).unwrap()
    };
    let before = sched.prefix_stats().0;
    let id = submit(&mut sched, &next, 6);
    let warm = run_to_end(&mut sched).remove(&id).unwrap();
    assert_eq!((sched.prefix_stats().0 - before) as usize, first.len() + answer.len() - 1, "resumed after the prompt and the fed answer");
    assert_eq!(warm, cold, "resuming after the answer reproduces the cold run");
}

#[brain_testutil::test]
fn cached_prompts_obey_namespaces_lru_and_reclaim() {
    let mut engine = engine_on(&Gpu::new_cpu(pipelines()), 3);
    let prompts: Vec<Vec<u32>> = (0..3).map(|s| tokens(10 + s, 20)).collect();
    let run = |engine: &mut RingEngine, namespace: u32, prompt: &[u32]| {
        let mut table = BlockTable::with_namespace(namespace);
        let hidden = engine.prefill(&mut table, prompt);
        engine.release_table(&mut table);
        hidden
    };

    // A prompt cached under one namespace is invisible to another and to the base.
    let cold = run(&mut engine, 7, &prompts[0]);
    assert_eq!(engine.prefix_stats().2, 1);
    run(&mut engine, 0, &prompts[0]);
    run(&mut engine, 8, &prompts[0]);
    assert_eq!(engine.prefix_stats().0, 0, "no other namespace may reuse the entry");
    assert_eq!(run(&mut engine, 7, &prompts[0]), cold, "its own namespace does, to the bit");
    assert_eq!(engine.prefix_stats().0 as usize, prompts[0].len());

    // Reclaiming blocks never drops an entry: the cache holds snapshot slots, not pool blocks.
    let entries = engine.prefix_stats().2;
    assert_eq!(engine.reclaim_prefix(MAX_CONCURRENT), 0);
    assert_eq!(engine.prefix_stats().2, entries);

    // Two snapshot slots: the third distinct prompt evicts the least recently used one.
    let mut engine = engine_on(&Gpu::new_cpu(pipelines()), 2);
    for p in &prompts {
        run(&mut engine, 0, p);
    }
    assert_eq!(engine.prefix_stats().2, 2);
    let hits = engine.prefix_stats().0;
    run(&mut engine, 0, &prompts[0]);
    assert_eq!(engine.prefix_stats().0, hits, "the oldest prompt was evicted");
    run(&mut engine, 0, &prompts[2]);
    assert_eq!(engine.prefix_stats().0 as usize, hits as usize + prompts[2].len(), "the newest is still cached");
}

#[brain_testutil::test]
fn a_released_slot_leaks_nothing_into_the_next_sequence() {
    let gpu = Gpu::new_cpu(pipelines());
    let victim = tokens(20, 30);
    let next = tokens(21, 25);
    let alone = {
        let mut sched = Scheduler::new(engine_on(&gpu, 0), 1);
        let id = submit(&mut sched, &next, 8);
        run_to_end(&mut sched).remove(&id).unwrap()
    };
    // One live slot, so the second request reuses the first's slot; the first is cancelled mid-decode.
    let mut sched = Scheduler::new(
        RingEngine::from_source_tier_on(&gpu, Qwen35Config::edgerock_tiny(), &weights(), 48, 1, 0, &f32_tier(), SlotTiers::EXACT),
        1,
    );
    let a = submit(&mut sched, &victim, 12);
    for _ in 0..5 {
        sched.step();
    }
    assert!(sched.cancel(a).is_some());
    let b = submit(&mut sched, &next, 8);
    assert_eq!(run_to_end(&mut sched).remove(&b).unwrap(), alone, "a reused slot must start empty");
}

#[brain_testutil::test]
fn state_bytes_are_fixed_and_match_the_analytic_size() {
    let cfg = Qwen35Config::edgerock_tiny();
    let mut engine = engine_on(&Gpu::new_cpu(pipelines()), PREFIX_SLOTS);
    let slots = u64::from(MAX_CONCURRENT + PREFIX_SLOTS);
    assert_eq!(engine.state_bytes(), qwen35::model::slot_state_bytes(&cfg, SlotTiers::EXACT) * slots);
    assert_eq!(engine.kv_pool_bytes(), engine.state_bytes());
    let before = engine.state_bytes();
    let mut table = BlockTable::new();
    engine.prefill(&mut table, &tokens(30, 40));
    engine.forward_batched_greedy(&mut [&mut table], &[3]);
    engine.release_table(&mut table);
    assert_eq!(engine.state_bytes(), before);
    assert!(qwen35::serve_ring::memory_param_bytes(&cfg) > 0);
    assert_eq!(engine.max_seq_len(), cfg.max_position_embeddings as usize);
    assert!(engine.max_seq_len() >= MIN_SEQ_TOKENS);
}

fn bf16_ring_engine() -> RingEngine {
    engine_with(&Gpu::new(pipelines()), PREFIX_SLOTS, SlotTiers { ring: KvTier::BF16, ..SlotTiers::EXACT })
}

/// The default tiers: bf16 ring, bank and recurrent state.
fn compact_engine() -> RingEngine {
    engine_with(&Gpu::new(pipelines()), PREFIX_SLOTS, SlotTiers::from(KvTier::BF16))
}

#[brain_testutil::test]
fn the_default_compact_tiers_conform_and_shrink_the_slot() {
    conformance::run_all(&Conformance { make: compact_engine, prefix_reuse: true, prefix_prompt_tokens: 24, load_adapter: None });
    let cfg = Qwen35Config::edgerock_tiny();
    let (exact, compact) = (qwen35::model::slot_state_bytes(&cfg, SlotTiers::EXACT), qwen35::model::slot_state_bytes(&cfg, KvTier::BF16));
    assert!(compact < exact);
    assert_eq!(compact_engine().state_bytes(), compact * u64::from(MAX_CONCURRENT + PREFIX_SLOTS));
}

#[brain_testutil::test]
fn a_bf16_ring_conforms_and_halves_the_ring_bytes() {
    conformance::run_all(&Conformance { make: bf16_ring_engine, prefix_reuse: true, prefix_prompt_tokens: 24, load_adapter: None });
    let cfg = Qwen35Config::edgerock_tiny();
    let (full, half) = (qwen35::model::slot_state_bytes(&cfg, SlotTiers::EXACT), qwen35::model::slot_state_bytes(&cfg, SlotTiers { ring: KvTier::BF16, ..SlotTiers::EXACT }));
    assert!(half < full, "a bf16 ring must cost fewer bytes ({half} against {full})");
    assert_eq!(bf16_ring_engine().state_bytes(), half * u64::from(MAX_CONCURRENT + PREFIX_SLOTS));
}

#[brain_testutil::test]
fn a_bf16_ring_stays_close_to_an_f32_ring_through_the_window() {
    // Sequences long enough to wrap the 11-row window several times: the bf16 rounding of the stored keys and
    // values may move a logit, not the hidden state's direction.
    let gpu = Gpu::new_cpu(pipelines());
    let prompt = tokens(9, 40);
    let hidden = |tiers: SlotTiers| {
        let mut engine = engine_with(&gpu, 0, tiers);
        let mut table = BlockTable::new();
        let first = engine.prefill(&mut table, &prompt[..30]);
        let after = engine.logits(&first);
        engine.release_table(&mut table);
        after
    };
    let (a, b) = (hidden(SlotTiers::EXACT), hidden(SlotTiers { ring: KvTier::BF16, ..SlotTiers::EXACT }));
    let dot: f64 = a.iter().zip(&b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
    let (na, nb): (f64, f64) = (a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt(), b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt());
    assert!(dot / (na * nb) > 0.999, "logits cosine {}", dot / (na * nb));
}
