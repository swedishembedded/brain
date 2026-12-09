// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements continuous-batching LLM serving whose
// restructurings provably change nothing a client sees. If your team needs
// expertise in LLM serving engines then you can procure our services by
// sending an email to info@swedishembedded.com.

//! Serving replay pins: a fixed workload of concurrent requests through the shared scheduler over a tiny Qwen3
//! engine, with what a client and an operator observe pinned exactly - each request's tokens, how it finished, the
//! prompt tokens its prefix cache served, and the engine's prefix and KV-pool accounting after every wave.
//!
//! The workload mixes prompt lengths, shares prefixes across waves and within an adapter's own namespace, runs
//! two adapters beside the base, samples one request with a fixed seed, cancels one mid-stream, speculates with an
//! n-gram drafter, and repeats the prefix waves under the exact-decode regime (whose prefix reuse stops at chunk
//! boundaries). Token ids, finish reasons and counters are exact by nature, so they are pinned as text; the sampled
//! request's log-probabilities are pinned as numbers (bit for bit under `--param pins=exact`). A backend's
//! rounding can move a sampled token, so every pin holds one entry per backend.

use std::collections::HashMap;

use brain_testutil::pinned::{assert_device_pinned, assert_device_text_pinned, PerBackend, Pins};
use model::serve::{NgramDrafter, Request, SampleParams, Scheduler};
use qwen3::serve::Engine;

use crate::serve_conformance::{engine, load_adapter};

/// A prompt of `len` ids in the tiny vocabulary, from a fixed LCG.
fn prompt(seed: u64, len: usize) -> Vec<u32> {
    let mut r = data::rng::Lcg::new(seed);
    (0..len).map(|_| r.next_u32() % qwen3::QwenConfig::tiny().vocab).collect()
}

fn request(prompt: Vec<u32>, max_new: usize, stop: Vec<u32>) -> Request {
    Request { prompt, max_new, stop }
}

/// Step `sched` until nothing is pending, cancelling `cancel = (id, after steps)` on the way. One line per request in
/// `ids` order (its tokens and how it ended), and the log-probabilities each completed request reported.
fn drain(sched: &mut Scheduler<Engine>, ids: &[(&str, u64)], cancel: Option<(u64, usize)>) -> (Vec<String>, HashMap<u64, Vec<f32>>) {
    let mut ended: HashMap<u64, String> = HashMap::new();
    let mut logprobs = HashMap::new();
    let mut steps = 0usize;
    while sched.pending() {
        if let Some((id, after)) = cancel {
            if steps == after {
                let partial = sched.cancel(id).expect("the cancelled request is still in flight");
                ended.insert(id, format!("cancelled after {} tokens {partial:?}", partial.len()));
            }
        }
        let report = sched.step_report();
        assert!(report.rejected.is_empty(), "a request was refused: {:?}", report.rejected);
        let meta: HashMap<u64, model::serve::Completion> = report.completed_meta.into_iter().collect();
        logprobs.extend(report.completed_logprobs);
        for (id, tokens) in report.completed {
            let m = meta[&id];
            ended.insert(id, format!("{tokens:?} cached={} stop={:?}", m.cached_tokens, m.stop_token));
        }
        steps += 1;
        assert!(steps < 10_000, "the workload never drained");
    }
    let lines = ids.iter().map(|(name, id)| format!("{name}: {}", ended.remove(id).unwrap_or_else(|| panic!("{name} never ended")))).collect();
    (lines, logprobs)
}

/// The engine's accounting after a wave: prefix reuse, free blocks, the claimable pool and nothing left running.
fn accounting(sched: &Scheduler<Engine>, wave: &str) -> String {
    assert_eq!(sched.running_len(), 0, "{wave}: a sequence is still running");
    format!("{wave}: prefix {:?} free {} pool {:?}", sched.prefix_stats(), sched.free_blocks(), sched.kv_pool())
}

/// The log-probabilities of every wave-1 request that completed (greedy `base` reports zeros).
const LOGPROBS: &PerBackend = &[("cpu", Pins {
    bits: 0x3160_9233_0c92_1c42,
    tensors: &[
        ("base", 0e0, 0e0),
        ("sampled", 9.153226173774005e0, -4.8781514167785645e0),
        ("stops", 5.282429264320015e0, -1.9941766262054443e0),
        ("adapter-a", 6.704538583857526e0, -3.496131896972656e-1),
        ("short", 7.1575192042609235e0, 2.5040171146392822e0),
    ],
}),
("software", Pins {
    bits: 0x6f5e840ec65c8d64,
    tensors: &[
        ("base", 0e0, 0e0),
        ("sampled", 9.15322611041642e0, -4.878152132034302e0),
        ("stops", 5.282429035217229e0, -1.9941766262054443e0),
        ("adapter-a", 6.704538740048571e0, -3.496122360229492e-1),
        ("short", 7.157519123262738e0, 2.504016876220703e0),
    ],
}),
];
const REPLAY: &PerBackend<u64> = &[("cpu", 0x2059_b9bb_e360_a28f), ("software", 0x2059_b9bb_e360_a28f)];
const EXACT_REPLAY: &PerBackend<u64> = &[("cpu", 0xee62_3d4e_ad9f_e88a), ("software", 0xee62_3d4e_ad9f_e88a)];

#[brain_testutil::test]
fn a_mixed_concurrent_workload_replays_its_pinned_streams_and_accounting() {
    let mut e = engine(false);
    let (a, b) = (load_adapter(&mut e), load_adapter(&mut e));
    let mut sched = Scheduler::new(e, 4);
    let shared = prompt(1, 21);
    let sampled = SampleParams { temp: 0.8, top_k: 12, top_p: 0.9, ..SampleParams::greedy() };
    let greedy = SampleParams::greedy();

    let mut lines = Vec::new();
    let wave1 = [
        ("base", sched.submit(request(shared.clone(), 12, vec![]))),
        ("cancelled", sched.submit_sampled(request(prompt(5, 20), 24, vec![]), sampled, 11)),
        ("sampled", sched.submit_sampled(request(prompt(3, 13), 14, vec![]), sampled, 5)),
        ("stops", sched.submit_sampled(request(prompt(4, 8), 16, vec![8]), sampled, 6)),
        ("adapter-a", sched.submit_for_adapter(request(shared.clone(), 8, vec![]), a, sampled, 7)),
        ("short", sched.submit_sampled(request(prompt(2, 5), 9, vec![]), sampled, 8)),
    ];
    let cancelled = wave1[1].1;
    let (wave1_lines, logprobs) = drain(&mut sched, &wave1, Some((cancelled, 4)));
    lines.extend(wave1_lines);
    lines.push(accounting(&sched, "wave 1"));

    let longer: Vec<u32> = shared.iter().copied().chain(prompt(6, 7)).collect();
    let wave2 = [
        ("base-extended", sched.submit_sampled(request(longer.clone(), 10, vec![]), sampled, 9)),
        ("adapter-a-again", sched.submit_for_adapter(request(longer, 6, vec![]), a, sampled, 10)),
        ("adapter-b", sched.submit_for_adapter(request(shared.clone(), 6, vec![]), b, greedy, 0)),
    ];
    lines.extend(drain(&mut sched, &wave2, None).0);
    lines.push(accounting(&sched, "wave 2"));

    // Speculation: a periodic prompt the n-gram drafter predicts, beside a plain one.
    sched.set_drafter(Box::new(NgramDrafter::new(2)));
    let period = prompt(7, 4);
    let spec = [
        ("speculated", sched.submit(request(period.iter().cycle().take(18).copied().collect(), 14, vec![]))),
        ("beside-speculated", sched.submit(request(prompt(8, 11), 10, vec![]))),
    ];
    lines.extend(drain(&mut sched, &spec, None).0);
    lines.push(accounting(&sched, "speculation"));

    assert_device_text_pinned("qwen3 serving replay", &lines, REPLAY);
    let drawn: Vec<(String, Vec<f32>)> = wave1.iter().filter(|(_, id)| *id != cancelled).map(|(name, id)| (name.to_string(), logprobs[id].clone())).collect();
    assert_device_pinned("qwen3 serving replay: log-probabilities", &drawn, LOGPROBS, 1e-6);
}

/// The prefix waves again under the exact-decode regime, where only whole prefill chunks are reused and published.
#[brain_testutil::test]
fn the_exact_decode_regime_replays_its_pinned_prefix_reuse() {
    let cfg = qwen3::QwenConfig::tiny();
    let w = qwen3::init_weights(&cfg, 7);
    let mut e = Engine::from_map_on(&gpu_core::testgpu::dev(&[]), cfg, &w, 4, 96, 4, 16, 16, false, false);
    e.set_gemm_precision(gpu_core::provider::library::GemmPrecision::Fp32Reference);
    e.set_exact_decode(true).expect("the tiny engine takes the exact-decode regime");
    let mut sched = Scheduler::new(e, 4);
    let shared = prompt(1, 37);
    let mut lines = Vec::new();
    let sampled = SampleParams { temp: 1.0, ..SampleParams::greedy() };
    let wave1 = [("base", sched.submit_sampled(request(shared.clone(), 8, vec![]), sampled, 1)), ("other", sched.submit_sampled(request(prompt(9, 19), 8, vec![]), sampled, 2))];
    lines.extend(drain(&mut sched, &wave1, None).0);
    lines.push(accounting(&sched, "exact wave 1"));
    let longer: Vec<u32> = shared.iter().copied().chain(prompt(6, 9)).collect();
    let wave2 = [("base-extended", sched.submit_sampled(request(longer, 8, vec![]), sampled, 3)), ("base-again", sched.submit_sampled(request(shared, 8, vec![]), sampled, 1))];
    lines.extend(drain(&mut sched, &wave2, None).0);
    lines.push(accounting(&sched, "exact wave 2"));
    assert_device_text_pinned("qwen3 exact-decode serving replay", &lines, EXACT_REPLAY);
}
