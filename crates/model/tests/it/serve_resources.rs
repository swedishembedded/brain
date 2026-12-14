// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements per-request cost accounting for shared
// inference servers for its clients. If your team needs expertise in metering
// batched model execution then you can procure our services by sending an
// email to info@swedishembedded.com.

//! What each finished request cost the scheduler ([`model::serve::SequenceTiming`]): the time it waited in the queue,
//! the time from leaving it to its first token, the time it decoded after that, and its share of the decoder's step
//! time. A step's time is split evenly among the sequences it carried, so the shares of every request sum to the time
//! the decoder spent, and a request waiting in the queue is charged nothing.
//!
//! The toy decoder advances a shared clock by a fixed amount per prompt it reads and per decode step, so every figure
//! is known exactly.

use std::sync::{Arc, Mutex};

use model::paged::{BlockAllocator, BlockTable};
use model::serve::{PagedDecoder, Request, Scheduler, SequenceTiming};

/// Seconds the toy takes to read one prompt, and to run one batched decode step.
const PREFILL_S: f64 = 1.0;
const STEP_S: f64 = 0.25;

struct Clocked {
    alloc: BlockAllocator,
    now: Arc<Mutex<f64>>,
}

impl Clocked {
    fn advance(&self, s: f64) {
        *self.now.lock().unwrap() += s;
    }
}

impl PagedDecoder for Clocked {
    fn alloc_mut(&mut self) -> &mut BlockAllocator {
        &mut self.alloc
    }
    fn max_prefill_tokens(&self) -> u32 {
        64
    }
    fn free_blocks(&self) -> u32 {
        self.alloc.free_blocks()
    }
    fn max_seq_len(&self) -> usize {
        1024
    }
    fn vocab(&self) -> usize {
        16
    }
    fn blocks_for(&self, tokens: u32) -> u32 {
        tokens.div_ceil(8)
    }
    fn reclaim_prefix(&mut self, _want: u32) -> u32 {
        0
    }
    fn release_table(&mut self, t: &mut BlockTable) {
        t.release(&mut self.alloc);
    }
    fn prefill(&mut self, table: &mut BlockTable, prompt: &[u32]) -> Vec<f32> {
        table.reserve(prompt.len() as u32, &mut self.alloc).unwrap();
        self.advance(PREFILL_S);
        vec![0.0]
    }
    fn logits(&self, _hidden: &[f32]) -> Vec<f32> {
        let mut row = vec![0.0; 16];
        row[5] = 1.0;
        row
    }
    fn forward_batched_greedy(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32]) -> Vec<u32> {
        for t in tables.iter_mut() {
            t.append(&mut self.alloc).unwrap();
        }
        self.advance(STEP_S);
        inputs.iter().map(|_| 5).collect()
    }
    fn forward_batched_greedy_window(&mut self, _: &mut [&mut BlockTable], _: &[u32], _: usize) -> Vec<Vec<u32>> {
        unreachable!("window capacity is 1")
    }
    fn prefix_stats(&self) -> (u64, u64, usize) {
        (0, 0, 0)
    }
    fn device_stats(&self) -> Option<gpu_core::DeviceStats> {
        None
    }
    fn kv_pool_bytes(&self) -> u64 {
        0
    }
    fn kv_pool_capacity_tokens(&self) -> u64 {
        4096
    }
    fn decode_window_capacity(&self) -> usize {
        1
    }
    fn forward_batched_topk(&mut self, _: &mut [&mut BlockTable], _: &[u32], _k: usize) -> Vec<Vec<(u32, f32)>> {
        unreachable!("every request here is greedy")
    }
    fn topk_capacity(&self) -> usize {
        8
    }
}

/// Run two greedy requests of four new tokens each, submitted together, on a scheduler that runs `width` at once;
/// return each one's timing in submission order, and the clock when both had finished.
fn two_requests(width: usize) -> ([SequenceTiming; 2], f64) {
    let now = Arc::new(Mutex::new(0.0));
    let mut sched = Scheduler::new(Clocked { alloc: BlockAllocator::new(256, 8), now: now.clone() }, width);
    let clock = now.clone();
    sched.set_clock(Box::new(move || *clock.lock().unwrap()));
    let ids = [0, 1].map(|_| sched.submit(Request { prompt: vec![1, 2, 3], max_new: 4, stop: Vec::new() }));
    let mut timing: [Option<SequenceTiming>; 2] = [None, None];
    for _ in 0..100 {
        for (id, meta) in sched.step_report().completed_meta {
            timing[ids.iter().position(|&i| i == id).unwrap()] = Some(meta.timing);
        }
        if timing.iter().all(Option::is_some) {
            break;
        }
    }
    let end = *now.lock().unwrap();
    (timing.map(|t| t.expect("both requests finish")), end)
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

/// One at a time: the second request waits in the queue for the whole service of the first and is charged nothing
/// for it; each is charged exactly the steps it ran (its prompt, then three decode steps after the first token its
/// prompt gave), and the two charges add up to the time the decoder spent.
#[brain_testutil::test]
fn a_request_is_charged_the_steps_it_ran_and_nothing_while_it_waited() {
    let ([a, b], end) = two_requests(1);
    let service = PREFILL_S + 3.0 * STEP_S;
    assert!(close(a.queue_s, 0.0), "{a:?}");
    assert!(close(a.prefill_s, PREFILL_S), "the first token comes with the prompt: {a:?}");
    assert!(close(a.decode_s, 3.0 * STEP_S), "{a:?}");
    assert!(close(a.compute_s, service), "alone, it is charged every step it ran: {a:?}");
    assert!(close(b.queue_s, service), "the second waits for the first: {b:?}");
    assert!(close(b.compute_s, service), "and is charged nothing while it waits: {b:?}");
    assert!(close(a.compute_s + b.compute_s, end), "the charges add up to the decoder's time: {a:?} {b:?} {end}");
}

/// Together: both prompts are read in one iteration and every decode step carries both, so each step's time is split
/// between them; neither waits, and the charges still add up to the decoder's time.
#[brain_testutil::test]
fn a_shared_step_is_split_among_the_requests_it_carried() {
    let ([a, b], end) = two_requests(2);
    for t in [a, b] {
        assert!(close(t.queue_s, 0.0), "{t:?}");
        assert!(close(t.compute_s, PREFILL_S + 3.0 * STEP_S / 2.0), "half of each shared step: {t:?}");
        assert!(t.prefill_s > 0.0 && t.decode_s > 0.0, "{t:?}");
    }
    assert!(close(a.compute_s + b.compute_s, end), "{a:?} {b:?} {end}");
}
