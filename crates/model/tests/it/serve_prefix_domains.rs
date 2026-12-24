// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for multi-tenant LLM serving whose
// shared caches cannot be used to learn what another customer sent, for its
// clients. If your team needs expertise in tenant isolation of inference
// servers, then you can procure our services by sending an email to
// info@swedishembedded.com.

//! Spec: the prefix cache is isolated per security domain. A request never adopts a block another domain's prompt
//! filled, so a caller cannot learn from its own time to first token or reuse counters whether another sent the same
//! prefix; callers of one domain still reuse each other's prefixes, an unnamed caller shares the one default domain
//! as before, and the cached-token count a request reports counts only its own domain's blocks.
//!
//! The decoder here records which domain filled every physical block and counts each adopted block that another
//! domain filled, so the invariant is checked on the blocks, not on timing.

use std::collections::HashMap;

use model::paged::{BlockAllocator, BlockTable, KvDomain, KvScope, PrefixCache};
use model::serve::{Completion, PagedDecoder, Request, Scheduler, Submission};

const VOCAB: usize = 64;
const BLOCK: u32 = 4;

struct Mock {
    alloc: BlockAllocator,
    prefix: PrefixCache,
    /// Token stored at each slot of each physical block.
    kv: HashMap<u32, Vec<u32>>,
    /// The domain whose prefill filled each physical block.
    owner: HashMap<u32, KvDomain>,
    /// Blocks a prefill adopted that another domain filled: must stay zero.
    crossings: u32,
}

impl Mock {
    fn new(blocks: u32) -> Mock {
        Mock { alloc: BlockAllocator::new(blocks, BLOCK), prefix: PrefixCache::new(), kv: HashMap::new(), owner: HashMap::new(), crossings: 0 }
    }

    fn write(&mut self, block: u32, offset: u32, token: u32) {
        let slots = self.kv.entry(block).or_default();
        slots.truncate(offset as usize);
        slots.push(token);
    }

    fn history(&self, table: &BlockTable) -> Vec<u32> {
        (0..table.len()).map(|i| self.kv[&table.blocks()[(i / BLOCK) as usize]][(i % BLOCK) as usize]).collect()
    }
}

/// A function of the whole cache, so the next token depends on every slot.
fn digest(history: &[u32]) -> u32 {
    let h = history.iter().fold(7u64, |h, &t| h.wrapping_mul(1_000_003) ^ (t as u64 + 1));
    (h >> 5) as u32 % VOCAB as u32
}

impl PagedDecoder for Mock {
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
        4096
    }
    fn vocab(&self) -> usize {
        VOCAB
    }
    fn blocks_for(&self, tokens: u32) -> u32 {
        tokens.div_ceil(BLOCK)
    }
    fn cached_prefix_blocks(&self, prompt: &[u32], scope: KvScope) -> u32 {
        self.prefix.peek_in(scope, prompt, BLOCK, prompt.len().saturating_sub(1)).len() as u32
    }
    fn reclaim_prefix(&mut self, want: u32) -> u32 {
        self.prefix.evict(want, &mut self.alloc)
    }
    fn reclaim_prefix_keeping(&mut self, want: u32, prompt: &[u32], scope: KvScope) -> u32 {
        let keep = self.prefix.peek_in(scope, prompt, BLOCK, prompt.len().saturating_sub(1));
        self.prefix.evict_keeping(want, &keep, &mut self.alloc)
    }
    fn release_table(&mut self, t: &mut BlockTable) {
        let history = self.history(t);
        let from = (t.cached_rows() / BLOCK) as usize;
        self.prefix.insert_chain_in(t.kv_scope(), &history, t.blocks(), from, &mut self.alloc);
        t.release(&mut self.alloc);
    }
    fn prefill(&mut self, table: &mut BlockTable, prompt: &[u32]) -> Vec<f32> {
        // Always compute the last token: its hidden state is what the caller samples from.
        let hits = self.prefix.lookup_in(table.kv_scope(), prompt, BLOCK, prompt.len() - 1);
        let domain = table.kv_scope().domain;
        self.crossings += hits.iter().filter(|b| self.owner.get(b) != Some(&domain)).count() as u32;
        self.prefix.adopt_into(table, &hits, prompt.len(), &mut self.alloc);
        let cached = table.len() as usize;
        let start = table.reserve((prompt.len() - cached) as u32, &mut self.alloc).expect("the scheduler admitted a prompt the pool cannot hold");
        self.owner.extend(table.blocks()[cached / BLOCK as usize..].iter().map(|&b| (b, domain)));
        for (i, &t) in prompt[cached..].iter().enumerate() {
            let pos = start + i as u32;
            self.write(table.blocks()[(pos / BLOCK) as usize], pos % BLOCK, t);
        }
        vec![digest(&self.history(table)) as f32]
    }
    fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        let mut l = vec![0.0; VOCAB];
        l[hidden[0] as usize % VOCAB] = 1.0;
        l
    }
    fn forward_batched_greedy(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32]) -> Vec<u32> {
        tables
            .iter_mut()
            .zip(inputs)
            .map(|(t, &input)| {
                let (block, offset) = t.append(&mut self.alloc).expect("the scheduler let a decode step run past the pool");
                self.write(block, offset, input);
                digest(&self.history(t))
            })
            .collect()
    }
    fn forward_batched_greedy_window(&mut self, _: &mut [&mut BlockTable], _: &[u32], _: usize) -> Vec<Vec<u32>> {
        unreachable!("window capacity is 1")
    }
    fn forward_batched_topk(&mut self, _: &mut [&mut BlockTable], _: &[u32], _: usize) -> Vec<Vec<(u32, f32)>> {
        unreachable!("these requests decode greedily")
    }
    fn topk_capacity(&self) -> usize {
        1
    }
    fn prefix_stats(&self) -> (u64, u64, usize) {
        self.prefix.stats()
    }
    fn device_stats(&self) -> Option<gpu_core::DeviceStats> {
        None
    }
    fn kv_pool_bytes(&self) -> u64 {
        0
    }
    fn kv_pool_capacity_tokens(&self) -> u64 {
        self.alloc.num_blocks() as u64 * BLOCK as u64
    }
    fn decode_window_capacity(&self) -> usize {
        1
    }
}


fn prompt() -> Vec<u32> {
    (0..40u32).map(|i| (i * 3 + 1) % VOCAB as u32).collect()
}

/// Run `submission` to completion: its tokens, and what it reports having served from the cache.
fn serve(sched: &mut Scheduler<Mock>, submission: Submission) -> (Vec<u32>, Completion) {
    let id = sched.submit_with(submission);
    let (mut out, mut meta) = (None, None);
    let mut steps = 0;
    while sched.pending() {
        let report = sched.step_report();
        meta = meta.or_else(|| report.completed_meta.iter().find(|(done, _)| *done == id).map(|(_, m)| *m));
        out = out.or_else(|| report.completed.into_iter().find(|(done, _)| *done == id).map(|(_, toks)| toks));
        steps += 1;
        assert!(steps < 1_000, "the scheduler stopped making progress");
    }
    (out.expect("finished"), meta.expect("reports its metadata"))
}

fn ask(sched: &mut Scheduler<Mock>, scope: &str) -> (Vec<u32>, Completion) {
    let domain = sched.domain_of(scope);
    serve(sched, Submission { domain, ..Submission::new(Request { prompt: prompt(), max_new: 4, stop: Vec::new() }) })
}

#[brain_testutil::test]
fn two_domains_sending_the_same_prompt_never_hit_each_other() {
    let mut sched = Scheduler::new(Mock::new(64), 4);
    let (alice_first, alice_meta) = ask(&mut sched, "alice");
    assert_eq!(alice_meta.cached_tokens, 0, "nothing was cached for the first prompt");
    let (hits, _, cached_blocks) = sched.prefix_stats();
    assert_eq!((hits, cached_blocks), (0, 10));

    let (bob_first, bob_meta) = ask(&mut sched, "bob");
    assert_eq!(bob_meta.cached_tokens, 0, "bob's response reports no cached tokens for alice's prompt");
    assert_eq!(sched.prefix_stats().0, 0, "no reuse counter moved for bob");
    assert_eq!(sched.prefix_stats().2, 20, "bob filled blocks of his own beside alice's");
    assert_eq!(bob_first, alice_first, "isolation changes no token");
    assert_eq!(sched.decoder_mut().crossings, 0, "no block was adopted across domains");
}

#[brain_testutil::test]
fn a_domain_hits_its_own_earlier_prompt() {
    let mut sched = Scheduler::new(Mock::new(64), 4);
    let (first, _) = ask(&mut sched, "alice");
    ask(&mut sched, "bob");
    let (again, meta) = ask(&mut sched, "alice");
    assert_eq!(meta.cached_tokens, 36, "alice resumes from her own cached blocks, less the last token");
    assert_eq!(sched.prefix_stats().0, 36, "and only hers are counted");
    assert_eq!(again, first, "a hit yields the cold run's tokens");
    assert_eq!(sched.decoder_mut().crossings, 0);
}

#[brain_testutil::test]
fn unnamed_callers_share_the_default_domain_as_before() {
    let mut sched = Scheduler::new(Mock::new(64), 4);
    let plain = |sched: &mut Scheduler<Mock>| {
        let id = sched.submit(Request { prompt: prompt(), max_new: 4, stop: Vec::new() });
        sched.run().remove(&id).expect("finished")
    };
    let first = plain(&mut sched);
    assert_eq!(plain(&mut sched), first);
    assert_eq!(sched.prefix_stats().0, 36, "submit() is the shared domain");
    let (_, meta) = ask(&mut sched, "");
    assert_eq!(meta.cached_tokens, 36, "an empty caller scope is the shared domain too");
    let (_, meta) = ask(&mut sched, "alice");
    assert_eq!(meta.cached_tokens, 0, "a named caller is not");
}

/// A domain's flood of one prompt, then another domain's: the second finds nothing even while the first's
/// sequences are still running and holding their blocks.
#[brain_testutil::test]
fn concurrent_sequences_of_two_domains_share_no_block() {
    let mut sched = Scheduler::new(Mock::new(64), 4);
    let (alice, bob) = (sched.domain_of("alice"), sched.domain_of("bob"));
    let a = sched.submit_with(Submission { domain: alice, ..Submission::new(Request { prompt: prompt(), max_new: 8, stop: Vec::new() }) });
    sched.step_report();
    let b = sched.submit_with(Submission { domain: bob, ..Submission::new(Request { prompt: prompt(), max_new: 8, stop: Vec::new() }) });
    let done = sched.run();
    assert_eq!(done[&a], done[&b]);
    assert_eq!(sched.prefix_stats().0, 0, "bob joined while alice's prompt was live and still hit nothing");
    assert_eq!(sched.decoder_mut().crossings, 0);
}
