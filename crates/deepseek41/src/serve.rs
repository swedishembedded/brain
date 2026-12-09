// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! The forward as a serving engine: [`Engine`] implements the shared continuous-batching seam
//! (`model::serve::PagedDecoder`), so `model::serve::Scheduler` drives it as it drives every other decoder (admission,
//! batched decode, cancellation, sampling over the returned candidates, the step timeline).
//!
//! Every decode step is one [`Model::forward_batch`] call over all running sequences, and the prompts admitted in one
//! scheduler iteration are prefilled together in one call. Each sequence keeps its own [`Cache`] (window rings,
//! compressor carries, compressed KV and index keys), created at admission for the engine's longest sequence and keyed
//! by the sequence's first block; the shared block allocator does the token accounting the scheduler admits by, and
//! [`Engine::max_batch`] bounds how many caches the caller's device budget holds. The reference supports neither chunked
//! prefill nor prefix reuse (a cache's compressor and indexer state follow its whole history), so a prompt goes in whole
//! and nothing is shared between sequences.

use std::collections::HashMap;

use model::paged::{BlockAllocator, BlockTable};
use model::serve::{PagedDecoder, PrefillJob, PrefillProgress};

use crate::forward::{BatchSeq, Cache, Model};

/// Positions one block of the token accounting spans.
const BLOCK: u32 = 16;

/// The forward behind `model::serve::Scheduler` (module documentation).
pub struct Engine<'g> {
    model: Model<'g>,
    alloc: BlockAllocator,
    /// The longest sequence (prompt and generated tokens) a cache holds.
    max_seq: usize,
    /// The most sequences whose caches the device budget holds at once.
    max_batch: usize,
    /// Each running sequence's cache, by its table's first block.
    caches: HashMap<u32, Cache>,
}

impl<'g> Engine<'g> {
    /// Serve `model` with sequences of up to `max_seq` positions and their caches within `kv_bytes` of device memory
    /// (the caller's budget, from the device's measured free memory). `Err` when not even one sequence fits.
    pub fn new(model: Model<'g>, max_seq: usize, kv_bytes: u64) -> Result<Engine<'g>, String> {
        let per = model.cache_bytes(max_seq).max(1);
        let max_batch = (kv_bytes / per) as usize;
        if max_batch == 0 || max_seq == 0 {
            return Err(format!("deepseek41 serve: a sequence of {max_seq} positions takes {per} bytes of cache, the budget is {kv_bytes}"));
        }
        let blocks = (max_seq as u32).div_ceil(BLOCK).saturating_mul(max_batch as u32);
        Ok(Engine { model, alloc: BlockAllocator::new(blocks, BLOCK), max_seq, max_batch, caches: HashMap::new() })
    }

    pub fn model(&self) -> &Model<'g> {
        &self.model
    }

    /// Run one call over `tables` (each with the tokens it brings), taking every table's cache out of the map for the
    /// call and putting it back after. A table without a cache yet starts a sequence.
    fn run(&mut self, tables: &[u32], tokens: &[&[u32]]) -> Vec<Vec<f32>> {
        let mut caches: Vec<Cache> = tables.iter().map(|k| self.caches.remove(k).unwrap_or_else(|| self.model.cache(self.max_seq))).collect();
        let mut seqs: Vec<BatchSeq> = caches.iter_mut().zip(tokens).map(|(cache, tokens)| BatchSeq { cache, tokens }).collect();
        let out = self.model.forward_batch(&mut seqs, None).unwrap_or_else(|e| panic!("deepseek41 serve: {e}"));
        drop(seqs);
        for (k, c) in tables.iter().zip(caches) {
            self.caches.insert(*k, c);
        }
        out
    }

    /// One decode step: every table takes one more position, then one call over all of them.
    fn decode(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32]) -> Vec<Vec<f32>> {
        let keys: Vec<u32> = tables
            .iter_mut()
            .map(|t| {
                t.append(&mut self.alloc).unwrap_or_else(|e| panic!("deepseek41 serve: the scheduler ran a sequence the pool cannot extend: {e}"));
                t.blocks()[0]
            })
            .collect();
        let toks: Vec<[u32; 1]> = inputs.iter().map(|&t| [t]).collect();
        let refs: Vec<&[u32]> = toks.iter().map(|t| &t[..]).collect();
        self.run(&keys, &refs)
    }
}

/// The `k` largest logits of `row`, best first (ties: the lower id).
fn topk(row: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut ids: Vec<u32> = (0..row.len() as u32).collect();
    let k = k.min(ids.len());
    if k == 0 {
        return Vec::new();
    }
    let by = |a: &u32, b: &u32| row[*b as usize].total_cmp(&row[*a as usize]).then(a.cmp(b));
    ids.select_nth_unstable_by(k - 1, by);
    ids.truncate(k);
    ids.sort_by(by);
    ids.into_iter().map(|i| (i, row[i as usize])).collect()
}

impl PagedDecoder for Engine<'_> {
    fn alloc_mut(&mut self) -> &mut BlockAllocator {
        &mut self.alloc
    }

    /// A prompt goes in whole (no chunked prefill in the reference).
    fn max_prefill_tokens(&self) -> u32 {
        self.max_seq as u32
    }

    fn max_batch(&self) -> Option<usize> {
        Some(self.max_batch)
    }

    fn free_blocks(&self) -> u32 {
        self.alloc.free_blocks()
    }

    fn max_seq_len(&self) -> usize {
        self.max_seq
    }

    fn vocab(&self) -> usize {
        self.model.cfg.vocab as usize
    }

    fn blocks_for(&self, tokens: u32) -> u32 {
        tokens.div_ceil(BLOCK)
    }

    fn reclaim_prefix(&mut self, _want: u32) -> u32 {
        0
    }

    fn release_table(&mut self, t: &mut BlockTable) {
        if let Some(b) = t.blocks().first() {
            self.caches.remove(b);
        }
        t.release(&mut self.alloc);
    }

    /// The prompt's last logits (the "hidden state" [`PagedDecoder::logits`] reads is the logits row itself).
    fn prefill(&mut self, table: &mut BlockTable, prompt: &[u32]) -> Vec<f32> {
        match self.prefill_chunks(&mut [PrefillJob { table, prompt, budget: prompt.len(), embeds: None }]).pop() {
            Some(PrefillProgress::Done(h)) => h,
            _ => unreachable!("a prompt goes in whole"),
        }
    }

    /// Every job's whole prompt in one call.
    fn prefill_chunks(&mut self, jobs: &mut [PrefillJob<'_>]) -> Vec<PrefillProgress> {
        let mut keys = Vec::with_capacity(jobs.len());
        for j in jobs.iter_mut() {
            assert!(j.embeds.is_none(), "deepseek41 serve: the text forward takes no embedding rows");
            assert_eq!(j.table.len(), 0, "deepseek41 serve: a prompt goes in whole, from its first position");
            j.table.reserve(j.prompt.len() as u32, &mut self.alloc).unwrap_or_else(|e| panic!("deepseek41 serve: the scheduler admitted a prompt the pool cannot hold: {e}"));
            keys.push(j.table.blocks()[0]);
        }
        let prompts: Vec<&[u32]> = jobs.iter().map(|j| j.prompt).collect();
        self.run(&keys, &prompts).into_iter().map(PrefillProgress::Done).collect()
    }

    fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        hidden.to_vec()
    }

    fn forward_batched_greedy(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32]) -> Vec<u32> {
        self.decode(tables, inputs).iter().map(|row| model::hostmath::argmax_row(row) as u32).collect()
    }

    /// `k` greedy steps, one call each (the forward has no on-device window; the capacity is 1).
    fn forward_batched_greedy_window(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32], k: usize) -> Vec<Vec<u32>> {
        let mut out: Vec<Vec<u32>> = vec![Vec::new(); inputs.len()];
        let mut next = inputs.to_vec();
        for _ in 0..k {
            next = self.forward_batched_greedy(tables, &next);
            for (o, &t) in out.iter_mut().zip(&next) {
                o.push(t);
            }
        }
        out
    }

    fn prefix_stats(&self) -> (u64, u64, usize) {
        (0, 0, 0)
    }

    fn device_stats(&self) -> Option<gpu_core::DeviceStats> {
        None
    }

    fn kv_pool_bytes(&self) -> u64 {
        self.model.cache_bytes(self.max_seq) * self.max_batch as u64
    }

    fn kv_pool_capacity_tokens(&self) -> u64 {
        u64::from(self.alloc.num_blocks()) * u64::from(BLOCK)
    }

    fn decode_window_capacity(&self) -> usize {
        1
    }

    fn forward_batched_topk(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32], k: usize) -> Vec<Vec<(u32, f32)>> {
        let k = k.min(self.topk_capacity());
        self.decode(tables, inputs).iter().map(|row| topk(row, k)).collect()
    }

    /// Candidates are taken from the whole logits row on the host, so any `k` up to the vocabulary is honoured.
    fn topk_capacity(&self) -> usize {
        self.model.cfg.vocab as usize
    }

    /// A decode step's logits come back as whole rows already ([`Engine::decode`]), so a request the candidate list
    /// cannot answer exactly (a wide nucleus, `min_p`, penalties) is sampled from the row itself.
    fn full_row_readback(&self) -> bool {
        true
    }

    fn forward_batched_logit_rows(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32]) -> Vec<Vec<f32>> {
        self.decode(tables, inputs)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn candidates_come_best_first_with_ties_to_the_lower_id() {
        assert_eq!(super::topk(&[0.5, 2.0, 2.0, -1.0, 3.0], 3), vec![(4, 3.0), (1, 2.0), (2, 2.0)]);
        assert_eq!(super::topk(&[1.0], 4), vec![(0, 1.0)]);
    }
}
