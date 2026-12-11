// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
// Swedish Embedded AB implements solutions for serving hybrid recurrent and sparse-attention language models to many
// users at once for its clients. If your team needs expertise in continuous batching and prefix reuse on the GPUs you
// already own then you can procure our services by sending an email to info@swedishembedded.com.

//! The device forward as a serving engine: [`Engine`] implements the shared continuous-batching seam
//! (`model::serve::PagedDecoder`), so `model::serve::Scheduler` drives Qwen4 as it drives every other decoder
//! (admission, chunked prefill, decode, cancellation, sampling over the returned candidates, the step timeline).
//!
//! # The sequence state
//!
//! A sequence's state is one [`DeviceState`]: every Gated DeltaNet layer's recurrent state and convolution window, every
//! QSA layer's rotated keys, values and indexer keys (raw and pooled), and every PLE layer's convolution window and
//! N-gram history. It is created when the sequence's prefill starts, recorded under the sequence's state row
//! (`BlockTable::state_row`) and dropped when the table is released. The shared block allocator does the token
//! accounting the scheduler admits by: a sequence holds the blocks its tokens cover, which is what its QSA cache grows
//! with (the recurrent part is fixed per sequence and charged by [`Engine::state_bytes`]).
//!
//! # Prefix reuse
//!
//! A recurrent layer resumes a prefix only from the state exactly after it, so the prefix cache keeps snapshots:
//! when a prefill completes, a device copy of the state is filed under the prompt (and its namespace), with the last
//! row's logits; a later prompt that starts with a cached prompt resumes from a copy of that snapshot and prefills only
//! the rest (a prompt equal to a cached one needs no compute). Entries are exact token prefixes, at most
//! [`EngineOptions::prefix_entries`] of them, evicted least recently used; each holds the blocks its tokens cover, so
//! the pool accounts for it and [`PagedDecoder::reclaim_prefix`] gives them back.
//!
//! # Scope
//!
//! A decode step is one batched forward over every running sequence (`Qwen4Device::forward_last_batch`: the rows
//! stacked, every weight read once per step, each sequence's GDN, QSA and PLE state read and advanced in place); a
//! prefill runs one sequence's chunk of at most [`EngineOptions::prefill_chunk`] tokens. The model may be split by
//! layer range over several cards. Not built: speculative decoding, adapters, scoring passes.

use std::collections::HashMap;

use model::paged::{BlockAllocator, BlockTable, KvNamespace};
use model::serve::{PagedDecoder, PrefillProgress};

use crate::config::TextConfig;
use crate::device::{DeviceState, Qwen4Device};
use crate::weights::Weights;

/// Positions one block of the token accounting spans.
pub const BLOCK_TOKENS: u32 = 16;

/// Candidates a decode step's top-k list holds at most.
const TOPK_CAPACITY: usize = 64;

/// How an engine is sized.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineOptions {
    /// The longest `prompt + generated` sequence.
    pub max_seq_len: u32,
    /// Sequences resident at once.
    pub max_batch: u32,
    /// Prompt tokens one prefill call runs at most.
    pub prefill_chunk: u32,
    /// Prompt snapshots the prefix cache keeps (0 turns reuse off).
    pub prefix_entries: u32,
}

impl EngineOptions {
    /// `max_batch` sequences of up to `max_seq_len` tokens, prefilled 512 tokens at a time, four cached prompts.
    pub fn new(max_seq_len: u32, max_batch: u32) -> EngineOptions {
        EngineOptions { max_seq_len, max_batch, prefill_chunk: 512, prefix_entries: 4 }
    }

    /// Blocks of the token pool: every resident sequence at full length, and every cached prompt.
    fn pool_blocks(&self) -> u32 {
        let per_seq = self.max_seq_len.div_ceil(BLOCK_TOKENS);
        per_seq.saturating_mul(self.max_batch + self.prefix_entries)
    }
}

/// Device bytes the activations of one forward call hold beside the weights and the states: a prefill chunk's rows
/// through one layer at a time (the streams and their normalized copies, the mixer's projections, the expert slots), a
/// factor of two of margin, and the last row's logits.
pub fn activation_bytes(text: &TextConfig, opts: &EngineOptions) -> u64 {
    let rows = u64::from(opts.prefill_chunk);
    let streams = (text.hc.count * text.hidden_size) as u64;
    let slots = (text.moe.num_experts_per_tok * text.moe.moe_intermediate_size * 3) as u64;
    let mixer = (4 * text.hidden_size) as u64;
    2 * 4 * rows * (6 * streams + slots + mixer) + 4 * text.vocab_size as u64
}

/// A sequence in flight.
struct Seq {
    state: DeviceState,
    /// Prompt tokens already in the state.
    consumed: usize,
}

/// A cached prompt: its tokens, the state after them, the last row's logits and the blocks it is charged.
struct PrefixEntry {
    namespace: KvNamespace,
    tokens: Vec<u32>,
    state: DeviceState,
    logits: Vec<f32>,
    table: BlockTable,
    used: u64,
}

/// The device forward behind `model::serve::Scheduler` (module documentation).
pub struct Engine<W: Weights> {
    model: Qwen4Device<W>,
    opts: EngineOptions,
    alloc: BlockAllocator,
    seqs: HashMap<u32, Seq>,
    free_rows: Vec<u32>,
    prefix: Vec<PrefixEntry>,
    /// Prompt tokens served from the prefix cache, and prompt tokens prefilled, over the engine's life.
    hits: u64,
    misses: u64,
    clock: u64,
}

impl<W: Weights> Engine<W> {
    pub fn new(model: Qwen4Device<W>, opts: EngineOptions) -> Result<Engine<W>, String> {
        if opts.max_batch == 0 || opts.max_seq_len == 0 || opts.prefill_chunk == 0 {
            return Err(format!("qwen4exp serve: {opts:?} serves nothing"));
        }
        let alloc = BlockAllocator::new(opts.pool_blocks(), BLOCK_TOKENS);
        Ok(Engine { model, opts, alloc, seqs: HashMap::new(), free_rows: (0..opts.max_batch).rev().collect(), prefix: Vec::new(), hits: 0, misses: 0, clock: 0 })
    }

    pub fn model(&self) -> &Qwen4Device<W> {
        &self.model
    }

    pub fn options(&self) -> &EngineOptions {
        &self.opts
    }

    /// Device bytes one sequence's state holds at `tokens` tokens ([`Qwen4Device::state_bytes`]).
    pub fn state_bytes(&self, tokens: u32) -> u64 {
        self.model.state_bytes(tokens as usize)
    }

    /// The sequence `table` runs, its state created (or resumed from the longest cached prefix of `prompt`) when the
    /// table has none yet.
    fn sequence(&mut self, table: &mut BlockTable, prompt: &[u32]) -> u32 {
        if let Some(row) = table.state_row() {
            return row;
        }
        let row = self.free_rows.pop().unwrap_or_else(|| panic!("qwen4exp serve: more than {} sequences at once", self.opts.max_batch));
        table.set_state_row(row);
        let (state, consumed) = match self.longest_prefix(table.kv_namespace(), prompt) {
            Some(i) => {
                self.clock += 1;
                let entry = &mut self.prefix[i];
                entry.used = self.clock;
                let n = entry.tokens.len();
                table.mark_cached(n as u32);
                self.hits += n as u64;
                (self.model.fork_state(&self.prefix[i].state), n)
            }
            None => (self.model.fresh_state(), 0),
        };
        self.seqs.insert(row, Seq { state, consumed });
        row
    }

    /// The cached prompt that is the longest prefix of `prompt` under `namespace` (all of it, or less).
    fn longest_prefix(&self, namespace: KvNamespace, prompt: &[u32]) -> Option<usize> {
        self.prefix.iter().enumerate().filter(|(_, e)| e.namespace == namespace && prompt.starts_with(&e.tokens)).max_by_key(|(_, e)| e.tokens.len()).map(|(i, _)| i)
    }

    /// File the state after `prompt` (copied) with its last logits, evicting the least recently used entry when full.
    fn remember(&mut self, namespace: KvNamespace, prompt: &[u32], state: &DeviceState, logits: &[f32]) {
        if self.opts.prefix_entries == 0 || self.prefix.iter().any(|e| e.namespace == namespace && e.tokens == prompt) {
            return;
        }
        if self.prefix.len() as u32 >= self.opts.prefix_entries {
            self.evict_lru();
        }
        let mut table = BlockTable::with_namespace(namespace);
        if table.reserve(prompt.len() as u32, &mut self.alloc).is_err() {
            // The pool is held by live sequences: the prompt is not cached.
            table.release(&mut self.alloc);
            return;
        }
        self.clock += 1;
        self.prefix.push(PrefixEntry { namespace, tokens: prompt.to_vec(), state: self.model.fork_state(state), logits: logits.to_vec(), table, used: self.clock });
    }

    /// Drop the least recently used cached prompt; the blocks it frees.
    fn evict_lru(&mut self) -> u32 {
        let Some(i) = self.prefix.iter().enumerate().min_by_key(|(_, e)| e.used).map(|(i, _)| i) else { return 0 };
        let mut entry = self.prefix.swap_remove(i);
        let blocks = entry.table.blocks().len() as u32;
        entry.table.release(&mut self.alloc);
        blocks
    }

    /// One decoded token for each `(table, input)`, every sequence in one batched forward: the next-token logits of
    /// every sequence.
    fn decode(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32]) -> Vec<Vec<f32>> {
        assert_eq!(tables.len(), inputs.len(), "qwen4exp serve: one input per sequence");
        let rows: Vec<u32> = tables
            .iter_mut()
            .map(|table| {
                table.append_or_raise(&mut self.alloc);
                table.state_row().expect("a decoding sequence was prefilled")
            })
            .collect();
        // The states leave the map for the call (one forward borrows them all) and go back after it.
        let mut seqs: Vec<Seq> = rows.iter().map(|row| self.seqs.remove(row).expect("a decoding sequence has a state")).collect();
        let tokens: Vec<&[u32]> = inputs.chunks(1).collect();
        let logits = {
            let mut states: Vec<&mut DeviceState> = seqs.iter_mut().map(|s| &mut s.state).collect();
            self.model.forward_last_batch(&mut states, &tokens)
        };
        self.seqs.extend(rows.into_iter().zip(seqs));
        logits.unwrap_or_else(|e| panic!("qwen4exp serve: {e}"))
    }
}

/// The ids of the `k` largest logits, best first, with their values.
fn top_k(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    let k = k.min(idx.len());
    let better = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]).then(a.cmp(b));
    if k < idx.len() {
        idx.select_nth_unstable_by(k, better);
        idx.truncate(k);
    }
    idx.sort_by(better);
    idx.into_iter().map(|i| (i, logits[i as usize])).collect()
}

impl<W: Weights> PagedDecoder for Engine<W> {
    fn alloc_mut(&mut self) -> &mut BlockAllocator {
        &mut self.alloc
    }

    fn max_prefill_tokens(&self) -> u32 {
        self.opts.prefill_chunk
    }

    fn max_batch(&self) -> Option<usize> {
        Some(self.opts.max_batch as usize)
    }

    fn free_blocks(&self) -> u32 {
        self.alloc.free_blocks()
    }

    fn max_seq_len(&self) -> usize {
        self.opts.max_seq_len as usize
    }

    fn vocab(&self) -> usize {
        self.model.text().vocab_size
    }

    fn blocks_for(&self, tokens: u32) -> u32 {
        tokens.div_ceil(BLOCK_TOKENS)
    }

    fn cached_prefix_blocks(&self, prompt: &[u32], adapter: Option<model::serve::AdapterId>) -> u32 {
        // A resumed prompt copies the snapshot's state, it adopts none of the entry's blocks.
        let _ = (prompt, adapter);
        0
    }

    fn reclaim_prefix(&mut self, want: u32) -> u32 {
        let mut freed = 0;
        while freed < want && !self.prefix.is_empty() {
            freed += self.evict_lru();
        }
        freed
    }

    fn release_table(&mut self, t: &mut BlockTable) {
        if let Some(row) = t.take_state_row() {
            self.seqs.remove(&row);
            self.free_rows.push(row);
        }
        t.release(&mut self.alloc);
    }

    fn prefill(&mut self, table: &mut BlockTable, prompt: &[u32]) -> Vec<f32> {
        loop {
            if let PrefillProgress::Done(logits) = self.prefill_chunk(table, prompt, self.opts.prefill_chunk as usize) {
                return logits;
            }
        }
    }

    fn prefill_chunk(&mut self, table: &mut BlockTable, prompt: &[u32], budget: usize) -> PrefillProgress {
        assert!(!prompt.is_empty(), "qwen4exp serve: an empty prompt");
        // What this call reads in counts from where the scheduler stands: nothing yet for a new sequence (a resumed
        // prefix is read in by this call), the tokens already in the state otherwise.
        let before = if table.state_row().is_none() { 0 } else { self.seqs[&table.state_row().expect("checked")].consumed };
        let row = self.sequence(table, prompt);
        let (consumed, cached_logits) = {
            let seq = &self.seqs[&row];
            let cached = (seq.consumed == prompt.len()).then(|| self.longest_prefix(table.kv_namespace(), prompt).map(|i| self.prefix[i].logits.clone())).flatten();
            (seq.consumed, cached)
        };
        if consumed == prompt.len() {
            // The whole prompt was cached: its logits are the entry's.
            table.reserve_or_raise(prompt.len() as u32 - table.len(), &mut self.alloc);
            return PrefillProgress::Done(cached_logits.expect("a fully cached prompt has its entry"));
        }
        let take = budget.max(1).min(self.opts.prefill_chunk as usize).min(prompt.len() - consumed);
        let chunk = &prompt[consumed..consumed + take];
        // The blocks of the cached part and of this chunk.
        let want = (consumed + take) as u32;
        table.reserve_or_raise(want - table.len().min(want), &mut self.alloc);
        let seq = self.seqs.get_mut(&row).expect("the sequence was just created");
        let logits = self.model.forward_last(&mut seq.state, chunk).unwrap_or_else(|e| panic!("qwen4exp serve: {e}"));
        seq.consumed += take;
        self.misses += take as u64;
        if seq.consumed < prompt.len() {
            return PrefillProgress::Partial { consumed: seq.consumed - before };
        }
        let namespace = table.kv_namespace();
        let state = std::mem::replace(&mut self.seqs.get_mut(&row).expect("live").state, self.model.fresh_state());
        self.remember(namespace, prompt, &state, &logits);
        self.seqs.get_mut(&row).expect("live").state = state;
        PrefillProgress::Done(logits)
    }

    /// The prefill's "hidden state" is the last row's logits already.
    fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        hidden.to_vec()
    }

    fn forward_batched_greedy(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32]) -> Vec<u32> {
        self.decode(tables, inputs).iter().map(|row| top_k(row, 1)[0].0).collect()
    }

    fn forward_batched_greedy_window(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32], k: usize) -> Vec<Vec<u32>> {
        assert!(k <= 1, "qwen4exp serve: the decode window is one step");
        self.forward_batched_greedy(tables, inputs).into_iter().map(|t| vec![t]).collect()
    }

    fn prefix_stats(&self) -> (u64, u64, usize) {
        (self.hits, self.misses, self.prefix.iter().map(|e| e.table.blocks().len()).sum())
    }

    fn device_stats(&self) -> Option<gpu_core::DeviceStats> {
        None
    }

    fn kv_pool_bytes(&self) -> u64 {
        u64::from(self.opts.max_batch) * self.state_bytes(self.opts.max_seq_len)
    }

    fn kv_pool_capacity_tokens(&self) -> u64 {
        u64::from(self.alloc.num_blocks()) * u64::from(BLOCK_TOKENS)
    }

    fn decode_window_capacity(&self) -> usize {
        1
    }

    fn forward_batched_topk(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32], k: usize) -> Vec<Vec<(u32, f32)>> {
        self.decode(tables, inputs).iter().map(|row| top_k(row, k.min(TOPK_CAPACITY))).collect()
    }

    fn topk_capacity(&self) -> usize {
        TOPK_CAPACITY
    }

    fn full_row_readback(&self) -> bool {
        true
    }

    fn forward_batched_logit_rows(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32]) -> Vec<Vec<f32>> {
        self.decode(tables, inputs)
    }
}
