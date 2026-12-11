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
//! # Speculative decoding
//!
//! The engine verifies proposals through the scheduler's speculation hooks (`model::serve::speculate`): a verify step is
//! one batched forward over each sequence's next input and its proposals (`Qwen4Device::forward_verify`: the Gated
//! DeltaNet rows decode steps one row at a time, the QSA and PLE rows a chunk), every row's logits returned, and
//! [`PagedDecoder::commit_verified`] returns each sequence to the state after its kept rows (the per-row Gated DeltaNet
//! and PLE states the verify kept, the QSA caches cut). Proposals come from the scheduler's drafter or, with an MTP
//! head attached to the model (`Qwen4Device::attach_mtp`), from the head: every row the target runs (prompt chunks,
//! decode steps, kept verify rows) is also run through the head paired with the target's streams (its catch-up), so a
//! draft step starts from the last streams and the next token, chained [`EngineOptions::spec_draft`] deep at most. A
//! sequence whose prefill began while the scheduler had drafter preparation off (`set_spec_prefill`) has no head state
//! and decodes without drafts. Greedy output equals plain decoding token for token up to the reduction order of the
//! batched products (as for any batch); a sampled request is settled by the shared module's rejection sampling over
//! whole logits rows.
//!
//! # Scope
//!
//! A decode step is one batched forward over every running sequence (`Qwen4Device::forward_last_batch`: the rows
//! stacked, every weight read once per step, each sequence's GDN, QSA and PLE state read and advanced in place); a
//! prefill runs one sequence's chunk of at most [`EngineOptions::prefill_chunk`] tokens. The model may be split by
//! layer range over several cards. Not built: adapters, scoring passes.

use std::collections::HashMap;

use model::paged::{BlockAllocator, BlockTable, KvNamespace};
use model::serve::{PagedDecoder, PrefillProgress};

use crate::config::TextConfig;
use crate::device::{DeviceState, HeadSeq, Qwen4Device, Verified};
use crate::weights::Weights;

/// Positions one block of the token accounting spans.
pub const BLOCK_TOKENS: u32 = 16;

/// Candidates a decode step's top-k list holds at most.
const TOPK_CAPACITY: usize = 64;

/// Proposals a sequence verifies at most per step unless configured otherwise.
pub const DEFAULT_SPEC_DRAFT: u32 = 3;

/// The longest draft a verify takes: the scheduler's window bound.
pub const MAX_SPEC_DRAFT: u32 = 7;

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
    /// Proposals a sequence verifies at most per step (0: the engine does not speculate; at most [`MAX_SPEC_DRAFT`]).
    pub spec_draft: u32,
}

impl EngineOptions {
    /// `max_batch` sequences of up to `max_seq_len` tokens, prefilled 512 tokens at a time, four cached prompts,
    /// [`DEFAULT_SPEC_DRAFT`] proposals a step.
    pub fn new(max_seq_len: u32, max_batch: u32) -> EngineOptions {
        EngineOptions { max_seq_len, max_batch, prefill_chunk: 512, prefix_entries: 4, spec_draft: DEFAULT_SPEC_DRAFT }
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
    /// The MTP head's state, when the model has a head and the sequence's prefill prepared it.
    head: Option<HeadSeq>,
    /// Prompt tokens already in the state.
    consumed: usize,
}

/// A verify forward waiting for [`PagedDecoder::commit_verified`]: the sequences' state rows and rows, and what the
/// forward kept.
struct PendingVerify {
    rows: Vec<u32>,
    tokens: Vec<Vec<u32>>,
    verified: Verified,
}

/// A cached prompt: its tokens, the state after them, the last row's logits and the blocks it is charged.
struct PrefixEntry {
    namespace: KvNamespace,
    tokens: Vec<u32>,
    state: DeviceState,
    head: Option<HeadSeq>,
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
    /// Whether prompts that begin now prepare the MTP head (`PagedDecoder::set_spec_prefill`).
    spec_prefill: bool,
    verify: Option<PendingVerify>,
}

impl<W: Weights> Engine<W> {
    pub fn new(model: Qwen4Device<W>, opts: EngineOptions) -> Result<Engine<W>, String> {
        if opts.max_batch == 0 || opts.max_seq_len == 0 || opts.prefill_chunk == 0 {
            return Err(format!("qwen4exp serve: {opts:?} serves nothing"));
        }
        if opts.spec_draft > MAX_SPEC_DRAFT {
            return Err(format!("qwen4exp serve: {} proposals a step; a verify takes at most {MAX_SPEC_DRAFT}", opts.spec_draft));
        }
        let alloc = BlockAllocator::new(opts.pool_blocks(), BLOCK_TOKENS);
        let free_rows = (0..opts.max_batch).rev().collect();
        Ok(Engine { model, opts, alloc, seqs: HashMap::new(), free_rows, prefix: Vec::new(), hits: 0, misses: 0, clock: 0, spec_prefill: true, verify: None })
    }

    pub fn model(&self) -> &Qwen4Device<W> {
        &self.model
    }

    pub fn options(&self) -> &EngineOptions {
        &self.opts
    }

    /// Device bytes one sequence's state holds at `tokens` tokens ([`Qwen4Device::state_bytes`]), with the MTP head's
    /// cache when a head is attached.
    pub fn state_bytes(&self, tokens: u32) -> u64 {
        let head = if self.model.has_mtp() { self.model.mtp_state_bytes(tokens as usize) } else { 0 };
        self.model.state_bytes(tokens as usize) + head
    }

    /// A fresh head state for a sequence whose prefill begins now, when the model has a head and drafting is prepared.
    fn fresh_head(&self) -> Option<HeadSeq> {
        (self.model.has_mtp() && self.spec_prefill).then(|| self.model.mtp_fresh_seq())
    }

    /// Run the MTP head over the rows the target just consumed (`Qwen4Device::mtp_catch_up`) for the sequences
    /// `rows` that keep a head state: `tokens[i]` from row `starts[i]` of `streams`.
    fn catch_up(&mut self, rows: &[u32], tokens: &[&[u32]], streams: &gpu_core::DeviceBuffer, starts: &[u32]) {
        let mut heads = Vec::new();
        let (mut toks, mut from) = (Vec::new(), Vec::new());
        let mut held: Vec<(u32, HeadSeq)> = Vec::new();
        for ((&row, &t), &start) in rows.iter().zip(tokens).zip(starts) {
            if let Some(head) = self.seqs.get_mut(&row).and_then(|s| s.head.take()) {
                held.push((row, head));
                toks.push(t);
                from.push(start);
            }
        }
        if held.is_empty() {
            return;
        }
        heads.extend(held.iter_mut().map(|(_, h)| h));
        self.model.mtp_catch_up(&mut heads, &toks, streams, &from).unwrap_or_else(|e| panic!("qwen4exp serve: {e}"));
        for (row, head) in held {
            self.seqs.get_mut(&row).expect("a live sequence").head = Some(head);
        }
    }

    /// The sequence `table` runs, its state created (or resumed from the longest cached prefix of `prompt`) when the
    /// table has none yet.
    fn sequence(&mut self, table: &mut BlockTable, prompt: &[u32]) -> u32 {
        if let Some(row) = table.state_row() {
            return row;
        }
        let row = self.free_rows.pop().unwrap_or_else(|| panic!("qwen4exp serve: more than {} sequences at once", self.opts.max_batch));
        table.set_state_row(row);
        let (state, head, consumed) = match self.longest_prefix(table.kv_namespace(), prompt) {
            Some(i) => {
                self.clock += 1;
                let entry = &mut self.prefix[i];
                entry.used = self.clock;
                let n = entry.tokens.len();
                table.mark_cached(n as u32);
                self.hits += n as u64;
                let entry = &self.prefix[i];
                // A snapshot filed without a head state resumes without one: the head never saw its rows.
                let head = entry.head.as_ref().filter(|_| self.spec_prefill).map(|h| self.model.mtp_fork_seq(h));
                (self.model.fork_state(&entry.state), head, n)
            }
            None => (self.model.fresh_state(), self.fresh_head(), 0),
        };
        self.seqs.insert(row, Seq { state, head, consumed });
        row
    }

    /// The cached prompt that is the longest prefix of `prompt` under `namespace` (all of it, or less).
    fn longest_prefix(&self, namespace: KvNamespace, prompt: &[u32]) -> Option<usize> {
        self.prefix.iter().enumerate().filter(|(_, e)| e.namespace == namespace && prompt.starts_with(&e.tokens)).max_by_key(|(_, e)| e.tokens.len()).map(|(i, _)| i)
    }

    /// File the state after `prompt` (copied, with the head's) with its last logits, evicting the least recently used
    /// entry when full.
    fn remember(&mut self, namespace: KvNamespace, prompt: &[u32], state: &DeviceState, head: Option<&HeadSeq>, logits: &[f32]) {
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
        let head = head.map(|h| self.model.mtp_fork_seq(h));
        self.prefix.push(PrefixEntry { namespace, tokens: prompt.to_vec(), state: self.model.fork_state(state), head, logits: logits.to_vec(), table, used: self.clock });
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
        let with_head = seqs.iter().any(|s| s.head.is_some());
        let ran = {
            let mut states: Vec<&mut DeviceState> = seqs.iter_mut().map(|s| &mut s.state).collect();
            if with_head {
                self.model.forward_last_batch_streams(&mut states, &tokens).map(|(logits, streams)| (logits, Some(streams)))
            } else {
                self.model.forward_last_batch(&mut states, &tokens).map(|logits| (logits, None))
            }
        };
        self.seqs.extend(rows.iter().copied().zip(seqs));
        let (logits, streams) = ran.unwrap_or_else(|e| panic!("qwen4exp serve: {e}"));
        if let Some(streams) = streams {
            let starts: Vec<u32> = (0..rows.len() as u32).collect();
            self.catch_up(&rows, &tokens, &streams, &starts);
        }
        logits
    }

    /// The verify forward over `rows[i]` (sequence `i`'s next input and its proposals) appended to `tables[i]`: every
    /// row's logits per sequence; the forward waits for [`PagedDecoder::commit_verified`].
    fn verify_rows(&mut self, tables: &mut [&mut BlockTable], rows: &[Vec<u32>]) -> Vec<Vec<Vec<f32>>> {
        assert_eq!(tables.len(), rows.len(), "qwen4exp serve: one row list per sequence");
        self.verify = None;
        let state_rows: Vec<u32> = tables
            .iter_mut()
            .zip(rows)
            .map(|(table, r)| {
                table.reserve_or_raise(r.len() as u32, &mut self.alloc);
                table.state_row().expect("a verified sequence was prefilled")
            })
            .collect();
        let mut seqs: Vec<Seq> = state_rows.iter().map(|row| self.seqs.remove(row).expect("a verified sequence has a state")).collect();
        let tokens: Vec<&[u32]> = rows.iter().map(Vec::as_slice).collect();
        let verified = {
            let mut states: Vec<&mut DeviceState> = seqs.iter_mut().map(|s| &mut s.state).collect();
            self.model.forward_verify(&mut states, &tokens)
        };
        self.seqs.extend(state_rows.iter().copied().zip(seqs));
        let verified = verified.unwrap_or_else(|e| panic!("qwen4exp serve: {e}"));
        let vocab = self.model.text().vocab_size;
        let out = verified.logits.iter().map(|l| l.chunks_exact(vocab).map(<[f32]>::to_vec).collect()).collect();
        self.verify = Some(PendingVerify { rows: state_rows, tokens: rows.to_vec(), verified });
        out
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
        let logits = if seq.head.is_some() {
            let (mut logits, streams) = self.model.forward_last_batch_streams(&mut [&mut seq.state], &[chunk]).unwrap_or_else(|e| panic!("qwen4exp serve: {e}"));
            self.catch_up(&[row], &[chunk], &streams, &[0]);
            logits.remove(0)
        } else {
            self.model.forward_last(&mut seq.state, chunk).unwrap_or_else(|e| panic!("qwen4exp serve: {e}"))
        };
        let seq = self.seqs.get_mut(&row).expect("the sequence was just created");
        seq.consumed += take;
        self.misses += take as u64;
        if seq.consumed < prompt.len() {
            return PrefillProgress::Partial { consumed: seq.consumed - before };
        }
        let namespace = table.kv_namespace();
        let state = std::mem::replace(&mut self.seqs.get_mut(&row).expect("live").state, self.model.fresh_state());
        let head = self.seqs.get_mut(&row).expect("live").head.take();
        self.remember(namespace, prompt, &state, head.as_ref(), &logits);
        let seq = self.seqs.get_mut(&row).expect("live");
        (seq.state, seq.head) = (state, head);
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

    fn spec_max_draft(&self) -> usize {
        self.opts.spec_draft as usize
    }

    fn set_spec_prefill(&mut self, on: bool) {
        self.spec_prefill = on;
    }

    /// The MTP head's greedy chained drafts for the sequences that keep a head state; none for the others.
    fn draft(&mut self, queries: &[model::serve::DraftQuery], ks: &[usize]) -> Vec<Vec<u32>> {
        let mut out = vec![Vec::new(); queries.len()];
        let mut held: Vec<(usize, u32, HeadSeq)> = Vec::new();
        for (i, (q, &k)) in queries.iter().zip(ks).enumerate() {
            let row = q.table.state_row();
            if let Some((row, head)) = row.filter(|_| k > 0).and_then(|row| Some((row, self.seqs.get_mut(&row)?.head.take()?))) {
                held.push((i, row, head));
            }
        }
        if held.is_empty() {
            return out;
        }
        let next: Vec<u32> = held.iter().map(|(i, _, _)| *queries[*i].context.last().expect("a context holds the next input")).collect();
        let windows: Vec<usize> = held.iter().map(|(i, _, _)| ks[*i]).collect();
        let drafts = {
            let mut heads: Vec<&mut HeadSeq> = held.iter_mut().map(|(_, _, h)| h).collect();
            self.model.mtp_draft(&mut heads, &next, &windows)
        };
        let mut drafted = Vec::with_capacity(held.len());
        for (i, row, head) in held {
            self.seqs.get_mut(&row).expect("a live sequence").head = Some(head);
            drafted.push(i);
        }
        for (i, d) in drafted.into_iter().zip(drafts.unwrap_or_else(|e| panic!("qwen4exp serve: {e}"))) {
            out[i] = d;
        }
        out
    }

    fn forward_batched_verify(&mut self, tables: &mut [&mut BlockTable], rows: &[Vec<u32>], cands: usize) -> Vec<Vec<Vec<(u32, f32)>>> {
        let k = cands.clamp(1, TOPK_CAPACITY);
        self.verify_rows(tables, rows).iter().map(|seq| seq.iter().map(|row| top_k(row, k)).collect()).collect()
    }

    fn forward_batched_verify_logit_rows(&mut self, tables: &mut [&mut BlockTable], rows: &[Vec<u32>]) -> Vec<Vec<Vec<f32>>> {
        self.verify_rows(tables, rows)
    }

    /// Settle the pending verify: each sequence back to the state after its kept rows, and its head caught up over them.
    fn commit_verified(&mut self, tables: &mut [&mut BlockTable], keep: &[usize]) {
        let PendingVerify { rows, tokens, verified } = self.verify.take().expect("qwen4exp serve: commit_verified without a verify");
        assert_eq!(tables.len(), rows.len(), "qwen4exp serve: the commit is for the verified sequences");
        let Verified { streams, tape, .. } = verified;
        let mut seqs: Vec<Seq> = rows.iter().map(|row| self.seqs.remove(row).expect("a verified sequence has a state")).collect();
        let committed = {
            let mut states: Vec<&mut DeviceState> = seqs.iter_mut().map(|s| &mut s.state).collect();
            self.model.commit_verify(&mut states, tape, keep)
        };
        self.seqs.extend(rows.iter().copied().zip(seqs));
        committed.unwrap_or_else(|e| panic!("qwen4exp serve: {e}"));
        let starts: Vec<u32> = tokens.iter().scan(0u32, |at, t| {
            let start = *at;
            *at += t.len() as u32;
            Some(start)
        }).collect();
        let kept: Vec<&[u32]> = tokens.iter().zip(keep).map(|(t, &k)| &t[..k]).collect();
        self.catch_up(&rows, &kept, &streams, &starts);
    }
}
