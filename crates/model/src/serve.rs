// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

//! Architecture-agnostic continuous-batching scheduler over a paged KV cache.
//!
//! Everything here is generic over [`PagedDecoder`] — the seam a model's own
//! serving engine implements to plug into [`Scheduler`]: admission, batched
//! decode with an on-device window, cancellation, prefix reuse, and the
//! `StepReport` timeline `brain perf` measures TTFA/ITL from. None of it
//! depends on a specific architecture; `crates/qwen3/src/serve.rs::Engine` was
//! the first implementation; every paged engine implements it (search for
//! `impl PagedDecoder for`).
//! `qwen3::serve::Scheduler` is a type alias for `Scheduler<Engine>` so no
//! caller of the qwen-specific names needs to change.
//!
//! Adopting this for another decoder (glm, gpt, moe) means writing that
//! architecture's own paged/batched forward (its `run_batched_submit`
//! equivalent) and implementing [`PagedDecoder`] over it — admission, prefix
//! cache, batching, cancellation and streaming all come from this module for
//! free.

use std::collections::{HashMap, VecDeque};

use crate::paged::{BlockAllocator, BlockTable, DomainIds, KvDomain, KvNamespace, KvScope, BASE_KV_NAMESPACE};

mod budget;
mod draw;
mod embeds;
mod fullrow;
mod observe;
mod round_rows;
mod sampler;
mod speculate;
pub mod taps;
pub mod rows;
pub mod conformance;
pub mod visit_state;
pub use budget::{MixedLimits, StepCost};
pub use draw::{draw_key, draw_list, draw_list_cut, draw_row, draw_row_supported, draw_row_traced, draw_row_whole, draw_rows_host, mix32, support_of_cut, token_gumbel, token_uniform, Drawn, RowDraw, Supported};
pub use embeds::{ContentKey, PromptEmbeds};
pub use fullrow::{best_candidates, sample_logits_row};
pub use observe::{KvObservation, SchedulerObservation, THROUGHPUT_WINDOW_SECS};
pub use round_rows::{prefill_round_rows_for, PREFILL_ROUND_ROWS, TENSOR_CORE_PREFILL_ROUND_ROWS};
pub use sampler::{apply_processors, apply_processors_to_row, apply_processors_with, ngram_followers, DryParams, NoRepeatNgram, ProcessorState, SampleContext, ThinkingBudget, MAX_DRY_BREAKERS, MAX_NGRAM_ALLOW, MAX_THINK_CLOSE, MAX_THINK_LEAD};
pub use taps::TapPool;
use speculate::Scored;
pub use speculate::{verify_proposals, DraftQuery, Drafter, NgramDrafter, SpecPolicy, SpecStats, SpeculativeMode, Verdict};

/// `(claimable tokens, total tokens)` of `dec`'s KV pool. Claimable is the free blocks plus the blocks the prefix cache
/// holds, which it gives up when the pool needs them: once the cache has filled, free blocks alone are near zero
/// however idle the pool is. A cached block a running sequence also shares is counted, so claimable is an upper bound.
fn pool_reading<D: PagedDecoder>(dec: &mut D) -> (u64, u64) {
    let cached = dec.prefix_stats().2 as u64;
    let alloc = dec.alloc_mut();
    let block = alloc.block_size() as u64;
    let total = alloc.num_blocks() as u64;
    ((alloc.free_blocks() as u64 + cached).min(total) * block, total * block)
}

/// The seam a model's paged serving engine implements. Every method mirrors
/// one qwen `Engine` method the [`Scheduler`] used to call directly (see
/// `crates/qwen3/src/serve.rs`'s `impl PagedDecoder for Engine`) — this trait
/// is the exact set [`Scheduler`] needs and nothing more.
pub trait PagedDecoder {
    /// Mutable access to the block allocator, for callers (here, [`Scheduler`])
    /// that must pass it alongside a [`BlockTable`] to a paged-cache operation
    /// (`BlockTable::truncate`/`reserve`) the decoder itself doesn't wrap.
    fn alloc_mut(&mut self) -> &mut BlockAllocator;

    /// Max prompt tokens the engine will prefill in one scheduler iteration
    /// before yielding to decode — the default per-iteration prefill budget.
    fn max_prefill_tokens(&self) -> u32;

    /// The most sequences one decode step carries, or `None` (the default) when
    /// it is not bounded by the decoder's own buffers. [`Scheduler::new`] never
    /// runs more sequences than this, whatever `max_running` it is given.
    fn max_batch(&self) -> Option<usize> {
        None
    }

    /// Get every decode step of up to `max_rows` rows ready before the first request (record its replay where the
    /// decoder replays steps), so the first step at each new row count does not leave the device idle while the host
    /// records it. [`Scheduler::new`] calls it once. The default does nothing.
    fn prepare_decode(&mut self, max_rows: usize) {
        let _ = max_rows;
    }

    /// KV blocks currently free in the pool.
    fn free_blocks(&self) -> u32;

    /// The bytes the device could allocate right now, as its driver reports them, or `None` (the default) for a
    /// decoder that cannot ask. After an out-of-memory failure the scheduler reads it to tell a card that gained
    /// memory since (another resident or process gave some back), whose batch it then gives back at once, from a card
    /// whose limit is still the width that failed ([`MemoryPressure`]). Read only while the batch is held under its
    /// width, at most once an iteration, so it must be cheap (one driver query, no device work).
    fn device_free_bytes(&self) -> Option<u64> {
        None
    }

    /// The largest `prompt + max_new` a single sequence's capacity admits.
    fn max_seq_len(&self) -> usize;

    /// Vocabulary size — prompt tokens at or above this are rejected at
    /// admission rather than gathered out of bounds. For a decoder that declares a
    /// [`head_transform`](Self::head_transform) with a valid-vocabulary bound it is that bound, not the (padded) row
    /// count of the unembedding table.
    fn vocab(&self) -> usize;

    /// The declared transform between the head's raw logits and the logits this decoder serves: a soft cap and a bound
    /// on the valid vocabulary ([`crate::head_transform`]). The default is the identity.
    ///
    /// A decoder that declares one serves the TRANSFORMED values from every readout this trait defines: `logits`, the
    /// admission picks, the candidate lists and keyed draws of a decode step, the full rows
    /// ([`forward_batched_logit_rows`](Self::forward_batched_logit_rows), verify rows) and the rows
    /// [`score_continuation`](Self::score_continuation) scores over. A served row has exactly [`vocab`](Self::vocab)
    /// entries (the padding is cut, never merely unlikely), so no token at or above `vocab()` can be picked, drawn or
    /// assigned probability. [`crate::head_transform::HeadTransform`] has the host and device steps that produce them; the
    /// conformance suite checks the declaration against what the decoder returns.
    fn head_transform(&self) -> crate::head_transform::HeadTransform {
        crate::head_transform::HeadTransform::NONE
    }

    /// The MoE calls this decoder records, in forward order, when a sequence's table carries a routing log
    /// ([`BlockTable::routing_log_mut`]): for every position a prefill or decode step computes, each MoE call writes
    /// the experts it selected there ([`crate::routing::RoutingLog::record`]); a position served from the prefix cache
    /// is not computed and stays unrecorded. `None` (the default): the decoder does not record routing, and a caller
    /// that asks for it ([`Scheduler::record_routing`]) is refused.
    fn routing_calls(&self) -> Option<Vec<crate::routing::RouterCallShape>> {
        None
    }

    /// KV blocks needed to hold `tokens` cached positions.
    fn blocks_for(&self, tokens: u32) -> u32;

    /// Blocks of the pool a sequence takes beyond its tokens' own when its prefill starts and gives back when it ends: the
    /// memory of its recurrent-state row, for a hybrid decoder whose state and KV blocks share one pool (the decoder takes
    /// them from the allocator with `BlockAllocator::lend`, and records the row as the table's state row). Admission and the
    /// debt of a prefill that has not started charge it, so a burst of admissions does not promise the same blocks to prompts
    /// and to state rows. An upper bound is fine; the default, for a decoder whose state is not in the pool, is 0.
    fn sequence_state_blocks(&self) -> u32 {
        0
    }

    // Prefix reuse comes in two shapes, both keyed by KV scope (security domain and
    // adapter) plus exact token prefix and both counted in `prefix_stats`:
    //  * shareable KV blocks (every attention layer): `crate::paged::PrefixCache`,
    //    which the decoder consults inside `prefill` and which `reclaim_prefix`
    //    shrinks;
    //  * snapshot-at-boundary state (a recurrent layer keeps a state, not rows,
    //    so a prefix resumes only from the state exactly after it):
    //    `crate::snapshot_prefix::SnapshotPrefixCache`, the same keys and
    //    recency rule over (KV rows, state snapshot row, resume payload) entries.
    // A hybrid decoder uses both kinds' bookkeeping from the shared crate and
    // implements only the device operations (copy rows, capture and restore state).

    /// Device blocks a fresh prefill of `prompt` in `scope` would adopt
    /// from the prefix cache instead of allocating, as the cache stands now
    /// (a peek: it neither refreshes recency nor counts as a lookup). Admission
    /// charges a request only for the rest, so the next turn of a long
    /// conversation is not refused for want of room its own cached history
    /// already occupies. A block the prefill copies before writing into it is
    /// not adopted. The default, for a decoder without a prefix cache, is 0.
    fn cached_prefix_blocks(&self, prompt: &[u32], scope: KvScope) -> u32 {
        let _ = (prompt, scope);
        0
    }

    /// Reclaim up to `want` cache-only prefix blocks back to the pool (live
    /// sequences always outrank the prefix cache). Returns blocks actually freed.
    fn reclaim_prefix(&mut self, want: u32) -> u32;

    /// [`Self::reclaim_prefix`] for the admission of a request with `prompt`
    /// in `scope`: the cached blocks that very prompt is about to adopt
    /// are spared. A conversation's next turn finds its own earlier turn at
    /// the cold end of the cache (the other conversations ran since), so
    /// reclaiming in plain recency order would free exactly the blocks the
    /// request is admitted to reuse. The default spares nothing.
    fn reclaim_prefix_keeping(&mut self, want: u32, prompt: &[u32], scope: KvScope) -> u32 {
        let _ = (prompt, scope);
        self.reclaim_prefix(want)
    }

    /// [`Self::cached_prefix_blocks`] for a prompt carrying embedding rows. The placeholder tokens are not the
    /// content a cache is keyed on, so the default (a decoder whose prefix cache ignores rows) adopts none and the
    /// prompt is charged in full; a decoder that keys reuse by [`PromptEmbeds::content_key`] answers like for text.
    fn cached_prefix_blocks_embedded(&self, prompt: &[u32], scope: KvScope, embeds: &PromptEmbeds) -> u32 {
        let _ = (prompt, scope, embeds);
        0
    }

    /// [`Self::reclaim_prefix_keeping`] for a prompt carrying embedding rows; the default spares what the same
    /// tokens without rows would.
    fn reclaim_prefix_keeping_embedded(&mut self, want: u32, prompt: &[u32], scope: KvScope, embeds: &PromptEmbeds) -> u32 {
        let _ = embeds;
        self.reclaim_prefix_keeping(want, prompt, scope)
    }

    /// Release a finished/cancelled sequence's blocks back to the pool.
    fn release_table(&mut self, t: &mut BlockTable);

    /// Release a sequence that finished with `tokens` in its cache: the ids whose K/V (or state) the sequence's rows
    /// hold, in position order - its prompt and the answer it was fed back, never the last sampled id, which no step
    /// read. A decoder with a prefix cache keeps what those rows computed for a later prompt that starts with the same
    /// ids (an agent's next call replays the answer as its sampled ids, so the next prompt is this one, its answer and
    /// the turns after it): the cache takes its own reference on what it keeps, evictable like any cached prefix, and
    /// the sequence's references go back as [`Self::release_table`] gives them. `tokens` never exceeds the rows the
    /// table holds. The default keeps nothing.
    fn release_finished(&mut self, t: &mut BlockTable, tokens: &[u32]) {
        let _ = tokens;
        self.release_table(t);
    }

    /// Prefill a fresh prompt into `table`, returning the final hidden state
    /// (from which the caller samples the first token).
    fn prefill(&mut self, table: &mut BlockTable, prompt: &[u32]) -> Vec<f32>;

    /// The final hidden state at each of `positions` of `prompt` run as a
    /// fresh sequence (teacher forcing: position `t` has read `prompt[..=t]`),
    /// what scoring a held-out record reads. The default prefills each prefix
    /// on its own table and keeps its last state, so it is correct for every
    /// engine; an engine with a whole-sequence pass overrides it.
    fn hidden_at(&mut self, prompt: &[u32], positions: &[usize]) -> Vec<Vec<f32>> {
        positions
            .iter()
            .map(|&t| {
                let mut table = BlockTable::new();
                let hidden = self.prefill(&mut table, &prompt[..=t]);
                self.release_table(&mut table);
                hidden
            })
            .collect()
    }

    /// Whether [`Self::score_continuation`] is implemented. A request for a policy trace is refused up front
    /// by a decoder that cannot score, instead of after its whole generation.
    fn scores_continuations(&self) -> bool {
        false
    }

    /// Whether [`Self::score_continuation`] may run now. A decoder whose scoring pass shares device state with a prompt
    /// being read in the background answers `false` while one is, and the caller asks again after a scheduler step; the
    /// default is always ready.
    fn scoring_ready(&self) -> bool {
        true
    }

    /// The log-probability of `tokens[p]` for every `p` in `from..tokens.len()` under the FULL vocabulary
    /// distribution `softmax(logits / temperature)` the serving forward computes at position `p - 1`: one
    /// teacher-forced pass over `tokens` as a fresh sequence in `namespace` (the adapter the tokens were
    /// generated under), so the figure comes from the same weights, quantisation, adapter and KV precision that
    /// served the request. Nothing is truncated (no top-k, top-p or min-p): this is the model's distribution, not
    /// the sampler's. `1 <= from <= tokens.len()`; `temperature` is finite and positive. The sequence is released
    /// before the call returns, and the prefix cache is neither read nor written.
    ///
    /// The default is an error naming the gap ([`Self::scores_continuations`] is `false`).
    fn score_continuation(&mut self, namespace: KvNamespace, tokens: &[u32], from: usize, temperature: f32) -> Result<Vec<f32>, String> {
        let _ = (namespace, tokens, from, temperature);
        Err("this decoder cannot score a continuation: it has no teacher-forced scoring pass".to_string())
    }

    /// Whether [`Self::score_continuation_top`] is implemented. A request for a policy trace with top log-probabilities
    /// is refused up front by a decoder that cannot, instead of after its whole generation.
    fn scores_top_log_probs(&self) -> bool {
        false
    }

    /// [`Self::score_continuation`] with the sampler's top list: for every `p` in `from..tokens.len()` the figure of
    /// `tokens[p]` and the `top` most likely tokens of the same row, from [`crate::logprobs::scored_position`] on the
    /// logits row the serving forward computes at position `p - 1`. One pass, the same row for both figures, so a token
    /// that is among the top reads its top entry's number exactly. The contract of [`Self::score_continuation`] holds
    /// otherwise.
    ///
    /// The default is an error naming the gap ([`Self::scores_top_log_probs`] is `false`).
    fn score_continuation_top(&mut self, namespace: KvNamespace, tokens: &[u32], from: usize, temperature: f32, top: usize) -> Result<Vec<crate::logprobs::ScoredPosition>, String> {
        let _ = (namespace, tokens, from, temperature, top);
        Err("this decoder cannot return the top log-probabilities of a continuation: its scoring pass reports only the scored token's".to_string())
    }

    /// `logits = hidden @ head^T` for [`prefill`](Self::prefill)'s hidden
    /// state - a full `[vocab]` vector. [`admit_greedy`](Self::admit_greedy)/
    /// [`admit_topk`](Self::admit_topk) are what admission actually calls;
    /// this method is their host-side fallback (and whatever else a decoder
    /// needs a raw logits vector for) so it stays required rather than
    /// folded into the two admission methods.
    fn logits(&self, hidden: &[f32]) -> Vec<f32>;

    /// Admission's greedy pick for [`prefill`](Self::prefill)'s hidden state.
    /// The default is a plain host argmax over [`logits`](Self::logits)'s
    /// full vocabulary vector; a decoder with an on-device head
    /// (`qwen3::serve::Engine`) overrides this to never ship that vector to
    /// the host at all.
    fn admit_greedy(&self, hidden: &[f32]) -> u32 {
        crate::hostmath::argmax_row(&self.logits(hidden))
    }

    /// Admission's non-greedy candidates (token id, logit) for
    /// [`prefill`](Self::prefill)'s hidden state, best first, clamped to
    /// [`Self::topk_capacity`]. The default sorts [`logits`](Self::logits)'s
    /// full vocabulary vector on the host; a decoder with on-device top-k
    /// (`qwen3::serve::Engine`) overrides this to never ship that vector to
    /// the host at all.
    fn admit_topk(&self, hidden: &[f32], k: usize) -> Vec<(u32, f32)> {
        let mut candidates: Vec<(u32, f32)> =
            self.logits(hidden).into_iter().enumerate().map(|(i, v)| (i as u32, v)).collect();
        candidates.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        candidates.truncate(k.max(1));
        candidates
    }

    /// The largest logit gap a batching difference may flip under this decoder's numeric contract, as a fraction of the
    /// row's largest logit magnitude: two greedy tokens that the reference's logits put this close may come out the other
    /// way round when the same sequence decodes beside others, and a correctness probe accepts such a flip (and records it) instead of failing on it. 0, the default,
    /// claims that a row decodes alike whatever shares its batch, so every divergence is a failure; a decoder that
    /// rounds a row's operands by its batch's shape (tuned candidates per row class, a different activation rounding at
    /// prefill and decode widths) states the gap that rounding can move.
    fn greedy_tie_tolerance(&self) -> f32 {
        0.0
    }

    /// One batched greedy decode step over every active sequence's current
    /// input, returning each sequence's next token.
    fn forward_batched_greedy(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32]) -> Vec<u32>;

    /// The on-device decode window: `k` greedy steps per host round-trip.
    /// Returns, per sequence, the (up to `k`) tokens it produced.
    fn forward_batched_greedy_window(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32], k: usize) -> Vec<Vec<u32>>;

    /// `(tokens served from cache, tokens looked up, cached blocks)`.
    fn prefix_stats(&self) -> (u64, u64, usize);

    /// Device-op accounting (submits/dispatches/readbacks), where the backend counts it.
    fn device_stats(&self) -> Option<gpu_core::DeviceStats>;

    /// Device bytes the paged KV pool costs at this decoder's sizing — a
    /// REQUIRED method (unlike `device_stats`, which is genuinely `Option`
    /// because some backends don't count): this is an analytic quantity
    /// every `PagedDecoder` can derive from its own pool geometry, computed
    /// before any device allocation happens (so residency budgeting can use
    /// it as a prediction, not a postmortem) — see
    /// `qwen3::serve::kv_pool_bytes`, the one implementation today.
    fn kv_pool_bytes(&self) -> u64;

    /// The pool's total theoretical cached-token capacity (`num_blocks *
    /// block_size`), independent of dtype — see
    /// `qwen3::serve::Engine::kv_pool_capacity_tokens`.
    fn kv_pool_capacity_tokens(&self) -> u64;

    /// The largest `k` [`forward_batched_greedy_window`](Self::forward_batched_greedy_window)
    /// may be called with — the decoder's own on-device decode-window scratch
    /// capacity. The scheduler must never request more: it is not a tunable
    /// policy knob, it is the bound the decoder's device buffers were sized to.
    fn decode_window_capacity(&self) -> usize;

    /// One batched decode step returning, per row, its top-`k` (token id,
    /// logit) candidates, best first — for a caller doing real (non-greedy)
    /// sampling without reading back the whole `[bsz, vocab]` row. `k` is
    /// clamped to [`Self::topk_capacity`].
    fn forward_batched_topk(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32], k: usize) -> Vec<Vec<(u32, f32)>>;

    /// The largest `k` [`forward_batched_topk`](Self::forward_batched_topk) will
    /// honor — the decoder's on-device top-K extraction scratch capacity.
    fn topk_capacity(&self) -> usize;

    /// Whether this decoder can read a decode step's whole `[vocab]` logits row back
    /// ([`forward_batched_logit_rows`](Self::forward_batched_logit_rows)). The scheduler samples a request the
    /// candidate list cannot answer exactly ([`SampleParams::needs_full_row`]) from the full row when this is
    /// true; a decoder that says false keeps the candidate list, which is exact only within its
    /// [`topk_capacity`](Self::topk_capacity). The default is false.
    fn full_row_readback(&self) -> bool {
        false
    }

    /// One batched decode step returning each row's full `[vocab]` logits, in the order
    /// [`forward_batched_topk`](Self::forward_batched_topk) ranks them from: the same step with the whole row
    /// read back instead of its best `k`. Called only when [`full_row_readback`](Self::full_row_readback) is true.
    fn forward_batched_logit_rows(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32]) -> Vec<Vec<f32>> {
        let _ = (tables, inputs);
        unimplemented!("this decoder does not read its logits rows back (full_row_readback is false)")
    }

    /// Advance every sequence by one token and answer each row of a keyed step: the token `draws[i]` draws from
    /// row `i` ([`Drawn::Token`]) where it is `Some`, row `i`'s whole logits ([`Drawn::Row`]) where it is `None`.
    /// Called only when [`full_row_readback`](Self::full_row_readback) is true. The default reads every row back
    /// ([`Self::forward_batched_logit_rows`]) and draws on the CPU pool ([`draw_rows_host`]); a decoder whose logits
    /// are on a device draws there ([`crate::readout::RowDrawer`]), so only `[rows]` (token, log-probability)
    /// pairs and the `None` rows cross to the host. Either way the answer is [`draw_row`]'s.
    fn forward_batched_drawn(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32], draws: &[Option<RowDraw>]) -> Vec<Drawn> {
        let rows = self.forward_batched_logit_rows(tables, inputs);
        draw_rows_host(rows, draws)
    }

    /// [`forward_batched_verify`](Self::forward_batched_verify) with each row's whole `[vocab]` logits read back
    /// instead of its best candidates: `rows[i][j]` is the distribution after row `j` of sequence `i`. Called only when
    /// [`full_row_readback`](Self::full_row_readback) is true and the decoder speculates
    /// ([`spec_max_draft`](Self::spec_max_draft) above zero); the verify is settled with
    /// [`commit_verified`](Self::commit_verified) as usual.
    fn forward_batched_verify_logit_rows(&mut self, tables: &mut [&mut BlockTable], rows: &[Vec<u32>]) -> Vec<Vec<Vec<f32>>> {
        let _ = (tables, rows);
        unimplemented!("this decoder does not read its verify rows back (full_row_readback is false or it does not speculate)")
    }

    // ---- prefill interleaved with decode (optional) ----
    //
    // A decoder that can prefill a prompt in slices says so with
    // `prefill_interleave_tokens`; the scheduler then prefills at most that many
    // prompt tokens per iteration and decodes every running sequence in between,
    // instead of stalling all of them for a whole prompt. The defaults are the
    // whole-prompt prefill that every decoder had.

    /// Prompt tokens per scheduler iteration to prefill when decode must keep
    /// moving, or `None` (the default) if this decoder prefills a prompt in one
    /// piece.
    fn prefill_interleave_tokens(&self) -> Option<usize> {
        None
    }

    /// Make `prompt[..at]` resumable for later prompts as soon as this
    /// sequence's prefill (of `prompt`, into `table`, possibly not started yet)
    /// has passed it, not only once the sequence ends; the decoder may round
    /// `at` down to a point it can resume from. Returns whether it will: the
    /// scheduler holds back a waiting request that shares that prefix only
    /// then, and admits it once the prefill is past `at`, so requests arriving
    /// together prefill a shared document once. The default declines.
    fn hint_shared_prefix(&mut self, table: &mut BlockTable, prompt: &[u32], at: usize) -> bool {
        let _ = (table, prompt, at);
        false
    }

    /// Prefill the next slice of `prompt` into `table`: at most `budget` (>= 1)
    /// tokens, continuing where the previous call for this sequence stopped
    /// (`table` is empty on the first). The default prefills the whole prompt.
    /// The decoder keeps whatever it needs between calls; the sequence can be
    /// released between them ([`Self::release_table`]).
    fn prefill_chunk(&mut self, table: &mut BlockTable, prompt: &[u32], budget: usize) -> PrefillProgress {
        let _ = budget;
        PrefillProgress::Done(self.prefill(table, prompt))
    }

    // ---- prompts with embedding rows (optional) ----
    //
    // A multimodal prompt carries rows from an encoder at some positions
    // ([`PromptEmbeds`]). A decoder that reads them says so with `embed_width`;
    // the scheduler then admits such requests and hands every prefill slice
    // (`prefill_chunk_embeds`, or the `embeds` of a [`PrefillJob`]) the rows. A
    // decoder that does not is never asked: the scheduler refuses the request
    // at admission. A decoder with prefix reuse must never serve a prefix across
    // differing rows: key reuse by [`PromptEmbeds::digest`] or keep embedding
    // spans out of it (the conformance suite checks this).

    /// Floats per embedding row a prompt may carry, or `None` (the default) if
    /// this decoder takes tokens only.
    fn embed_width(&self) -> Option<usize> {
        None
    }

    /// [`Self::prefill_chunk`] for a prompt some of whose positions are
    /// embedding rows: the row at position `p` is `embeds.row_at(p)`, and the
    /// prompt's token there is a placeholder the decoder does not look up. Only
    /// called when [`Self::embed_width`] is `Some`.
    fn prefill_chunk_embeds(&mut self, table: &mut BlockTable, prompt: &[u32], embeds: &PromptEmbeds, budget: usize) -> PrefillProgress {
        let _ = (table, prompt, embeds, budget);
        unreachable!("a decoder that declares embed_width must implement prefill_chunk_embeds")
    }

    // ---- prefill of several sequences in one forward (optional) ----
    //
    // A decoder whose forward is cheaper per row the more rows it carries (every
    // weight is read once however many rows share the pass) says how many rows it
    // takes with `prefill_batch_tokens`; the scheduler then hands it the next slices
    // of SEVERAL prefilling sequences in one `prefill_chunks` call, instead of one
    // sequence's slice per call. The default is the one-slice-per-call loop.

    /// Total prompt rows the decoder prefills in one [`Self::prefill_chunks`] call
    /// across sequences, or `None` (the default) if it prefills one sequence per
    /// call. The scheduler's per-iteration prefill budget then defaults to it, and
    /// [`Self::prefill_interleave_tokens`] stays the most one sequence gets of it
    /// while others wait.
    fn prefill_batch_tokens(&self) -> Option<usize> {
        None
    }

    /// Prefill the next slice of every job in one call: job `i` gets at most
    /// `jobs[i].budget` tokens, with the semantics of [`Self::prefill_chunk`], and
    /// the answers come back in job order. The default is one `prefill_chunk` per
    /// job; a decoder that overrides [`Self::prefill_batch_tokens`] overrides this
    /// to run the jobs' rows as one forward.
    fn prefill_chunks(&mut self, jobs: &mut [PrefillJob<'_>]) -> Vec<PrefillProgress> {
        jobs.iter_mut()
            .map(|j| match j.embeds {
                Some(e) => self.prefill_chunk_embeds(j.table, j.prompt, e, j.budget),
                None => self.prefill_chunk(j.table, j.prompt, j.budget),
            })
            .collect()
    }

    // ---- prefill in the background (optional) ----
    //
    // A decoder that can read prompts in on another stream of its device while
    // decode steps run says so with `background_prefill`; the scheduler then
    // hands it every prompt still being read, every iteration, and decodes
    // without waiting for them - a prompt is never what holds a running
    // sequence's next token back. The default keeps the slices above.

    /// Whether this decoder reads prompts in while it decodes
    /// ([`Self::prefill_background`] instead of the slices above).
    fn background_prefill(&self) -> bool {
        false
    }

    /// Advance the prompts of `jobs` (every sequence still being prefilled, in
    /// the order the scheduler wants them read: a decoder that reads one prompt
    /// at a time starts the first job not yet answered; `table` empty on a
    /// sequence's first call, `budget` its tokens still to read): start, continue or finish them on the decoder's
    /// background work, without waiting for it while `wait` is false - the
    /// scheduler decodes this iteration. `wait` is true when nothing decodes:
    /// the decoder then waits until a job has advanced, so the scheduler never
    /// spins. One answer per job in job order: `Partial { consumed }` with the
    /// tokens read in since the last call (0 for a job not reached yet), or
    /// `Done`. The default is [`Self::prefill_chunks`].
    fn prefill_background(&mut self, jobs: &mut [PrefillJob<'_>], wait: bool) -> Vec<PrefillProgress> {
        let _ = wait;
        self.prefill_chunks(jobs)
    }

    // ---- mixed iterations (optional) ----
    //
    // A decoder whose forward can carry the next token of every running sequence AND slices of the prompts
    // still being read in as ONE pass (each weight read once for both) says so with `mixed_step`. The
    // scheduler then runs one such forward per iteration, sizing the prompt part from the decoder's latency
    // target and the cost of the iterations it has timed ([`StepCost`]), instead of separate prefill and
    // decode passes. This supersedes the background prefill above for a decoder that offers both.

    /// The shape of mixed iteration this decoder takes, or `None` (the default) if it runs prefill and decode
    /// as separate passes.
    fn mixed_step(&self) -> Option<MixedLimits> {
        None
    }

    /// One iteration as one forward: the decode step of `tables` (row `i` is `inputs[i]` at the next position
    /// of `tables[i]`, as [`Self::forward_batched_greedy`] / [`Self::forward_batched_topk`] take them) and the
    /// next slice of every job (the semantics of [`Self::prefill_chunks`]). `cands == 0` asks for greedy
    /// picks, answered `(token, 0.0)`; `cands >= 1` for that many `(token, logit)` candidates, best first,
    /// clamped to [`Self::topk_capacity`]. Either part may be empty. Each decode row must equal what the
    /// separate decode step gives, and each job what the separate prefill gives, up to the decoder's
    /// numerics. The default runs the two passes one after the other.
    fn forward_mixed(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32], cands: usize, jobs: &mut [PrefillJob<'_>]) -> MixedOutcome {
        let prefilled = if jobs.is_empty() { Vec::new() } else { self.prefill_chunks(jobs) };
        let decoded = if tables.is_empty() {
            Vec::new()
        } else if cands == 0 {
            self.forward_batched_greedy(tables, inputs).into_iter().map(|t| vec![(t, 0.0)]).collect()
        } else {
            self.forward_batched_topk(tables, inputs, cands)
        };
        MixedOutcome { decoded, prefilled, first: Vec::new() }
    }

    /// [`Self::forward_mixed`] whose decode rows are a speculative verify step: `rows[i]` are the consecutive tokens
    /// of the sequence of `tables[i]` ([`Self::forward_batched_verify`]'s rows), scored in the same forward as the
    /// next slice of every job. Answers the candidates of every verify row, the jobs' progress, and (for a job that
    /// finished) the candidates of its first token from the same head pass; the verify is settled with
    /// [`Self::commit_verified`] as usual. The default runs the two passes one after the other.
    fn forward_mixed_verify(&mut self, tables: &mut [&mut BlockTable], rows: &[Vec<u32>], cands: usize, jobs: &mut [PrefillJob<'_>]) -> MixedVerifyOutcome {
        let prefilled = if jobs.is_empty() { Vec::new() } else { self.prefill_chunks(jobs) };
        let scored = self.forward_batched_verify(tables, rows, cands);
        MixedVerifyOutcome { scored, prefilled, first: Vec::new() }
    }

    /// [`Self::forward_mixed`] for a step whose decode rows are sampled from their whole logits rows
    /// ([`Self::forward_batched_logit_rows`]); `first` stays empty, so a prompt that finished takes its first token
    /// from its hidden state. The default runs the two passes one after the other, which a decoder that fuses them
    /// for candidates need not improve on: the rows are exact either way.
    fn forward_mixed_logit_rows(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32], jobs: &mut [PrefillJob<'_>]) -> MixedRowsOutcome {
        let prefilled = if jobs.is_empty() { Vec::new() } else { self.prefill_chunks(jobs) };
        let decoded = if tables.is_empty() { Vec::new() } else { self.forward_batched_logit_rows(tables, inputs) };
        MixedRowsOutcome { decoded, prefilled }
    }

    /// The largest `k` [`Self::forward_batched_drawn_window`] takes: `1` (the default) for a decoder without a keyed
    /// window, which the scheduler then never asks for.
    fn drawn_window_capacity(&self) -> usize {
        1
    }

    /// Advance every sequence by `k` tokens with one host round-trip, each drawn by its keyed draw: `draws[i][s]` is
    /// row `i`'s draw at window step `s` (the same parameters, the key of its position), and the token drawn at a
    /// step feeds the next on the decoder. Returns each row's `k` `(token, log-probability)`, the ones `k` single keyed
    /// steps would give. Every draw is one the decoder answers without its candidate list (no `top_k` inside the
    /// vocabulary). The caller owns end-of-sequence handling and rolls back the slots a finished row did not use, as
    /// for [`Self::forward_batched_greedy_window`].
    fn forward_batched_drawn_window(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32], draws: &[Vec<RowDraw>], k: usize) -> Vec<Vec<(u32, f32)>> {
        let _ = (tables, inputs, draws, k);
        unreachable!("forward_batched_drawn_window on a decoder whose drawn_window_capacity is 1")
    }

    /// [`Self::forward_mixed_logit_rows`] for a keyed step ([`Self::forward_batched_drawn`]): the same two-pass
    /// default, the decode rows drawn where the decoder draws them.
    fn forward_mixed_drawn(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32], draws: &[Option<RowDraw>], jobs: &mut [PrefillJob<'_>]) -> MixedDrawnOutcome {
        let prefilled = if jobs.is_empty() { Vec::new() } else { self.prefill_chunks(jobs) };
        let decoded = if tables.is_empty() { Vec::new() } else { self.forward_batched_drawn(tables, inputs, draws) };
        MixedDrawnOutcome { decoded, prefilled }
    }

    /// [`Self::forward_mixed_verify`] over whole logits rows ([`Self::forward_batched_verify_logit_rows`]); the same
    /// two-pass default as [`Self::forward_mixed_logit_rows`].
    fn forward_mixed_verify_logit_rows(&mut self, tables: &mut [&mut BlockTable], rows: &[Vec<u32>], jobs: &mut [PrefillJob<'_>]) -> MixedVerifyRowsOutcome {
        let prefilled = if jobs.is_empty() { Vec::new() } else { self.prefill_chunks(jobs) };
        let scored = self.forward_batched_verify_logit_rows(tables, rows);
        MixedVerifyRowsOutcome { scored, prefilled }
    }

    /// A prefill call unwound with a device allocation failure
    /// ([`gpu_core::DeviceOutOfMemory`]): drop whatever prompt the decoder was
    /// reading in and leave the device idle, so the scheduler can release the
    /// prefilling sequences and go on. The default holds no such work.
    fn abandon_prefill(&mut self) {}

    // ---- speculative decoding (optional; see [`speculate`]) ----
    //
    // Every method below defaults to "this decoder does not speculate", so an
    // existing `PagedDecoder` keeps compiling and being scheduled exactly as
    // before. A decoder that CAN verify several positions per sequence in one
    // batched step overrides `spec_max_draft` and `forward_batched_verify`
    // (and `commit_verified`, if it holds per-sequence state a rejected
    // position must not leave behind); a decoder with a drafter of its own
    // also overrides `draft`, otherwise the scheduler's installed
    // [`Drafter`] supplies proposals.

    /// The most proposals per sequence one [`Self::forward_batched_verify`]
    /// may be asked to score. `0` (the default) means the decoder does not
    /// speculate and the scheduler never calls the other speculation methods.
    fn spec_max_draft(&self) -> usize {
        0
    }

    /// The most rows (one input plus its proposals) one verify may carry for the sequence of `table` as it stands,
    /// when something about its position bounds that below [`Self::spec_row_budget`]: a decoder whose result
    /// depends on where a forward falls (latent sparse attention indexes a cluster block when a forward starts, so a
    /// verify that crossed a block boundary would read an index a plain decode builds one step later) asks for
    /// windows that do not cross it. The scheduler shrinks the sequence's proposals to fit; the default is no bound.
    fn spec_rows_limit(&self, table: &BlockTable) -> usize {
        let _ = table;
        usize::MAX
    }

    // ---- hidden-state taps (optional; see [`taps`]) ----
    //
    // A drafter that reads the target's internals needs the hidden state at chosen depths for every position the
    // decoder consumes. The defaults say "this decoder retains none".

    /// Start retaining the hidden state at each of `depths` for every position the decoder consumes from now on,
    /// prefill, decode and verify rows alike, in blocks shared with its KV so that rollback and prefix reuse need nothing
    /// more. A depth is the decoder's own **logical depth**: a decoder layer for a plain stack, a visit (a layer counted
    /// once per time it runs) for a looped one, and the decoder documents what the row at a depth holds (the residual
    /// leaving a layer, the carried state entering a visit, the final normalised row at the full depth): whatever
    /// the drafter's checkpoint was trained on. Sequences already running have no rows for the positions they
    /// consumed before; call this before the first request. The default refuses.
    fn enable_taps(&mut self, depths: &[usize]) -> Result<(), String> {
        let _ = depths;
        Err("this decoder does not retain hidden states".into())
    }

    /// The depths [`Self::enable_taps`] enabled, in row order; empty while none are.
    fn tap_depths(&self) -> &[usize] {
        &[]
    }

    /// The retained rows of positions `from .. from + count` of `table` (`[count, depths x hidden]`). An error when
    /// taps are not enabled or the range is not cached.
    fn read_taps(&self, table: &BlockTable, from: u32, count: u32) -> Result<Vec<f32>, String> {
        let _ = (table, from, count);
        Err("this decoder does not retain hidden states".into())
    }

    /// The largest number of sequences for which verifying beats plain
    /// batched decode on this decoder - the measured crossover. Past it the
    /// scheduler decodes plainly for that step.
    fn spec_max_batch(&self) -> usize {
        usize::MAX
    }

    /// The most rows - the sum over sequences of one input plus its proposals -
    /// one [`Self::forward_batched_verify`] may carry (the decoder's scratch
    /// for undoing a rejection is sized for it). The scheduler shrinks windows
    /// to fit and does not speculate when even one row per sequence will not.
    fn spec_row_budget(&self) -> usize {
        usize::MAX
    }

    /// Whether the time a step takes on this decoder is a signal worth acting
    /// on: the scheduler then times plain and speculative steps and speculates
    /// only where that has been producing more tokens per second, trying the
    /// other mode again now and then. `false` (the default) leaves speculation
    /// to the windows and [`Self::spec_max_batch`] alone.
    fn spec_cost_aware(&self) -> bool {
        false
    }

    /// Seconds the decoder's per-prompt drafter preparation (feeding the drafter
    /// the prompt's hidden states) has cost one sequence, averaged over recent
    /// sequences; `None` (the default) when the decoder has no such cost or has
    /// not measured one yet. The scheduler weighs it against what speculation
    /// saves per request (`speculate::PrefillGate`).
    fn spec_prefill_cost(&self) -> Option<f64> {
        None
    }

    /// The step duration the decoder is asked to hold for the sequences it carries (their token interval), when it
    /// has such a target. A cost-aware scheduler ([`Self::spec_cost_aware`]) then does not speculate where a
    /// speculative step exceeds it and a plain one does not, whatever speculation gains in tokens a second. `None`
    /// (the default) ranks the two by throughput alone.
    fn step_latency_target(&self) -> Option<std::time::Duration> {
        None
    }

    /// The iteration length a mixed iteration holds while prompts are read in beside running sequences, when the
    /// operator asked for one. `None` means no such request: the iteration then takes every prompt row the forward
    /// has room for (decode rows ride along, so no sequence waits for more than one forward between tokens), which
    /// reads the queue in at the card's best rate. The default is the general latency target.
    fn mixed_latency_target(&self) -> Option<std::time::Duration> {
        self.step_latency_target()
    }

    /// Whether prompts that begin from now on prepare the drafter. Off, their
    /// sequences are decoded without drafts until they end. Called by the
    /// scheduler before it starts prefilling; the default ignores it.
    fn set_spec_prefill(&mut self, on: bool) {
        let _ = on;
    }

    /// The decoder's own proposals: `ks[i]` is how many to propose after
    /// `queries[i]`'s context. Fewer (or none) is always allowed. Called only
    /// when no external [`Drafter`] is installed; the default proposes nothing.
    fn draft(&mut self, queries: &[DraftQuery], ks: &[usize]) -> Vec<Vec<u32>> {
        let _ = ks;
        vec![Vec::new(); queries.len()]
    }

    /// Score `rows[i]` (the sequence's next input followed by its proposals)
    /// at consecutive new positions of `tables[i]`, appending `rows[i].len()`
    /// positions to each table. Returns, per sequence and row, the top
    /// `cands` `(token id, logit)` candidates of the distribution AFTER that
    /// row, best first (`cands == 1` is the greedy pick). The decoder must be
    /// able to undo the verify: until [`Self::commit_verified`] it keeps
    /// whatever it needs to restore each sequence to any row boundary.
    fn forward_batched_verify(&mut self, tables: &mut [&mut BlockTable], rows: &[Vec<u32>], cands: usize) -> Vec<Vec<Vec<(u32, f32)>>> {
        let _ = (tables, rows, cands);
        unreachable!("forward_batched_verify on a decoder whose spec_max_draft is 0")
    }

    /// Settle the verify just run: sequence `i` keeps the first `keep[i]`
    /// rows (the input row plus its accepted proposals) and every later row
    /// is rolled back - recurrent state restored to the state after row
    /// `keep[i] - 1`. The tables still hold every verified position; the
    /// scheduler truncates them afterwards. A decoder with a drafter also
    /// advances it here.
    fn commit_verified(&mut self, tables: &mut [&mut BlockTable], keep: &[usize]) {
        let _ = (tables, keep);
    }

    // ---- host-RAM KV offload (optional; see `crate::kv_offload`) ----
    //
    // Every method below has a default that reports "this decoder cannot
    // offload", so an existing `PagedDecoder` implementation keeps compiling
    // and behaving exactly as it did. A decoder that CAN offload implements
    // `crate::kv_offload::KvOffload` over its own pool buffers and forwards
    // these to it - see `qwen3::serve::Engine`.

    /// Host bytes available to hold demoted sequences' KV. `0` (the default)
    /// disables preemption-by-swap in [`Scheduler`] entirely.
    fn kv_offload_bytes(&self) -> u64 {
        0
    }

    /// Copy this sequence's whole KV to host RAM and free its device blocks,
    /// returning how many blocks the pool got back.
    fn demote_sequence(&mut self, key: u64, table: &mut BlockTable) -> Result<u32, crate::kv_offload::KvOffloadError> {
        let _ = (key, table);
        Err(crate::kv_offload::KvOffloadError::Unsupported)
    }

    /// Bring a demoted sequence back onto the device, exact bytes, resuming at
    /// the length it was demoted at.
    fn promote_sequence(&mut self, key: u64) -> Result<BlockTable, crate::kv_offload::KvOffloadError> {
        let _ = key;
        Err(crate::kv_offload::KvOffloadError::Unsupported)
    }

    /// Device blocks a demoted sequence needs to come back, `None` if it is not
    /// demoted - what the scheduler checks before attempting a promote.
    fn offloaded_blocks(&self, key: u64) -> Option<u32> {
        let _ = key;
        None
    }

    /// Drop a demoted sequence's host KV without restoring it (cancellation).
    fn discard_offloaded(&mut self, key: u64) -> bool {
        let _ = key;
        false
    }

    /// Swap accounting, for a server or benchmark to report.
    fn offload_stats(&self) -> crate::kv_offload::OffloadStats {
        crate::kv_offload::OffloadStats::default()
    }

    /// Latent sparse attention's index and read counters, for a server's
    /// metrics; `None` (the default) when the decoder reads every key.
    fn sparse_attention_stats(&self) -> Option<crate::lsa::engine::LsaStats> {
        None
    }

    // ---- runtime adapters (optional) ----
    //
    // Every method below has a default that reports "this decoder serves the
    // base model only", so an existing `PagedDecoder` implementation keeps
    // compiling and behaving exactly as it did, and refuses adapter requests
    // instead of silently answering them with the base weights.
    //
    // A decoder that CAN apply an adapter at run time resolves each row's
    // adapter from its block table: [`BlockTable::kv_namespace`] is the
    // sequence's [`AdapterId`] namespace (or the base's), so `prefill` and the
    // batched forwards need no extra argument.

    /// Can sequences using `adapter` be admitted now? A decoder with a bounded
    /// set of resident adapters starts making `adapter` resident here when it
    /// is not (loading, or evicting an unpinned one) and answers
    /// [`AdapterAvailability::Loading`] until that finishes, so the call must
    /// be cheap and idempotent: the scheduler repeats it every iteration while
    /// a request waits. An answer of `Resident` holds until the scheduler's
    /// next [`Self::pin_adapter`] for it, which follows immediately.
    fn adapter_availability(&mut self, adapter: AdapterId) -> AdapterAvailability {
        let _ = adapter;
        AdapterAvailability::Unknown
    }

    /// A sequence using `adapter` was admitted: keep it resident until the
    /// matching [`Self::unpin_adapter`]. Called once per admitted sequence,
    /// only for an adapter that just answered `Resident`.
    fn pin_adapter(&mut self, adapter: AdapterId) {
        let _ = adapter;
    }

    /// The sequence that pinned `adapter` finished or was cancelled; its
    /// slot may be reclaimed once no sequence pins it.
    fn unpin_adapter(&mut self, adapter: AdapterId) {
        let _ = adapter;
    }
}

/// One sequence's share of a [`PagedDecoder::prefill_chunks`] call.
pub struct PrefillJob<'a> {
    /// The sequence's blocks (empty on its first slice).
    pub table: &'a mut BlockTable,
    /// The whole prompt.
    pub prompt: &'a [u32],
    /// At most this many more prompt tokens (>= 1).
    pub budget: usize,
    /// The embedding rows of the prompt, when it carries any.
    pub embeds: Option<&'a PromptEmbeds>,
}

/// A job's first-token candidates from a mixed forward's head pass (empty: none).
type FirstCandidates = Vec<(u32, f32)>;

/// What one [`PagedDecoder::forward_mixed`] call produced.
pub struct MixedOutcome {
    /// Per decode row, its candidates (`cands == 0`: the greedy token with logprob 0).
    pub decoded: Vec<Vec<(u32, f32)>>,
    /// One answer per job, in job order.
    pub prefilled: Vec<PrefillProgress>,
    /// For a job that finished ([`PrefillProgress::Done`]), the candidates of its first token, taken from the same
    /// head pass as the decode rows' (so the head's weights are read once, not once more per finished prompt), in
    /// the form `cands` asked for. Empty for a job that did not finish or a decoder that has none: the scheduler
    /// then runs [`PagedDecoder::admit_greedy`] / [`PagedDecoder::admit_topk`] on the job's hidden state.
    pub first: Vec<Vec<(u32, f32)>>,
}

/// What one [`PagedDecoder::forward_mixed_verify`] call produced.
pub struct MixedVerifyOutcome {
    /// Per sequence, per verify row, its candidates ([`PagedDecoder::forward_batched_verify`]'s answer).
    pub scored: Vec<Vec<Vec<(u32, f32)>>>,
    /// One answer per job, in job order.
    pub prefilled: Vec<PrefillProgress>,
    /// As [`MixedOutcome::first`].
    pub first: Vec<Vec<(u32, f32)>>,
}

/// What one [`PagedDecoder::forward_mixed_logit_rows`] call produced.
pub struct MixedRowsOutcome {
    /// Per decode row, its whole logits row.
    pub decoded: Vec<Vec<f32>>,
    /// One answer per job, in job order.
    pub prefilled: Vec<PrefillProgress>,
}

/// What one [`PagedDecoder::forward_mixed_drawn`] call produced.
pub struct MixedDrawnOutcome {
    /// Per decode row, its drawn token or its whole logits row ([`Drawn`]).
    pub decoded: Vec<Drawn>,
    /// One answer per job, in job order.
    pub prefilled: Vec<PrefillProgress>,
}

/// What one [`PagedDecoder::forward_mixed_verify_logit_rows`] call produced.
pub struct MixedVerifyRowsOutcome {
    /// Per sequence, per verify row, its whole logits row.
    pub scored: Vec<Vec<Vec<f32>>>,
    /// One answer per job, in job order.
    pub prefilled: Vec<PrefillProgress>,
}

/// `f`, with a device allocation failure it unwinds with
/// ([`gpu_core::DeviceOutOfMemory`]) returned as an error. Any other panic keeps
/// unwinding: only a full card is a condition the scheduler can serve through.
fn catch_device_oom<R>(f: impl FnOnce() -> R) -> Result<R, gpu_core::DeviceOutOfMemory> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(r) => Ok(r),
        Err(payload) => match payload.downcast::<gpu_core::DeviceOutOfMemory>() {
            Ok(oom) => Err(*oom),
            Err(other) => std::panic::resume_unwind(other),
        },
    }
}

/// What one [`PagedDecoder::prefill_chunk`] call achieved.
pub enum PrefillProgress {
    /// The prompt is in: the final hidden state, as [`PagedDecoder::prefill`] returns it.
    Done(Vec<f32>),
    /// `consumed` prompt tokens went in and more remain.
    Partial { consumed: usize },
}

/// Which adapter a request runs under. It doubles as the adapter's
/// [`KvNamespace`]: the owner of adapter identities (one per resident
/// adapter, from [`crate::paged::NamespaceIds`]) never reuses a value, and
/// "no adapter" (the base model) is the absence of an `AdapterId`, never a
/// reserved value inside one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AdapterId(std::num::NonZeroU32);

impl AdapterId {
    /// The adapter whose KV namespace is `namespace`; `None` for the base
    /// namespace, which no adapter can have.
    pub fn new(namespace: KvNamespace) -> Option<AdapterId> {
        std::num::NonZeroU32::new(namespace).map(AdapterId)
    }

    /// The KV namespace this adapter's sequences compute and cache K/V in.
    pub fn kv_namespace(self) -> KvNamespace {
        self.0.get()
    }
}

/// A decoder's answer to [`PagedDecoder::adapter_availability`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdapterAvailability {
    /// Resident now: the request may be admitted.
    Resident,
    /// Not resident yet but becoming so (loading, or waiting for a slot to
    /// free up). The request is skipped, not blocked on: requests behind it
    /// are admitted past it and it is asked again next iteration.
    Loading,
    /// Not served by this decoder (never registered, unloaded, or the decoder
    /// has no adapter support): the request is rejected.
    Unknown,
}

/// Why a request that asked for its sampler's support ([`SampleParams::trace_support`]) has none to report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SupportGap {
    /// The token at `position` (counted over the generated tokens, the stop token last) was chosen by a step that does
    /// not report its draw's support: a greedy, speculated, host-sampled or forced token.
    Unreported { position: usize },
    /// The draw at `position` kept more survivors than the request's cap.
    Overflow { position: usize },
}

/// A request's sampler supports: per generated token (and its stop token) the ids its cut draw kept, best first, or
/// why they cannot be reported.
pub type Supports = Result<Vec<Vec<u32>>, SupportGap>;

/// A request's top lists: per generated token (and its stop token) the most probable `(token, whole-row log-probability)`
/// pairs of the row it was drawn from, most probable first ([`StepReport::completed_top_lists`]).
pub type TopLists = Vec<Vec<(u32, f32)>>;

/// Temperature / top-k / top-p sampling parameters for one sequence.
/// `SampleParams::greedy()` (the default) reproduces today's argmax-only
/// behaviour exactly, via the same fast, already-gated batched-greedy path —
/// [`Scheduler`] only takes the (slower, no on-device window) top-K sampling
/// path when at least one ACTIVE sequence in the current iteration wants real
/// sampling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleParams {
    /// `<= 0.0` is greedy (argmax), matching `qwen3::sample::sample_logits`.
    pub temp: f32,
    /// `0` (or `>=` the decoder's candidate list) disables top-k filtering.
    pub top_k: usize,
    /// `<= 0.0` or `>= 1.0` disables nucleus filtering.
    pub top_p: f32,
    /// Drop every token whose probability is below `min_p` times the best
    /// token's, after temperature, top-k and top-p; `<= 0.0` disables it.
    pub min_p: f32,
    /// OpenAI `presence_penalty`: subtracted from the logit of every token that
    /// already appears in the generated text. `0.0` disables it.
    pub presence_penalty: f32,
    /// OpenAI `frequency_penalty`: subtracted once per occurrence in the
    /// generated text. `0.0` disables it.
    pub frequency_penalty: f32,
    /// vLLM `repetition_penalty`: divides a seen token's positive logit (multiplies
    /// a negative one), the prompt included. `1.0` disables it.
    pub repetition_penalty: f32,
    /// The DRY repetition penalty over the whole context (prompt and generated).
    pub dry: DryParams,
    /// Force the closing tag after this many tokens inside a think block.
    pub thinking: Option<ThinkingBudget>,
    /// Ban tokens that would repeat an n-gram of the generated text.
    pub no_repeat: NoRepeatNgram,
    /// How many of each row's most probable tokens a whole-row draw reports with its token, as whole-row
    /// log-probabilities at the draw's temperature ([`RowDraw::top`], [`StepReport::completed_top_lists`]); `0` for
    /// none. A draw that cuts the row, a greedy one and a speculated one report none, and a caller that needs them
    /// scores the tokens afterwards ([`PagedDecoder::score_continuation_top`]).
    pub trace_top: usize,
    /// The most survivors a cut draw (`top_k`, `top_p`, `min_p`) reports as the support each token was drawn from
    /// ([`RowDraw::support`], [`StepReport::completed_supports`]); `0` for none. A request whose draw cuts the row and
    /// asks for it takes single decode steps, and its top list ([`Self::trace_top`]) then comes from the same candidates.
    pub trace_support: usize,
    /// The sequence's tokens are held to a [`TokenConstraint`] ([`Scheduler::submit_constrained`] sets it): each is
    /// drawn on the host from its whole logits row with every token the constraint does not allow masked out, one
    /// token a step (no decode window, no speculation). A decoder that cannot read its rows back refuses such a request.
    pub constrained: bool,
}

/// What a sequence's next token may be: an answer format (a JSON schema, a forced tool call) a request holds its
/// generation to. The scheduler asks it before every draw of the sequence and tells it every token drawn, so a reply
/// that ends is one the format accepts.
pub trait TokenConstraint: Send {
    /// One entry per id of a logits row of `row_len`: whether the sequence may draw that token next. The stop tokens
    /// are allowed exactly when the answer may end.
    fn allowed(&mut self, row_len: usize) -> &[bool];
    /// The sequence drew `token`.
    fn accept(&mut self, token: u32);
}

impl TokenConstraint for data::json_constraint::Constraint {
    fn allowed(&mut self, row_len: usize) -> &[bool] {
        data::json_constraint::Constraint::allowed(self, row_len)
    }
    fn accept(&mut self, token: u32) {
        data::json_constraint::Constraint::accept(self, token)
    }
}

/// Mask out of `row` every token `constraint` does not allow next.
fn mask_row(row: &mut [f32], constraint: &mut dyn TokenConstraint) {
    let allowed = constraint.allowed(row.len());
    for (logit, &ok) in row.iter_mut().zip(allowed) {
        if !ok {
            *logit = f32::NEG_INFINITY;
        }
    }
}

impl Default for SampleParams {
    fn default() -> SampleParams {
        SampleParams::greedy()
    }
}

impl SampleParams {
    pub fn greedy() -> SampleParams {
        SampleParams { temp: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0, frequency_penalty: 0.0, repetition_penalty: 1.0, dry: DryParams::off(), thinking: None, no_repeat: NoRepeatNgram::off(), trace_top: 0, trace_support: 0, constrained: false }
    }
    pub fn is_greedy(&self) -> bool {
        self.temp <= 0.0
    }
    /// Whether a token drawn with these settings is drawn from the whole distribution `softmax(logits / temp)`: real
    /// sampling with no top-k, nucleus or min-p cut, no logit processor and no thinking budget. A sampler that draws
    /// over the whole row then reports each token's log-probability under exactly that distribution.
    pub fn draws_from_whole_distribution(&self) -> bool {
        !self.is_greedy() && self.top_k == 0 && (self.top_p <= 0.0 || self.top_p >= 1.0) && self.min_p <= 0.0 && !self.has_processors() && self.thinking.is_none() && !self.constrained
    }
    /// Whether any logit processor (penalty or DRY) is asked for. Off by
    /// default; a request that asks for none samples exactly as it always did.
    pub fn has_processors(&self) -> bool {
        self.has_penalties() || self.no_repeat.active()
    }
    /// The processors that reorder the whole candidate list (penalties and DRY).
    fn has_penalties(&self) -> bool {
        self.presence_penalty != 0.0 || self.frequency_penalty != 0.0 || (self.repetition_penalty != 1.0 && self.repetition_penalty > 0.0) || self.dry.active()
    }
    /// Whether the step must see the decoder's candidate list instead of taking
    /// its on-device argmax: real sampling, or a processor that changes which
    /// token is the best (a penalised greedy decode is an argmax of the
    /// penalised logits, so it needs the candidates too). The no-repeat filter
    /// is not here: it bans a known handful of tokens, so a step asks for just
    /// that many extra candidates only when the history bans one.
    pub fn needs_candidates(&self) -> bool {
        !self.is_greedy() || self.has_penalties() || self.constrained
    }
    /// Whether a candidate list of `capacity` tokens cannot answer this request exactly, so a decoder that can
    /// read its whole logits row back should be sampled from that row: a processor moves tokens from
    /// anywhere in the row, and a draw without a `top_k` that fits the list (`top_k == 0`, or wider than
    /// `capacity`) is over a distribution the list truncates, which `top_p` and `min_p` make visible and a plain
    /// temperature draw makes slightly wrong too. A greedy request without a penalty is the list's first entry.
    pub fn needs_full_row(&self, capacity: usize) -> bool {
        self.has_penalties() || self.constrained || (!self.is_greedy() && !(self.top_k > 0 && self.top_k <= capacity))
    }
    /// Whether a draw over a logits row needs nothing but the row and a keyed noise source ([`RowDraw`]): real
    /// sampling with no logit processor, so the distribution is the softmax over the row's `top_k`, `top_p` and
    /// `min_p` survivors.
    pub fn row_drawable(&self) -> bool {
        !self.is_greedy() && !self.has_processors() && !self.constrained
    }
}

/// Sample one token from a row's sorted-descending top-K `(token id, logit)`
/// candidates — temperature scale, truncate to `top_k` (a no-op re-sort since
/// the list already arrives sorted), softmax, nucleus-truncate to `top_p`,
/// then draw via inverse-CDF. A light, self-contained duplicate of
/// `qwen3::sample::sample_logits`'s algorithm (pure math, no qwen dependency)
/// operating over a candidate LIST rather than a full vocab vector — the
/// candidate list is what makes this cheap enough to run per decode step
/// without shipping `[bsz, vocab]` back to the host. Candidates beyond
/// `candidates.len()` cannot be represented (the decoder's `topk_capacity`
/// bounds how wide the nucleus can ever be). The list is therefore exact only for a
/// `top_k` within it; a request without one is sampled from the decoder's whole
/// row instead ([`sample_logits_row`]) when the decoder offers it
/// ([`PagedDecoder::full_row_readback`]).
pub fn sample_from_topk(candidates: &[(u32, f32)], params: SampleParams, rng: &mut data::rng::Rng) -> u32 {
    sample_from_topk_impl(candidates, params, rng).0
}

/// Like [`sample_from_topk`], but also returns the sampled token's own
/// log-probability under the exact truncated, temperature-scaled
/// distribution it was drawn from - captured for free at the point of
/// sampling instead of re-derived by a second softmax pass later (a
/// rollout's GRPO-style `pi_old`; see `crate::rollout::Completion::logprobs`).
/// Greedy decoding is deterministic, so its "probability" is `1.0`
/// (`logprob = 0.0`).
pub fn sample_from_topk_with_logprob(candidates: &[(u32, f32)], params: SampleParams, rng: &mut data::rng::Rng) -> (u32, f32) {
    sample_from_topk_impl(candidates, params, rng)
}

/// [`sample_from_topk_with_logprob`] for a sequence with a context: the request's
/// logit processors (penalties, DRY) are applied to the candidates first, so the
/// choice (greedy or drawn) and the reported log-probability are those of the
/// processed distribution. With no processor asked for it is the plain function.
pub fn sample_in_context(candidates: &[(u32, f32)], params: SampleParams, ctx: &SampleContext<'_>, rng: &mut data::rng::Rng) -> (u32, f32) {
    sample_in_context_with(candidates, params, ctx, &mut ProcessorState::default(), rng)
}

/// [`sample_in_context`] over the sequence's own [`ProcessorState`]: the scheduler's per-token form, which
/// folds only the tokens appended since the previous step into the penalties instead of rescanning the context.
pub fn sample_in_context_with(candidates: &[(u32, f32)], params: SampleParams, ctx: &SampleContext<'_>, state: &mut ProcessorState, rng: &mut data::rng::Rng) -> (u32, f32) {
    if !params.has_processors() {
        return sample_from_topk_impl(candidates, params, rng);
    }
    let mut processed = candidates.to_vec();
    apply_processors_with(&mut processed, &params, ctx, state);
    sample_from_topk_impl(&processed, params, rng)
}

/// Shared body for [`sample_from_topk`]/[`sample_from_topk_with_logprob`] -
/// one sampling implementation, two return shapes, so the two callers can
/// never drift apart on the actual math.
fn sample_from_topk_impl(candidates: &[(u32, f32)], params: SampleParams, rng: &mut data::rng::Rng) -> (u32, f32) {
    assert!(!candidates.is_empty(), "sample_from_topk: no candidates");
    if params.is_greedy() {
        return (candidates[0].0, 0.0);
    }
    draw_truncated(candidates, params, None, rng)
}

/// The inverse-CDF draw over [`truncated_weights_of`]'s surviving prefix of `candidates`, with the sampled token's
/// log-probability under that distribution. `full_mass` is the softmax normaliser of a list that is only a prefix
/// of a larger row (see [`truncated_weights_of`]).
fn draw_truncated(candidates: &[(u32, f32)], params: SampleParams, full_mass: Option<f32>, rng: &mut data::rng::Rng) -> (u32, f32) {
    let (probs, kept_sum) = truncated_weights_of(candidates, params, full_mass);
    let r = rng.next_f32() * kept_sum;
    let mut acc = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if acc >= r {
            return (candidates[i].0, p.ln() - kept_sum.ln());
        }
    }
    let last = probs.len() - 1;
    (candidates[last].0, probs[last].ln() - kept_sum.ln())
}

/// The log-probability of `token` under the distribution [`sample_from_topk`]
/// draws from for `candidates` and `params` (`0.0` when decoding is greedy).
/// A token outside the truncated set has probability zero, which is `-inf`.
pub fn candidate_logprob(candidates: &[(u32, f32)], params: SampleParams, token: u32) -> f32 {
    if params.is_greedy() {
        return 0.0;
    }
    let (weights, kept_sum) = truncated_weights(candidates, params);
    candidates[..weights.len()].iter().position(|&(t, _)| t == token).map_or(f32::NEG_INFINITY, |i| weights[i].ln() - kept_sum.ln())
}

/// The unnormalised weights (and their sum) of the distribution a non-greedy
/// pick draws from: temperature scale, truncate to `top_k`, softmax, then
/// nucleus-truncate to `top_p`. Weight `i` belongs to `candidates[i]`, and
/// only the surviving prefix is returned. The one definition of "the target
/// distribution" shared by plain sampling and speculative verification, so
/// the two can never disagree about it.
fn truncated_weights(candidates: &[(u32, f32)], params: SampleParams) -> (Vec<f32>, f32) {
    truncated_weights_of(candidates, params, None)
}

/// [`truncated_weights`] for a `candidates` list that is the best-first prefix of a row whose softmax normaliser
/// (the sum of `exp(logit / temp - best / temp)` over the whole row) is `full_mass`: the nucleus is the shortest
/// prefix whose mass reaches `top_p` of that normaliser, not of the list's own sum. `None` is a list that is the
/// whole distribution (a `top_k` list, or a decoder's candidates).
fn truncated_weights_of(candidates: &[(u32, f32)], params: SampleParams, full_mass: Option<f32>) -> (Vec<f32>, f32) {
    let temp = params.temp.max(1e-6);
    let n = if params.top_k > 0 { params.top_k.min(candidates.len()) } else { candidates.len() };
    let mut probs: Vec<f32> = candidates[..n].iter().map(|&(_, v)| v / temp).collect();
    let max = probs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for p in probs.iter_mut() {
        *p = (*p - max).exp();
        sum += *p;
    }
    // Nucleus (top-p): candidates already arrive sorted descending, so the
    // cumulative-mass prefix IS the nucleus — no re-sort needed.
    let mut cut = n;
    let whole = full_mass.unwrap_or(sum);
    if params.top_p > 0.0 && params.top_p < 1.0 && whole > 0.0 {
        let mut kept = 0.0f32;
        for (rank, p) in probs.iter().enumerate() {
            kept += p;
            if kept / whole >= params.top_p {
                cut = rank + 1;
                break;
            }
        }
    }
    probs.truncate(cut);
    // min-p: the candidates are sorted, so the survivors are a prefix, and the
    // best token (`probs[0]`) always survives.
    if params.min_p > 0.0 {
        let floor = probs[0] * params.min_p;
        let keep = probs.iter().take_while(|&&p| p >= floor).count().max(1);
        probs.truncate(keep);
    }
    let kept_sum: f32 = probs.iter().sum();
    (probs, kept_sum)
}

/// Ports vLLM's `NoRepeatNGramLogitsProcessor` verbatim
/// (`vllm/model_executor/models/deepseek_ocr.py`, the
/// `NGramPerReqLogitsProcessor` its own `deepseek-ai/DeepSeek-OCR` recipe
/// wires up) - the anti-repetition filter upstream recommends specifically
/// because a long OCR document's greedy decode can lock onto a repeated
/// span (a table row, a repeated header) with nothing to break the loop.
/// Upstream's own recipe values: `ngram_size = 30`, `window_size = 90`,
/// `whitelist_token_ids = {<td>, </td>}` - table cells legitimately repeat
/// a short tag pair far more than 30 tokens apart, so banning them would
/// corrupt real tables rather than protect against a stuck decode.
///
/// `history` is the GENERATED ids so far (never the prompt - matching
/// vLLM's own `output_ids`, which tracks only what the request itself
/// produced). Operates in place on `logits`, a full `[vocab]` row (this
/// decode step's own shape, unlike [`sample_from_topk`]'s candidate list -
/// there is no on-device top-K truncation upstream of this call to filter
/// instead). Finds every earlier position in the last `window_size`
/// generated tokens whose following `(ngram_size - 1)`-token span matches
/// the CURRENT trailing span, and bans whatever token immediately followed
/// each such match there (i.e. every token that would recreate an n-gram
/// already seen inside the window), except tokens in `whitelist`. A no-op
/// once `history.len() < ngram_size` (not enough tokens yet to form one).
pub fn apply_no_repeat_ngram(logits: &mut [f32], history: &[u32], ngram_size: usize, window_size: usize, whitelist: &std::collections::HashSet<u32>) {
    for tok in sampler::ngram_followers(history, ngram_size, window_size) {
        if whitelist.contains(&tok) {
            continue;
        }
        if let Some(l) = logits.get_mut(tok as usize) {
            *l = f32::NEG_INFINITY;
        }
    }
}

/// A request with everything the scheduler needs beyond its tokens: [`Scheduler::submit_with`] takes one, and every
/// other `submit_*` form builds one with the parts it names and the defaults of [`Submission::new`] for the rest.
pub struct Submission {
    pub req: Request,
    /// The security domain the request's K/V may be shared in: its prefix-cache hits, in-flight prefix sharing and
    /// reuse counts are confined to it ([`KvDomain`]). The shared domain by default.
    pub domain: KvDomain,
    /// The adapter the request runs under; `None` is the base model.
    pub adapter: Option<AdapterId>,
    /// Embedding rows some positions of the prompt are made of.
    pub embeds: Option<std::sync::Arc<PromptEmbeds>>,
    pub sample: SampleParams,
    /// This sequence's own RNG seed.
    pub seed: u64,
    /// What the request's tokens are held to ([`SampleParams::constrained`]).
    pub constraint: Option<Box<dyn TokenConstraint>>,
}

impl Submission {
    /// `req` on the base model in the shared domain, decoded greedily.
    pub fn new(req: Request) -> Submission {
        Submission { req, domain: KvDomain::SHARED, adapter: None, embeds: None, sample: SampleParams::greedy(), seed: 0, constraint: None }
    }
}

/// A submitted generation request.
pub struct Request {
    pub prompt: Vec<u32>,
    pub max_new: usize,
    /// The ids that end this sequence: a checkpoint may declare several
    /// (`generation_config.json`'s `eos_token_id` list), and a chat format
    /// adds its own end-of-turn marker. Empty stops only at `max_new`.
    pub stop: Vec<u32>,
}

/// Why a request was refused at admission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RejectReason {
    /// Can never fit the engine's per-sequence capacity.
    ExceedsCapacity { need: u32, capacity: u32 },
    /// Refused by the installed [`AdmissionPolicy`].
    PolicyRejected { policy: &'static str },
    /// A prompt token outside the model's vocabulary. Admitting it would make
    /// the embedding gather read out of bounds — the kernels are trusted (no
    /// per-access clamps), so the failure would be silent garbage, not an
    /// error.
    InvalidToken { token: u32, vocab: u32 },
    /// The request names an adapter the decoder does not serve (see
    /// [`AdapterAvailability::Unknown`]). Refusing beats answering with the
    /// base model's weights.
    AdapterUnavailable { adapter: AdapterId },
    /// The embedding rows do not fit the request or the decoder (see
    /// [`PromptEmbeds::refusal`]).
    InvalidEmbeds { why: String },
    /// The card had no memory left for this request even with nothing else on it, after the prefix cache was given
    /// back. Retrying later, or with a shorter prompt, can succeed.
    DeviceOutOfMemory { bytes: u64 },
    /// The sampling the request asks for draws from the whole row (`top_p`, `min_p`, a penalty, or no `top_k` within
    /// the decoder's candidate list), and this decoder can return only its best `capacity` candidates
    /// ([`PagedDecoder::full_row_readback`] is false). Drawing from the list would sample a truncated distribution
    /// while reporting the requested one, so the request is refused instead.
    InexactSampling { capacity: usize },
}

impl std::fmt::Display for RejectReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RejectReason::ExceedsCapacity { need, capacity } => {
                write!(f, "needs {need} tokens, engine capacity is {capacity}")
            }
            RejectReason::PolicyRejected { policy } => write!(f, "rejected by {policy}"),
            RejectReason::InvalidToken { token, vocab } => {
                write!(f, "token {token} is outside the vocabulary ({vocab})")
            }
            RejectReason::AdapterUnavailable { adapter } => {
                write!(f, "adapter {} is not available", adapter.kv_namespace())
            }
            RejectReason::InvalidEmbeds { why } => write!(f, "invalid embedding rows: {why}"),
            RejectReason::DeviceOutOfMemory { bytes } => write!(f, "the device ran out of memory ({bytes} bytes refused) and the request does not fit it even alone"),
            RejectReason::InexactSampling { capacity } => write!(
                f,
                "this decoder samples from its best {capacity} candidates only; ask for greedy decoding or a top_k of at most {capacity} without top_p, min_p or penalties"
            ),
        }
    }
}

/// How the scheduler answers a device allocation failure: activation scratch and recurrent state live beside the KV
/// pool, so the pool's block count cannot say how many sequences the card holds. A failure is the card telling the
/// scheduler its real limit, so the scheduler admits fewer sequences at once ([`Self::limit`]) and gives the batch
/// back as soon as the card holds more, re-judged after every iteration:
///
/// - under the width that failed, the limit grows by half (at least one sequence) every [`Self::GROW_AFTER_STEPS`]
///   iterations without a failure, so a halved batch is back within a few dozen iterations;
/// - at that width, it grows the same way as soon as the device reports more free memory than at the failure
///   ([`PagedDecoder::device_free_bytes`], by [`Self::ROOM_GAINED_BYTES`]): the card gained room, and the width
///   that failed says nothing about it any more;
/// - otherwise it probes past that width by an eighth every [`Self::PROBE_AFTER_STEPS`] iterations, which bounds what
///   a card whose limit really is that width pays for being probed (a recompute of what was in flight);
/// - a scheduler that has drained forgets it all: everything it held is given back.
///
/// A KV pool that ran out of free blocks ([`crate::paged::pool_ran_dry`]) is not the card's limit: the pool is
/// sized when it is built, and running it dry means the block accounting was short. Its sequences go back to the queue
/// and nothing is narrowed, unless it happens again before an iteration succeeds: an accounting that keeps failing is
/// then held to fewer sequences like the card (knowledge #613: a burst read every dry pool as the card's limit, and
/// the batch collapsed to 5 of 64 while the card was half empty).
#[derive(Debug, Default)]
struct MemoryPressure {
    /// Most sequences (decoding and prefilling) in flight while the card has shown it cannot hold more; `None` until a
    /// failure.
    limit: Option<usize>,
    /// The fewest sequences in flight at a failure since the scheduler last drained or the card gained room.
    failed_at: Option<usize>,
    /// What [`PagedDecoder::device_free_bytes`] read once the last failure's sequences were given back.
    free_at_failure: Option<u64>,
    /// Iterations with work in flight since the last failure or growth.
    calm_steps: u32,
    /// Whether the iteration now running has had a failure.
    failed_this_step: bool,
    /// Whether the last failure was a dry pool not followed by a calm iteration.
    dry_pending: bool,
    /// Consecutive failures of a call that carried the only sequence in the scheduler.
    lone_failures: u32,
    /// What the last failures were and when: kept when a drained scheduler forgets its limit, for an observer.
    history: PressureHistory,
}

/// Why a scheduler last gave sequences back to its queue ([`Backoff::cause`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PressureCause {
    /// The device refused an allocation: the card is full.
    DeviceOutOfMemory,
    /// The paged KV pool had no free block: the scheduler's block accounting was short ([`crate::paged::pool_ran_dry`]).
    KvPoolDry,
}

impl PressureCause {
    /// The cause's stable name in a metrics document.
    pub fn slug(self) -> &'static str {
        match self {
            PressureCause::DeviceOutOfMemory => "device_out_of_memory",
            PressureCause::KvPoolDry => "kv_pool_dry",
        }
    }
}

/// The failures [`MemoryPressure`] has seen, by kind and wall-clock time.
#[derive(Clone, Copy, Debug, Default)]
struct PressureHistory {
    cause: Option<PressureCause>,
    last_device_oom_unix_ms: Option<u64>,
    last_pool_dry_unix_ms: Option<u64>,
}

/// A scheduler's back-off as an observer reads it ([`Scheduler::observe`]): whether it admits fewer sequences than its
/// batch, why, since when, and how far it is on its way back ([`MemoryPressure`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Backoff {
    /// The most sequences it admits at once while the card has shown it holds no more; `None` while it admits its
    /// whole batch.
    pub limit: Option<usize>,
    /// The fewest sequences in flight at a failure since it last drained or the card gained room.
    pub failed_at_width: Option<usize>,
    /// What the last failure was; `None` until one.
    pub cause: Option<PressureCause>,
    /// Wall-clock time of the last refused device allocation, in milliseconds since the Unix epoch.
    pub last_device_oom_unix_ms: Option<u64>,
    /// Wall-clock time the KV pool last ran dry, in milliseconds since the Unix epoch.
    pub last_pool_dry_unix_ms: Option<u64>,
    /// Iterations with work in flight and no failure since the last failure or growth.
    pub calm_iterations: u32,
    /// The calm iterations after which the limit next grows; `None` without a limit.
    pub grows_after_iterations: Option<u32>,
    /// The limit after that growth, `None` when it is the whole batch again (or there is no limit).
    pub next_limit: Option<usize>,
}

/// Milliseconds since the Unix epoch now: when a failure happened, for an observer on another machine.
fn unix_ms_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

impl MemoryPressure {
    /// Calm iterations after which a limit under the width that failed (or on a card that gained room) grows by half.
    const GROW_AFTER_STEPS: u32 = 4;
    /// Calm iterations after which a limit at the width that failed, on a card that gained no room, grows by an eighth.
    const PROBE_AFTER_STEPS: u32 = 32;
    /// Free device memory beyond what the failure left that counts as the card having gained room.
    const ROOM_GAINED_BYTES: u64 = 256 << 20;
    /// Failures of a sequence that is alone on the card after which it is refused: nothing else holds memory it could
    /// be waiting for. The prefix cache is given back before the last attempt.
    const LONE_ATTEMPTS: u32 = 3;

    /// A call with `in_flight` sequences failed; `dry`: the KV pool ran out of blocks rather than the device of memory.
    /// The caller records [`Self::free_at_failure`] once it has given back what the call carried.
    fn fail(&mut self, in_flight: usize, dry: bool) {
        self.failed_this_step = true;
        self.calm_steps = 0;
        let now = Some(unix_ms_now());
        if dry {
            self.history.cause = Some(PressureCause::KvPoolDry);
            self.history.last_pool_dry_unix_ms = now;
        } else {
            self.history.cause = Some(PressureCause::DeviceOutOfMemory);
            self.history.last_device_oom_unix_ms = now;
        }
        if dry && !self.dry_pending {
            self.dry_pending = true;
            return;
        }
        let in_flight = in_flight.max(1);
        self.failed_at = Some(self.failed_at.map_or(in_flight, |f| f.min(in_flight)));
        let halved = (in_flight / 2).max(1);
        self.limit = Some(self.limit.map_or(halved, |l| l.min(halved)));
    }

    /// Whether the batch is held under the width that failed or at it: only then is the device's free memory asked.
    fn at_failed_width(&self) -> bool {
        matches!((self.limit, self.failed_at), (Some(l), Some(f)) if l + 1 >= f)
    }

    /// How the limit `limit` grows next under a batch of `max`: after how many calm iterations, and to what width
    /// (`max` or more is the whole batch again).
    fn growth(&self, limit: usize, max: usize) -> (u32, usize) {
        if self.at_failed_width() {
            (Self::PROBE_AFTER_STEPS, limit + (limit / 8).max(1))
        } else {
            let cap = self.failed_at.map_or(max, |f| f.saturating_sub(1).max(limit + 1));
            (Self::GROW_AFTER_STEPS, (limit + (limit / 2).max(1)).min(cap))
        }
    }

    /// The back-off as an observer reads it, under a batch of `max`.
    fn report(&self, max: usize) -> Backoff {
        let limit = self.limit.map(|l| l.min(max));
        let growth = limit.map(|l| self.growth(l, max));
        Backoff {
            limit,
            failed_at_width: self.failed_at,
            cause: self.history.cause,
            last_device_oom_unix_ms: self.history.last_device_oom_unix_ms,
            last_pool_dry_unix_ms: self.history.last_pool_dry_unix_ms,
            calm_iterations: self.calm_steps,
            grows_after_iterations: growth.map(|(after, _)| after),
            next_limit: growth.and_then(|(_, grown)| (grown < max).then_some(grown)),
        }
    }

    /// An iteration that had `in_flight` sequences ended; `max` is the scheduler's own ceiling; `free`: the device's
    /// free bytes now, asked only when [`Self::at_failed_width`].
    fn end_step(&mut self, in_flight: usize, max: usize, free: Option<u64>) {
        if std::mem::take(&mut self.failed_this_step) {
            return;
        }
        if in_flight == 0 {
            *self = MemoryPressure { history: self.history, ..MemoryPressure::default() };
            return;
        }
        self.lone_failures = 0;
        self.dry_pending = false;
        let Some(limit) = self.limit else { return };
        if self.at_failed_width() && matches!((free, self.free_at_failure), (Some(now), Some(then)) if now >= then.saturating_add(Self::ROOM_GAINED_BYTES)) {
            // The card gained room since the failure: the width that failed no longer bounds it.
            self.failed_at = None;
            self.free_at_failure = None;
        }
        self.calm_steps += 1;
        let (after, grown) = self.growth(limit, max);
        if self.calm_steps >= after {
            self.calm_steps = 0;
            self.limit = (grown < max).then_some(grown);
            if self.limit.is_none() {
                self.failed_at = None;
                self.free_at_failure = None;
            }
        }
    }
}

/// What [`Scheduler::admissibility`] found out about one request.
enum Admissibility {
    Admissible,
    /// Its adapter is still loading: asked about again next iteration.
    AdapterLoading,
    Refused(RejectReason),
}

/// What the queue looks like when an admission decision is made.
#[derive(Clone, Copy, Debug)]
pub struct QueueState {
    /// Requests already waiting ahead of this one (its position in the queue).
    pub queued_ahead: usize,
    /// Sequences currently decoding.
    pub running: usize,
    /// KV blocks free in the pool.
    pub free_blocks: u32,
    /// Observed mean milliseconds a request takes from the start of its service (admission out of the queue) to
    /// completion, excluding time spent queued; `None` until one has completed.
    pub mean_service_ms: Option<f64>,
}

/// Decide what to do with work that arrives beyond capacity.
///
/// `perf overload` measured the default (queue without bound) collapsing once
/// offered load ran past capacity: goodput fell away because compute was spent on
/// answers past their deadline. An engine is rewarded for refusing work it
/// provably cannot finish in time; policies are pure functions of
/// [`QueueState`], unit-testable with no engine at all.
pub trait AdmissionPolicy: Send + Sync {
    fn name(&self) -> &'static str;
    /// May this request enter the queue / stay admissible?
    fn admit(&self, req: &Request, state: &QueueState) -> bool;
}

/// Queue without bound — the historical behaviour and the default.
pub struct UnboundedQueue;
impl AdmissionPolicy for UnboundedQueue {
    fn name(&self) -> &'static str {
        "unbounded_queue"
    }
    fn admit(&self, _req: &Request, _state: &QueueState) -> bool {
        true
    }
}

/// Refuse once `max` or more requests are already waiting (so at most `max` ever queue).
pub struct MaxQueueDepth(pub usize);
impl AdmissionPolicy for MaxQueueDepth {
    fn name(&self) -> &'static str {
        "max_queue_depth"
    }
    fn admit(&self, _req: &Request, state: &QueueState) -> bool {
        state.queued_ahead < self.0
    }
}

/// Refuse work that provably cannot start inside its deadline: everything
/// ahead must clear first, and if that alone exceeds the budget the compute
/// would be spent on an answer nobody can use.
pub struct DeadlineAware {
    /// Per-request start deadline, ms.
    pub deadline_ms: f64,
}
impl AdmissionPolicy for DeadlineAware {
    fn name(&self) -> &'static str {
        "deadline_aware"
    }
    fn admit(&self, _req: &Request, state: &QueueState) -> bool {
        match state.mean_service_ms {
            Some(svc) => (state.queued_ahead as f64) * svc <= self.deadline_ms,
            None => true, // nothing measured yet — cannot prove lateness
        }
    }
}

/// What one [`Scheduler::step_report`] iteration did. Latency metrics
/// (time-to-first-token, inter-token latency) are computed from this: [`Scheduler::step`]
/// alone reports only *completions*, which is too coarse to see when a sequence
/// was admitted or when each token landed, so no caller can derive TTFT/ITL from it.
#[derive(Debug, Default)]
pub struct StepReport {
    /// Requests admitted (prefilled + first token sampled) this iteration.
    pub admitted: Vec<u64>,
    /// `(id, tokens produced this iteration)` — the first token counts on the
    /// iteration the request was admitted.
    pub produced: Vec<(u64, usize)>,
    /// Requests that finished this iteration.
    pub finished: Vec<u64>,
    /// Requests refused at admission — impossible sizes and policy rejections
    /// alike. Refusing beats both crashing and queueing forever.
    pub rejected: Vec<(u64, RejectReason)>,
    /// The same `(id, tokens)` pairs [`Scheduler::step`] returns.
    pub completed: Vec<(u64, Vec<u32>)>,
    /// For each of `completed`, the log-probability of every generated token
    /// under the distribution it was decoded from: the temperature, top-k and
    /// top-p truncated softmax a sampled token was drawn from, and `0.0` for
    /// greedy decoding (deterministic). Same order and lengths as `completed`.
    pub completed_logprobs: Vec<(u64, Vec<f32>)>,
    /// For each of `completed` whose every token (and its stop token) was drawn by a decode step that reported the
    /// token's log-probability under the whole row at the request temperature, those figures, one per generated
    /// token and one more for the stop token: the behaviour policy of a draw that cut the row (top-k, top-p, min-p),
    /// from the arithmetic that drew the tokens. A request not listed has no such trace: its tokens were greedy,
    /// speculated, or sampled on the host, and a caller that needs the figures scores them.
    pub completed_traces: Vec<(u64, Vec<f32>)>,
    /// For each of `completed` that asked for the top of every row ([`SampleParams::trace_top`]) and whose every token
    /// (and its stop token) was drawn by a decode step that reported it ([`Drawn::Traced`]): per generated token and one
    /// more for the stop token, the `trace_top` most probable `(token, whole-row log-probability)` pairs of the row it was
    /// drawn from, most probable first, at the request temperature. The drawn token's figure in
    /// [`Self::completed_traces`] is its entry in the list whenever it is among them. A request not listed asked for
    /// none, or drew a token from a path that cannot report the list (a cut draw, a greedy, speculated or host-sampled
    /// token): a caller that needs the lists scores the tokens.
    pub completed_top_lists: Vec<(u64, TopLists)>,
    /// For each of `completed` that asked for its sampler's support ([`SampleParams::trace_support`]) and whose draw cuts
    /// the row: per generated token and one more for the stop token, the survivors its draw kept ([`Drawn::Supported`]),
    /// or the first position that could not report them. The sampled tokens' figures under those supports are
    /// [`Self::completed_logprobs`] (and the stop token's [`Completion::stop_logprob`]).
    pub completed_supports: Vec<(u64, Supports)>,
    /// For each of `completed`, how its prompt was served and why it stopped (see [`Completion`]).
    pub completed_meta: Vec<(u64, Completion)>,
    /// For each of `completed`, the MoE routing the decoder recorded for its prompt and generated tokens, while
    /// [`Scheduler::record_routing`] is on (position `p` is the `p`-th token of prompt then generated tokens).
    pub completed_routing: Vec<(u64, crate::routing::RoutingLog)>,
    /// Requests preempted this iteration: their KV went to host RAM and their
    /// device blocks back to the pool (see [`crate::kv_offload`]).
    pub demoted: Vec<u64>,
    /// Requests whose KV came back from host RAM this iteration.
    pub promoted: Vec<u64>,
    /// Requests preempted by recompute this iteration: their KV was dropped
    /// and they were requeued to prefill their context again.
    pub recomputed: Vec<u64>,
}

/// The oldest prefilling sequence's share of an iteration's prompt rows is one part in this many (see
/// [`Scheduler::oldest_floor`]).
const OLDEST_SHARE: usize = 8;

/// A submitted request that has not been admitted yet.
struct Waiting {
    id: u64,
    /// What the request's tokens are held to ([`SampleParams::constrained`]).
    constraint: Option<Box<dyn TokenConstraint>>,
    req: Request,
    /// The adapter the request runs under; `None` is the base model.
    adapter: Option<AdapterId>,
    /// The security domain the request's K/V may be shared in ([`Submission::domain`]).
    domain: KvDomain,
    sample: SampleParams,
    seed: u64,
    /// `Some` when this is a running sequence that was preempted by
    /// recompute: `req.prompt` is then the context whose KV must be rebuilt and
    /// `req.max_new` is still the request's whole token budget.
    resume: Option<Resume>,
    /// Embedding rows of the prompt. They index the ORIGINAL prompt, which a
    /// preempted sequence's context starts with, so they stay valid through a
    /// recompute.
    embeds: Option<std::sync::Arc<PromptEmbeds>>,
    /// The first prompt token outside the vocabulary, found once when the request was queued (O(prompt)) so
    /// admission, which looks at every waiting request each iteration, does not scan the prompt again. `None`
    /// for a prompt that passed, which is every one a preempted sequence requeues.
    bad_token: Option<u32>,
}

impl Waiting {
    /// Where this request's K/V may be shared: its domain and adapter.
    fn scope(&self) -> KvScope {
        KvScope::new(self.domain, self.adapter.map_or(BASE_KV_NAMESPACE, |a| a.kv_namespace()))
    }
}

/// What a sequence preempted by recompute carries through the waiting queue so
/// that, once its context is prefilled again, it continues exactly where it
/// stopped instead of starting over: the tokens already produced, the sampler's
/// RNG stream and the adaptive speculation window. Its adapter stays pinned
/// the whole time.
struct Resume {
    /// The whole-row figures of `generated` ([`Running::whole`]) and their top lists ([`Running::tops`]).
    whole: Option<Vec<f32>>,
    tops: Option<TopLists>,
    /// The supports of `generated` ([`Running::supports`]).
    supports: Option<Supports>,
    generated: Vec<u32>,
    /// The log-probability of each token in `generated`.
    logprobs: Vec<f32>,
    /// The token whose K/V is not in the cache yet (the last one produced).
    next_input: u32,
    spec: speculate::SeqSpec,
    rng: data::rng::Rng,
    /// Where the sequence was in its think block.
    think: Option<sampler::ThinkState>,
    /// Prompt tokens the first admission served from the prefix cache.
    cached_tokens: usize,
    /// The routing recorded before the preemption, continued after it.
    routing: Option<crate::routing::RoutingLog>,
}

/// What a finished request reports beside its tokens, the same for every decoder whatever shape its cache has.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Completion {
    /// Prompt tokens the decoder's prefix cache served instead of computing them (0 for a cold prompt).
    pub cached_tokens: usize,
    /// The stop token the sequence ended on. It is not among the generated tokens (a stop id is a control
    /// signal, not output); `None` when the sequence ended on its token budget or was cancelled.
    pub stop_token: Option<u32>,
    /// The log-probability the stop token was drawn with (`0.0` under greedy decoding): `Some` exactly when
    /// [`Self::stop_token`] is. An objective that trains the policy to stop needs it as it does the log-probability
    /// of every generated token.
    pub stop_logprob: Option<f32>,
    /// What the request cost the scheduler, filled for a request that finished ([`StepReport::completed_meta`]).
    pub timing: SequenceTiming,
}

/// What one finished request cost the scheduler, in seconds of its clock ([`Scheduler::set_clock`]): what a server
/// reports per request so a caller can price it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SequenceTiming {
    /// From submission until it left the queue (its first admission).
    pub queue_s: f64,
    /// From leaving the queue until its first token: its prompt read, in slices between other sequences' steps.
    pub prefill_s: f64,
    /// From its first token until it finished.
    pub decode_s: f64,
    /// Its share of the decoder's time: each iteration's time divided evenly among the sequences it carried (prefilling
    /// or decoding). The shares of every request sum to the time the iterations took; a request waiting in the queue,
    /// or preempted to host memory, is charged nothing.
    pub compute_s: f64,
}

/// The instants and the running charge [`SequenceTiming`] is made of, for one request from submission to its end.
#[derive(Clone, Copy, Debug)]
struct SeqClock {
    submitted: f64,
    started: Option<f64>,
    first_token: Option<f64>,
    compute_s: f64,
}

impl SeqClock {
    fn timing(&self, now: f64) -> SequenceTiming {
        let started = self.started.unwrap_or(now);
        let first = self.first_token.unwrap_or(now);
        SequenceTiming { queue_s: started - self.submitted, prefill_s: first - started, decode_s: now - first, compute_s: self.compute_s }
    }
}

/// A request being prefilled over several iterations: it holds its blocks and a
/// slot of the batch but does not decode yet.
struct Prefilling {
    id: u64,
    constraint: Option<Box<dyn TokenConstraint>>,
    prompt: Vec<u32>,
    /// Prompt tokens already in.
    done: usize,
    /// Blocks the prompt adopts from the prefix cache, asked of the decoder once at admission: they are resident
    /// already and owed nothing (see [`Scheduler::prefill_owed`]).
    adopted: u32,
    max_new: usize,
    stop: Vec<u32>,
    adapter: Option<AdapterId>,
    sample: SampleParams,
    seed: u64,
    table: BlockTable,
    resume: Option<Resume>,
    embeds: Option<std::sync::Arc<PromptEmbeds>>,
    /// What the decoder answered when asked to make a prefix of this prompt
    /// resumable for a waiting request ([`PagedDecoder::hint_shared_prefix`]):
    /// the prefix it will file, or `None` once it declined. Unasked: unset.
    shared_hint: Option<Option<usize>>,
}

/// A sequence the scheduler is actively decoding.
struct Running {
    id: u64,
    constraint: Option<Box<dyn TokenConstraint>>,
    table: BlockTable,
    /// Pinned in the decoder from admission until the sequence is dropped
    /// (finished, cancelled, or the scheduler torn down), preempted or not.
    adapter: Option<AdapterId>,
    generated: Vec<u32>,
    /// `logprobs[i]` is the log-probability `generated[i]` was decoded with
    /// (see [`StepReport::completed_logprobs`]).
    logprobs: Vec<f32>,
    /// `whole[i]` is the log-probability of `generated[i]` under the whole row at the request temperature, as the
    /// decode step that drew it reported it ([`Drawn::Token`]): the behaviour policy a trainer weighs the token by,
    /// whatever cut the draw made. `None` once any token came from a path that does not report it (a greedy or
    /// speculated step, a row sampled on the host): such a sequence's trace is scored afterwards instead.
    whole: Option<Vec<f32>>,
    /// The whole-row figure of the stop token, with [`Self::stop_logprob`].
    stop_whole: Option<f32>,
    /// The whole-row figure of the token about to be accepted, set by the step that drew it and taken by
    /// [`accept_token`].
    next_whole: Option<f32>,
    /// For a request that asked for the top of each row ([`SampleParams::trace_top`]): `tops[i]` is the row `generated[i]`
    /// was drawn from, its most probable tokens with their whole-row log-probabilities ([`Drawn::Traced`]). `None` for a
    /// request that did not ask, and once any token came from a step that did not report its list: the list is then
    /// scored afterwards.
    tops: Option<TopLists>,
    /// The stop token's row, with [`Self::stop_whole`], and the row of the token about to be accepted ([`Self::next_whole`]).
    stop_top: Option<Vec<(u32, f32)>>,
    next_top: Option<Vec<(u32, f32)>>,
    /// For a request whose cut draw reports its support ([`SampleParams::trace_support`]): the support of each of
    /// `generated`, or the first position that reported none. `None` for a request that did not ask (or draws
    /// over the whole row).
    supports: Option<Supports>,
    /// The stop token's support, and the support the step that drew the next token reported (`Some(None)`: the draw
    /// overflowed its cap).
    stop_support: Option<Vec<u32>>,
    next_support: Option<Option<Vec<u32>>>,
    max_new: usize,
    stop: Vec<u32>,
    next_input: u32,
    /// The prompt followed by `generated`: what a drafter reads.
    context: Vec<u32>,
    /// This sequence's adaptive speculation window.
    spec: speculate::SeqSpec,
    done: bool,
    /// This sequence's sampling params + its own RNG stream. Kept per-sequence
    /// (not per-batch) so a `seed` reproduces exactly regardless of what else
    /// is in the batch alongside it.
    sample: SampleParams,
    /// Where the sequence is in its think block when a thinking budget was asked for.
    think: Option<sampler::ThinkState>,
    /// What the logit processors have read of `context` so far (empty until a processor is asked for).
    procs: ProcessorState,
    /// The seed `rng` started from, kept so a preempted sequence can be
    /// requeued as the request it was.
    seed: u64,
    rng: data::rng::Rng,
    /// Prompt tokens served from the decoder's prefix cache when the sequence was first admitted
    /// (see [`BlockTable::cached_rows`]); a recompute after preemption does not change it.
    cached_tokens: usize,
    /// The stop token that ended the sequence, once it has, and the log-probability it was drawn with.
    stop_token: Option<u32>,
    stop_logprob: Option<f32>,
    /// The prompt's embedding rows, kept for a recompute (see [`Waiting::embeds`]).
    embeds: Option<std::sync::Arc<PromptEmbeds>>,
}

/// The block tables of the sequences `in_batch` marks, in `running` order. O(running).
fn active_tables<'a>(running: &'a mut [Running], in_batch: &[bool]) -> Vec<&'a mut BlockTable> {
    running.iter_mut().zip(in_batch).filter(|(_, &on)| on).map(|(r, _)| &mut r.table).collect()
}

/// The token each sequence of `active` samples from its candidates (`candidates[bi]` for `active[bi]`): real
/// sampling under the sequence's own parameters, penalties and random stream.
fn sample_rows(running: &mut [Running], active: &[usize], candidates: &[Vec<(u32, f32)>]) -> Vec<Vec<(u32, f32)>> {
    active
        .iter()
        .enumerate()
        .map(|(bi, &si)| {
            let r = &mut running[si];
            // A keyed request draws from its list as it would from its row, so its tokens do not depend on whether
            // the step read candidates or rows.
            if let Some(d) = RowDraw::of(&r.sample, r.seed, r.context.len()) {
                return vec![draw_list(&candidates[bi], d, None)];
            }
            let ctx = SampleContext { context: &r.context, prompt_len: r.context.len() - r.generated.len() };
            vec![sample_in_context_with(&candidates[bi], r.sample, &ctx, &mut r.procs, &mut r.rng)]
        })
        .collect()
}

/// Each sequence's keyed draw for a step that reads or draws whole rows (`draws[bi]` for `active[bi]`): `None` for a
/// request the keyed draw does not cover, which takes its row to the host sampler.
fn row_draws(running: &[Running], active: &[usize]) -> Vec<Option<RowDraw>> {
    active.iter().map(|&si| RowDraw::of(&running[si].sample, running[si].seed, running[si].context.len())).collect()
}

/// [`sample_rows`] over a keyed step's answers (`drawn[bi]` for `active[bi]`): a row drawn by the decoder is taken
/// as it is, and a row read back is sampled from the exact distribution of the sequence's own parameters
/// ([`sample_logits_row`]), every such row in parallel on the CPU pool.
fn settle_drawn(running: &mut [Running], active: &[usize], drawn: Vec<Drawn>) -> Vec<Vec<(u32, f32)>> {
    assert_eq!(active.len(), drawn.len(), "a keyed step answers every row");
    debug_assert!(active.windows(2).all(|w| w[0] < w[1]), "the active sequences are in running order");
    let mut picked: Vec<Option<(u32, f32)>> = drawn.iter().map(|d| match d { Drawn::Token(t, lp, _) | Drawn::Traced(t, lp, _, _) => Some((*t, *lp)), Drawn::Supported(s) => Some((s.token, s.sampler)), Drawn::Row(_) => None }).collect();
    let mut drawn = drawn;
    for (&si, d) in active.iter().zip(&mut drawn) {
        match d {
            Drawn::Token(_, _, whole) => running[si].next_whole = Some(*whole),
            Drawn::Traced(_, _, whole, top) => {
                running[si].next_whole = Some(*whole);
                running[si].next_top = Some(std::mem::take(top));
            }
            Drawn::Supported(s) => {
                running[si].next_whole = Some(s.whole);
                running[si].next_top = s.top.take();
                running[si].next_support = Some(s.support.take());
            }
            Drawn::Row(_) => {}
        }
    }
    // The sequences whose rows came back, each with its row and a slot for its token, in running order.
    let mut rows = active.iter().zip(drawn).filter_map(|(&si, d)| match d { Drawn::Row(row) => Some((si, row)), Drawn::Token(..) | Drawn::Traced(..) | Drawn::Supported(..) => None }).peekable();
    let mut on_host: Vec<(&mut Running, Vec<f32>, (u32, f32))> = Vec::new();
    for (si, r) in running.iter_mut().enumerate() {
        if rows.peek().is_some_and(|&(want, _)| want == si) {
            on_host.push((r, rows.next().expect("peeked").1, (0, 0.0)));
        }
    }
    if !on_host.is_empty() {
        backend_cpu::par::chunks_mut(&mut on_host, 1, |_, one| {
            let (r, row, out) = &mut one[0];
            if let Some(c) = r.constraint.as_deref_mut() {
                mask_row(row, c);
            }
            let ctx = SampleContext { context: &r.context, prompt_len: r.context.len() - r.generated.len() };
            *out = sample_logits_row(row, r.sample, &ctx, &mut r.procs, &mut r.rng);
        });
        let mut host = on_host.into_iter().map(|(_, _, out)| out);
        for p in picked.iter_mut().filter(|p| p.is_none()) {
            *p = host.next();
        }
    }
    picked.into_iter().map(|p| vec![p.expect("every row answered")]).collect()
}

/// Accept a freshly sampled token into `r`.
///
/// If `next` is one of the sequence's stop ids, `r` is marked done WITHOUT
/// appending it to `generated` — a stop id is a control signal, not output
/// text. Appending it (the previous behavior) meant the token's decoded text
/// (e.g. Qwen's `<|im_end|>`) leaked into every streamed response, since
/// `generated`/`tokens_of` feed the text returned to callers. Otherwise
/// `next` is appended normally, and `r` is marked done if `max_new` is now
/// reached. A free function (not `Scheduler<D>::accept_token`) because it
/// only ever touches `Running`, never `D`/`self`.
fn accept_token(r: &mut Running, next: u32, logprob: f32) {
    if let Some(c) = r.constraint.as_deref_mut() {
        c.accept(next);
    }
    // A token whose step did not report its whole-row figure leaves the sequence without a complete decode-time trace.
    let whole = r.next_whole.take();
    let top = r.next_top.take();
    if whole.is_none() {
        r.whole = None;
    }
    // A request that asked for the top lists has a complete set only when every token's step reported its list.
    if r.tops.is_some() && top.is_none() {
        r.tops = None;
    }
    // A request that reports its supports keeps them only while every token's step reported one.
    let support = r.next_support.take();
    let stopping = r.stop.contains(&next);
    if let Some(Ok(supports)) = r.supports.as_mut() {
        let position = r.generated.len();
        match support {
            None => r.supports = Some(Err(SupportGap::Unreported { position })),
            Some(None) => r.supports = Some(Err(SupportGap::Overflow { position })),
            Some(Some(ids)) if stopping => r.stop_support = Some(ids),
            Some(Some(ids)) => supports.push(ids),
        }
    }
    if stopping {
        r.done = true;
        r.stop_token = Some(next);
        r.stop_logprob = Some(logprob);
        r.stop_whole = whole;
        r.stop_top = top;
        return;
    }
    if let (Some(traced), Some(whole)) = (r.whole.as_mut(), whole) {
        traced.push(whole);
    }
    if let (Some(lists), Some(top)) = (r.tops.as_mut(), top) {
        lists.push(top);
    }
    if let Some(t) = r.think.as_mut() {
        t.accept(next);
    }
    r.generated.push(next);
    r.logprobs.push(logprob);
    r.context.push(next);
    r.next_input = next;
    if r.generated.len() >= r.max_new {
        r.done = true;
    }
}

/// The token a thinking budget forces: its own, or for an end of turn the request's first end-of-turn token
/// (`None` when the request has none, and the sequence then simply ends).
fn forced_token(forced: sampler::Forced, stop: &[u32]) -> Option<u32> {
    match forced {
        sampler::Forced::Token(token) => Some(token),
        sampler::Forced::EndTurn => stop.first().copied(),
    }
}

/// How many times a scoring pass asks whether its adapter is resident yet (a millisecond apart) before it gives up.
const ADAPTER_LOAD_POLLS: u32 = 10_000;

/// **Continuous-batching scheduler.** Requests are submitted at any time, admitted
/// when the KV pool + batch have room (prefilled + first token sampled), then every
/// running sequence advances together in one batched decode step per iteration.
/// Finished sequences return their blocks immediately, so newly submitted requests
/// can be admitted mid-flight — the batch composition changes each iteration to keep
/// as much useful work resident as possible. Generic over the model's own
/// [`PagedDecoder`]; `qwen3::serve::Scheduler` is `Scheduler<qwen3::serve::Engine>`.
pub struct Scheduler<D: PagedDecoder> {
    dec: D,
    /// The KV pool as the last iteration left it: `(free tokens, total tokens)`, read by [`Scheduler::kv_pool`]
    /// without the decoder (whose allocator is only reachable mutably).
    kv_pool: (u64, u64),
    waiting: VecDeque<Waiting>,
    /// Requests admitted and being prefilled in slices, oldest first.
    prefilling: VecDeque<Prefilling>,
    running: Vec<Running>,
    next_id: u64,
    /// The security domain of every caller scope this scheduler has seen ([`Self::domain_of`]).
    domains: DomainIds,
    max_running: usize,
    /// Admission policy — what to do with work arriving beyond capacity.
    admission: Box<dyn AdmissionPolicy>,
    /// EWMA of ms per completed request, from the start of its service (not its submission), feeding DeadlineAware
    /// decisions: the policy multiplies it by the queue length, so queue wait must not be in it.
    mean_service_ms: Option<f64>,
    /// Clock seconds at which each admitted request left the queue and began service; feeds `mean_service_ms`.
    started: HashMap<u64, f64>,
    /// Each request's timing from submission until it is reported finished, cancelled or refused ([`SequenceTiming`]).
    clocks: HashMap<u64, SeqClock>,
    /// Policy rejections made at submit time, surfaced in the next report.
    pending_rejects: Vec<(u64, RejectReason)>,
    /// Max prompt tokens prefilled per iteration before yielding to decode.
    ///
    /// Prefill is chunked: each iteration spends at most this many prompt tokens
    /// across the sequences being prefilled, so a long prompt spans several
    /// iterations. Unbounded, a burst of N arrivals would perform N whole prompt
    /// forwards back-to-back while every running sequence stalls - measured as TTFA and inter-token
    /// tail latency each growing by an order of magnitude from concurrency 1 to
    /// 32, with the interactive SLO met at no concurrency level. Bounding the
    /// prefill work per iteration lets decode run every iteration and spreads
    /// a burst across several; the budget always admits at least one waiting
    /// request per iteration, so nothing can starve.
    prefill_budget: u32,
    /// Admitted sequences whose KV currently lives in host RAM
    /// ([`crate::kv_offload`]), waiting for device blocks to come back. FIFO:
    /// the sequence demoted longest ago resumes first.
    ///
    /// These are NOT waiting requests - they have been prefilled, they have
    /// produced tokens, and their whole cache exists; only their device blocks
    /// were taken away. That is why admission stops while any of them is
    /// outstanding: preferring new work over work already in flight would let
    /// a busy queue starve a preempted sequence for as long as it stays busy.
    swapped: VecDeque<Running>,
    /// Proposal source installed with [`Scheduler::set_drafter`]; `None` uses
    /// the decoder's own [`PagedDecoder::draft`].
    drafter: Option<Box<dyn Drafter>>,
    spec_policy: SpecPolicy,
    spec_stats: SpecStats,
    /// Plain and speculative step rates per batch-size bucket - see [`speculate::CostGate`].
    gate: speculate::CostGate,
    spec_costs: speculate::SpecCosts,
    /// Whether new prompts prepare the drafter - see [`speculate::PrefillGate`].
    prefill_gate: speculate::PrefillGate,
    /// Seconds, for the cost gate and the mixed iteration's cost model.
    clock: Box<dyn Fn() -> f64 + Send>,
    /// What a mixed iteration of a given number of rows costs - see [`StepCost`].
    step_cost: StepCost,
    /// How many sequences the card has shown it can hold - see [`MemoryPressure`].
    pressure: MemoryPressure,
    /// The oldest prefilling sequence and the prompt rows it has earned by being passed over, on a decoder that reads
    /// whole prompts (see [`Scheduler::oldest_due`]).
    oldest_credit: Option<(u64, usize)>,
    /// Token rows of one KV block of the decoder's pool.
    block_rows: u32,
    /// The decoder's MoE calls while every admitted sequence records its routing ([`Scheduler::record_routing`]).
    routing_calls: Option<Vec<crate::routing::RouterCallShape>>,
    /// Tokens decoded and prefilled, and their rate over a window ([`Self::observe`]).
    throughput: observe::Throughput,
}

impl<D: PagedDecoder> Scheduler<D> {
    pub fn new(mut dec: D, max_running: usize) -> Scheduler<D> {
        let max_running = dec.max_batch().map_or(max_running, |m| max_running.min(m));
        dec.prepare_decode(max_running);
        let block_rows = dec.alloc_mut().block_size();
        // Default budget: two full prefill chunks per iteration. Enough to keep
        // admission moving under load, small enough that running sequences see
        // a decode step between arrivals.
        let prefill_budget = dec.prefill_batch_tokens().or(dec.prefill_interleave_tokens()).map_or_else(|| dec.max_prefill_tokens().saturating_mul(2), |n| n as u32).max(1);
        let kv_pool = pool_reading(&mut dec);
        Scheduler {
            dec,
            kv_pool,
            waiting: VecDeque::new(),
            prefilling: VecDeque::new(),
            running: Vec::new(),
            next_id: 0,
            domains: DomainIds::default(),
            max_running,
            admission: Box::new(UnboundedQueue),
            mean_service_ms: None,
            started: HashMap::new(),
            clocks: HashMap::new(),
            pending_rejects: Vec::new(),
            prefill_budget,
            swapped: VecDeque::new(),
            drafter: None,
            spec_policy: SpecPolicy::default(),
            spec_stats: SpecStats::default(),
            gate: speculate::CostGate::default(),
            spec_costs: speculate::SpecCosts::default(),
            prefill_gate: speculate::PrefillGate::default(),
            clock: {
                let start = std::time::Instant::now();
                Box::new(move || start.elapsed().as_secs_f64())
            },
            step_cost: StepCost::default(),
            pressure: MemoryPressure::default(),
            oldest_credit: None,
            block_rows,
            routing_calls: None,
            throughput: observe::Throughput::new(0.0),
        }
    }

    /// Record the MoE routing of every sequence admitted from now on (`true`), reported with its completion in
    /// [`StepReport::completed_routing`]; `false` stops. Refused, naming the decoder's gap, when the decoder does not
    /// record routing ([`PagedDecoder::routing_calls`]).
    pub fn record_routing(&mut self, on: bool) -> Result<(), String> {
        self.routing_calls = match on {
            false => None,
            true => Some(self.dec.routing_calls().ok_or_else(|| "this decoder does not record its MoE routing (PagedDecoder::routing_calls)".to_string())?),
        };
        Ok(())
    }

    /// Install an admission policy (default: [`UnboundedQueue`], the historical
    /// behaviour). Applied at submit time; a refused request is reported in the
    /// next iteration's [`StepReport::rejected`].
    pub fn set_admission(&mut self, p: Box<dyn AdmissionPolicy>) {
        self.admission = p;
    }

    /// Override the per-iteration prefill budget (tokens). `u32::MAX` restores
    /// the old admit-everything behaviour; recorded by `brain perf` in the
    /// artifact's target config so a run states the policy it used.
    pub fn set_prefill_budget(&mut self, tokens: u32) {
        self.prefill_budget = tokens.max(1);
    }

    /// Enqueue a request; returns its id (results come back keyed by it).
    /// Submit a request. The admission policy is consulted HERE — a refusal
    /// returns the id with the request never queued, and the rejection appears
    /// in the next [`Scheduler::step_report`]. Greedy — identical to
    /// `submit_sampled(req, SampleParams::greedy(), 0)`, kept as the
    /// zero-argument-change entry point every existing caller already uses.
    pub fn submit(&mut self, req: Request) -> u64 {
        self.submit_sampled(req, SampleParams::greedy(), 0)
    }

    /// [`Self::submit`] with real (non-greedy) sampling params and this
    /// sequence's own RNG seed — reproducible regardless of what else is in
    /// the batch alongside it, since each `Running` sequence carries its own
    /// RNG stream (see `Running::rng`), never a batch-shared one.
    pub fn submit_sampled(&mut self, req: Request, sample: SampleParams, seed: u64) -> u64 {
        self.enqueue(req, None, sample, seed)
    }

    /// [`Self::submit_sampled`] for a request that runs under `adapter`.
    ///
    /// While the adapter is not resident ([`AdapterAvailability::Loading`])
    /// the request waits WITHOUT holding up the requests behind it, so a cold
    /// adapter cannot delay base traffic; a decoder that does not serve the
    /// adapter makes the request come back in [`StepReport::rejected`] as
    /// [`RejectReason::AdapterUnavailable`]. Once admitted, the sequence's
    /// block table is in the adapter's KV namespace and the adapter stays
    /// pinned in the decoder until the sequence is gone.
    pub fn submit_for_adapter(&mut self, req: Request, adapter: AdapterId, sample: SampleParams, seed: u64) -> u64 {
        self.enqueue(req, Some(adapter), sample, seed)
    }

    fn enqueue(&mut self, req: Request, adapter: Option<AdapterId>, sample: SampleParams, seed: u64) -> u64 {
        self.enqueue_submission(Submission { adapter, sample, seed, ..Submission::new(req) })
    }

    /// [`Self::submit_embedded_for`] with the request's tokens held to `constraint` ([`SampleParams::constrained`]):
    /// each drawn on the host from its whole row among the tokens the constraint allows. A decoder that cannot read
    /// its rows back refuses it in the next report ([`RejectReason::InexactSampling`]).
    pub fn submit_constrained(&mut self, req: Request, embeds: Option<PromptEmbeds>, adapter: Option<AdapterId>, sample: SampleParams, seed: u64, constraint: Box<dyn TokenConstraint>) -> u64 {
        self.submit_with(Submission { embeds: embeds.map(std::sync::Arc::new), adapter, sample, seed, constraint: Some(constraint), ..Submission::new(req) })
    }

    /// [`Self::submit_sampled`] for a prompt some of whose positions are
    /// embedding rows (a multimodal request). `embeds` must fit the prompt and
    /// the decoder ([`PagedDecoder::embed_width`]); a request that does not is
    /// reported in the next [`StepReport::rejected`] as
    /// [`RejectReason::InvalidEmbeds`] and never queued. The rows travel with the
    /// request through chunked prefill and preemption by recompute.
    pub fn submit_embedded(&mut self, req: Request, embeds: PromptEmbeds, sample: SampleParams, seed: u64) -> u64 {
        self.submit_embedded_for(req, embeds, None, sample, seed)
    }

    /// [`Self::submit_embedded`] for a request that may run under `adapter` ([`Self::submit_for_adapter`]): the
    /// adapter's deltas apply to the decoder's linear layers whatever the input rows are, and the prompt's cached
    /// K/V lives in the adapter's namespace, never the base's.
    pub fn submit_embedded_for(&mut self, req: Request, embeds: PromptEmbeds, adapter: Option<AdapterId>, sample: SampleParams, seed: u64) -> u64 {
        self.submit_with(Submission { embeds: Some(std::sync::Arc::new(embeds)), adapter, sample, seed, ..Submission::new(req) })
    }

    /// The [`KvDomain`] of the caller scope `scope` (`capability::Invocation::scope`: who the serving surface
    /// authenticated, the notion fair-share already tells callers apart by): what [`Submission::domain`] is set from.
    /// An empty scope is the shared domain; every other scope is a domain of its own, and the same one each time.
    pub fn domain_of(&mut self, scope: &str) -> KvDomain {
        self.domains.of(scope)
    }

    /// Enqueue `submission`, the one entry every `submit_*` form reduces to: the only one that names a security
    /// [`KvDomain`].
    pub fn submit_with(&mut self, mut submission: Submission) -> u64 {
        if let Some(refused) = submission.embeds.as_ref().and_then(|e| self.refuse_embeds(&submission.req, e)) {
            return refused;
        }
        if submission.constraint.is_some() {
            submission.sample = SampleParams { constrained: true, ..submission.sample };
        }
        self.enqueue_submission(submission)
    }

    /// The id of `req` refused for embedding rows that do not fit it or the decoder, reported in the next report.
    fn refuse_embeds(&mut self, req: &Request, embeds: &PromptEmbeds) -> Option<u64> {
        let why = embeds.refusal(req.prompt.len(), self.dec.embed_width())?;
        let id = self.next_id;
        self.next_id += 1;
        self.pending_rejects.push((id, RejectReason::InvalidEmbeds { why }));
        Some(id)
    }

    fn enqueue_submission(&mut self, submission: Submission) -> u64 {
        let Submission { req, domain, adapter, embeds, sample, seed, constraint } = submission;
        let id = self.next_id;
        self.next_id += 1;
        let state = QueueState {
            queued_ahead: self.waiting.len(),
            running: self.running.len(),
            free_blocks: self.dec.free_blocks(),
            mean_service_ms: self.mean_service_ms,
        };
        if !self.admission.admit(&req, &state) {
            self.pending_rejects.push((id, RejectReason::PolicyRejected { policy: self.admission.name() }));
            return id;
        }
        if let Some(reason) = self.sampling_refusal(sample) {
            self.pending_rejects.push((id, reason));
            return id;
        }
        let bad_token = self.invalid_token(&req.prompt);
        self.waiting.push_back(Waiting { id, constraint, req, adapter, domain, sample, seed, resume: None, embeds, bad_token });
        self.clocks.insert(id, SeqClock { submitted: (self.clock)(), started: None, first_token: None, compute_s: 0.0 });
        id
    }

    /// Cancel a request: drop it whether queued or mid-decode and return its KV
    /// blocks to the pool immediately. Returns the tokens produced so far, or
    /// `None` if the id is unknown (already finished, or never submitted).
    ///
    /// Without this, an abandoned request keeps decoding to `max_new` — spending
    /// device time on output nobody will read, and holding KV blocks that
    /// requests still being waited on need. Reclaiming on cancel is what stops a
    /// server under normal churn from losing its cache to dead sequences.
    pub fn cancel(&mut self, id: u64) -> Option<Vec<u32>> {
        self.cancel_detailed(id).map(|(tokens, _)| tokens)
    }

    /// The decode-time whole-row log-probabilities of `r`'s tokens and its stop token, when every one was reported
    /// ([`Running::whole`]).
    fn trace_of(r: &Running) -> Option<Vec<f32>> {
        let mut trace = r.whole.clone()?;
        if r.stop_token.is_some() {
            trace.push(r.stop_whole?);
        }
        (trace.len() == r.generated.len() + usize::from(r.stop_token.is_some())).then_some(trace)
    }

    /// [`StepReport::completed_traces`] for request `id` still in the scheduler (a request a caller is about to
    /// [`Self::cancel_detailed`]): `None` when it is gone or any of its tokens did not report its figure.
    pub fn trace_logprobs_of(&self, id: u64) -> Option<Vec<f32>> {
        self.running.iter().chain(self.swapped.iter()).find(|r| r.id == id).and_then(Self::trace_of)
    }

    /// The top lists of `r`'s tokens and its stop token ([`Running::tops`]), when the request asked for them
    /// ([`SampleParams::trace_top`]) and every one was reported, in the order of [`Self::trace_of`].
    fn top_lists_of(r: &Running) -> Option<TopLists> {
        let mut lists = r.tops.clone()?;
        if r.stop_token.is_some() {
            lists.push(r.stop_top.clone()?);
        }
        (lists.len() == r.generated.len() + usize::from(r.stop_token.is_some())).then_some(lists)
    }

    /// The supports of `r`'s tokens and its stop token ([`Running::supports`]), when the request asked for them, in the
    /// order of [`Self::trace_of`].
    fn supports_of(r: &Running) -> Option<Supports> {
        let supports = r.supports.clone()?;
        Some(supports.map(|mut lists| {
            lists.extend(r.stop_token.and(r.stop_support.clone()));
            lists
        }))
    }

    /// [`StepReport::completed_supports`] for request `id` still in the scheduler (see [`Self::trace_logprobs_of`]).
    pub fn trace_supports_of(&self, id: u64) -> Option<Supports> {
        self.running.iter().chain(self.swapped.iter()).find(|r| r.id == id).and_then(Self::supports_of)
    }

    /// [`StepReport::completed_top_lists`] for request `id` still in the scheduler (see [`Self::trace_logprobs_of`]).
    pub fn trace_top_lists_of(&self, id: u64) -> Option<TopLists> {
        self.running.iter().chain(self.swapped.iter()).find(|r| r.id == id).and_then(Self::top_lists_of)
    }

    /// What request `id` reports so far (see [`Completion`]); the default for an unknown id or a request not
    /// admitted yet. Ask before [`Self::cancel_detailed`], which forgets the request.
    pub fn completion_of(&self, id: u64) -> Completion {
        let cached = |cached_tokens| Completion { cached_tokens, ..Completion::default() };
        if let Some(r) = self.running.iter().chain(self.swapped.iter()).find(|r| r.id == id) {
            return Completion { cached_tokens: r.cached_tokens, stop_token: r.stop_token, stop_logprob: r.stop_logprob, timing: self.timing_of(id) };
        }
        if let Some(p) = self.prefilling.iter().find(|p| p.id == id) {
            return cached(p.resume.as_ref().map_or(p.table.cached_rows() as usize, |r| r.cached_tokens));
        }
        cached(self.waiting.iter().find(|w| w.id == id).and_then(|w| w.resume.as_ref()).map_or(0, |r| r.cached_tokens))
    }

    /// [`Self::cancel`], also returning the log-probability of each token it
    /// produced (see [`StepReport::completed_logprobs`]).
    pub fn cancel_detailed(&mut self, id: u64) -> Option<(Vec<u32>, Vec<f32>)> {
        self.clocks.remove(&id);
        if let Some(pos) = self.waiting.iter().position(|w| w.id == id) {
            let w = self.waiting.remove(pos).expect("position just found it");
            // A request never admitted produced nothing; one preempted by
            // recompute keeps its adapter pinned and has output to hand back.
            return Some(w.resume.map_or_else(Default::default, |r| {
                self.unpin(w.adapter);
                (r.generated, r.logprobs)
            }));
        }
        if let Some(pos) = self.prefilling.iter().position(|p| p.id == id) {
            let mut p = self.prefilling.remove(pos).expect("position just found it");
            self.started.remove(&id);
            self.dec.release_table(&mut p.table);
            self.unpin(p.adapter);
            return Some(p.resume.map_or_else(Default::default, |r| (r.generated, r.logprobs)));
        }
        if let Some(pos) = self.swapped.iter().position(|r| r.id == id) {
            // Demoted: its blocks are already back in the pool, its bytes are
            // in host RAM. Dropping the host record is the whole reclaim.
            let r = self.swapped.remove(pos).expect("position just found it");
            self.started.remove(&id);
            self.dec.discard_offloaded(id);
            self.unpin(r.adapter);
            return Some((r.generated, r.logprobs));
        }
        let pos = self.running.iter().position(|r| r.id == id)?;
        let mut r = self.running.remove(pos);
        self.started.remove(&id);
        self.dec.release_table(&mut r.table);
        self.unpin(r.adapter);
        Some((r.generated, r.logprobs))
    }

    fn unpin(&mut self, adapter: Option<AdapterId>) {
        if let Some(adapter) = adapter {
            self.dec.unpin_adapter(adapter);
        }
    }

    /// Requests currently admitted and decoding.
    pub fn running_len(&self) -> usize {
        self.running.len()
    }

    /// Requests admitted but currently preempted, their KV held in host RAM
    /// (see [`crate::kv_offload`]). They resume - exact bytes, same length -
    /// as soon as device blocks are available.
    pub fn swapped_len(&self) -> usize {
        self.swapped.len()
    }

    /// Swap accounting - see [`PagedDecoder::offload_stats`].
    pub fn offload_stats(&self) -> crate::kv_offload::OffloadStats {
        self.dec.offload_stats()
    }

    /// See [`PagedDecoder::sparse_attention_stats`].
    pub fn sparse_attention_stats(&self) -> Option<crate::lsa::engine::LsaStats> {
        self.dec.sparse_attention_stats()
    }

    /// The decoder, borrowed.
    pub fn decoder(&self) -> &D {
        &self.dec
    }

    /// The decoder, for an operation between scheduling steps that must not
    /// rebuild it (registering or unloading an adapter on a live engine).
    /// Nothing the scheduler tracks refers into the decoder, so changing the
    /// decoder's own registries is safe; changing what a running sequence
    /// reads is not, and is the caller's to avoid.
    pub fn decoder_mut(&mut self) -> &mut D {
        &mut self.dec
    }

    /// Consume the scheduler and hand the decoder back, releasing every
    /// sequence it still holds (running blocks to the pool, preempted KV out
    /// of host RAM) so the decoder comes back with nothing leaked.
    ///
    /// The seam a caller needs to reconfigure a live engine between workloads:
    /// `Scheduler` owns its decoder, and rebuilding one to change a policy
    /// knob would mean reloading the weights.
    pub fn into_decoder(mut self) -> D {
        for r in &mut self.running {
            self.dec.release_table(&mut r.table);
            if let Some(adapter) = r.adapter {
                self.dec.unpin_adapter(adapter);
            }
        }
        for p in &mut self.prefilling {
            self.dec.release_table(&mut p.table);
            if let Some(adapter) = p.adapter {
                self.dec.unpin_adapter(adapter);
            }
        }
        for r in &self.swapped {
            self.dec.discard_offloaded(r.id);
            if let Some(adapter) = r.adapter {
                self.dec.unpin_adapter(adapter);
            }
        }
        for w in self.waiting.iter().filter(|w| w.resume.is_some()) {
            if let Some(adapter) = w.adapter {
                self.dec.unpin_adapter(adapter);
            }
        }
        self.dec
    }

    /// Every sequence's generated tokens so far, by request id: running, preempted to host RAM, and
    /// preempted by recompute (the same set [`Self::tokens_of`] reads). One O(sequences) pass, so a caller
    /// that streams every open request each iteration pays O(sequences) per iteration instead of a
    /// linear find per request (O(sequences^2)). The map borrows the scheduler; read what you need from
    /// it before the next `&mut` call.
    pub fn streams(&self) -> HashMap<u64, &[u32]> {
        self.streaming_sequences().collect()
    }

    /// The `(id, generated tokens)` of every sequence a streaming caller may read.
    fn streaming_sequences(&self) -> impl Iterator<Item = (u64, &[u32])> {
        // Preempted sequences are included: preemption is invisible to a caller
        // streaming a response, so its progress must stay readable while its
        // KV sits in host RAM or is being recomputed.
        let preempted = self.waiting.iter().filter_map(|w| w.resume.as_ref().map(|r| (w.id, r.generated.as_slice())));
        self.running.iter().chain(self.swapped.iter()).map(|r| (r.id, r.generated.as_slice())).chain(preempted)
    }

    /// All tokens generated so far for a still-running sequence (`None` if
    /// `id` is unknown, queued, or already reaped) — the seam a streaming
    /// caller uses to emit the NEW suffix each iteration without waiting for
    /// the sequence to finish (`step`/`step_report` only return a completed
    /// sequence's full token list, not a running one's partial progress).
    ///
    /// A linear find: right for one request. A caller reading every open
    /// request per iteration uses [`Self::streams`].
    pub fn tokens_of(&self, id: u64) -> Option<&[u32]> {
        self.streaming_sequences().find(|&(rid, _)| rid == id).map(|(_, generated)| generated)
    }

    /// Requests admitted but not yet started.
    pub fn waiting_len(&self) -> usize {
        self.waiting.len()
    }

    /// True while any request is waiting, running, or preempted to host RAM.
    pub fn pending(&self) -> bool {
        !self.waiting.is_empty() || !self.prefilling.is_empty() || !self.running.is_empty() || !self.swapped.is_empty()
    }


    /// One scheduler iteration, reporting **everything that happened** — not just
    /// what finished.
    ///
    /// [`Scheduler::step`] returns only completed requests, which is all a caller
    /// collecting outputs needs but leaves per-request latency unobservable: with
    /// completions alone you cannot tell when a sequence was admitted or when
    /// each token appeared, so time-to-first-token and inter-token latency cannot
    /// be computed at all. This variant additionally reports admissions and
    /// per-sequence token counts, which is what `brain perf` measures.
    pub fn step_report(&mut self) -> StepReport {
        let mut report = StepReport::default();
        report.rejected.append(&mut self.pending_rejects);
        let produced_before: HashMap<u64, usize> =
            self.running.iter().map(|r| (r.id, r.generated.len())).collect();

        let completed = self.step_inner(&mut report);
        self.kv_pool = pool_reading(&mut self.dec);

        // Tokens produced this iteration by sequences that are still running...
        for r in &self.running {
            let prev = produced_before.get(&r.id).copied().unwrap_or(0);
            if r.generated.len() > prev {
                report.produced.push((r.id, r.generated.len() - prev));
            }
        }
        // ...and by those that finished in this iteration.
        for (id, toks) in &completed {
            let prev = produced_before.get(id).copied().unwrap_or(0);
            if toks.len() > prev {
                report.produced.push((*id, toks.len() - prev));
            }
            report.finished.push(*id);
        }
        report.completed = completed;
        report
    }

    /// The number of KV blocks still free in the pool — the memory-pressure
    /// signal a benchmark records alongside its latencies.
    pub fn free_blocks(&self) -> u32 {
        self.dec.free_blocks()
    }

    /// Prefix-cache effectiveness — see [`PagedDecoder::prefix_stats`].
    pub fn prefix_stats(&self) -> (u64, u64, usize) {
        self.dec.prefix_stats()
    }

    /// Device-op accounting — see [`PagedDecoder::device_stats`].
    pub fn device_stats(&self) -> Option<gpu_core::DeviceStats> {
        self.dec.device_stats()
    }

    /// KV pool byte cost — see [`PagedDecoder::kv_pool_bytes`].
    pub fn kv_pool_bytes(&self) -> u64 {
        self.dec.kv_pool_bytes()
    }

    /// KV pool token capacity — see [`PagedDecoder::kv_pool_capacity_tokens`].
    pub fn kv_pool_capacity_tokens(&self) -> u64 {
        self.dec.kv_pool_capacity_tokens()
    }

    /// Whether the decoder can return a policy trace ([`Self::score_continuation`]).
    pub fn scores_continuations(&self) -> bool {
        self.dec.scores_continuations()
    }

    /// Whether this decoder's decode steps can report a cut draw's support ([`SampleParams::trace_support`]): it draws
    /// its sampled rows from rows it can read back ([`PagedDecoder::full_row_readback`]).
    pub fn reports_sampler_supports(&self) -> bool {
        self.dec.full_row_readback()
    }

    /// Whether a request sampled with `sample` reports a support per token ([`StepReport::completed_supports`]): it asks
    /// for one ([`SampleParams::trace_support`]) and its draw cuts this decoder's row. A request that asks and whose draw
    /// cuts nothing has the whole row as every token's support.
    pub fn draw_reports_support(&self, sample: &SampleParams) -> bool {
        RowDraw::of(sample, 0, 0).is_some_and(|d| d.reports_support(self.dec.vocab()))
    }

    /// Whether the log-probability this scheduler reports for a token drawn with `sample` is the token's under the
    /// whole distribution `softmax(logits / temp)` of the decode step that drew it: a whole-distribution draw
    /// ([`SampleParams::draws_from_whole_distribution`]) on a decoder that draws over its whole logits row
    /// ([`PagedDecoder::full_row_readback`]), not over a candidate list that truncates it. Such figures are the
    /// behaviour policy itself, from the arithmetic that drew the tokens, which a later scoring pass can only
    /// approximate (its kernels and batch shape differ from the decode's).
    pub fn reports_whole_distribution_logprobs(&self, sample: &SampleParams) -> bool {
        sample.draws_from_whole_distribution() && self.dec.full_row_readback()
    }

    /// Whether the decoder can run a scoring pass now ([`PagedDecoder::scoring_ready`]).
    pub fn scoring_ready(&self) -> bool {
        self.dec.scoring_ready()
    }

    /// The full-distribution log-probabilities of the last `tokens.len() - from` tokens of `tokens` under the
    /// serving forward ([`PagedDecoder::score_continuation`]), for a sequence that ran under `adapter`. Run
    /// between steps, on the scheduling thread: it holds the decoder for one prefill of `tokens`.
    pub fn score_continuation(&mut self, adapter: Option<AdapterId>, tokens: &[u32], from: usize, temperature: f32) -> Result<Vec<f32>, String> {
        self.scored(adapter, tokens, from, temperature, |dec, namespace| dec.score_continuation(namespace, tokens, from, temperature))
    }

    /// [`Self::score_continuation`] with the `top` most likely tokens of every scored position
    /// ([`PagedDecoder::score_continuation_top`]).
    pub fn score_continuation_top(&mut self, adapter: Option<AdapterId>, tokens: &[u32], from: usize, temperature: f32, top: usize) -> Result<Vec<crate::logprobs::ScoredPosition>, String> {
        self.scored(adapter, tokens, from, temperature, |dec, namespace| dec.score_continuation_top(namespace, tokens, from, temperature, top))
    }

    /// Whether the decoder can return top log-probabilities with a policy trace ([`Self::score_continuation_top`]).
    pub fn scores_top_log_probs(&self) -> bool {
        self.dec.scores_top_log_probs()
    }

    /// One scoring pass `run` under the namespace of `adapter`, after the arguments every pass shares are checked and the
    /// adapter is resident and pinned for the pass.
    fn scored<T>(&mut self, adapter: Option<AdapterId>, tokens: &[u32], from: usize, temperature: f32, run: impl FnOnce(&mut D, KvNamespace) -> Result<T, String>) -> Result<T, String> {
        if from == 0 || from > tokens.len() {
            return Err(format!("score_continuation: `from` is {from} for {} tokens; it must lie in 1..={}", tokens.len(), tokens.len()));
        }
        if !(temperature.is_finite() && temperature > 0.0) {
            return Err(format!("score_continuation: the temperature is {temperature}; it must be finite and positive"));
        }
        let namespace = adapter.map_or(BASE_KV_NAMESPACE, |a| a.kv_namespace());
        let Some(adapter) = adapter else { return run(&mut self.dec, namespace) };
        // An adapter must be resident in the decoder's bank while its rows run, as for a decoded sequence: made
        // resident (it may be loading), pinned for the pass, unpinned however the pass ends.
        let mut attempts = 0u32;
        loop {
            match self.dec.adapter_availability(adapter) {
                AdapterAvailability::Resident => break,
                AdapterAvailability::Unknown => return Err("score_continuation: the adapter is not served by this decoder".to_string()),
                AdapterAvailability::Loading if attempts < ADAPTER_LOAD_POLLS => {
                    attempts += 1;
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                AdapterAvailability::Loading => return Err("score_continuation: the adapter did not become resident in time".to_string()),
            }
        }
        self.dec.pin_adapter(adapter);
        let scored = run(&mut self.dec, namespace);
        self.dec.unpin_adapter(adapter);
        scored
    }

    /// The most context one sequence may hold, prompt and reply together:
    /// the decoder's sequence limit within the KV pool. A request that names
    /// no budget generates until it ends its turn or reaches this.
    pub fn sequence_capacity(&self) -> usize {
        let pool_tokens = usize::try_from(self.dec.kv_pool_capacity_tokens()).unwrap_or(usize::MAX);
        self.dec.max_seq_len().min(pool_tokens)
    }

    /// One scheduler iteration: admit waiting requests that fit, advance their
    /// prefill by up to `prefill_budget` prompt tokens (a long prompt spans several
    /// iterations, sampling its first token when the prompt is done), run one
    /// batched decode step over all running sequences, then reap completed ones.
    /// Returns the `(id, tokens)` of requests finished here.
    pub fn step(&mut self) -> Vec<(u64, Vec<u32>)> {
        let mut sink = StepReport::default();
        let completed = self.step_inner(&mut sink);
        self.kv_pool = pool_reading(&mut self.dec);
        completed
    }

    /// The KV pool after the last iteration: `(claimable tokens, total tokens)`, claimable being free blocks plus the
    /// blocks only the prefix cache holds (an upper bound: see `pool_reading`).
    pub fn kv_pool(&self) -> (u64, u64) {
        self.kv_pool
    }

    /// The most sequences that decode at once.
    pub fn max_running(&self) -> usize {
        self.max_running
    }

    /// The most sequences (decoding and prefilling) it admits at once now: [`Self::max_running`], or fewer while the
    /// card has shown it holds no more ([`MemoryPressure`]). What a server advertises as the model's decode slots.
    pub fn admitted_width(&self) -> usize {
        self.pressure.limit.map_or(self.max_running, |l| l.min(self.max_running))
    }

    /// Time the scheduler by `clock` (seconds since any fixed start) from now on: its cost models and its token rates
    /// ([`Self::observe`]), whose window starts again. A test drives time by hand with it.
    pub fn set_clock(&mut self, clock: Box<dyn Fn() -> f64 + Send>) {
        self.clock = clock;
        self.throughput.restart((self.clock)());
    }

    /// What the scheduler is doing now, for an observer: its pool, the sequences it holds, its back-off, and the
    /// tokens it decoded and prefilled with their rate over the last [`THROUGHPUT_WINDOW_SECS`]. Cheap: no device work.
    pub fn observe(&self) -> SchedulerObservation {
        let block_tokens = self.block_rows;
        let (claimable_tokens, total_tokens) = self.kv_pool;
        let (decode_tokens_per_s, prefill_tokens_per_s) = self.throughput.rates((self.clock)());
        SchedulerObservation {
            kv: KvObservation {
                block_tokens,
                total_blocks: u32::try_from(total_tokens / u64::from(block_tokens.max(1))).unwrap_or(u32::MAX),
                free_blocks: self.dec.free_blocks(),
                prefix_cached_blocks: self.dec.prefix_stats().2,
                claimable_tokens,
                total_tokens,
            },
            running: self.running.len(),
            prefilling: self.prefilling.len(),
            waiting: self.waiting.len(),
            swapped: self.swapped.len(),
            admitted_width: self.admitted_width(),
            max_width: self.max_running,
            backoff: self.pressure.report(self.max_running),
            decoded_tokens: self.throughput.decoded,
            prefilled_tokens: self.throughput.prefilled,
            decode_tokens_per_s,
            prefill_tokens_per_s,
        }
    }

    /// Bring preempted sequences back onto the device, oldest demotion first,
    /// while the pool can hold them and the batch has room. A promote that
    /// cannot fit yet leaves the sequence demoted and stops the loop - the
    /// queue is in demotion order, so letting a later (smaller) sequence jump
    /// ahead of a stuck one is how a long sequence gets starved.
    fn resume_swapped(&mut self, report: &mut StepReport) {
        while !self.swapped.is_empty() && self.running.len() + self.prefilling.len() < self.max_running {
            let id = self.swapped.front().expect("non-empty").id;
            // Its own blocks back, PLUS what the sequences already decoding
            // need to append this iteration, plus one for its own next token.
            // Promoting on the bare restore cost alone would hand the pool
            // straight back to `ensure_decode_room`, which would preempt
            // something (possibly this very sequence) again - two transfers
            // for no token.
            //
            // With NOTHING running there is no such trade to make, and the
            // slack is dropped: a sequence whose KV nearly fills the pool must
            // still come back, or a queue that emptied around it would spin
            // forever refusing to restore the one thing left to do.
            let slack = if self.running.is_empty() { 0 } else { self.blocks_for_next_token() + 1 };
            let need = self.dec.offloaded_blocks(id).unwrap_or(0) + slack;
            if self.dec.free_blocks() < need {
                // Cached prefix blocks are reclaimable capacity; a sequence
                // that already exists outranks the prefix cache exactly as
                // admission does.
                self.reclaim_for_running(need - self.dec.free_blocks());
                if self.dec.free_blocks() < need {
                    break;
                }
            }
            let mut r = self.swapped.pop_front().expect("non-empty");
            match self.dec.promote_sequence(r.id) {
                Ok(table) => {
                    let routing = r.table.take_routing_log();
                    r.table = table;
                    if let Some(log) = routing {
                        r.table.begin_routing_log(log);
                    }
                    report.promoted.push(r.id);
                    self.running.push(r);
                }
                Err(crate::kv_offload::KvOffloadError::DevicePoolExhausted { .. }) => {
                    // Still no room (the estimate above raced the pool): put it
                    // back at the head and try again next iteration.
                    self.swapped.push_front(r);
                    break;
                }
                Err(_) => {
                    // The host record is gone or the decoder cannot offload at
                    // all: neither is retryable, and looping on it would hang
                    // the scheduler. Finish the sequence with what it produced.
                    r.done = true;
                    self.running.push(r);
                }
            }
        }
    }

    /// Device blocks the running batch needs to append one more token each. O(running).
    fn blocks_for_next_token(&self) -> u32 {
        self.running.iter().map(|r| self.next_token_blocks(r)).sum()
    }

    /// Blocks `r` needs to append one more token (none once it is done).
    fn next_token_blocks(&self, r: &Running) -> u32 {
        if r.done {
            return 0;
        }
        self.dec.blocks_for(r.table.len() + 1).saturating_sub(r.table.blocks().len() as u32)
    }

    /// Device blocks the sequences still being prefilled have been promised
    /// (their whole prompt plus the first token) but do not hold yet. Prefill
    /// takes them chunk by chunk, so until it has, the pool looks emptier than
    /// it is. A prefill that has not started yet holds no blocks; the ones it
    /// will adopt from the prefix cache are resident already and owed nothing.
    /// O(prefilling): the adopted count was taken at admission, not re-asked
    /// (a prefix-cache lookup hashes the whole prompt) on every call.
    fn prefill_debt(&self) -> u32 {
        self.prefilling.iter().map(|p| self.prefill_owed(p)).sum()
    }

    /// Blocks `p` is still owed: its prompt and first token, less what it holds
    /// (or, before it holds any, what it adopts from the cache).
    fn prefill_owed(&self, p: &Prefilling) -> u32 {
        let held = match p.table.blocks().len() as u32 {
            0 => p.adopted,
            n => n,
        };
        self.dec.blocks_for(p.prompt.len() as u32 + 1).saturating_sub(held) + self.state_owed(&p.table)
    }

    /// Blocks a sequence with `table` still owes the pool for its state row: all of them until the decoder has given it one.
    fn state_owed(&self, table: &BlockTable) -> u32 {
        if table.state_row().is_none() {
            self.dec.sequence_state_blocks()
        } else {
            0
        }
    }

    /// Blocks a fresh prefill of `prompt` will adopt from the prefix cache
    /// ([`PagedDecoder::cached_prefix_blocks`], or its embedded form for a prompt carrying embedding rows: the
    /// placeholder ids are not the content a cache is keyed on, so only a decoder that keys by the rows answers).
    fn adopted_blocks(&self, prompt: &[u32], scope: KvScope, embeds: Option<&PromptEmbeds>) -> u32 {
        match embeds {
            Some(e) => self.dec.cached_prefix_blocks_embedded(prompt, scope, e),
            None => self.dec.cached_prefix_blocks(prompt, scope),
        }
    }

    /// Blocks this iteration has already spoken for: one more token for every
    /// running sequence and the unfinished prefills. Admission and speculative
    /// proposals may only use what is left.
    fn committed_blocks(&self) -> u32 {
        self.blocks_for_next_token() + self.prefill_debt()
    }

    /// Reclaim up to `want` cached prefix blocks for sequences already in flight, and re-read what every prefill that
    /// has not started yet adopts from the cache: the blocks it was admitted to adopt may be among those reclaimed, and
    /// its debt ([`Self::prefill_owed`]) must then count them, or the pool runs dry under it (knowledge #613). `true`
    /// when anything was reclaimed. O(unstarted prefills x prompt) only when blocks were actually freed.
    fn reclaim_for_running(&mut self, want: u32) -> bool {
        if self.dec.reclaim_prefix(want) == 0 {
            return false;
        }
        let stale: Vec<usize> = (0..self.prefilling.len()).filter(|&i| self.prefilling[i].adopted > 0 && self.prefilling[i].table.blocks().is_empty()).collect();
        for i in stale {
            let p = &self.prefilling[i];
            let adopted = self.adopted_blocks(&p.prompt, p.table.kv_scope(), p.embeds.as_deref());
            self.prefilling[i].adopted = adopted;
        }
        true
    }

    /// Whether a prefill admitted but not started yet counts on blocks of the prefix cache: a reclaim now could free
    /// them before it adopts them.
    fn unstarted_prefill_adopts(&self) -> bool {
        self.prefilling.iter().any(|p| p.adopted > 0 && p.table.blocks().is_empty())
    }

    /// Make the pool able to back everything this iteration has committed to -
    /// one more token for every active sequence and the rest of every prefill -
    /// or leave it with a single sequence, which fits by construction
    /// (`next_admissible` rejects a request larger than the pool).
    ///
    /// Admission only proves that a PROMPT fits, so the sequences it lets in can
    /// outgrow the pool together while they decode. The victims are chosen newest
    /// first - the sequences furthest from finishing, so the oldest keep running
    /// and release their blocks soonest - and a sequence still prefilling is
    /// always newer than one decoding:
    ///
    /// 1. A prefilling sequence loses its partial prefill and goes back to the
    ///    head of the waiting queue; it has produced nothing.
    /// 2. A decoding sequence is demoted to host RAM when the decoder can
    ///    ([`PagedDecoder::demote_sequence`]) and has budget left: a copy of
    ///    its cache costs less than recomputing it.
    /// 3. Otherwise (no offload, or the host budget is spent) it is preempted by
    ///    **recompute**: its blocks go back to the pool and it is requeued at the
    ///    head of the waiting queue with the tokens it has produced, the sampler's
    ///    RNG stream and its speculation window, to prefill its context again
    ///    once the pool has room. Recompute was chosen over reserving
    ///    `prompt + max_new` blocks for every admitted sequence because `max_new`
    ///    is a ceiling, not a forecast: most sequences stop earlier, so a worst
    ///    case reservation would keep the batch far below what the pool can
    ///    actually hold, on every request, to avoid a cost paid only under
    ///    overload. The continuation is the same tokens: the rebuilt cache holds
    ///    the same positions, the next input is the token already chosen, and a
    ///    sampled sequence resumes its own RNG where it stopped, so its seed
    ///    still reproduces it.
    ///
    /// The last active sequence is never preempted: it has nothing to yield to.
    fn ensure_decode_room(&mut self, report: &mut StepReport) {
        // The total is computed once and each victim's own share is subtracted when it leaves, so choosing V
        // victims among B sequences costs O(B + V), not O(B x V) from recounting the batch per victim.
        let mut need = self.committed_blocks();
        if self.dec.free_blocks() >= need {
            return;
        }
        if self.reclaim_for_running(need - self.dec.free_blocks()) {
            // A prefill not started yet may have lost blocks it was admitted to adopt: it owes them now.
            need = self.committed_blocks();
        }
        let mut active = self.running.iter().filter(|r| !r.done).count();
        let promoted: std::collections::HashSet<u64> = report.promoted.iter().copied().collect();
        while self.dec.free_blocks() < need {
            if let Some(p) = self.prefilling.pop_back() {
                need -= self.prefill_owed(&p);
                self.requeue_prefilling(p);
                debug_assert_eq!(need, self.committed_blocks(), "the running total follows every sequence that left");
                continue;
            }
            if active <= 1 {
                return;
            }
            // Prefer not to re-demote a sequence promoted in THIS iteration: it
            // is the newest entry in `running`, so the plain "newest first"
            // choice would pick it, pay both transfers and produce no token -
            // pure thrash. Only when nothing else can yield does it go too:
            // thrash beats a pool that cannot back the step.
            let pos = self
                .running
                .iter()
                .rposition(|r| !r.done && !promoted.contains(&r.id))
                .or_else(|| self.running.iter().rposition(|r| !r.done))
                .expect("at least two active sequences");
            let mut r = self.running.remove(pos);
            need -= self.next_token_blocks(&r);
            active -= 1;
            match self.dec.demote_sequence(r.id, &mut r.table) {
                Ok(_) => {
                    report.demoted.push(r.id);
                    self.swapped.push_back(r);
                }
                Err(_) => {
                    report.recomputed.push(r.id);
                    self.requeue_for_recompute(r);
                }
            }
            debug_assert_eq!(need, self.committed_blocks(), "the running total follows every sequence that left");
        }
    }

    /// Drop a partially prefilled request's blocks and put it back at the head
    /// of the waiting queue. A sequence resumed after recompute keeps its
    /// adapter pinned; a fresh one gives the pin back, since admission pins again.
    fn requeue_prefilling(&mut self, mut p: Prefilling) {
        self.dec.release_table(&mut p.table);
        // A resumed sequence keeps what it recorded; a fresh one records its prompt again when it is prefilled again.
        if let Some(resume) = &mut p.resume {
            resume.routing = p.table.take_routing_log();
        }
        if p.resume.is_none() {
            self.unpin(p.adapter);
        }
        let req = Request { prompt: p.prompt, max_new: p.max_new, stop: p.stop };
        self.waiting.push_front(Waiting { id: p.id, constraint: p.constraint, req, adapter: p.adapter, domain: p.table.kv_scope().domain, sample: p.sample, seed: p.seed, resume: p.resume, embeds: p.embeds, bad_token: None });
    }

    /// Preempt a decoding sequence by recompute (see [`Self::ensure_decode_room`]):
    /// free its blocks and queue it, ahead of everything waiting, to prefill the
    /// context its cache held. The last produced token is not in the cache yet -
    /// it is the next decode input - so it travels as `next_input` rather than
    /// as part of the context to prefill.
    fn requeue_for_recompute(&mut self, mut r: Running) {
        self.dec.release_table(&mut r.table);
        let routing = r.table.take_routing_log();
        let domain = r.table.kv_scope().domain;
        let Running { id, constraint, adapter, generated, logprobs, whole, tops, supports, max_new, stop, next_input, mut context, spec, sample, seed, rng, think, embeds, cached_tokens, .. } = r;
        let uncached = context.pop();
        debug_assert_eq!(uncached, Some(next_input), "the newest token is the one with no cache entry yet");
        let req = Request { prompt: context, max_new, stop };
        self.waiting.push_front(Waiting { id, constraint, req, adapter, domain, sample, seed, resume: Some(Resume { generated, logprobs, whole, tops, supports, next_input, spec, rng, think, cached_tokens, routing }), embeds, bad_token: None });
    }

    /// Index of the first waiting request that can be admitted this
    /// iteration, in arrival order.
    ///
    /// On the way, requests that can never be served are removed and reported
    /// rejected - a prompt that exceeds the engine's capacity, a token outside
    /// the vocabulary, an adapter the decoder does not serve - since leaving
    /// them would block the queue forever (or, before the capacity check,
    /// corrupt the block table). A request whose adapter is still loading is
    /// stepped over: it stays queued in place and is asked about again next
    /// iteration. Only adapter residency is skipped; a request that merely
    /// does not fit the pool yet still holds the line (the caller stops at
    /// it), exactly as before adapters existed.
    ///
    /// Behind a request whose adapter is still loading, a later request for a
    /// resident adapter is stepped over too: admitting it would pin that
    /// adapter's slot again, and with more adapters at work than bank slots
    /// the loading one would never get a slot (every resident one kept busy by
    /// later arrivals). Held back, the resident adapters' running sequences
    /// end, a slot falls idle and the waiting adapter takes it, in arrival
    /// order. A base request pins no slot and is still admitted past it.
    fn next_admissible(&mut self, report: &mut StepReport) -> Option<usize> {
        let mut pos = 0;
        let mut slot_awaited = false;
        while let Some(w) = self.waiting.get(pos) {
            let (id, adapter) = (w.id, w.adapter);
            // Already admitted once (so it passed every check below) and now
            // waiting only for pool room to rebuild its cache.
            if w.resume.is_some() {
                return Some(pos);
            }
            let verdict = match self.queued_refusal(w.bad_token, w.req.prompt.len(), w.req.max_new) {
                Some(reason) => Admissibility::Refused(reason),
                None => self.adapter_verdict(adapter),
            };
            match verdict {
                Admissibility::Admissible if slot_awaited && adapter.is_some() => pos += 1,
                Admissibility::Admissible if self.waits_for_shared_prefill(pos) => pos += 1,
                Admissibility::Admissible => return Some(pos),
                Admissibility::AdapterLoading => {
                    slot_awaited = true;
                    pos += 1;
                }
                Admissibility::Refused(reject) => {
                    self.waiting.remove(pos);
                    report.rejected.push((id, reject));
                }
            }
        }
        None
    }

    /// Whether the waiting request at `pos` should let a sequence still
    /// prefilling the start of its prompt get past it first.
    ///
    /// Requests that arrive together and share a document (one system prompt,
    /// one file, different questions) would each prefill it, since none of
    /// them is cached when they are admitted. When the shared part is at least
    /// two prefill slices, the scheduler asks the decoder to make it resumable
    /// as soon as the earlier prefill has passed it
    /// ([`PagedDecoder::hint_shared_prefix`]) and, if it agrees, steps over the
    /// request until then; it is admitted afterwards and resumes from the
    /// prefix. The wait is bounded by that one prefill's progress, and a
    /// decoder that declines is not asked again for that prefill.
    fn waits_for_shared_prefill(&mut self, pos: usize) -> bool {
        let Some(slice) = self.dec.prefill_interleave_tokens() else { return false };
        let w = &self.waiting[pos];
        if w.embeds.is_some() {
            return false;
        }
        let shared = |p: &Prefilling| p.prompt.iter().zip(&w.req.prompt).take_while(|(a, b)| a == b).count();
        let best = self
            .prefilling
            .iter()
            .enumerate()
            .filter(|(_, p)| p.table.kv_scope() == w.scope() && p.embeds.is_none() && p.shared_hint != Some(None))
            .map(|(i, p)| (i, shared(p)))
            .filter(|&(i, at)| at >= 2 * slice && self.prefilling[i].done < at)
            .max_by_key(|&(_, at)| at);
        let Some((i, at)) = best else { return false };
        let p = &mut self.prefilling[i];
        match p.shared_hint {
            Some(Some(filed)) if filed <= at => true,
            _ => {
                let agreed = self.dec.hint_shared_prefix(&mut p.table, &p.prompt, at);
                p.shared_hint = Some(agreed.then_some(at));
                agreed
            }
        }
    }

    /// Ask the decoder to make the prefix the newest prefilling sequence shares
    /// with a waiting request resumable as its prefill passes it
    /// ([`PagedDecoder::hint_shared_prefix`]), when that is at least two slices:
    /// a decoder that prefills one prompt at a time admits the waiting request
    /// only after this prefill, which then leaves the shared part cached.
    fn hint_for_waiting_sharers(&mut self) {
        let Some(slice) = self.dec.prefill_interleave_tokens() else { return };
        let Some(p) = self.prefilling.back_mut() else { return };
        if p.embeds.is_some() {
            return;
        }
        let at = self
            .waiting
            .iter()
            .filter(|w| w.scope() == p.table.kv_scope() && w.embeds.is_none())
            .map(|w| w.req.prompt.iter().zip(&p.prompt).take_while(|(a, b)| a == b).count())
            .max()
            .filter(|&at| at >= 2 * slice);
        if let Some(at) = at {
            let agreed = self.dec.hint_shared_prefix(&mut p.table, &p.prompt, at);
            p.shared_hint = Some(agreed.then_some(at));
        }
    }

    /// Whether `req` (for `adapter`) can ever be served by this decoder, without queueing it:
    /// `None` when it can, or when only its adapter is still loading; otherwise why not. The
    /// scheduler's admission applies the same test, so a caller that asks first gets the
    /// refusal the queue would have given it - without waiting for a slot to find out.
    pub fn refusal(&mut self, req: &Request, adapter: Option<AdapterId>) -> Option<RejectReason> {
        if let Some(reason) = self.queued_refusal(self.invalid_token(&req.prompt), req.prompt.len(), req.max_new) {
            return Some(reason);
        }
        match self.adapter_verdict(adapter) {
            Admissibility::Refused(reason) => Some(reason),
            Admissibility::Admissible | Admissibility::AdapterLoading => None,
        }
    }

    /// Why `embeds` cannot belong to a prompt of `req` for this decoder (a row
    /// outside the prompt, the wrong width, a decoder that takes tokens only),
    /// without queueing it: the refusal [`Self::submit_embedded`] would report.
    pub fn embeds_refusal(&self, req: &Request, embeds: &PromptEmbeds) -> Option<RejectReason> {
        embeds.refusal(req.prompt.len(), self.dec.embed_width()).map(|why| RejectReason::InvalidEmbeds { why })
    }

    /// Why this decoder cannot sample `sample` exactly, if it cannot: see [`RejectReason::InexactSampling`].
    pub fn sampling_refusal(&self, sample: SampleParams) -> Option<RejectReason> {
        let capacity = self.dec.topk_capacity();
        (!self.dec.full_row_readback() && sample.needs_full_row(capacity)).then_some(RejectReason::InexactSampling { capacity })
    }

    /// The first token of `prompt` outside the vocabulary, if any. O(prompt): done once per request, at
    /// submission, not on every admission pass.
    fn invalid_token(&self, prompt: &[u32]) -> Option<u32> {
        let vocab = self.dec.vocab() as u32;
        prompt.iter().copied().find(|&t| t >= vocab)
    }

    /// Why a queued prompt (of `prompt_len` tokens, `bad_token` its [`Self::invalid_token`]) can never be
    /// served: a token outside the vocabulary, or more than the engine's capacity. O(1).
    ///
    /// A sequence can only ever run alone in the pool, so it must fit it: the KV
    /// of every token but the last one it produces.
    fn queued_refusal(&self, bad_token: Option<u32>, prompt_len: usize, max_new: usize) -> Option<RejectReason> {
        if let Some(token) = bad_token {
            return Some(RejectReason::InvalidToken { token, vocab: self.dec.vocab() as u32 });
        }
        let need = prompt_len + max_new;
        let cap = self.sequence_capacity();
        (need.saturating_sub(1) > cap).then_some(RejectReason::ExceedsCapacity { need: need as u32, capacity: cap as u32 })
    }

    fn adapter_verdict(&mut self, adapter: Option<AdapterId>) -> Admissibility {
        match adapter.map(|a| (a, self.dec.adapter_availability(a))) {
            None | Some((_, AdapterAvailability::Resident)) => Admissibility::Admissible,
            Some((_, AdapterAvailability::Loading)) => Admissibility::AdapterLoading,
            Some((adapter, AdapterAvailability::Unknown)) => Admissibility::Refused(RejectReason::AdapterUnavailable { adapter }),
        }
    }

    /// A fully prefilled request becomes a running sequence: its first token is
    /// picked from the prefill's final hidden state.
    fn start_running(&mut self, p: Prefilling, hidden: Vec<f32>, first_candidates: Vec<(u32, f32)>, report: &mut StepReport) {
        let Prefilling { id, mut constraint, prompt, max_new, stop, adapter, sample, seed, table, resume, embeds, .. } = p;
        if let Some(Resume { generated, logprobs, whole, tops, supports, next_input, spec, rng, think, cached_tokens, .. }) = resume {
            // The cache is whole again; the token to decode next was chosen
            // before the preemption, so the prefill's own output is not used.
            let mut context = prompt;
            context.push(next_input);
            self.running.push(Running { id, constraint, table, adapter, generated, logprobs, whole, stop_whole: None, next_whole: None, tops, stop_top: None, next_top: None, supports, stop_support: None, next_support: None, max_new, stop, next_input, context, spec, done: false, sample, think, procs: ProcessorState::default(), seed, rng, embeds, cached_tokens, stop_token: None, stop_logprob: None });
            return;
        }
        let cached_tokens = table.cached_rows() as usize;
        let now = (self.clock)();
        if let Some(clock) = self.clocks.get_mut(&id) {
            clock.first_token.get_or_insert(now);
        }
        let mut rng = data::rng::Rng::new(seed);
        // `admit_greedy`/`admit_topk` are on-device for a decoder that has
        // one (`qwen3::serve::Engine`): neither ships a `[vocab]` block to
        // the host for this one-time-per-request first token, matching
        // the steady-state per-token decode loop.
        let think = sample.thinking.map(sampler::ThinkState::new);
        // A cut draw that asked for its support reports one per token, the first included.
        let reports_support = RowDraw::of(&sample, seed, prompt.len()).is_some_and(|d| d.reports_support(self.dec.vocab()));
        let mut first_support = None;
        let (first, first_logprob, first_whole, first_top) = if let Some(forced) = think.and_then(|t| t.forced_next()).and_then(|f| forced_token(f, &stop)) {
            // A prompt that ends inside a think block whose budget is zero: the closing tag comes first.
            (forced, 0.0, None, None)
        } else if !sample.needs_candidates() {
            (first_candidates.first().map_or_else(|| self.dec.admit_greedy(&hidden), |&(token, _)| token), 0.0, None, None)
        } else if self.dec.full_row_readback() && (sample.needs_full_row(self.dec.topk_capacity()) || RowDraw::of(&sample, seed, prompt.len()).is_some()) {
            // A keyed draw reads the one row of the request's first token (not one per decode step) so that the token
            // carries its whole-row log-probability like every later one: its trace is then complete without a scoring pass.
            let mut row = self.dec.logits(&hidden);
            match RowDraw::of(&sample, seed, prompt.len()) {
                Some(d) if d.reports_support(self.dec.vocab()) => match draw_row_supported(&row, d) {
                    Drawn::Supported(s) => {
                        first_support = Some(s.support);
                        (s.token, s.sampler, Some(s.whole), s.top)
                    }
                    other => unreachable!("a row that reports its support is answered with it: {other:?}"),
                },
                Some(d) if d.carries_top_list(self.dec.vocab()) => match draw_row_traced(&row, d) {
                    Drawn::Traced(token, lp, whole, top) => (token, lp, Some(whole), Some(top)),
                    other => unreachable!("a row that carries a top list is answered with it: {other:?}"),
                },
                Some(d) => {
                    let (token, lp, whole) = draw_row_whole(&row, d);
                    (token, lp, Some(whole), None)
                }
                None => {
                    if let Some(c) = constraint.as_deref_mut() {
                        mask_row(&mut row, c);
                    }
                    let (token, lp) = sample_logits_row(&mut row, sample, &SampleContext { context: &prompt, prompt_len: prompt.len() }, &mut ProcessorState::default(), &mut rng);
                    (token, lp, None, None)
                }
            }
        } else {
            // The iteration's head pass gave the full candidate list when it was asked for candidates (see
            // `mixed_iteration`); a shorter list is the greedy pick and the head runs again.
            let candidates = if first_candidates.len() >= self.dec.topk_capacity().max(1) { first_candidates } else { self.dec.admit_topk(&hidden, self.dec.topk_capacity().max(1)) };
            let (token, lp) = match RowDraw::of(&sample, seed, prompt.len()) {
                Some(d) => draw_list(&candidates, d, None),
                None => sample_in_context(&candidates, sample, &SampleContext { context: &prompt, prompt_len: prompt.len() }, &mut rng),
            };
            (token, lp, None, None)
        };
        let mut r = Running { id, constraint, table, adapter, generated: Vec::new(), logprobs: Vec::new(), whole: Some(Vec::new()), stop_whole: None, next_whole: first_whole, tops: (sample.trace_top > 0).then(Vec::new), stop_top: None, next_top: first_top, supports: reports_support.then(|| Ok(Vec::new())), stop_support: None, next_support: first_support, max_new, stop, next_input: first, context: prompt, spec: speculate::SeqSpec::new(), done: false, sample, think, procs: ProcessorState::default(), seed, rng, embeds, cached_tokens, stop_token: None, stop_logprob: None };
        accept_token(&mut r, first, first_logprob);
        self.throughput.decoded += 1;
        report.admitted.push(id);
        self.running.push(r);
    }

    /// Move the first admissible waiting request into `prefilling` when the batch has
    /// room and the pool has blocks for its prompt (cached prefixes are reclaimed to
    /// make them), and `allow(prompt tokens)` agrees. Nothing is admitted while a
    /// preempted sequence is still waiting for its blocks - see `Scheduler::swapped`.
    /// A request that can never be admitted (see `next_admissible`) is rejected on the
    /// way and one whose adapter is still loading is stepped over.
    fn admit_one(&mut self, report: &mut StepReport, allow: impl FnOnce(usize) -> bool) -> bool {
        if !self.swapped.is_empty() || self.running.len() + self.prefilling.len() >= self.admitted_width() {
            return false;
        }
        let Some(pos) = self.next_admissible(report) else { return false };
        let need = match self.waiting.get(pos) {
            Some(w) => w.req.prompt.len(),
            None => return false,
        };
        if !allow(need) {
            return false;
        }
        // The prompt, its first token, and what the sequences already in flight
        // are owed this iteration: admitting into those blocks would only get the
        // newcomer preempted before it produced anything. The blocks the prompt
        // adopts from the prefix cache are resident already: charging for them
        // again would refuse a long conversation's next turn for want of the room
        // its own history occupies, forever when nothing else is running.
        let cached = {
            let w = &self.waiting[pos];
            self.adopted_blocks(&w.req.prompt, w.scope(), w.embeds.as_deref())
        };
        let want = self.dec.blocks_for(need as u32 + 1).saturating_sub(cached) + self.dec.sequence_state_blocks() + self.committed_blocks();
        let free = self.dec.free_blocks();
        if free < want && self.unstarted_prefill_adopts() {
            // Reclaiming now could free the cached blocks a request admitted before this one is about to adopt (the
            // cold end of the cache is every conversation's earlier turn): its prefill would then run the pool dry.
            // It starts this iteration or the next; this request waits until then (knowledge #613).
            return false;
        }
        if free < want {
            // Cached prefix blocks are reclaimable capacity: live sequences always
            // outrank the cache, but not the cache this very request reuses.
            let waiting = &self.waiting[pos];
            match waiting.embeds.as_deref() {
                Some(e) => self.dec.reclaim_prefix_keeping_embedded(want - free, &waiting.req.prompt, waiting.scope(), e),
                None => self.dec.reclaim_prefix_keeping(want - free, &waiting.req.prompt, waiting.scope()),
            };
        }
        if self.dec.free_blocks() < want {
            return false;
        }
        let Waiting { id, constraint, req, adapter, domain, sample, seed, mut resume, embeds, .. } = self.waiting.remove(pos).expect("admissible position");
        // Service starts here; a preempted request that comes back keeps its first start.
        let now = (self.clock)();
        self.started.entry(id).or_insert(now);
        if let Some(clock) = self.clocks.get_mut(&id) {
            clock.started.get_or_insert(now);
        }
        let table = match adapter {
            Some(adapter) => {
                // A resumed sequence never gave its pin back.
                if resume.is_none() {
                    self.dec.pin_adapter(adapter);
                }
                BlockTable::with_scope(KvScope::new(domain, adapter.kv_namespace()))
            }
            None => BlockTable::with_scope(KvScope::new(domain, BASE_KV_NAMESPACE)),
        };
        let mut table = table;
        if let Some(calls) = &self.routing_calls {
            let earlier = resume.as_mut().and_then(|r| r.routing.take());
            table.begin_routing_log(earlier.unwrap_or_else(|| crate::routing::RoutingLog::new(calls)));
        }
        self.prefilling.push_back(Prefilling { id, constraint, prompt: req.prompt, done: 0, adopted: cached, max_new: req.max_new, stop: req.stop, adapter, sample, seed, table, resume, embeds, shared_hint: None });
        self.hint_for_waiting_sharers();
        true
    }

    /// One iteration's prefill for a decoder that takes rows across sequences
    /// ([`PagedDecoder::prefill_batch_tokens`]): admit every waiting request that fits, then hand the decoder the
    /// next slices of the prefilling sequences in a single call, shared out in the scheduler's one order
    /// ([`Self::allot_prefill`]), the oldest's floor a slice of [`PagedDecoder::prefill_interleave_tokens`].
    fn prefill_batched(&mut self, report: &mut StepReport) {
        while self.admit_one(report, |_| true) {}
        if self.prefilling.is_empty() {
            return;
        }
        let takes = self.allot_prefill(self.prefill_budget as usize, self.oldest_floor(), false);
        let mut jobs: Vec<PrefillJob<'_>> =
            self.prefilling.iter_mut().zip(&takes).filter(|(_, &take)| take > 0).map(|(p, &take)| PrefillJob { table: &mut p.table, prompt: &p.prompt, budget: take, embeds: p.embeds.as_deref() }).collect();
        let progress = catch_device_oom(|| self.dec.prefill_chunks(&mut jobs));
        drop(jobs);
        match progress {
            Ok(progress) => self.settle_prefill(&takes, progress, Vec::new(), report),
            Err(oom) => self.recover_from_oom(report, oom, &[]),
        }
    }

    /// One iteration's prefill for a decoder that reads one sequence's prompt per call
    /// ([`PagedDecoder::prefill_chunk`]): admit every waiting request that fits, then read in what
    /// [`Self::allot_prefill`] gives this iteration's budget, one call a sequence. A decoder that cannot read a prompt
    /// in part ([`PagedDecoder::prefill_interleave_tokens`] `None`) reads whole prompts.
    fn prefill_sequential(&mut self, report: &mut StepReport) {
        while self.admit_one(report, |_| true) {}
        if self.prefilling.is_empty() {
            return;
        }
        let whole = self.dec.prefill_interleave_tokens().is_none();
        let takes = self.allot_prefill(self.prefill_budget as usize, self.oldest_floor(), whole);
        let mut answered = vec![0usize; takes.len()];
        let mut progress = Vec::new();
        for (idx, &take) in takes.iter().enumerate() {
            if take == 0 {
                continue;
            }
            let p = &mut self.prefilling[idx];
            let answer = catch_device_oom(|| match p.embeds.as_deref() {
                Some(e) => self.dec.prefill_chunk_embeds(&mut p.table, &p.prompt, e, take),
                None => self.dec.prefill_chunk(&mut p.table, &p.prompt, take),
            });
            match answer {
                Ok(answer) => {
                    answered[idx] = take;
                    progress.push(answer);
                }
                Err(oom) => {
                    // What was read in before the failure is lost with the requeue of every prefilling sequence.
                    return self.recover_from_oom(report, oom, &[]);
                }
            }
        }
        self.settle_prefill(&answered, progress, Vec::new(), report);
    }

    /// Rows the oldest prefilling sequence is given each iteration on a decoder that reads prompts in parts: an
    /// eighth of the iteration's prefill budget, the share of the mixed rounds (`MixedLimits::min_prompt_rows`, 512 of
    /// 4096 rows on the hybrid decoders, knowledge 400); on one that reads whole prompts, the rows it earns each
    /// iteration it is passed over: one prefill round ([`PagedDecoder::max_prefill_tokens`]).
    fn oldest_floor(&self) -> usize {
        match self.dec.prefill_interleave_tokens() {
            Some(_) => self.prefill_budget as usize / OLDEST_SHARE,
            None => self.dec.max_prefill_tokens() as usize,
        }
        .max(1)
    }

    /// Rows the oldest prefilling sequence is owed this iteration before the rest are served by length: `floor` rows
    /// where the decoder reads a prompt in parts (`whole` false); where it reads whole prompts, its whole prompt
    /// once the iterations it was passed over have earned it that many rows (`floor` each), else none.
    fn oldest_due(&mut self, floor: usize, whole: bool) -> usize {
        let Some(oldest) = self.prefilling.front() else {
            self.oldest_credit = None;
            return 0;
        };
        let left = oldest.prompt.len() - oldest.done;
        if !whole {
            return left.min(floor);
        }
        let earned = match self.oldest_credit {
            Some((id, rows)) if id == oldest.id => rows,
            _ => 0,
        };
        if earned >= left {
            self.oldest_credit = None;
            left
        } else {
            self.oldest_credit = Some((oldest.id, earned + floor));
            0
        }
    }

    /// The one order the scheduler reads prompts in, on every prefill path: split `budget` prompt rows over the
    /// prefilling sequences so the prompt with the fewest rows left finishes first (ties go to the older), each
    /// taking everything it can use before the next gets a row. A prompt that is read in whole starts decoding
    /// sooner than one read in alongside many others, which lowers the median time to first token at the same total
    /// rate, and a round that is mostly one prompt's rows runs fewer, longer segments through the attention and
    /// recurrent kernels. The oldest prefilling sequence is never starved: it is served first what
    /// [`Self::oldest_due`] owes it (`floor` rows a round).
    ///
    /// `whole`: the decoder reads a sequence's whole prompt in one call. A take is then that sequence's whole prompt,
    /// and after the first a prompt is taken only when it fits what the budget has left.
    ///
    /// One entry per prefilling sequence; O(prefilling log prefilling).
    fn allot_prefill(&mut self, budget: usize, floor: usize, whole: bool) -> Vec<usize> {
        let mut takes = vec![0usize; self.prefilling.len()];
        let due = self.oldest_due(floor, whole);
        let mut left = budget;
        if due > 0 {
            takes[0] = if whole { due } else { due.min(left) };
            left = left.saturating_sub(takes[0]);
        }
        for i in self.shortest_first() {
            let room = self.prefilling[i].prompt.len() - self.prefilling[i].done - takes[i];
            if room == 0 {
                continue;
            }
            if whole {
                // Longer prompts follow: none of them fits either.
                if takes.iter().any(|&t| t > 0) && room > left {
                    break;
                }
                takes[i] = room;
                left = left.saturating_sub(room);
            } else {
                let rows = room.min(left);
                takes[i] += rows;
                left -= rows;
            }
        }
        takes
    }

    /// Positions in `prefilling` by the rows each has left to compute, fewest first, ties to the older.
    fn shortest_first(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.prefilling.len()).collect();
        order.sort_by_key(|&i| self.rows_to_compute(&self.prefilling[i]));
        order
    }

    /// Prompt rows `p` has left to compute: before it starts, a prompt less the prefix it adopts from the cache (a
    /// conversation's next turn is a short prompt however long its history), else what it has not read in yet.
    fn rows_to_compute(&self, p: &Prefilling) -> usize {
        let cached = if p.done == 0 { (p.adopted as usize).saturating_mul(self.block_rows as usize) } else { 0 };
        p.prompt.len() - p.done.max(cached.min(p.prompt.len().saturating_sub(1)))
    }

    /// Record what a prefill call answered for the sequences `takes` gave rows to (one answer per non-zero
    /// take, in order): advance the partial ones and start decoding the ones whose prompt is in, oldest first.
    ///
    /// `first` is [`MixedOutcome::first`] (one entry per answer, or none at all when the decoder gave none).
    fn settle_prefill(&mut self, takes: &[usize], progress: Vec<PrefillProgress>, first: Vec<Vec<(u32, f32)>>, report: &mut StepReport) {
        assert_eq!(progress.len(), takes.iter().filter(|&&t| t > 0).count(), "the prefill call answers every job");
        assert!(first.is_empty() || first.len() == progress.len(), "a decoder gives the first tokens of every job or of none");
        let mut finished = Vec::new();
        let mut partial = 0u64;
        let mut answers = progress.into_iter().enumerate();
        let mut first = first.into_iter();
        for (idx, p) in self.prefilling.iter_mut().enumerate() {
            if takes[idx] == 0 {
                continue;
            }
            let (_, answer) = answers.next().expect("one answer per job");
            let candidates = first.next().unwrap_or_default();
            match answer {
                PrefillProgress::Partial { consumed } => {
                    p.done += consumed;
                    partial += consumed as u64;
                }
                PrefillProgress::Done(hidden) => finished.push((idx, hidden, candidates)),
            }
        }
        // Oldest first, as the one-sequence loop starts them.
        let mut starting: Vec<(Prefilling, Vec<f32>, FirstCandidates)> = Vec::new();
        for (idx, hidden, candidates) in finished.into_iter().rev() {
            starting.push((self.prefilling.remove(idx).expect("index just visited"), hidden, candidates));
        }
        self.throughput.prefilled += partial;
        for (p, hidden, candidates) in starting.into_iter().rev() {
            self.throughput.prefilled += self.rows_to_compute(&p) as u64;
            self.start_running(p, hidden, candidates, report);
        }
    }

    /// One iteration's prefill for a decoder that reads prompts in while it
    /// decodes ([`PagedDecoder::background_prefill`]): admit every waiting
    /// request that fits, then hand the decoder every prompt still being read,
    /// oldest first, each with what it has left. It waits for them only when
    /// nothing will decode this iteration.
    fn prefill_in_background(&mut self, report: &mut StepReport) {
        while self.admit_one(report, |_| true) {}
        if self.prefilling.is_empty() {
            return;
        }
        let wait = self.running.iter().all(|r| r.done);
        // The jobs go in the one order (`Self::allot_prefill`): the decoder reads one prompt at a time, so the oldest
        // goes first once it has earned its prompt's rows, and the rest by the rows they have left.
        let oldest_first = self.oldest_due(self.oldest_floor(), true) > 0;
        let mut order: Vec<usize> = self.shortest_first();
        if oldest_first {
            order.retain(|&i| i != 0);
            order.insert(0, 0);
        }
        let mut slots: Vec<Option<&mut Prefilling>> = self.prefilling.iter_mut().map(Some).collect();
        let mut jobs: Vec<PrefillJob<'_>> = order
            .iter()
            .map(|&i| {
                let p = slots[i].take().expect("each prefilling sequence once");
                PrefillJob { table: &mut p.table, prompt: &p.prompt, budget: p.prompt.len() - p.done, embeds: p.embeds.as_deref() }
            })
            .collect();
        let progress = catch_device_oom(|| self.dec.prefill_background(&mut jobs, wait));
        drop((jobs, slots));
        let progress = match progress {
            Ok(progress) => progress,
            Err(oom) => return self.recover_from_oom(report, oom, &[]),
        };
        assert_eq!(progress.len(), self.prefilling.len(), "prefill_background answers every job");
        let mut answers: Vec<Option<PrefillProgress>> = (0..order.len()).map(|_| None).collect();
        for (&i, answer) in order.iter().zip(progress) {
            answers[i] = Some(answer);
        }
        let mut finished = Vec::new();
        let mut partial = 0u64;
        for (idx, (p, answer)) in self.prefilling.iter_mut().zip(answers.into_iter().map(|a| a.expect("one answer a job"))).enumerate() {
            match answer {
                PrefillProgress::Partial { consumed } => {
                    p.done += consumed;
                    partial += consumed as u64;
                }
                PrefillProgress::Done(hidden) => finished.push((idx, hidden)),
            }
        }
        // Oldest first, as the other prefill paths start them.
        let mut starting: Vec<(Prefilling, Vec<f32>)> = Vec::new();
        for (idx, hidden) in finished.into_iter().rev() {
            starting.push((self.prefilling.remove(idx).expect("index just visited"), hidden));
        }
        self.throughput.prefilled += partial;
        for (p, hidden) in starting.into_iter().rev() {
            self.throughput.prefilled += self.rows_to_compute(&p) as u64;
            self.start_running(p, hidden, Vec::new(), report);
        }
    }

    /// A call ran the card out of memory. `decoding` are the positions in `running` of the sequences it carried
    /// (the call's answers for them are lost with its unwind); the prompts being read in are carried too, and a
    /// prompt half read in cannot be resumed from a state nobody reported. All of them go back to the head of the
    /// queue, oldest first, to be read in again ([`Self::requeue_for_recompute`], [`Self::requeue_prefilling`]), the
    /// decoder drops its prefill work, and the scheduler admits fewer sequences at once ([`MemoryPressure`]), so the
    /// retry finds the card with less on it. Sequences not carried by the call go on.
    ///
    /// A request fails only when it is the only sequence in the scheduler and has failed [`MemoryPressure::LONE_ATTEMPTS`]
    /// times: nothing else holds memory it could wait for, and the prefix cache has been given back already.
    fn recover_from_oom(&mut self, report: &mut StepReport, oom: gpu_core::DeviceOutOfMemory, decoding: &[usize]) {
        self.dec.abandon_prefill();
        let carried = decoding.len() + self.prefilling.len();
        let in_flight = self.running.len() + self.prefilling.len();
        self.pressure.fail(in_flight, crate::paged::pool_ran_dry(&oom));
        match self.pressure.limit {
            Some(limit) => eprintln!("[warn] scheduler: {oom}; {carried} sequence(s) go back to the queue and at most {limit} run at once until the card holds more"),
            None => eprintln!("[warn] scheduler: {oom}; {carried} sequence(s) go back to the queue, the batch stays {}", self.admitted_width()),
        }
        let lone = in_flight == 1;
        if lone {
            self.pressure.lone_failures += 1;
            if self.pressure.lone_failures == MemoryPressure::LONE_ATTEMPTS - 1 {
                self.dec.reclaim_prefix(u32::MAX);
            }
        }
        let refuse = lone && self.pressure.lone_failures >= MemoryPressure::LONE_ATTEMPTS;
        // Newest first, each at the head of the queue, so the oldest sequence ends up in front.
        while let Some(p) = self.prefilling.pop_back() {
            if refuse {
                self.refuse_oom(p.id, p.table, p.adapter, oom.bytes, report);
            } else {
                self.requeue_prefilling(p);
            }
        }
        for &i in decoding.iter().rev() {
            let r = self.running.remove(i);
            if refuse {
                self.refuse_oom(r.id, r.table, r.adapter, oom.bytes, report);
            } else {
                self.requeue_for_recompute(r);
            }
        }
        if refuse {
            self.pressure.lone_failures = 0;
        }
        // The card as the failure leaves it, with what the call carried given back: the baseline a later reading must
        // beat for the card to have gained room.
        if self.pressure.failed_this_step && self.pressure.failed_at.is_some() {
            self.pressure.free_at_failure = self.dec.device_free_bytes();
        }
    }

    /// Refuse a request the card cannot hold even alone: its blocks and adapter pin are returned.
    fn refuse_oom(&mut self, id: u64, mut table: BlockTable, adapter: Option<AdapterId>, bytes: u64, report: &mut StepReport) {
        self.dec.release_table(&mut table);
        self.unpin(adapter);
        self.started.remove(&id);
        report.rejected.push((id, RejectReason::DeviceOutOfMemory { bytes }));
    }

    /// Split the iteration that began at `began` evenly among the sequences it carried (those prefilling or decoding now
    /// and those it finished), then give each finished one its [`SequenceTiming`] and forget the clocks of finished and
    /// refused requests.
    fn charge_iteration(&mut self, began: f64, completed: &[(u64, Vec<u32>)], report: &mut StepReport) {
        let now = (self.clock)();
        let carried: Vec<u64> = self.running.iter().map(|r| r.id).chain(self.prefilling.iter().map(|p| p.id)).chain(completed.iter().map(|(id, _)| *id)).collect();
        if !carried.is_empty() {
            let share = (now - began).max(0.0) / carried.len() as f64;
            for id in &carried {
                if let Some(clock) = self.clocks.get_mut(id) {
                    clock.compute_s += share;
                }
            }
        }
        for (id, meta) in &mut report.completed_meta {
            if let Some(clock) = self.clocks.remove(id) {
                meta.timing = clock.timing(now);
            }
        }
        for (id, _) in &report.rejected {
            self.clocks.remove(id);
        }
    }

    /// [`SequenceTiming`] of request `id` so far (the default for an unknown one).
    fn timing_of(&self, id: u64) -> SequenceTiming {
        self.clocks.get(&id).map(|c| c.timing((self.clock)())).unwrap_or_default()
    }

    /// Fold a finished request's time in service (admission out of the queue to completion, queue wait excluded) into
    /// the mean the admission policy reads.
    fn record_service_time(&mut self, id: u64) {
        if let Some(t0) = self.started.remove(&id) {
            let ms = ((self.clock)() - t0) * 1000.0;
            self.mean_service_ms = Some(self.mean_service_ms.map_or(ms, |m| 0.8 * m + 0.2 * ms));
        }
    }

    /// One iteration ([`Self::iterate`]) and what it says about the card: an iteration that carried work and ran
    /// without a device allocation failure counts towards giving the batch back ([`MemoryPressure`]).
    fn step_inner(&mut self, report: &mut StepReport) -> Vec<(u64, Vec<u32>)> {
        let began = (self.clock)();
        let completed = self.iterate(report);
        self.charge_iteration(began, &completed, report);
        for (id, _) in &completed {
            self.record_service_time(*id);
        }
        let in_flight = self.running.len() + self.prefilling.len() + completed.len();
        let free = if self.pressure.at_failed_width() { self.dec.device_free_bytes() } else { None };
        self.pressure.end_step(in_flight, self.max_running, free);
        self.throughput.bank((self.clock)());
        completed
    }

    fn iterate(&mut self, report: &mut StepReport) -> Vec<(u64, Vec<u32>)> {
        // Named ranges on the driver-native profiler's timeline (NVTX under Nsight): one per iteration, one per phase.
        let _step = gpu_core::markers::range(c"serve.step");
        // 0. Resume preempted sequences before anything else touches the pool:
        //    work already in flight outranks work still queued.
        self.resume_swapped(report);

        // Prompts that begin now prepare the drafter only if speculation will repay it.
        if self.spec_policy.enabled && self.dec.spec_max_draft() > 0 && self.dec.spec_cost_aware() {
            let active = (self.running.len() + self.prefilling.len() + self.waiting.len()).clamp(1, self.max_running.max(1));
            // A batch past the decoder's crossover decodes plainly, so a prompt prepared now would pay for a drafter nothing consults.
            let speculates = active <= self.spec_policy.max_batch.min(self.dec.spec_max_batch());
            let prepare = speculates && self.prefill_gate.prepare(&self.gate, active, self.dec.spec_prefill_cost(), self.dec.step_latency_target().map(|t| t.as_secs_f64()));
            self.dec.set_spec_prefill(prepare);
        }

        // 1. Admit while there's batch room and enough free blocks for the prompt, then read prompts in on the
        //    decoder's path, in the one order (`Scheduler::allot_prefill`) and within this iteration's prefill budget,
        //    so decode runs between rounds. Nothing new is admitted while a preempted sequence is still waiting for
        //    its blocks - see `Scheduler::swapped`.
        let prefill_range = gpu_core::markers::range(c"serve.admit_prefill");
        let mixed = self.dec.mixed_step();
        if mixed.is_some() {
            // The prompts are read in by the iteration's one forward (below), beside the decode rows.
            while self.admit_one(report, |_| true) {}
        } else if self.dec.background_prefill() {
            self.prefill_in_background(report);
        } else if self.dec.prefill_batch_tokens().is_some() {
            self.prefill_batched(report);
        } else {
            self.prefill_sequential(report);
        }

        // 2. Make room for this iteration's decode. Admission only checks that
        //    a PROMPT fits; a sequence that has been decoding for a while can
        //    still walk the pool dry mid-batch, and `BlockTable::append` has
        //    nowhere to go when it does. Preempt (swap out) the most recently
        //    admitted sequences until every remaining one can append its next
        //    token - the classic "newest first" victim choice, so the sequences
        //    closest to finishing (and to releasing their blocks) are the ones
        //    that keep running.
        drop(prefill_range);
        self.ensure_decode_room(report);

        // 3. Batched decode over every running (not-done) sequence. When
        //    nothing is waiting to be admitted, decode a WINDOW of tokens per
        //    host round-trip (A4): the readback-per-token becomes a readback
        //    per window, at the cost of up to window-1 wasted decode steps for
        //    a sequence that hits EOS mid-window (its surplus K/V is rolled
        //    back below). With work waiting, the window stays 1 so admission
        //    latency is never traded away silently.
        let active: Vec<usize> = (0..self.running.len()).filter(|&i| !self.running[i].done).collect();
        // Membership as a mask: the decode step picks the batch's tables out of `running` in one pass.
        let mut in_batch = vec![false; self.running.len()];
        for &i in &active {
            in_batch[i] = true;
        }
        let decode_range = gpu_core::markers::range(c"serve.decode");
        'decode: {
        if let Some(limits) = mixed.filter(|_| !self.prefilling.is_empty()) {
            self.mixed_iteration(limits, &active, &in_batch, report);
            break 'decode;
        }
        if active.is_empty() || self.speculative_step(&active, report) {
            break 'decode;
        }
        {
            let plain_started = (self.clock)();
            let generated_before: usize = active.iter().map(|&i| self.running[i].generated.len()).sum();
            let inputs: Vec<u32> = active.iter().map(|&i| self.running[i].next_input).collect();
            let remaining_min = active
                .iter()
                .map(|&i| {
                    let r = &self.running[i];
                    r.max_new.saturating_sub(r.generated.len()).max(1)
                })
                .min()
                .unwrap_or(1);
            // A window of several tokens a host round-trip: a purely greedy batch takes the greedy window, a batch
            // whose every row is a keyed draw the decoder answers on its own takes the keyed window, and any other
            // batch decodes one token.
            //
            // The no-repeat filter bans a handful of tokens known from the history before the step: a
            // step whose history bans none is plain greedy, one that bans some asks for that many extra
            // candidates and takes the best that is not banned.
            let (all_greedy, banned_max) = self.sampling_mode(&active);
            // A thinking budget is checked on the host after every token, so such a batch takes no window either;
            // neither does a filter that must see each token before the next is chosen.
            let host_checked = active.iter().any(|&i| self.running[i].think.is_some_and(|t| t.watching()) || self.running[i].sample.no_repeat.active());
            // A batch of keyed draws the decoder answers on its own (no candidate list) takes a keyed window: its
            // draws are keyed by position, so a window draws what single steps would.
            let keyed = !all_greedy && {
                let vocab = self.dec.vocab();
                active.iter().all(|&i| RowDraw::of(&self.running[i].sample, self.running[i].seed, 0).is_some_and(|d| !d.keeps_top_k(vocab) && !d.carries_top_list(vocab) && !d.reports_support(vocab)))
            };
            let capacity = if all_greedy {
                self.dec.decode_window_capacity()
            } else if keyed {
                self.dec.drawn_window_capacity()
            } else {
                1
            };
            let mut k = if self.waiting.is_empty() && self.prefilling.is_empty() && !host_checked { remaining_min.min(capacity) } else { 1 };
            // Every append must succeed mid-window (no host decisions there):
            // require a comfortable block reserve, else fall back to one step.
            if k > 1 && (self.dec.free_blocks() as usize) < active.len() * k {
                k = 1;
            }
            let decoded = catch_device_oom(|| -> Vec<Vec<(u32, f32)>> { if all_greedy {
                let mut refs = active_tables(&mut self.running, &in_batch);
                // Greedy tokens are deterministic: probability one, logprob zero.
                let greedy = if k > 1 {
                    self.dec.forward_batched_greedy_window(&mut refs, &inputs, k)
                } else {
                    self.dec.forward_batched_greedy(&mut refs, &inputs).into_iter().map(|t| vec![t]).collect()
                };
                greedy.into_iter().map(|row| row.into_iter().map(|t| (t, 0.0)).collect()).collect()
            } else if k > 1 {
                // A keyed window: each row's draws at its next `k` positions.
                let draws: Vec<Vec<RowDraw>> = active
                    .iter()
                    .map(|&i| {
                        let r = &self.running[i];
                        (0..k).map(|s| RowDraw::of(&r.sample, r.seed, r.context.len() + s).expect("a keyed window's rows are keyed")).collect()
                    })
                    .collect();
                let mut refs = active_tables(&mut self.running, &in_batch);
                self.dec.forward_batched_drawn_window(&mut refs, &inputs, &draws, k)
            } else {
                if self.wants_full_rows(&active) {
                    // A request the candidate list cannot answer exactly, on a decoder that reads its rows back:
                    // the decoder draws every keyed row itself and returns the others' whole `[vocab]` rows, which
                    // each sequence samples from on the host.
                    let draws = row_draws(&self.running, &active);
                    let drawn = {
                        let mut refs = active_tables(&mut self.running, &in_batch);
                        self.dec.forward_batched_drawn(&mut refs, &inputs, &draws)
                    };
                    let _sample = gpu_core::markers::range(c"serve.sample");
                    settle_drawn(&mut self.running, &active, drawn)
                } else {
                    let wanted = self.candidates_wanted(&active, banned_max);
                    let candidates = {
                        let mut refs = active_tables(&mut self.running, &in_batch);
                        self.dec.forward_batched_topk(&mut refs, &inputs, wanted)
                    };
                    let _sample = gpu_core::markers::range(c"serve.sample");
                    sample_rows(&mut self.running, &active, &candidates)
                }
            }});
            let window = match decoded {
                Ok(window) => window,
                Err(oom) => {
                    // The step ran the card out of memory: the sequences it carried go back to the queue to be
                    // recomputed, since the step's answers for all of them are lost with its unwind.
                    self.recover_from_oom(report, oom, &active);
                    break 'decode;
                }
            };
            let accepted = gpu_core::markers::range(c"serve.accept");
            self.accept_window(&active, &window, k);
            drop(accepted);
            if self.dec.spec_cost_aware() {
                let produced: usize = active.iter().map(|&i| self.running[i].generated.len()).sum::<usize>() - generated_before;
                self.gate.observe_plain(speculate::CostGate::bucket(active.len()), produced, (self.clock)() - plain_started);
            }
        }
        }

        drop(decode_range);
        // 4. Reap completed sequences, returning their blocks to the pool.
        let mut completed = Vec::new();
        let mut i = 0;
        while i < self.running.len() {
            if self.running[i].done {
                let mut r = self.running.remove(i);
                // The context's rows that hold K/V: a prompt with embedding rows is keyed by their content, which the
                // ids alone do not name, so such a sequence keeps nothing.
                let fed = if r.embeds.is_some() { 0 } else { r.context.len().min(r.table.len() as usize) };
                self.dec.release_finished(&mut r.table, &r.context[..fed]);
                if let Some(log) = r.table.take_routing_log() {
                    report.completed_routing.push((r.id, log));
                }
                self.unpin(r.adapter);
                if let Some(trace) = Self::trace_of(&r) {
                    report.completed_traces.push((r.id, trace));
                }
                if let Some(supports) = Self::supports_of(&r) {
                    report.completed_supports.push((r.id, supports));
                }
                if let Some(lists) = Self::top_lists_of(&r) {
                    report.completed_top_lists.push((r.id, lists));
                }
                report.completed_logprobs.push((r.id, r.logprobs));
                report.completed_meta.push((r.id, Completion { cached_tokens: r.cached_tokens, stop_token: r.stop_token, stop_logprob: r.stop_logprob, timing: SequenceTiming::default() }));
                self.prefill_gate.observe_reply(r.generated.len());
                completed.push((r.id, r.generated));
            } else {
                i += 1;
            }
        }
        completed
    }

    /// `(every row is plain greedy, most tokens any row's no-repeat filter bans)` for the sequences `active`.
    /// The filter bans a handful of tokens known from the history before the step: a step whose history bans
    /// none is plain greedy, one that bans some asks for that many extra candidates and takes the best that is
    /// not banned.
    fn sampling_mode(&self, active: &[usize]) -> (bool, usize) {
        let banned_max = active.iter().map(|&i| self.running[i].sample.no_repeat.banned(&self.running[i].generated).len()).max().unwrap_or(0);
        let all_greedy = banned_max == 0 && active.iter().all(|&i| !self.running[i].sample.needs_candidates());
        (all_greedy, banned_max)
    }

    /// Whether this decode step reads whole logits rows back instead of candidate lists: the decoder can, and some
    /// sequence of `active` either samples a distribution its list cannot answer exactly
    /// ([`SampleParams::needs_full_row`]) or is a keyed draw ([`SampleParams::row_drawable`]). A keyed draw is answered by
    /// the decoder with the token's log-probability under the whole row ([`Drawn::Token`]), which a candidate list,
    /// holding the best few logits and not the row's mass, cannot give: a policy trace of a top-k draw needs it, and the
    /// token is the same either way.
    fn wants_full_rows(&self, active: &[usize]) -> bool {
        let capacity = self.dec.topk_capacity();
        self.dec.full_row_readback() && active.iter().any(|&i| self.running[i].sample.needs_full_row(capacity) || self.running[i].sample.row_drawable())
    }

    /// Candidates per row a non-greedy step asks for. Real sampling and the penalties read the whole candidate
    /// list; a step that only has banned tokens to step over needs those and one more.
    fn candidates_wanted(&self, active: &[usize], banned_max: usize) -> usize {
        if active.iter().any(|&i| self.running[i].sample.needs_candidates()) {
            self.dec.topk_capacity()
        } else {
            (banned_max + 1).min(self.dec.topk_capacity())
        }
    }

    /// Take the tokens a decode step produced (`window[bi]` for sequence `active[bi]`, at most `k` each) into
    /// their sequences, and roll back the slots a sequence that finished mid-window did not use.
    fn accept_window(&mut self, active: &[usize], window: &[Vec<(u32, f32)>], k: usize) {
        for (bi, &si) in active.iter().enumerate() {
            let r = &mut self.running[si];
            let mut used = 0usize;
            for &(next, logprob) in &window[bi] {
                // The budget ran out: the forced token replaces the model's choice. The window's later draws
                // followed the model's own choice, so a forced token ends the window; the cache rows kept are
                // those of the inputs up to its slot, which are the tokens the sequence holds.
                let forced = r.think.and_then(|t| t.forced_next());
                let (next, logprob) = match forced {
                    None => (next, logprob),
                    Some(f) => match forced_token(f, &r.stop) {
                        Some(token) => (token, 0.0),
                        // An end of turn on a request with no end-of-turn token: the sequence just ends.
                        None => {
                            r.done = true;
                            break;
                        }
                    },
                };
                // `used` counts consumed window slots (a real decode step
                // happened and wrote a KV-cache entry) regardless of
                // whether `next` ends up in `generated` - EOS still
                // occupies a real slot, it just isn't output text.
                used += 1;
                accept_token(r, next, logprob);
                self.throughput.decoded += 1;
                if r.done || forced.is_some() {
                    break;
                }
            }
            // A sequence that finished mid-window consumed only `used`
            // inputs; the remaining pre-allocated slots hold garbage K/V
            // and are rolled back so the pool never leaks waste.
            let surplus = (k - used) as u32;
            if surplus > 0 {
                let len = r.table.len();
                r.table.truncate(len - surplus, self.dec.alloc_mut());
            }
        }
    }

    /// **One mixed iteration** ([`PagedDecoder::mixed_step`]): the next token of every sequence in `active` and
    /// a slice of the prompts still being read in, as one forward. The slice is sized from the decoder's
    /// latency target and the cost of the iterations timed so far ([`StepCost::prompt_rows`]), and shared out
    /// over the prefilling sequences in the one order ([`Self::allot_prefill`]). A decoder that speculates has the decode rows verify
    /// their drafts in the same forward ([`PagedDecoder::forward_mixed_verify`]).
    fn mixed_iteration(&mut self, limits: MixedLimits, active: &[usize], in_batch: &[bool], report: &mut StepReport) {
        let target = self.dec.mixed_latency_target().map(|t| t.as_secs_f64());
        // Drafting comes first: the verify rows are decode rows of the forward, and the prompt slice is what the
        // target leaves after them.
        let proposals = self.propose(active, true);
        let decode_rows = proposals.as_ref().map_or(active.len(), |p| p.rows.iter().map(Vec::len).sum());
        let started = (self.clock)();
        let prompt_rows = self.step_cost.prompt_rows(limits, decode_rows, target);
        let takes = self.allot_prefill(prompt_rows, limits.min_prompt_rows, false);
        let inputs: Vec<u32> = active.iter().map(|&i| self.running[i].next_input).collect();
        let (mut all_greedy, banned_max) = self.sampling_mode(active);
        // A prompt that ends in this iteration has its first token taken from the same head pass as the decode rows'
        // ([`MixedOutcome::first`]), so the pass asks for what that prompt's sampling needs too.
        let finishing_needs_candidates = self.prefilling.iter().zip(&takes).any(|(p, &take)| take > 0 && p.done + take >= p.prompt.len() && p.sample.needs_candidates());
        all_greedy &= !finishing_needs_candidates;
        let cands = if all_greedy {
            0
        } else if finishing_needs_candidates {
            self.dec.topk_capacity()
        } else {
            self.candidates_wanted(active, banned_max)
        };
        // Whole rows when a sequence's distribution is wider than a candidate list can answer.
        let full_rows = proposals.as_ref().map_or_else(|| self.wants_full_rows(active), |p| p.full_rows);
        let draws = if full_rows && proposals.is_none() { row_draws(&self.running, active) } else { Vec::new() };
        let mut tables = active_tables(&mut self.running, in_batch);
        let mut jobs: Vec<PrefillJob<'_>> =
            self.prefilling.iter_mut().zip(&takes).filter(|(_, &take)| take > 0).map(|(p, &take)| PrefillJob { table: &mut p.table, prompt: &p.prompt, budget: take, embeds: p.embeds.as_deref() }).collect();
        let outcome = {
            let _forward = gpu_core::markers::range(c"serve.mixed");
            catch_device_oom(|| match (&proposals, full_rows) {
                (Some(_), true) => {
                    let o = self.dec.forward_mixed_verify_logit_rows(&mut tables, &proposals.as_ref().expect("matched Some").rows, &mut jobs);
                    (Some(Scored::Rows(o.scored)), Vec::new(), None, o.prefilled, Vec::new())
                }
                (Some(p), false) => {
                    let o = self.dec.forward_mixed_verify(&mut tables, &p.rows, cands.max(p.cands), &mut jobs);
                    (Some(Scored::Lists(o.scored)), Vec::new(), None, o.prefilled, o.first)
                }
                (None, true) => {
                    let o = self.dec.forward_mixed_drawn(&mut tables, &inputs, &draws, &mut jobs);
                    (None, Vec::new(), Some(o.decoded), o.prefilled, Vec::new())
                }
                (None, false) => {
                    let o = self.dec.forward_mixed(&mut tables, &inputs, cands, &mut jobs);
                    (None, o.decoded, None, o.prefilled, o.first)
                }
            })
        };
        drop((tables, jobs));
        let (scored, decoded, decoded_rows, prefilled, first) = match outcome {
            Ok(outcome) => outcome,
            Err(oom) => {
                // The forward carried every sequence and prompt in flight and its answers are lost with the unwind.
                return self.recover_from_oom(report, oom, active);
            }
        };
        let rows = decode_rows + takes.iter().sum::<usize>();
        let iteration_secs = (self.clock)() - started;
        self.step_cost.observe(rows, iteration_secs);
        self.spec_costs.observe_mixed(iteration_secs);
        match proposals {
            Some(proposals) => self.settle_verified(active, proposals, scored.expect("a verify answers with scores")),
            None => {
                let sampled = gpu_core::markers::range(c"serve.sample");
                let window = match decoded_rows {
                    Some(drawn) => settle_drawn(&mut self.running, active, drawn),
                    None if all_greedy => decoded,
                    None => sample_rows(&mut self.running, active, &decoded),
                };
                drop(sampled);
                let accepted = gpu_core::markers::range(c"serve.accept");
                self.accept_window(active, &window, 1);
                drop(accepted);
            }
        }
        self.settle_prefill(&takes, prefilled, first, report);
    }

    /// Drive to completion, returning every request's tokens keyed by id.
    pub fn run(&mut self) -> HashMap<u64, Vec<u32>> {
        let mut out = HashMap::new();
        while self.pending() {
            for (id, toks) in self.step() {
                out.insert(id, toks);
            }
        }
        out
    }
}

/// The mean loss over the supervised positions of `rows` (`(tokens, targets)`,
/// one record a row, `targets[t]` the token after `tokens[t]` or
/// [`crate::IGNORE`]) scored through `engine`: what serving computes for
/// those tokens, the engine's kernels and storage tiers included.
pub fn teacher_forced_loss(engine: &mut dyn PagedDecoder, rows: &[(Vec<u32>, Vec<u32>)]) -> Result<f64, String> {
    let (mut nll, mut positions) = (0f64, 0usize);
    for (tokens, targets) in rows {
        let at: Vec<usize> = targets.iter().enumerate().filter(|(_, &y)| y != crate::IGNORE).map(|(t, _)| t).collect();
        let Some(&last) = at.last() else { continue };
        if last >= engine.max_seq_len() {
            return Err(format!("a record of {} tokens is past the engine's {}", last + 1, engine.max_seq_len()));
        }
        for (hidden, &t) in engine.hidden_at(&tokens[..=last], &at).iter().zip(&at) {
            nll -= crate::logprobs::row_logprob(&engine.logits(hidden), targets[t] as usize) as f64;
            positions += 1;
        }
    }
    if positions == 0 {
        return Err("no supervised position to score".into());
    }
    Ok(nll / positions as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_from_topk_is_greedy_at_temp_zero() {
        let candidates = [(7u32, 3.0f32), (2, 5.0), (9, 1.0)];
        // Deliberately NOT pre-sorted -- greedy must return the FIRST entry
        // (the scheduler's real candidate lists are always sorted descending
        // by construction; this asserts the greedy short-circuit trusts that
        // contract rather than re-deriving it).
        let mut rng = data::rng::Rng::new(data::rng::random_seed());
        let params = SampleParams { temp: 0.0, top_k: 0, top_p: 1.0, ..SampleParams::greedy() };
        assert_eq!(sample_from_topk(&candidates, params, &mut rng), 7);
    }

    #[test]
    fn sample_from_topk_top_k_1_is_deterministically_the_best_candidate() {
        // top_k=1 over a positive-temperature softmax must degenerate to
        // picking the single highest-value candidate, regardless of the RNG
        // draw -- there is only one candidate left to draw from.
        let candidates = [(3u32, 9.0f32), (1, 4.0), (2, -1.0)];
        let params = SampleParams { temp: 0.7, top_k: 1, top_p: 1.0, ..SampleParams::greedy() };
        for _ in 0..8 {
            let mut rng = data::rng::Rng::new(data::rng::random_seed());
            assert_eq!(sample_from_topk(&candidates, params, &mut rng), 3);
        }
    }

    #[test]
    fn sample_from_topk_never_returns_a_token_outside_the_candidate_set() {
        let candidates: Vec<(u32, f32)> = (0..40).map(|i| (100 + i, 40.0 - i as f32)).collect();
        let ids: std::collections::HashSet<u32> = candidates.iter().map(|&(id, _)| id).collect();
        let params = SampleParams { temp: 1.0, top_k: 10, top_p: 0.9, ..SampleParams::greedy() };
        let mut rng = data::rng::Rng::new(data::rng::random_seed());
        for _ in 0..200 {
            let t = sample_from_topk(&candidates, params, &mut rng);
            assert!(ids.contains(&t), "sampled token {t} was never in the candidate set");
        }
    }

    /// min-p keeps the tokens whose probability is at least `min_p` times the best token's (after
    /// temperature, top-k and top-p) and never removes the best one; 0 leaves the set alone.
    #[test]
    fn min_p_drops_tokens_far_below_the_best() {
        let candidates = [(1u32, 2.0f32), (2, 1.9), (3, -3.0)];
        let plain = SampleParams { temp: 1.0, top_k: 0, top_p: 1.0, ..SampleParams::greedy() };
        let with = SampleParams { min_p: 0.5, ..plain };
        assert!(candidate_logprob(&candidates, plain, 3).is_finite(), "without min-p the tail token can be drawn");
        assert_eq!(candidate_logprob(&candidates, with, 3), f32::NEG_INFINITY, "its probability is far below half the best's");
        assert!(candidate_logprob(&candidates, with, 2).is_finite(), "0.91 of the best survives min_p 0.5");
        let extreme = SampleParams { min_p: 1.0, ..plain };
        assert!(candidate_logprob(&candidates, extreme, 1).is_finite() && candidate_logprob(&candidates, extreme, 2) == f32::NEG_INFINITY, "min_p 1 keeps only the best");
        let mut rng = data::rng::Rng::new(data::rng::random_seed());
        for _ in 0..200 {
            assert_ne!(sample_from_topk(&candidates, with, &mut rng), 3);
        }
    }

    #[test]
    fn sample_from_topk_is_reproducible_for_a_fixed_seed() {
        let candidates: Vec<(u32, f32)> = (0..40).map(|i| (i, 40.0 - i as f32 * 0.3)).collect();
        let params = SampleParams { temp: 0.8, top_k: 20, top_p: 0.95, ..SampleParams::greedy() };
        let draw = |seed: u64| {
            let mut rng = data::rng::Rng::new(seed);
            (0..20).map(|_| sample_from_topk(&candidates, params, &mut rng)).collect::<Vec<u32>>()
        };
        assert_eq!(draw(1234), draw(1234));
        assert_ne!(draw(1234), draw(5678), "different seeds should not collide on 20 draws");
    }

    /// The logprob returned alongside the token must be exactly `ln(chosen
    /// probability under the truncated, temperature-scaled distribution)` -
    /// the value `sample_from_topk` (which discards it) computed internally
    /// anyway, not a value re-derived by a second pass over `candidates`.
    #[test]
    fn sample_from_topk_with_logprob_matches_a_manual_softmax_over_the_kept_set() {
        let candidates = [(5u32, 2.0f32), (1, 1.0), (9, 0.5), (3, -3.0)];
        let params = SampleParams { temp: 0.7, top_k: 3, top_p: 1.0, ..SampleParams::greedy() };
        for _ in 0..16 {
            let seed = data::rng::random_seed();
            let mut rng = data::rng::Rng::new(seed);
            let (tok, logprob) = sample_from_topk_with_logprob(&candidates, params, &mut rng);
            // Independent oracle: manual temperature-scaled softmax over the
            // top-3 candidates (top_k=3 keeps everything but the last).
            let kept = &candidates[..3];
            let scaled: Vec<f32> = kept.iter().map(|&(_, v)| v / params.temp).collect();
            let max = scaled.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scaled.iter().map(|&s| (s - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let rank = kept.iter().position(|&(id, _)| id == tok).expect("sampled token must be in the kept set");
            let expected = exps[rank].ln() - sum.ln();
            assert!((logprob - expected).abs() < 1e-5, "seed {seed}: logprob {logprob} != expected {expected}");
        }
    }

    /// Greedy decoding is deterministic - the sampled token's "probability"
    /// is exactly `1.0`, so its logprob must be exactly `0.0`.
    #[test]
    fn sample_from_topk_with_logprob_is_zero_at_greedy() {
        let candidates = [(7u32, 3.0f32), (2, 5.0), (9, 1.0)];
        let mut rng = data::rng::Rng::new(data::rng::random_seed());
        let params = SampleParams { temp: 0.0, top_k: 0, top_p: 1.0, ..SampleParams::greedy() };
        let (tok, logprob) = sample_from_topk_with_logprob(&candidates, params, &mut rng);
        assert_eq!(tok, 7); // first entry, matching sample_from_topk's greedy contract
        assert_eq!(logprob, 0.0);
    }

    #[test]
    fn sample_from_topk_top_p_narrows_to_the_nucleus() {
        // A sharply peaked distribution: candidate 0 alone carries ~most of
        // the mass at temp=1. A tight top_p must keep drawing it; top_p=1
        // (disabled) must occasionally draw further down the tail.
        let candidates = [(0u32, 20.0f32), (1, 1.0), (2, 0.5), (3, 0.1)];
        let narrow = SampleParams { temp: 1.0, top_k: 0, top_p: 0.5, ..SampleParams::greedy() };
        let mut rng = data::rng::Rng::new(data::rng::random_seed());
        for _ in 0..50 {
            assert_eq!(sample_from_topk(&candidates, narrow, &mut rng), 0, "tight top_p must stay on the dominant candidate");
        }
    }

    /// The logprob a sampled token carries is the one of the truncated,
    /// temperature-scaled distribution it was drawn from, whichever path
    /// (plain sampling or speculative verification) produced it.
    #[test]
    fn candidate_logprob_is_the_probability_the_sampler_drew_with() {
        let candidates: Vec<(u32, f32)> = vec![(7, 3.0), (2, 2.0), (9, 1.0), (4, 0.5)];
        let params = SampleParams { temp: 0.8, top_k: 3, top_p: 0.95, ..SampleParams::greedy() };
        let mut rng = data::rng::Rng::new(data::rng::random_seed());
        for _ in 0..20 {
            let (token, drawn) = sample_from_topk_with_logprob(&candidates, params, &mut rng);
            assert!((candidate_logprob(&candidates, params, token) - drawn).abs() < 1e-6);
        }
        assert_eq!(candidate_logprob(&candidates, SampleParams::greedy(), 7), 0.0);
    }

    // ── accept_token ─────────────────────────────────────────────

    fn running(stop: &[u32], max_new: usize) -> Running {
        Running {
            id: 0,
            constraint: None,
            table: BlockTable::new(),
            adapter: None,
            generated: Vec::new(),
            logprobs: Vec::new(),
            whole: Some(Vec::new()),
            stop_whole: None,
            next_whole: None,
            tops: None,
            stop_top: None,
            next_top: None,
            supports: None,
            stop_support: None,
            next_support: None,
            max_new,
            stop: stop.to_vec(),
            next_input: 0,
            context: Vec::new(),
            spec: speculate::SeqSpec::new(),
            done: false,
            sample: SampleParams::greedy(),
            think: None,
            procs: ProcessorState::default(),
            seed: data::rng::random_seed(),
            rng: data::rng::Rng::new(data::rng::random_seed()),
            embeds: None,
            cached_tokens: 0,
            stop_token: None,
            stop_logprob: None,
        }
    }

    #[test]
    fn accept_token_eos_marks_done_without_appending_it() {
        // Regression test: the EOS token id must never end up in `generated`
        // (it feeds tokens_of()/completed, which the tokenizer decodes back
        // to text - an appended EOS id decodes to its literal special-token
        // text, e.g. Qwen's "<|im_end|>", leaking into every response).
        let mut r = running(&[99], 100);
        r.generated.push(5); // a real token already generated this turn
        accept_token(&mut r, 99, 0.0);
        assert!(r.done, "EOS must mark the sequence done");
        assert_eq!(r.generated, vec![5], "EOS must not be appended to generated");
    }

    /// R1-Distill-Qwen declares two eos ids; each alone ends the sequence.
    #[test]
    fn any_stop_id_finishes() {
        for id in [151643, 151645] {
            let mut r = running(&[151643, 151645], 100);
            accept_token(&mut r, id, 0.0);
            assert!(r.done && r.generated.is_empty(), "{id}");
        }
    }

    #[test]
    fn accept_token_normal_token_is_appended_and_not_done() {
        let mut r = running(&[99], 100);
        accept_token(&mut r, 42, 0.0);
        assert!(!r.done);
        assert_eq!(r.generated, vec![42]);
        assert_eq!(r.next_input, 42);
    }

    #[test]
    fn accept_token_reaching_max_new_marks_done_and_still_appends() {
        // Unlike EOS, hitting the length cap on a real token must still
        // include that token in the output - only EOS is excluded.
        let mut r = running(&[99], 1);
        accept_token(&mut r, 42, 0.0);
        assert!(r.done);
        assert_eq!(r.generated, vec![42]);
    }

    #[test]
    fn accept_token_with_no_eos_configured_never_stops_on_token_value() {
        let mut r = running(&[], 100);
        accept_token(&mut r, 99, 0.0); // would be EOS if configured
        assert!(!r.done);
        assert_eq!(r.generated, vec![99]);
    }

    /// A hand-worked case matching vLLM's own `NoRepeatNGramLogitsProcessor`
    /// semantics exactly: `ngram_size = 3` means the ban key is the trailing
    /// TWO-token prefix. History `[1,2,3, 4,5, 1,2,3, 4,5, 1,2]` ends in the
    /// prefix `(1,2)`; that pair occurred twice before (positions 0 and 5),
    /// each time followed by `3` - so `3` alone is banned, not `4` or `5`
    /// (which never immediately follow `(1,2)`).
    #[test]
    fn no_repeat_ngram_bans_exactly_the_token_that_completes_a_seen_ngram() {
        let history = [1u32, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2];
        let mut logits = vec![0.0f32; 6];
        apply_no_repeat_ngram(&mut logits, &history, 3, 90, &std::collections::HashSet::new());
        assert_eq!(logits[3], f32::NEG_INFINITY, "token 3 completes the twice-seen (1,2) ngram and must be banned");
        assert_eq!(logits[4], 0.0, "token 4 never immediately follows (1,2) and must be untouched");
        assert_eq!(logits[5], 0.0, "token 5 never immediately follows (1,2) and must be untouched");
        assert_eq!(logits[1], 0.0);
        assert_eq!(logits[2], 0.0);
    }

    /// The whitelist exempts a token from the ban even though it would
    /// otherwise complete a seen n-gram - upstream's own reason for this
    /// (DeepSeek-OCR's `<td>`/`</td>` table tags) is exactly this shape: a
    /// short, LEGITIMATELY-repeating pair inside a real table.
    #[test]
    fn no_repeat_ngram_whitelist_exempts_an_otherwise_banned_token() {
        let history = [1u32, 2, 3, 1, 2];
        let mut logits = vec![0.0f32; 4];
        let whitelist: std::collections::HashSet<u32> = [3].into_iter().collect();
        apply_no_repeat_ngram(&mut logits, &history, 3, 90, &whitelist);
        assert_eq!(logits[3], 0.0, "3 is whitelisted, so it must survive despite completing the seen (1,2) ngram");
    }

    /// `window_size` bounds the lookback: a match older than `window_size`
    /// generated tokens must NOT be found, matching vLLM's own
    /// `search_start = max(0, len(output_ids) - window_size)`.
    #[test]
    fn no_repeat_ngram_respects_the_window() {
        // (1,2)->9 occurs at position 0, then 6 filler tokens, then the
        // current trailing prefix (1,2) again. With window_size=5 the match
        // at position 0 is outside the window (search_start = 10-5 = 5) so 9
        // must NOT be banned; with window_size=90 it must be.
        let history = [1u32, 2, 9, 0, 0, 0, 0, 0, 0, 1, 2];
        let mut narrow = vec![0.0f32; 10];
        apply_no_repeat_ngram(&mut narrow, &history, 3, 5, &std::collections::HashSet::new());
        assert_eq!(narrow[9], 0.0, "the (1,2)->9 match at position 0 is outside a 5-token window");

        let mut wide = vec![0.0f32; 10];
        apply_no_repeat_ngram(&mut wide, &history, 3, 90, &std::collections::HashSet::new());
        assert_eq!(wide[9], f32::NEG_INFINITY, "the same match must be found with a 90-token window");
    }

    /// Too few generated tokens to form even one n-gram: a no-op, not a panic
    /// (the reference's own early return, `len(output_ids) < ngram_size`).
    #[test]
    fn no_repeat_ngram_is_a_noop_below_ngram_size() {
        let history = [1u32, 2];
        let mut logits = vec![0.0f32; 4];
        apply_no_repeat_ngram(&mut logits, &history, 5, 90, &std::collections::HashSet::new());
        assert!(logits.iter().all(|&x| x == 0.0));
    }

    /// Upstream's own recipe values for `deepseek-ai/DeepSeek-OCR`
    /// (`ngram_size=30, window_size=90`) end to end: a 30-token span repeated
    /// verbatim (as a stuck decode would produce) must have its continuation
    /// banned the moment the SAME 29-token prefix recurs, and a genuine table
    /// alternating `<td>`/`</td>` every other token (a far shorter cycle than
    /// 30) must NOT be affected by the ngram gate at all - it never forms a
    /// repeated 29-token prefix in the first place, so the whitelist is
    /// belt-and-braces here, not what saves it.
    #[test]
    fn no_repeat_ngram_matches_the_deepseek_ocr_recipe_defaults() {
        const NGRAM: usize = 30;
        const WINDOW: usize = 90;
        let span: Vec<u32> = (100..129).collect(); // 29 distinct filler tokens
        let mut history = span.clone();
        history.push(7); // the span's own 30th token, first time through
        history.extend(span.clone()); // repeat the 29-token prefix verbatim
        let mut logits = vec![0.0f32; 200];
        apply_no_repeat_ngram(&mut logits, &history, NGRAM, WINDOW, &std::collections::HashSet::new());
        assert_eq!(logits[7], f32::NEG_INFINITY, "repeating the exact 29-token prefix must ban its historical continuation");

        // A real table: <td>(128821) content(50) </td>(128822) content(51) ...
        let mut table = Vec::new();
        for _ in 0..40 {
            table.extend([128821u32, 50, 128822, 51]);
        }
        let whitelist: std::collections::HashSet<u32> = [128821, 128822].into_iter().collect();
        let mut table_logits = vec![0.0f32; 128823];
        apply_no_repeat_ngram(&mut table_logits, &table, NGRAM, WINDOW, &whitelist);
        assert_eq!(table_logits[128821], 0.0, "<td> must survive inside its own real table");
        assert_eq!(table_logits[128822], 0.0, "</td> must survive inside its own real table");
    }
}

