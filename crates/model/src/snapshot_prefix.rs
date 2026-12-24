// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for agent workloads that resend long
// conversation histories to large language models for its clients. If your team
// needs expertise in prefix reuse for hybrid recurrent/attention models then you
// can procure our services by sending an email to info@swedishembedded.com.

//! The snapshot prompt-prefix cache: the bookkeeping only -
//! which prompts are cached, which snapshot row and KV block each owns, who is
//! evicted - with no device in it, so it is unit-tested directly.
//!
//! # What a cache entry is
//!
//! Shared by every engine whose layers keep a recurrent state (Gated-DeltaNet
//! and the like): the entry is keyed like the block cache ([`crate::paged::PrefixCache`]) -
//! scope (security domain and adapter identity) plus exact token prefix - and evicted by the same
//! recency rule, but resumes from a state snapshot instead of by sharing blocks
//!
//! An agent resends the same long history every turn; prefilling it again costs
//! tens of seconds on the 27B. A full-attention model reuses KV rows for that.
//! This model is 3:1 Gated-DeltaNet, whose layers keep a recurrent STATE, not
//! rows: a prefix can be resumed only from the state exactly AFTER the prefix.
//! So an entry is the pair that makes a prefix resumable:
//!
//! * the **KV rows** `0..L` of the sequence that prefilled it. Decoding only
//!   appends rows past the prompt, so these stay valid for as long as the
//!   sequence's physical block is kept - the entry simply retains the block
//!   (`table`) when the sequence ends instead of freeing it;
//! * a **snapshot** of every GDN layer's state (and conv history) taken the
//!   moment the prefill ended, before the first decode step advanced it: a row
//!   of the engine's snapshot pool (`snap_row`);
//! * the last prompt token's **hidden row**, so a prompt that is exactly the
//!   cached one needs no compute at all.
//!
//! A new prompt that starts with a cached prompt gets the KV rows (copied into its
//! own block, or - with paged KV - by sharing the entry's blocks), restores the snapshot and prefills only the rest. Entries are
//! exact-token prefixes (no hashing, no false sharing between prompts that
//! merely look alike), at most `capacity` of them, evicted least recently used.
//!
//! An entry belongs to the KV scope (domain and adapter) of the sequence that prefilled it (its
//! `table`'s): K/V computed under one adapter are not the base's or another
//! adapter's, so a prompt only ever resumes from an entry of its own scope.
//!
//! # Looped decoders
//!
//! An entry is keyed by the prompt alone, so a decoder that runs some layers several times per token (a
//! [`crate::looped::VisitPlan`]) files ONE entry for all its visits: the `table` holds the blocks of every
//! full-attention visit at once (their planes share block ids, [`crate::serve::visit_state`]), and the snapshot row
//! holds every windowed visit's ring and every visit's convolution state. Which visit owns which part of the row is
//! the engine's layout; the cache never sees it.

use std::sync::Arc;

use crate::paged::{BlockTable, KvNamespace, KvScope};
use crate::serve::ContentKey;

/// A prompt as the cache sees it: its tokens, and what the embedding rows inside it make of each prefix
/// ([`ContentKey`]). Placeholder tokens at embedding positions say nothing about the rows, so two prompts with the
/// same tokens and other images are other prompts. A slice of token ids is a prompt without rows.
#[derive(Clone, Copy)]
pub struct Prompt<'a> {
    pub tokens: &'a [u32],
    pub content: &'a ContentKey,
}

static NO_CONTENT: ContentKey = ContentKey::none();

impl<'a> Prompt<'a> {
    /// `tokens` with the rows `content` describes.
    pub fn new(tokens: &'a [u32], content: &'a ContentKey) -> Prompt<'a> {
        Prompt { tokens, content }
    }
}

impl<'a> From<&'a [u32]> for Prompt<'a> {
    fn from(tokens: &'a [u32]) -> Prompt<'a> {
        Prompt { tokens, content: &NO_CONTENT }
    }
}

impl<'a> From<&'a Vec<u32>> for Prompt<'a> {
    fn from(tokens: &'a Vec<u32>) -> Prompt<'a> {
        Prompt::from(tokens.as_slice())
    }
}

impl<'a, const N: usize> From<&'a [u32; N]> for Prompt<'a> {
    fn from(tokens: &'a [u32; N]) -> Prompt<'a> {
        Prompt::from(&tokens[..])
    }
}

/// One cached prompt.
pub struct Entry<P> {
    pub tokens: Vec<u32>,
    /// The embedding rows of the prompt this entry was filed from (none for text); only the part inside `tokens`
    /// is compared, so the key of the whole prompt serves its checkpoints.
    content: Arc<ContentKey>,
    /// Owns the physical block holding KV rows `0..tokens.len()`.
    pub table: BlockTable,
    pub snap_row: u32,
    /// What the engine needs to resume from this entry besides the KV rows and
    /// the snapshot (the last prompt token's hidden row, which drafter rows are
    /// valid, ...): opaque to the cache.
    pub payload: P,
    stamp: u64,
    /// A branch point ([`SnapshotPrefixCache::branch_point`]): a prefix
    /// different prompts continue, kept while they extend it.
    branch: bool,
    /// Filed beside the prefixes it extends ([`Entry::beside`]): it replaces none of them.
    beside: bool,
}

impl<P> Entry<P> {
    pub fn new(tokens: Vec<u32>, table: BlockTable, snap_row: u32, payload: P) -> Entry<P> {
        Entry { tokens, content: Arc::new(ContentKey::none()), table, snap_row, payload, stamp: 0, branch: false, beside: false }
    }

    /// This entry as the prefix of a prompt with embedding rows `content` describes: only prompts with the same
    /// rows inside the prefix resume from it.
    pub fn with_content(mut self, content: Arc<ContentKey>) -> Entry<P> {
        self.content = content;
        self
    }

    /// This entry as a branch point: the prompts that extend it are other
    /// continuations of a shared prefix, not later turns replacing it, so it is
    /// neither superseded by them nor taken as their earlier turn's row; it
    /// leaves the cache only by recency.
    pub fn branch(mut self) -> Entry<P> {
        self.branch = true;
        self
    }

    /// This entry filed beside the cached prefixes it extends instead of replacing them: the state after a prompt and
    /// one sampled answer, which the next turn of that answer's conversation resumes from while other samples of the
    /// same prompt still resume from the prompt. It is itself replaced by a turn that extends it, like any entry.
    pub fn beside(mut self) -> Entry<P> {
        self.beside = true;
        self
    }

    /// Whether this entry was filed [`Self::beside`] its prompt: the state after a sampled answer, which only resumes
    /// prompts that extend it (no step read its last id, so it holds no result for a repeat of exactly its tokens).
    pub fn is_beside(&self) -> bool {
        self.beside
    }

    /// Whether `self` is a cached prefix of `prompt` in `scope` that a turn
    /// extending it replaces. A branch point is replaced only by the same prefix
    /// filed again (two prompts that left one document at once both file it).
    fn superseded_by(&self, scope: KvScope, prompt: Prompt<'_>) -> bool {
        self.is_prefix_of(scope, prompt) && (!self.branch || self.tokens.len() == prompt.tokens.len())
    }

    /// Whether `self` is a cached prefix of `prompt` in `scope`: its tokens begin the prompt and the embedding
    /// rows inside them are the prompt's.
    fn is_prefix_of(&self, scope: KvScope, prompt: Prompt<'_>) -> bool {
        let n = self.tokens.len();
        self.table.kv_scope() == scope && n <= prompt.tokens.len() && prompt.tokens[..n] == self.tokens[..] && self.content.digest_at(n) == prompt.content.digest_at(n)
    }
}

/// The cache: entries plus the pool of snapshot rows they and in-flight
/// prefills draw from.
pub struct SnapshotPrefixCache<P> {
    entries: Vec<Entry<P>>,
    free_rows: Vec<u32>,
    /// Rows `0..rows` exist (free, held by an entry or by a prefill in flight).
    rows: u32,
    tick: u64,
    hit_tokens: u64,
    lookup_tokens: u64,
}

impl<P> SnapshotPrefixCache<P> {
    /// A cache over `snapshot_rows` snapshot rows (0 disables it).
    pub fn new(snapshot_rows: u32) -> SnapshotPrefixCache<P> {
        SnapshotPrefixCache { entries: Vec::new(), free_rows: (0..snapshot_rows).rev().collect(), rows: snapshot_rows, tick: 0, hit_tokens: 0, lookup_tokens: 0 }
    }

    /// Rows the cache draws from: `0..rows()`.
    pub fn rows(&self) -> u32 {
        self.rows
    }

    /// Rows no entry or prefill holds.
    pub fn free_row_count(&self) -> usize {
        self.free_rows.len()
    }

    /// Grow the cache to `rows` rows (a store that backs its rows as it fills them hands the new ones over); the new
    /// rows are taken lowest first, after the free ones already there. Never shrinks.
    pub fn grow_to(&mut self, rows: u32) {
        if rows <= self.rows {
            return;
        }
        let mut grown: Vec<u32> = (self.rows..rows).rev().collect();
        grown.append(&mut self.free_rows);
        self.free_rows = grown;
        self.rows = rows;
    }

    pub fn enabled(&self) -> bool {
        !self.entries.is_empty() || !self.free_rows.is_empty()
    }

    /// The entry [`Self::lookup`] would pick, without counting the lookup or refreshing the entry.
    pub fn peek<'p>(&self, scope: KvScope, prompt: impl Into<Prompt<'p>>) -> Option<usize> {
        let prompt = prompt.into();
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.is_prefix_of(scope, prompt))
            .max_by_key(|(_, e)| e.tokens.len())
            .map(|(i, _)| i)
    }

    /// The entry holding the longest cached prefix of `prompt` (an entry equal
    /// to the whole prompt qualifies), refreshed as most recently used.
    /// Counts the lookup for [`Self::stats`].
    pub fn lookup<'p>(&mut self, scope: KvScope, prompt: impl Into<Prompt<'p>>) -> Option<usize> {
        let prompt = prompt.into();
        self.lookup_tokens += prompt.tokens.len() as u64;
        let best = self.peek(scope, prompt)?;
        self.tick += 1;
        self.entries[best].stamp = self.tick;
        self.hit_tokens += self.entries[best].tokens.len() as u64;
        Some(best)
    }

    pub fn entry(&self, i: usize) -> &Entry<P> {
        &self.entries[i]
    }

    /// The payload of the entry for exactly `tokens` in `scope`, to update
    /// what became true of it after it was filed (`None` once it is gone).
    /// `prompt`'s tokens are the entry's exactly (its rows, inside them, too).
    pub fn payload_mut<'p>(&mut self, scope: KvScope, prompt: impl Into<Prompt<'p>>) -> Option<&mut P> {
        let prompt = prompt.into();
        self.entries.iter_mut().find(|e| e.tokens.len() == prompt.tokens.len() && e.is_prefix_of(scope, prompt)).map(|e| &mut e.payload)
    }

    /// Where `prompt` leaves the cached prompt it shares the most with, floored
    /// to a multiple of `align`, when that is at least `min` tokens and longer
    /// than any cached prefix of `prompt`; `None` otherwise.
    ///
    /// A recurrent layer resumes only from the state exactly after a cached
    /// prefix, so two prompts that share a long document and then diverge leave
    /// nothing the next prompt sharing that document can resume from: each
    /// entry ends inside its own continuation. A prefill that files the state
    /// at the branch point as an entry ([`Entry::branch`]) turns the document
    /// into a prefix every later such prompt resumes from.
    pub fn branch_point<'p>(&self, scope: KvScope, prompt: impl Into<Prompt<'p>>, align: usize, min: usize) -> Option<usize> {
        let prompt = prompt.into();
        let resumable = self.peek(scope, prompt).map_or(0, |i| self.entries[i].tokens.len());
        let shared = self
            .entries
            .iter()
            .filter(|e| e.table.kv_scope() == scope)
            .map(|e| {
                let n = e.tokens.iter().zip(prompt.tokens).take_while(|(a, b)| a == b).count();
                // Rows that differ inside the shared tokens leave a text prefix and nothing a branch could keep.
                if e.content.digest_at(n) == prompt.content.digest_at(n) { n } else { 0 }
            })
            .max()?;
        let at = shared / align.max(1) * align.max(1);
        (at >= min && at > resumable && at < prompt.tokens.len()).then_some(at)
    }

    /// A snapshot row for a prefill of `prompt` (in `scope`) that is about
    /// to finish: a free one, else the row of an entry `prompt` supersedes (a
    /// cached prefix of it: the earlier turn of the same conversation, which
    /// [`Self::insert`] retires anyway), else the least recently used entry's.
    ///
    /// Taking the superseded entry before an unrelated one matters when the
    /// concurrent conversations fill the cache: every conversation holds its
    /// previous turn's entry while the next turn runs, so evicting the least
    /// recently used one drops a conversation whose next turn is about to
    /// arrive, and that turn then prefills its whole history again (round-robin
    /// turns defeat LRU exactly when conversations = rows).
    ///
    /// The evicted entry's block table is returned for the caller to release;
    /// `None` row when every row is held by a prefill still in flight.
    pub fn take_row<'p>(&mut self, scope: KvScope, prompt: impl Into<Prompt<'p>>) -> (Option<u32>, Option<BlockTable>) {
        self.take_row_for(scope, prompt.into(), false)
    }

    /// [`Self::take_row`] for an entry filed [`Entry::beside`] the prefixes it extends: a free row, else the least
    /// recently used answer's; `None` when every row holds a prompt, which an answer never displaces, or when the
    /// answer's ids are an entry's already.
    pub fn take_row_beside<'p>(&mut self, scope: KvScope, prompt: impl Into<Prompt<'p>>) -> (Option<u32>, Option<BlockTable>) {
        self.take_row_for(scope, prompt.into(), true)
    }

    fn take_row_for(&mut self, scope: KvScope, prompt: Prompt<'_>, beside: bool) -> (Option<u32>, Option<BlockTable>) {
        // An answer that adds no id to a cached prefix (a reply of one token, which no step fed back) is that prefix
        // already: filing it would shadow the entry a repeat resumes from with one that cannot answer it.
        if beside && self.entries.iter().any(|e| e.tokens.len() == prompt.tokens.len() && e.is_prefix_of(scope, prompt)) {
            return (None, None);
        }
        if let Some(row) = self.free_rows.pop() {
            return (Some(row), None);
        }
        // An answer takes a free row or another answer's, the least recently used: never a prompt's, which a repeat
        // of the prompt (another sample of a group, the same request again) resumes from.
        // Answers live in the rows prompts leave free: a prompt filed into a full cache takes an answer's row first.
        let oldest_answer = self.entries.iter().enumerate().filter(|(_, e)| e.beside).min_by_key(|(_, e)| e.stamp).map(|(i, _)| i);
        let victim = if beside {
            oldest_answer
        } else {
            let superseded = self.entries.iter().position(|e| e.superseded_by(scope, prompt));
            superseded.or(oldest_answer).or_else(|| self.entries.iter().enumerate().min_by_key(|(_, e)| e.stamp).map(|(i, _)| i))
        };
        match victim {
            Some(i) => {
                let e = self.entries.remove(i);
                (Some(e.snap_row), Some(e.table))
            }
            None => (None, None),
        }
    }

    /// Add `entry`. Entries it supersedes - a cached prompt that is a prefix of
    /// it, which an agent conversation growing turn by turn always leaves
    /// behind - are removed, and an identical prompt keeps only the newer one.
    /// Returns the retired entries' tables and the rows they free.
    pub fn insert(&mut self, mut entry: Entry<P>) -> Vec<BlockTable> {
        let mut retired = Vec::new();
        let mut i = 0;
        while i < self.entries.len() {
            if !entry.beside && self.entries[i].superseded_by(entry.table.kv_scope(), Prompt::new(&entry.tokens, &entry.content)) {
                let e = self.entries.remove(i);
                self.free_rows.push(e.snap_row);
                retired.push(e.table);
            } else {
                i += 1;
            }
        }
        self.tick += 1;
        entry.stamp = self.tick;
        self.entries.push(entry);
        retired
    }

    /// Drop every entry of `namespace` (its adapter was unloaded), returning
    /// their tables for the caller to release.
    pub fn evict_namespace(&mut self, namespace: KvNamespace) -> Vec<BlockTable> {
        let (gone, kept): (Vec<Entry<P>>, Vec<Entry<P>>) = std::mem::take(&mut self.entries).into_iter().partition(|e| e.table.kv_namespace() == namespace);
        self.entries = kept;
        self.free_rows.extend(gone.iter().map(|e| e.snap_row));
        gone.into_iter().map(|e| e.table).collect()
    }

    /// Evict the least recently used entry, returning its table (to free a
    /// block). `None` when the cache is empty.
    pub fn evict_lru(&mut self) -> Option<BlockTable> {
        self.evict_lru_sparing(None)
    }

    /// [`Self::evict_lru`] sparing the entry [`Self::lookup`] would pick for `prompt` in `scope`: the
    /// admission of that prompt is about to resume from it. `None` when nothing else is cached.
    pub fn evict_lru_keeping<'p>(&mut self, scope: KvScope, prompt: impl Into<Prompt<'p>>) -> Option<BlockTable> {
        let keep = self.peek(scope, prompt);
        self.evict_lru_sparing(keep)
    }

    fn evict_lru_sparing(&mut self, keep: Option<usize>) -> Option<BlockTable> {
        let i = self.entries.iter().enumerate().filter(|(i, _)| Some(*i) != keep).min_by_key(|(_, e)| e.stamp).map(|(i, _)| i)?;
        let e = self.entries.remove(i);
        self.free_rows.push(e.snap_row);
        Some(e.table)
    }

    /// `(hit tokens, looked-up tokens, cached prompts)`.
    pub fn stats(&self) -> (u64, u64, usize) {
        (self.hit_tokens, self.lookup_tokens, self.entries.len())
    }

    /// KV blocks the entries' tables hold (a block two entries share counts twice): what an engine whose entries retain
    /// blocks reports as its cached blocks (`PagedDecoder::prefix_stats`).
    pub fn held_blocks(&self) -> usize {
        self.entries.iter().map(|e| e.table.blocks().len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paged::{DomainIds, KvDomain};

    fn entry(tokens: &[u32], row: u32) -> Entry<u32> {
        Entry::new(tokens.to_vec(), BlockTable::new(), row, 0)
    }

    /// The longest cached prefix wins, an exact-length match counts, and a
    /// prompt that merely shares a start with an entry (not all of it) does not.
    #[test]
    fn lookup_finds_the_longest_cached_prefix_only() {
        let mut c = SnapshotPrefixCache::<u32>::new(4);
        let r1 = c.take_row(KvScope::BASE, &[]).0.unwrap();
        assert!(c.insert(entry(&[1, 2, 3], r1)).is_empty());
        let r2 = c.take_row(KvScope::BASE, &[]).0.unwrap();
        // Not a prefix of the first: a different conversation.
        c.insert(entry(&[1, 2, 9, 9], r2));
        assert_eq!(c.lookup(KvScope::BASE, &[1, 2, 3, 4, 5]).map(|i| c.entry(i).tokens.len()), Some(3));
        assert_eq!(c.lookup(KvScope::BASE, &[1, 2, 3]).map(|i| c.entry(i).tokens.len()), Some(3), "an identical prompt hits");
        assert!(c.lookup(KvScope::BASE, &[1, 2]).is_none(), "a prompt shorter than the entry cannot reuse it");
        assert!(c.lookup(KvScope::BASE, &[7, 7, 7]).is_none());
    }

    /// Two prompts that share a document and then diverge leave no entry the next such prompt can resume from:
    /// every entry ends past the shared part. The branch point is where they part, on the alignment, and only when
    /// it is a prefix the cache cannot already resume from.
    #[test]
    fn the_branch_point_is_where_a_prompt_leaves_a_cached_one() {
        let mut c = SnapshotPrefixCache::<u32>::new(4);
        let doc: Vec<u32> = (0..10).collect();
        let first: Vec<u32> = doc.iter().copied().chain([50, 51, 52]).collect();
        let r = c.take_row(KvScope::BASE, &first).0.unwrap();
        c.insert(entry(&first, r));
        let second: Vec<u32> = doc.iter().copied().chain([60, 61, 62]).collect();
        assert_eq!(c.branch_point(KvScope::BASE, &second, 4, 4), Some(8), "10 shared tokens, floored to the alignment");
        assert_eq!(c.branch_point(KvScope::BASE, &second, 4, 12), None, "shorter than the minimum is not worth a row");
        assert_eq!(c.branch_point(KvScope::new(KvDomain::SHARED, 7), &second, 4, 4), None, "only entries of the prompt's own namespace count");
        let extended: Vec<u32> = first.iter().copied().chain([53]).collect();
        assert_eq!(c.branch_point(KvScope::BASE, &extended, 4, 4), None, "a prompt the entry is a prefix of resumes from it instead");
        assert_eq!(c.branch_point(KvScope::BASE, &[9, 9, 9, 9, 9, 9], 4, 4), None);

        // Filed, the branch entry serves every later prompt that shares the document.
        let r = c.take_row(KvScope::BASE, &second[..8]).0.unwrap();
        c.insert(entry(&second[..8], r).branch());
        let third: Vec<u32> = doc.iter().copied().chain([70]).collect();
        assert_eq!(c.peek(KvScope::BASE, &third).map(|i| c.entry(i).tokens.len()), Some(8));
        assert_eq!(c.branch_point(KvScope::BASE, &third, 4, 4), None, "the cache already resumes from 8");
        *c.payload_mut(KvScope::BASE, &second[..8]).expect("filed") = 5;
        assert_eq!(c.entry(c.peek(KvScope::BASE, &third).unwrap()).payload, 5);
        assert!(c.payload_mut(KvScope::BASE, &second[..7]).is_none(), "only the exact prefix names an entry");
    }

    /// A branch entry is shared by different continuations: a longer prompt it is a prefix of does not supersede it,
    /// and a finishing prefill does not take its row as its own earlier turn's.
    #[test]
    fn a_branch_entry_outlives_the_prompts_that_extend_it() {
        let mut c = SnapshotPrefixCache::<u32>::new(2);
        let r = c.take_row(KvScope::BASE, &[]).0.unwrap();
        c.insert(entry(&[1, 2, 3, 4], r).branch());
        let r = c.take_row(KvScope::BASE, &[]).0.unwrap();
        assert!(c.insert(entry(&[1, 2, 3, 4, 5, 6], r)).is_empty(), "the branch entry is not retired");
        assert_eq!(c.stats().2, 2);
        let (row, evicted) = c.take_row(KvScope::BASE, &[1, 2, 3, 4, 5, 6, 7]);
        assert!(row.is_some() && evicted.is_some());
        assert_eq!(c.peek(KvScope::BASE, &[1, 2, 3, 4, 9]).map(|i| c.entry(i).tokens.len()), Some(4), "the conversation's own entry went, not the branch");
        assert_eq!(c.insert(entry(&[1, 2, 3, 4], row.unwrap()).branch()).len(), 1, "the same branch point filed twice is kept once");
    }

    /// A sampled answer is filed beside the prompt it extends: the prompt stays for the other samples, the answer's
    /// next turn replaces the answer, and a full cache gives up its least recently used entry for it.
    #[test]
    fn an_answer_filed_beside_its_prompt_keeps_the_prompt() {
        let mut c = SnapshotPrefixCache::<u32>::new(2);
        let r = c.take_row(KvScope::BASE, &[]).0.unwrap();
        c.insert(entry(&[1, 2, 3], r));
        let r = c.take_row_beside(KvScope::BASE, &[1, 2, 3, 7, 8]).0.unwrap();
        assert!(c.insert(entry(&[1, 2, 3, 7, 8], r).beside()).is_empty(), "the prompt is not retired");
        assert_eq!(c.peek(KvScope::BASE, &[1, 2, 3, 9]).map(|i| c.entry(i).tokens.len()), Some(3));
        assert_eq!(c.peek(KvScope::BASE, &[1, 2, 3, 7, 8, 9]).map(|i| c.entry(i).tokens.len()), Some(5));
        c.lookup(KvScope::BASE, &[1, 2, 3, 9]);
        let (row, evicted) = c.take_row_beside(KvScope::BASE, &[1, 2, 3, 9, 4, 4]);
        assert!(row.is_some() && evicted.is_some(), "a full cache evicts by recency");
        assert_eq!(c.peek(KvScope::BASE, &[1, 2, 3, 7, 8, 9]).map(|i| c.entry(i).tokens.len()), Some(3), "the older answer went, the prompt stayed");
        c.insert(entry(&[1, 2, 3, 9, 4, 4], row.unwrap()).beside());
        let r = c.take_row(KvScope::BASE, &[1, 2, 3, 9, 4, 4, 5]).0.unwrap();
        c.insert(entry(&[1, 2, 3, 9, 4, 4, 5], r));
        assert_eq!(c.stats().2, 1, "a turn extending the answer replaces it and the prompt");
    }

    /// An answer whose ids are a cached prompt's (a one-token reply, nothing fed back) is not filed: it would shadow
    /// the prompt's entry, which a repeat resumes from, with one that holds no hidden row.
    #[test]
    fn an_answer_that_adds_nothing_is_not_filed() {
        let mut c = SnapshotPrefixCache::<u32>::new(4);
        let r = c.take_row(KvScope::BASE, &[1, 2, 3]).0.unwrap();
        c.insert(entry(&[1, 2, 3], r));
        let (row, evicted) = c.take_row_beside(KvScope::BASE, &[1, 2, 3]);
        assert!(row.is_none() && evicted.is_none());
    }

    /// Answers live in the rows prompts leave free: an answer never takes a prompt's row, and a prompt filed into a
    /// full cache takes an answer's before another prompt's, so the cache holds as many prompts as it did before
    /// answers were filed (a prompt repeated later, the next sample of a group, still resumes from its entry).
    #[test]
    fn answers_never_cost_a_prompt_its_entry() {
        let mut c = SnapshotPrefixCache::<u32>::new(2);
        let r = c.take_row(KvScope::BASE, &[1, 2, 3]).0.unwrap();
        c.insert(entry(&[1, 2, 3], r));
        let r = c.take_row_beside(KvScope::BASE, &[1, 2, 3, 7, 8]).0.unwrap();
        c.insert(entry(&[1, 2, 3, 7, 8], r).beside());
        let r = c.take_row(KvScope::BASE, &[4, 5, 6]).0.unwrap();
        c.insert(entry(&[4, 5, 6], r));
        assert!(c.peek(KvScope::BASE, &[1, 2, 3]).is_some(), "the second prompt took the answer's row");
        let (row, evicted) = c.take_row_beside(KvScope::BASE, &[4, 5, 6, 7, 8]);
        assert!(row.is_none() && evicted.is_none(), "a cache of prompts files no answer");
        assert!(c.peek(KvScope::BASE, &[1, 2, 3]).is_some() && c.peek(KvScope::BASE, &[4, 5, 6]).is_some());
    }

    /// A cache whose rows are backed as it fills grows without disturbing what it holds: the rows it already had are
    /// handed out first, the new ones lowest first after them, and it evicts only once every grown row is in use.
    #[test]
    fn a_grown_cache_hands_out_its_new_rows_before_evicting() {
        let mut c = SnapshotPrefixCache::<u32>::new(2);
        let r0 = c.take_row(KvScope::BASE, &[]).0.unwrap();
        c.insert(entry(&[1], r0));
        c.grow_to(4);
        c.grow_to(3);
        assert_eq!((c.rows(), c.free_row_count()), (4, 3), "growth never shrinks");
        let rows: Vec<u32> = (0..3).map(|i| {
            let r = c.take_row(KvScope::BASE, &[]).0.unwrap();
            c.insert(entry(&[10 + i], r));
            r
        }).collect();
        assert_eq!(rows, vec![1, 2, 3], "the old free row, then the grown ones lowest first");
        let (row, evicted) = c.take_row(KvScope::BASE, &[]);
        assert_eq!((row, evicted.is_some()), (Some(r0), true), "with every row held, the least recently used entry goes");
    }

    /// A conversation that grows replaces its own earlier entry, freeing the
    /// snapshot row and handing back the block to release.
    #[test]
    fn a_longer_prompt_supersedes_the_prefix_it_extends() {
        let mut c = SnapshotPrefixCache::<u32>::new(2);
        let r1 = c.take_row(KvScope::BASE, &[]).0.unwrap();
        c.insert(entry(&[1, 2], r1));
        let r2 = c.take_row(KvScope::BASE, &[]).0.unwrap();
        let retired = c.insert(entry(&[1, 2, 3, 4], r2));
        assert_eq!(retired.len(), 1, "the shorter entry's block is returned for release");
        assert_eq!(c.stats().2, 1);
        assert_eq!(c.take_row(KvScope::BASE, &[]).0, Some(r1), "its snapshot row is free again");
    }

    /// With every row in use the least recently used entry is evicted, and a
    /// lookup counts as a use.
    #[test]
    fn the_least_recently_used_entry_is_evicted_for_a_row() {
        let mut c = SnapshotPrefixCache::<u32>::new(2);
        for (tokens, _) in [([1u32, 1], 0), ([2, 2], 1)] {
            let r = c.take_row(KvScope::BASE, &[]).0.unwrap();
            c.insert(entry(&tokens, r));
        }
        c.lookup(KvScope::BASE, &[1, 1, 5]); // [1,1] is now the most recently used
        let (row, evicted) = c.take_row(KvScope::BASE, &[]);
        assert!(row.is_some() && evicted.is_some());
        assert!(c.lookup(KvScope::BASE, &[2, 2, 5]).is_none(), "[2,2] was the least recently used and is gone");
        assert!(c.lookup(KvScope::BASE, &[1, 1, 5]).is_some());
    }

    /// Round-robin turns of as many conversations as there are rows: a finishing
    /// turn takes the row of its own earlier turn, not the least recently used
    /// entry, which belongs to the conversation whose turn comes next.
    #[test]
    fn a_turn_takes_its_own_earlier_entry_before_another_conversations() {
        let mut c = SnapshotPrefixCache::<u32>::new(2);
        let (a1, b1) = ([1u32, 1, 1], [2u32, 2, 2]);
        for tokens in [a1, b1] {
            let r = c.take_row(KvScope::BASE, &tokens).0.unwrap();
            c.insert(entry(&tokens, r));
        }
        for turn in 2..6u32 {
            for conv in [1u32, 2] {
                let prompt: Vec<u32> = std::iter::repeat_n(conv, 3).chain(std::iter::repeat_n(9, turn as usize)).collect();
                assert!(c.lookup(KvScope::BASE, &prompt).is_some(), "turn {turn} of conversation {conv} resumes from its previous turn");
                let (row, evicted) = c.take_row(KvScope::BASE, &prompt);
                assert!(row.is_some() && evicted.is_some());
                c.insert(entry(&prompt, row.unwrap()));
            }
        }
        assert_eq!(c.stats().2, 2, "one entry per conversation");
    }

    /// K/V computed under an adapter are not the base's: a prompt resumes only
    /// from an entry of its own scope, and unloading an adapter drops
    /// exactly its entries and frees their rows.
    #[test]
    fn entries_belong_to_their_adapters_namespace() {
        let mut c = SnapshotPrefixCache::<u32>::new(3);
        let prompt = [1u32, 2, 3];
        let scope = |ns| KvScope::new(KvDomain::SHARED, ns);
        for ns in [0, 1, 2] {
            let r = c.take_row(KvScope::BASE, &[]).0.unwrap();
            c.insert(Entry::new(prompt.to_vec(), BlockTable::with_namespace(ns), r, 0));
        }
        assert_eq!(c.stats().2, 3, "the same prompt in three namespaces is three entries, none superseding another");
        for ns in [0, 1, 2] {
            let hit = c.lookup(scope(ns), &[1, 2, 3, 4]).expect("own namespace hits");
            assert_eq!(c.entry(hit).table.kv_namespace(), ns);
        }
        assert!(c.lookup(scope(7), &[1, 2, 3, 4]).is_none(), "a namespace with no entry misses");
        assert_eq!(c.evict_namespace(1).len(), 1);
        assert!(c.lookup(scope(1), &[1, 2, 3]).is_none() && c.lookup(scope(2), &[1, 2, 3]).is_some());
        assert!(c.take_row(KvScope::BASE, &[]).0.is_some(), "the dropped entry's snapshot row is free again");
    }

    /// A prompt resumes only from an entry of its own security domain: another domain neither hits, peeks, branches
    /// from, supersedes nor takes the entry, and an adapter unload drops it in every domain.
    #[test]
    fn entries_belong_to_their_domain() {
        let mut c = SnapshotPrefixCache::<u32>::new(4);
        let mut domains = DomainIds::default();
        let (alice, bob) = (KvScope::new(domains.of("alice"), 3), KvScope::new(domains.of("bob"), 3));
        let prompt = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let r = c.take_row(alice, &prompt).0.unwrap();
        c.insert(Entry::new(prompt.to_vec(), BlockTable::with_scope(alice), r, 0));
        assert!(c.lookup(alice, &prompt).is_some(), "the domain that filed it hits");
        for other in [bob, KvScope::new(KvDomain::SHARED, 3), KvScope::BASE] {
            assert!(c.lookup(other, &prompt).is_none() && c.peek(other, &prompt).is_none(), "{other:?} never hits alice's prompt");
            assert_eq!(c.branch_point(other, &[1, 2, 3, 4, 5, 6, 7, 9], 4, 4), None);
        }
        assert_eq!(c.stats(), (8, 32, 1), "only alice's lookup counted a hit");
        let r = c.take_row(bob, &prompt).0.unwrap();
        c.insert(Entry::new(prompt.to_vec(), BlockTable::with_scope(bob), r, 0));
        assert_eq!(c.stats().2, 2, "bob's identical prompt is an entry of his own, superseding nothing");
        assert_eq!(c.evict_namespace(3).len(), 2, "an adapter unload drops its entries in every domain");
    }

    /// A prompt with an image is another prompt for another image, though every token is the same placeholder:
    /// an entry serves a prompt only when the rows inside the entry's tokens are the prompt's. The text before the
    /// image is shared whatever the image.
    #[test]
    fn an_entry_serves_only_prompts_with_the_same_rows_inside_it() {
        use crate::serve::PromptEmbeds;
        let key = |v: f32| PromptEmbeds::run(1, 2, vec![v, v]).unwrap().content_key();
        let (cat, dog) = (key(1.0), key(2.0));
        let tokens = [1u32, 2, 9, 9, 3, 4];
        let mut c = SnapshotPrefixCache::<u32>::new(4);
        let r = c.take_row(KvScope::BASE, Prompt::new(&tokens, &cat)).0.unwrap();
        c.insert(entry(&tokens, r).with_content(cat.clone()));
        let longer = [1u32, 2, 9, 9, 3, 4, 5];
        assert!(c.lookup(KvScope::BASE, Prompt::new(&longer, &cat)).is_some(), "the same image hits");
        assert!(c.lookup(KvScope::BASE, Prompt::new(&longer, &dog)).is_none(), "another image at the same place misses");
        assert!(c.lookup(KvScope::BASE, &longer).is_none(), "the placeholders as plain text miss");
        assert!(c.peek(KvScope::BASE, Prompt::new(&tokens[..2], &dog)).is_none(), "an entry longer than the prompt never serves it");
        // An entry that ends before the image serves every prompt that has the same text before it.
        let r = c.take_row(KvScope::BASE, Prompt::new(&tokens[..2], &cat)).0.unwrap();
        c.insert(entry(&tokens[..2], r).with_content(cat.clone()));
        let hit = c.lookup(KvScope::BASE, Prompt::new(&longer, &dog)).expect("the text before the image is shared");
        assert_eq!(c.entry(hit).tokens.len(), 2);
        // Filing the same tokens with another image supersedes the shared text prefix, not the other image's entry.
        let r = c.take_row(KvScope::BASE, Prompt::new(&tokens, &dog)).0.unwrap();
        assert_eq!(c.insert(entry(&tokens, r).with_content(dog.clone())).len(), 1);
        assert_eq!(c.stats().2, 2);
        assert!(c.payload_mut(KvScope::BASE, Prompt::new(&tokens, &dog)).is_some());
        assert!(c.payload_mut(KvScope::BASE, &tokens).is_none(), "plain text names neither entry");
    }

    /// Reclaiming for a waiting prompt spares the entry that prompt resumes from, however old it is.
    #[test]
    fn eviction_for_a_waiting_prompt_spares_the_entry_it_resumes_from() {
        let mut c = SnapshotPrefixCache::<u32>::new(2);
        for tokens in [[1u32, 1, 1], [2, 2, 2]] {
            let r = c.take_row(KvScope::BASE, &tokens).0.unwrap();
            c.insert(entry(&tokens, r));
        }
        assert!(c.evict_lru_keeping(KvScope::BASE, &[1, 1, 1, 9]).is_some(), "the other entry goes");
        assert!(c.peek(KvScope::BASE, &[1, 1, 1, 9]).is_some());
        assert!(c.evict_lru_keeping(KvScope::BASE, &[1, 1, 1, 9]).is_none(), "nothing else is left to give");
        assert_eq!(c.stats(), (0, 0, 1), "peeking counts no lookup");
    }

    #[test]
    fn a_disabled_cache_hands_out_no_rows() {
        let mut c = SnapshotPrefixCache::<u32>::new(0);
        assert!(!c.enabled());
        let (row, evicted) = c.take_row(KvScope::BASE, &[]);
        assert!(row.is_none() && evicted.is_none());
    }

    #[test]
    fn stats_count_hit_and_looked_up_tokens() {
        let mut c = SnapshotPrefixCache::<u32>::new(1);
        let r = c.take_row(KvScope::BASE, &[]).0.unwrap();
        c.insert(entry(&[1, 2, 3], r));
        c.lookup(KvScope::BASE, &[1, 2, 3, 4]);
        c.lookup(KvScope::BASE, &[9, 9]);
        assert_eq!(c.stats(), (3, 6, 1));
    }
}
