// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements continuous-batching LLM serving for clients
// whose agents resend long conversation histories. If your team needs
// expertise in LLM serving throughput then you can procure our services by
// sending an email to info@swedishembedded.com.

//! The conformance suite every [`PagedDecoder`] registered for `brain serve`
//! must pass. The scheduler ([`Scheduler`]) owns continuous batching, fair
//! admission, chunked prefill and the order of work; the decoder only
//! implements the contract documented on [`PagedDecoder`]. A model that
//! follows the contract's rules gets these behaviours with no model-specific
//! scheduling code; this suite is what proves it did.
//!
//! The suite is generic over the decoder and runs against tiny random-weight
//! engines, so it fits CI. Each engine crate calls [`run_all`] from a test with
//! its own factory (`scripts/gates` fails a registered decoder with no call).
//!
//! The properties (all with greedy decoding, so outputs are comparable):
//!
//! * [`batched_output_equals_single_request_output`]: sequences decoded
//!   together produce what each produces alone.
//! * [`a_cancelled_request_frees_its_state_and_spares_its_neighbours`][]: a
//!   request cancelled mid-decode hands back what it produced, returns its KV
//!   blocks to the pool at once and never completes, and the requests decoding
//!   beside it answer what each answers alone.
//! * [`a_short_request_is_not_held_behind_a_long_decode`]: a short request
//!   admitted while a long sequence decodes finishes in about its own number
//!   of steps, and the long one is still running (no head-of-line blocking).
//! * [`a_prefix_hit_prefills_only_the_suffix`]: a prompt extending a served
//!   one reuses it (counted by `prefix_stats`) and answers exactly as a cold
//!   prefill would; a decoder that declares no prefix reuse reports none.
//! * [`adapters_never_share_kv_with_the_base`]: K/V computed under an adapter
//!   is never served to the base or to another adapter, in either direction.
//! * [`security_domains_never_share_kv`]: K/V computed for one security domain is never served to another, so a
//!   caller learns nothing about another's prompts from its own reuse counts (the property holds with and without
//!   prefix reuse: a domain's own repeat hits exactly when the decoder declares reuse).
//!
//! * [`scoring_is_declared_exactly_when_it_works`]: a decoder that declares a teacher-forced scoring pass scores a
//!   continuation deterministically (under the base and under an adapter) and releases what it took; one that does not
//!   declare it refuses by naming the gap.
//! * [`embedded_prompts_batch_and_never_share_a_prefix`]: a decoder that takes
//!   embedding rows in a prompt ([`PagedDecoder::embed_width`]) decodes
//!   batched embedded requests as it does each alone, and never serves a cached
//!   prefix across differing rows (nor rows' blocks to a token-only prompt with
//!   the same token ids); a decoder that takes tokens only refuses an embedded
//!   request cleanly and keeps serving.
//! * [`speculation_equals_plain_greedy`]: a decoder that declares speculation
//!   ([`PagedDecoder::spec_max_draft`] above 0) decodes, under a drafter that
//!   is right, half right and always wrong, exactly the tokens plain greedy
//!   decode produces, with both accepted and rejected proposals exercised. A
//!   decoder that does not speculate passes it trivially (nothing to verify);
//!   once it does, the property applies with no change to its factory.
//! * [`full_rows_rank_what_the_candidate_list_ranks`]: a decoder that reads its
//!   logits rows back ([`PagedDecoder::full_row_readback`]) returns, for the
//!   same step (and, for a decoder that speculates, the same verify step),
//!   rows whose best entries are the candidate list's and which hold nothing
//!   above its last entry. The gate `check/serve-conformance` requires every
//!   serving engine to read its rows back, so the property never passes
//!   trivially for a real engine.
//!
//!   Bit identity: the property compares token streams exactly, so a verify
//!   kernel whose floating-point order differs from plain decode may flip an
//!   argmax that is a near tie. The contract is that verify rows are computed
//!   to the same numerics as plain decode for the same position (the
//!   decoder's `forward_batched_verify` documents any exception, and its
//!   tiny-engine factory then builds weights with a clear top-1 margin so the
//!   suite does not depend on a tie). Tolerance is not added here: a
//!   tolerant comparison would hide a verify that really diverges.
//! * [`keyed_draws_are_the_rows_draws`]: a decoder that reads its rows back
//!   answers a keyed step ([`PagedDecoder::forward_batched_drawn`]) with the
//!   tokens the host reference draws from those rows, so a decoder that draws
//!   on its device draws what every other decoder draws, and a cut draw that
//!   asks for its support reports the survivors the host reference keeps.
//!
//! A server that receives SIGTERM with nothing in flight exits within a bound:
//! that lives in the process layer (`brain_shutdown::bound_drain`), not the
//! decoder, and has its own test there.

use super::{AdapterId, Completion, DraftQuery, Drafter, PagedDecoder, PromptEmbeds, RejectReason, Request, SampleParams, Scheduler, SpecPolicy, Submission};

/// How a decoder is brought to the suite.
pub struct Conformance<D: PagedDecoder> {
    /// A fresh decoder with an empty KV pool and prefix cache. It must hold
    /// at least [`MIN_SEQ_TOKENS`] tokens per sequence and 4 sequences.
    pub make: fn() -> D,
    /// Whether the decoder reuses KV prefixes (`prefix_stats` then counts hits).
    pub prefix_reuse: bool,
    /// The prompt length the prefix test serves first, then extends by 8
    /// tokens: an engine that caches only prompts of some minimum length needs
    /// a longer one. The decoder must hold this plus 12 tokens per sequence.
    pub prefix_prompt_tokens: usize,
    /// Loads one distinct adapter into a decoder and returns its id; `None`
    /// for a decoder without an adapter bank.
    pub load_adapter: Option<fn(&mut D) -> AdapterId>,
}

/// The per-sequence capacity (prompt + generated) a suite decoder must have
/// (more for a `prefix_prompt_tokens` above 36).
pub const MIN_SEQ_TOKENS: usize = 48;

fn tokens(vocab: usize, seed: usize, n: usize) -> Vec<u32> {
    let span = vocab.saturating_sub(2).clamp(1, 61);
    (0..n).map(|i| 1 + ((seed * 7 + i * 13 + i * i) % span) as u32).collect()
}

fn request(prompt: Vec<u32>, max_new: usize) -> Request {
    Request { prompt, max_new, stop: Vec::new() }
}

fn complete<D: PagedDecoder>(sched: &mut Scheduler<D>, id: u64) -> Vec<u32> {
    let mut out = None;
    while sched.pending() {
        for (done, toks) in sched.step() {
            if done == id {
                out = Some(toks);
            }
        }
    }
    out.expect("the request completed")
}

/// [`complete`], also returning what the scheduler reported for the request.
fn complete_with_meta<D: PagedDecoder>(sched: &mut Scheduler<D>, id: u64) -> (Vec<u32>, Completion) {
    let (mut out, mut meta) = (None, None);
    while sched.pending() {
        let report = sched.step_report();
        meta = meta.or_else(|| report.completed_meta.iter().find(|(done, _)| *done == id).map(|(_, m)| *m));
        for (done, toks) in report.completed {
            if done == id {
                out = Some(toks);
            }
        }
    }
    (out.expect("the request completed"), meta.expect("a completed request reports its metadata"))
}

/// Greedy output of one request alone on a fresh decoder.
fn alone<D: PagedDecoder>(c: &Conformance<D>, prompt: &[u32], max_new: usize) -> Vec<u32> {
    let mut sched = Scheduler::new((c.make)(), 4);
    let id = sched.submit(request(prompt.to_vec(), max_new));
    complete(&mut sched, id)
}

pub fn run_all<D: PagedDecoder>(c: &Conformance<D>) {
    batched_output_equals_single_request_output(c);
    a_cancelled_request_frees_its_state_and_spares_its_neighbours(c);
    a_short_request_is_not_held_behind_a_long_decode(c);
    a_prefix_hit_prefills_only_the_suffix(c);
    security_domains_never_share_kv(c);
    if c.load_adapter.is_some() {
        adapters_never_share_kv_with_the_base(c);
    }
    embedded_prompts_batch_and_never_share_a_prefix(c);
    if c.load_adapter.is_some() {
        adapters_serve_embedded_prompts_apart_from_the_base(c);
    }
    speculation_equals_plain_greedy(c);
    scoring_is_declared_exactly_when_it_works(c);
    full_rows_rank_what_the_candidate_list_ranks(c);
    keyed_draws_are_the_rows_draws(c);
    a_declared_head_transform_is_honoured(c);
}

/// A decoder that declares a head transform ([`PagedDecoder::head_transform`]) serves only its transformed logits: with a
/// valid-vocabulary bound `vocab()` is the bound, and every readout stays inside it (the admission picks, the candidate
/// lists, the full rows, whose length is `vocab()`); with a soft cap no served logit exceeds the cap in magnitude. A
/// decoder that declares nothing passes trivially.
pub fn a_declared_head_transform_is_honoured<D: PagedDecoder>(c: &Conformance<D>) {
    let mut d = (c.make)();
    let t = d.head_transform();
    if t.is_identity() {
        return;
    }
    let vocab = d.vocab();
    if let Some(n) = t.valid_vocab {
        assert_eq!(vocab, n as usize, "a decoder with a valid-vocabulary bound reports it as vocab()");
    }
    let prompt = tokens(vocab, 3, 9);
    let mut table = crate::paged::BlockTable::new();
    let hidden = d.prefill(&mut table, &prompt);
    let within = |what: &str, token: u32| assert!((token as usize) < vocab, "{what} returned token {token}, outside the served vocabulary of {vocab}");
    within("admit_greedy", d.admit_greedy(&hidden));
    let k = d.topk_capacity().clamp(1, 8);
    d.admit_topk(&hidden, k).iter().for_each(|&(token, _)| within("admit_topk", token));
    let capped = |what: &str, row: &[f32]| {
        assert_eq!(row.len(), vocab, "{what}: a served row has one logit per served token");
        if let Some(cap) = t.softcap {
            assert!(row.iter().all(|v| v.abs() <= cap * (1.0 + 1e-5)), "{what}: a served logit exceeds the soft cap {cap}");
        }
    };
    capped("logits", &d.logits(&hidden));
    let next = tokens(vocab, 4, 1)[0];
    d.forward_batched_topk(&mut [&mut table], &[next], k).remove(0).iter().for_each(|&(token, _)| within("forward_batched_topk", token));
    if d.full_row_readback() {
        capped("forward_batched_logit_rows", &d.forward_batched_logit_rows(&mut [&mut table], &[next]).remove(0));
    }
    d.release_table(&mut table);
}

/// A decoder that declares [`PagedDecoder::scores_continuations`] returns one finite, non-positive log-probability for
/// each scored token, the same on a second decoder, under an adapter as well as under the base, and leaves the pool as
/// it found it; one that does not declare it refuses the call by name of the gap, so a caller is refused by capability.
pub fn scoring_is_declared_exactly_when_it_works<D: PagedDecoder>(c: &Conformance<D>) {
    let mut sched = Scheduler::new((c.make)(), 4);
    let vocab = sched.decoder_mut().vocab();
    let sequence = tokens(vocab, 3, 14);
    let free = sched.free_blocks();
    if !sched.scores_continuations() {
        let error = sched.score_continuation(None, &sequence, 6, 1.0).expect_err("a decoder that declares no scoring pass refuses to score");
        assert!(error.contains("cannot score"), "the refusal names the gap: {error}");
        return;
    }
    let scored = sched.score_continuation(None, &sequence, 6, 1.0).expect("the decoder scores what it declares it can");
    assert_eq!(scored.len(), sequence.len() - 6, "one log-probability per scored token");
    assert!(scored.iter().all(|l| l.is_finite() && *l <= 1e-6), "log-probabilities of the full distribution: {scored:?}");
    assert_eq!(sched.free_blocks(), free, "a scoring pass releases what it took");
    let mut other = Scheduler::new((c.make)(), 4);
    assert_eq!(other.score_continuation(None, &sequence, 6, 1.0).unwrap(), scored, "scoring is deterministic across decoders built alike");
    // A decoder that declares the top list reports, for every scored token, the figure the plain pass gives it and its
    // most probable tokens (most likely first, the token's own figure among them bit for bit when it is); one that does
    // not declares it refuses by name of the gap.
    if sched.scores_top_log_probs() {
        let with_top = sched.score_continuation_top(None, &sequence, 6, 0.8, 5).expect("the decoder reports the top list it declares");
        let plain = sched.score_continuation(None, &sequence, 6, 0.8).unwrap();
        assert_eq!(with_top.len(), plain.len());
        for (i, (got, want)) in with_top.iter().zip(&plain).enumerate() {
            assert_eq!(got.log_prob.to_bits(), want.to_bits(), "position {i}: the figure of the plain pass");
            assert!(got.top.len() == 5 && got.top.windows(2).all(|w| w[0].1 >= w[1].1), "position {i}: five, most likely first: {:?}", got.top);
            if let Some(entry) = got.top.iter().find(|e| e.0 == sequence[6 + i]) {
                assert_eq!(entry.1.to_bits(), got.log_prob.to_bits(), "position {i}: the token's figure is its entry");
            }
        }
    } else {
        let error = sched.score_continuation_top(None, &sequence, 6, 1.0, 5).expect_err("a decoder that declares no top list refuses");
        assert!(error.contains("top log-probabilities"), "the refusal names the gap: {error}");
    }
    if let Some(load) = c.load_adapter {
        let adapter = load(sched.decoder_mut());
        let under = sched.score_continuation(Some(adapter), &sequence, 6, 1.0).expect("the decoder scores under a resident adapter");
        assert_eq!(under.len(), scored.len());
        assert_eq!(sched.free_blocks(), free);
    }
    // The arguments are checked: a start outside the sequence and a temperature that is not positive are refused.
    assert!(sched.score_continuation(None, &sequence, 0, 1.0).is_err() && sched.score_continuation(None, &sequence, sequence.len() + 1, 1.0).is_err());
    assert!(sched.score_continuation(None, &sequence, 6, 0.0).is_err());
}

pub fn batched_output_equals_single_request_output<D: PagedDecoder>(c: &Conformance<D>) {
    let mut sched = Scheduler::new((c.make)(), 4);
    let vocab = sched.decoder_mut().vocab();
    let prompts: Vec<Vec<u32>> = [5usize, 9, 17, 25].iter().enumerate().map(|(i, &n)| tokens(vocab, i + 1, n)).collect();
    let ids: Vec<u64> = prompts.iter().map(|p| sched.submit(request(p.clone(), 6))).collect();
    let together = sched.run();
    for (p, id) in prompts.iter().zip(ids) {
        assert_eq!(together[&id], alone(c, p, 6), "a batched request must decode exactly as it does alone (prompt of {} tokens)", p.len());
    }
}

/// The longest generation the cancellation property asks for: it must outlast two scheduler steps of a decoder that
/// produces a window of tokens per step, and fit [`MIN_SEQ_TOKENS`] with its prompt.
const CANCELLED_MAX_NEW: usize = 40;

pub fn a_cancelled_request_frees_its_state_and_spares_its_neighbours<D: PagedDecoder>(c: &Conformance<D>) {
    let mut sched = Scheduler::new((c.make)(), 4);
    let vocab = sched.decoder_mut().vocab();
    let (keep_a, doomed, keep_b) = (tokens(vocab, 21, 6), tokens(vocab, 22, 7), tokens(vocab, 23, 5));
    let a = sched.submit(request(keep_a.clone(), 10));
    let d = sched.submit(request(doomed, CANCELLED_MAX_NEW));
    let b = sched.submit(request(keep_b.clone(), 10));
    let mut finished = std::collections::HashMap::new();
    for _ in 0..2 {
        finished.extend(sched.step());
    }
    assert!(!finished.contains_key(&d), "the request to cancel is still decoding after two steps");
    let free = sched.free_blocks();
    let produced = sched.cancel(d).expect("a running request can be cancelled");
    assert!(produced.len() < CANCELLED_MAX_NEW, "a cancelled request hands back only what it produced ({} tokens)", produced.len());
    assert!(sched.free_blocks() > free, "a cancelled request's KV blocks return to the pool at once ({} free before, {} after)", free, sched.free_blocks());
    assert!(sched.cancel(d).is_none(), "a request is cancelled once");
    while sched.pending() {
        finished.extend(sched.step());
    }
    assert!(!finished.contains_key(&d), "a cancelled request never completes");
    assert_eq!(finished[&a], alone(c, &keep_a, 10), "a neighbour of a cancelled request decodes as it does alone");
    assert_eq!(finished[&b], alone(c, &keep_b, 10), "a neighbour of a cancelled request decodes as it does alone");
}

pub fn a_short_request_is_not_held_behind_a_long_decode<D: PagedDecoder>(c: &Conformance<D>) {
    held_behind_check(c, false);
    if c.load_adapter.is_some() {
        held_behind_check(c, true);
    }
}

/// With `adapters`, the long request runs under one adapter and the shorts
/// under the base and another adapter: a mixed batch must not wait either.
fn held_behind_check<D: PagedDecoder>(c: &Conformance<D>, adapters: bool) {
    let mut sched = Scheduler::new((c.make)(), 4);
    let vocab = sched.decoder_mut().vocab();
    let loaded: Vec<AdapterId> = match (adapters, c.load_adapter) {
        (true, Some(load)) => vec![load(sched.decoder_mut()), load(sched.decoder_mut())],
        _ => Vec::new(),
    };
    let submit = |sched: &mut Scheduler<D>, req: Request, which: usize| match loaded.get(which) {
        Some(&a) => sched.submit_for_adapter(req, a, SampleParams::greedy(), 0),
        None => sched.submit(req),
    };
    let long = submit(&mut sched, request(tokens(vocab, 1, 16), 24), 0);
    for _ in 0..3 {
        assert!(sched.step().is_empty(), "the long request must still be running");
    }
    // One short request per kind the long one is not: the base and the other adapter.
    let short_new = 3usize;
    let shorts: Vec<u64> = (0..2).map(|i| submit(&mut sched, request(tokens(vocab, 2 + i, 6), short_new), if i == 0 { usize::MAX } else { 1 })).collect();
    let mut left: Vec<u64> = shorts;
    let mut steps = 0;
    while !left.is_empty() {
        steps += 1;
        for (id, toks) in sched.step() {
            assert_ne!(id, long, "the long request finished before the short ones: it was not decoding alongside (adapters: {adapters})");
            assert_eq!(toks.len(), short_new);
            left.retain(|s| *s != id);
        }
        assert!(steps <= 2 * short_new + 8, "short requests waited {steps} steps behind the long decode (adapters: {adapters})");
    }
    assert!(sched.pending(), "the long request is still decoding when the short ones are done (adapters: {adapters})");
}

pub fn a_prefix_hit_prefills_only_the_suffix<D: PagedDecoder>(c: &Conformance<D>) {
    let mut sched = Scheduler::new((c.make)(), 4);
    let vocab = sched.decoder_mut().vocab();
    let first = tokens(vocab, 3, c.prefix_prompt_tokens);
    let mut second = first.clone();
    second.extend(tokens(vocab, 4, 8));
    let id = sched.submit(request(first.clone(), 4));
    let cold = complete_with_meta(&mut sched, id);
    assert_eq!(cold.1.cached_tokens, 0, "a prompt nothing was cached for reported cached tokens");
    let (hit_before, _, _) = sched.prefix_stats();
    let id = sched.submit(request(second.clone(), 4));
    let (warm, meta) = complete_with_meta(&mut sched, id);
    let gained = sched.prefix_stats().0 - hit_before;
    // What the request reports is what the cache counted: one number, whatever shape the cache has.
    assert_eq!(meta.cached_tokens as u64, gained, "the outcome's cached tokens disagree with the cache's hit count");
    if c.prefix_reuse {
        assert!(gained as usize >= first.len() / 2, "a prompt extending a served one reused only {gained} of {} cached tokens", first.len());
        assert!(gained as usize <= first.len(), "reuse cannot exceed the cached prompt ({gained} tokens)");
    } else {
        assert_eq!(gained, 0, "a decoder declaring no prefix reuse reported hits");
    }
    assert_eq!(warm, alone(c, &second, 4), "output after a prefix hit must equal a cold prefill's");
}

pub fn security_domains_never_share_kv<D: PagedDecoder>(c: &Conformance<D>) {
    let mut sched = Scheduler::new((c.make)(), 4);
    let vocab = sched.decoder_mut().vocab();
    let prompt = tokens(vocab, 11, c.prefix_prompt_tokens);
    let ask = |sched: &mut Scheduler<D>, scope: &str| {
        let domain = sched.domain_of(scope);
        let id = sched.submit_with(Submission { domain, ..Submission::new(request(prompt.clone(), 4)) });
        complete_with_meta(sched, id)
    };
    let (alice, meta) = ask(&mut sched, "alice");
    assert_eq!(meta.cached_tokens, 0, "the first request had nothing to adopt");
    let before = sched.prefix_stats().0;
    let (bob, meta) = ask(&mut sched, "bob");
    assert_eq!(sched.prefix_stats().0, before, "a request adopted K/V another security domain computed");
    assert_eq!(meta.cached_tokens, 0, "a request reported cached tokens another security domain filed");
    let (anonymous, meta) = ask(&mut sched, "");
    assert_eq!(sched.prefix_stats().0, before, "the shared domain adopted K/V a named caller computed");
    assert_eq!(meta.cached_tokens, 0);
    assert!(alice == bob && bob == anonymous, "isolation changed what a prompt answers");
    if c.prefix_reuse {
        let (again, meta) = ask(&mut sched, "alice");
        assert!(meta.cached_tokens > 0, "a domain's repeated prompt found none of its own cached K/V");
        assert_eq!(again, bob, "a domain's own hit changed its answer");
    }
}

pub fn adapters_never_share_kv_with_the_base<D: PagedDecoder>(c: &Conformance<D>) {
    let load = c.load_adapter.expect("an adapter loader");
    let mut sched = Scheduler::new((c.make)(), 4);
    let adapter = load(sched.decoder_mut());
    let other = load(sched.decoder_mut());
    let vocab = sched.decoder_mut().vocab();
    let prompt = tokens(vocab, 5, c.prefix_prompt_tokens);
    let mut extended = prompt.clone();
    extended.extend(tokens(vocab, 6, 8));
    let hits = |sched: &Scheduler<D>| sched.prefix_stats().0;
    let base = sched.submit(request(prompt.clone(), 4));
    let base_out = complete(&mut sched, base);
    let before = hits(&sched);
    let id = sched.submit_for_adapter(request(extended.clone(), 4), adapter, SampleParams::greedy(), 0);
    complete(&mut sched, id);
    assert_eq!(hits(&sched), before, "an adapter request adopted K/V the base computed");
    let id = sched.submit_for_adapter(request(extended.clone(), 4), other, SampleParams::greedy(), 0);
    complete(&mut sched, id);
    assert_eq!(hits(&sched), before, "an adapter request adopted K/V another adapter computed");
    let id = sched.submit(request(extended, 4));
    complete(&mut sched, id);
    if c.prefix_reuse {
        assert!(hits(&sched) > before, "the base lost its own cached prefix to the adapters' requests");
    }
    let again = sched.submit(request(prompt, 4));
    assert_eq!(complete(&mut sched, again), base_out, "the base's answer changed after adapter requests ran");
}

/// Proposes the plain-greedy continuation of the prompt it recognises for its
/// first `right` tokens, then deliberately wrong ones (the token after the
/// true one), so a verify sees full accepts, partial accepts and rejects.
struct ScriptedDrafter {
    /// `(prompt, plain greedy output, right)` per sequence.
    scripts: Vec<(Vec<u32>, Vec<u32>, usize)>,
    vocab: u32,
}

impl Drafter for ScriptedDrafter {
    fn draft(&mut self, queries: &[DraftQuery], ks: &[usize]) -> Vec<Vec<u32>> {
        queries
            .iter()
            .zip(ks)
            .map(|(q, &k)| {
                let Some((prompt, plain, right)) = self.scripts.iter().find(|(p, plain, _)| q.context.starts_with(p) && plain.starts_with(&q.context[p.len()..])) else {
                    return Vec::new();
                };
                let generated = q.context.len() - prompt.len();
                plain.iter().skip(generated).take(k).enumerate().map(|(i, &t)| if i < *right { t } else { (t + 1) % self.vocab }).collect()
            })
            .collect()
    }
}

/// Speculation never changes what greedy decoding emits. Repetitive prompts
/// run together under three drafters (all right, one right then wrong, all
/// wrong); every output must equal the plain greedy output of the same
/// request alone, and the run must really have accepted and rejected proposals.
pub fn speculation_equals_plain_greedy<D: PagedDecoder>(c: &Conformance<D>) {
    let mut sched = Scheduler::new((c.make)(), 4);
    if sched.decoder_mut().spec_max_draft() == 0 {
        return;
    }
    let vocab = sched.decoder_mut().vocab();
    // The scheduler speculates only up to the decoder's crossover batch size.
    let seqs = sched.decoder_mut().spec_max_batch().clamp(1, 4);
    let rights = [usize::MAX, 1, 0, usize::MAX];
    let max_new = 14;
    let scripts: Vec<(Vec<u32>, Vec<u32>, usize)> = (0..seqs)
        .map(|i| {
            let period = tokens(vocab, i + 11, 3 + i);
            let prompt: Vec<u32> = period.iter().cycle().take(10 + 4 * i).copied().collect();
            let plain = plain_greedy(c, &prompt, max_new);
            (prompt, plain, rights[i])
        })
        .collect();
    sched.set_drafter(Box::new(ScriptedDrafter { scripts: scripts.clone(), vocab: vocab as u32 }));
    let ids: Vec<u64> = scripts.iter().map(|(p, _, _)| sched.submit(request(p.clone(), max_new))).collect();
    let done = sched.run();
    for ((prompt, plain, right), id) in scripts.iter().zip(ids) {
        assert_eq!(done[&id], *plain, "speculative output differs from plain greedy (prompt of {} tokens, drafter right for {right} tokens)", prompt.len());
    }
    let stats = sched.spec_stats();
    assert!(stats.verify_steps > 0 && stats.proposed > 0, "the decoder declares speculation but no step verified a proposal: {stats:?}");
    assert!(stats.accepted > 0, "no proposal was ever accepted, so accept handling was not exercised: {stats:?}");
    if seqs > 1 {
        assert!(stats.accepted < stats.proposed, "no proposal was ever rejected, so rollback was not exercised: {stats:?}");
    }
}

/// One decode step read back as a whole logits row and as a candidate list, on two identical decoders (a step
/// advances a sequence, so it cannot be run twice on one): every candidate's logit is the row's at its token, and no
/// token outside the list outranks the list's last entry. A decoder that speculates is held to the same for a verify
/// step, row by row. A decoder without row readback passes trivially; `make check/serve-conformance` requires every
/// serving engine to implement it.
pub fn full_rows_rank_what_the_candidate_list_ranks<D: PagedDecoder>(c: &Conformance<D>) {
    let (mut by_list, mut by_row) = ((c.make)(), (c.make)());
    if !by_row.full_row_readback() {
        return;
    }
    let vocab = by_row.vocab();
    let prompt = tokens(vocab, 3, 9);
    let next = tokens(vocab, 4, 1)[0];
    let (mut list_table, mut row_table) = (crate::paged::BlockTable::new(), crate::paged::BlockTable::new());
    by_list.prefill(&mut list_table, &prompt);
    by_row.prefill(&mut row_table, &prompt);
    let k = by_list.topk_capacity().clamp(1, 8);
    let candidates = by_list.forward_batched_topk(&mut [&mut list_table], &[next], k).remove(0);
    let row = by_row.forward_batched_logit_rows(&mut [&mut row_table], &[next]).remove(0);
    assert_row_ranks_list(&row, &candidates, vocab);
    by_list.release_table(&mut list_table);
    by_row.release_table(&mut row_table);

    if by_row.spec_max_draft() == 0 {
        return;
    }
    // A verify step over the next input and two proposals: three rows, each read back both ways.
    let rows = vec![vec![next, tokens(vocab, 5, 1)[0], tokens(vocab, 6, 1)[0]]];
    let (mut list_table, mut row_table) = (crate::paged::BlockTable::new(), crate::paged::BlockTable::new());
    by_list.prefill(&mut list_table, &prompt);
    by_row.prefill(&mut row_table, &prompt);
    let listed = by_list.forward_batched_verify(&mut [&mut list_table], &rows, k).remove(0);
    let whole = by_row.forward_batched_verify_logit_rows(&mut [&mut row_table], &rows).remove(0);
    assert_eq!(whole.len(), rows[0].len(), "a verify step answers one row per input");
    for (row, candidates) in whole.iter().zip(&listed) {
        assert_row_ranks_list(row, candidates, vocab);
    }
}

/// Two batched decode steps (a plain draw, a row read back, a nucleus with a floor and a `top_k`; then two cut draws that
/// ask for their support beside a row read back) read back as whole rows and answered as keyed steps, on two identical
/// decoders: every keyed row is the token [`super::draw_row`] draws from the row and its log-probability, wherever the
/// decoder draws it, a row that asked for its support is answered with the survivors the host reference keeps
/// ([`super::draw_row_supported`]), and the row whose draw is `None` comes back as the row. A decoder without row
/// readback passes trivially.
pub fn keyed_draws_are_the_rows_draws<D: PagedDecoder>(c: &Conformance<D>) {
    keyed_draws(c);
}

/// A decoder that reads its rows back and has the candidate extraction answers a whole-row keyed draw that asks for its top
/// list ([`RowDraw::top`]) with it ([`Drawn::Traced`]), equal to the row's own top, so a trace served from its decode steps needs
/// no scoring pass. The engines the trace is served from must pass it ([`keyed_draws_are_the_rows_draws`] lets a decoder
/// without the extraction answer the token alone, and the scheduler then scores its list).
pub fn keyed_draws_answer_the_top_list_they_are_asked_for<D: PagedDecoder>(c: &Conformance<D>) {
    assert!(keyed_draws(c), "the decoder answered no top list for a whole-row keyed draw that asked for one");
}

/// [`keyed_draws_are_the_rows_draws`]'s checks; whether a row that asked for its top list was answered with it.
fn keyed_draws<D: PagedDecoder>(c: &Conformance<D>) -> bool {
    use super::{draw_key, RowDraw};
    let whole = [Some(RowDraw { temp: 1.0, min_p: 0.0, top_p: 1.0, top_k: 0, top: 4, support: 0, key: draw_key(1, 9, 0) }), None, Some(RowDraw { temp: 0.7, min_p: 0.05, top_p: 0.9, top_k: 0, top: 0, support: 0, key: draw_key(2, 9, 0) }), Some(RowDraw { temp: 1.0, min_p: 0.0, top_p: 1.0, top_k: 5, top: 0, support: 0, key: draw_key(3, 9, 0) })];
    // Two cut draws that report their support (a `top_k` with a nucleus and its top list, a nucleus with a floor) beside
    // a row read back.
    let supported = [
        Some(RowDraw { temp: 0.9, min_p: 0.0, top_p: 0.8, top_k: 6, top: 2, support: 6, key: draw_key(4, 9, 0) }),
        None,
        Some(RowDraw { temp: 0.8, min_p: 0.01, top_p: 0.5, top_k: 0, top: 0, support: 128, key: draw_key(5, 9, 0) }),
    ];
    let answered_a_list = keyed_step(c, &whole);
    keyed_step(c, &supported);
    answered_a_list
}

/// One keyed step of `draws` (at most four rows) checked against the rows the same step reads back; whether a row that
/// asked for its top list was answered with it.
fn keyed_step<D: PagedDecoder>(c: &Conformance<D>, draws: &[Option<super::RowDraw>]) -> bool {
    use super::{draw_row, draw_row_supported, Drawn};
    let mut answered_a_list = false;
    let (mut by_row, mut by_draw) = ((c.make)(), (c.make)());
    if !by_row.full_row_readback() {
        return false;
    }
    let vocab = by_row.vocab();
    let prompts: Vec<Vec<u32>> = (0..draws.len()).map(|s| tokens(vocab, 3 + s, 9)).collect();
    let next: Vec<u32> = (0..draws.len()).map(|s| tokens(vocab, 7 + s, 1)[0]).collect();
    let mut row_tables: Vec<crate::paged::BlockTable> = prompts.iter().map(|_| crate::paged::BlockTable::new()).collect();
    let mut draw_tables: Vec<crate::paged::BlockTable> = prompts.iter().map(|_| crate::paged::BlockTable::new()).collect();
    for (p, (a, b)) in prompts.iter().zip(row_tables.iter_mut().zip(draw_tables.iter_mut())) {
        by_row.prefill(a, p);
        by_draw.prefill(b, p);
    }
    let rows = by_row.forward_batched_logit_rows(&mut row_tables.iter_mut().collect::<Vec<_>>(), &next);
    let drawn = by_draw.forward_batched_drawn(&mut draw_tables.iter_mut().collect::<Vec<_>>(), &next, draws);
    assert_eq!(drawn.len(), draws.len(), "a keyed step answers every row");
    for (i, (d, got)) in draws.iter().zip(&drawn).enumerate() {
        match (d, got) {
            (Some(d), Drawn::Token(t, lp, whole) | Drawn::Traced(t, lp, whole, _)) if !d.reports_support(vocab) => {
                let (want, want_lp) = draw_row(&rows[i], *d);
                assert_eq!(*t, want, "row {i}: the keyed draw is not the row's draw");
                assert!((lp - want_lp).abs() <= 1e-3 * want_lp.abs().max(1.0), "row {i}: logprob {lp} against the row's {want_lp}");
                // The figure a policy trace carries of a draw that cut the row: its token's log-softmax at the temperature.
                let want_whole = crate::logprobs::row_logprob_at(&rows[i], want as usize, d.temp);
                assert!((whole - want_whole).abs() <= 1e-3 * want_whole.abs().max(1.0), "row {i}: whole-row logprob {whole} against the row's {want_whole}");
                // A row that asked for its top list and draws over the whole row is answered with it where the decoder can
                // (a decoder without the candidate extraction answers the token alone): the row's own top, the drawn
                // token's figure its entry, bit for bit.
                if let Drawn::Traced(_, _, _, list) = got {
                    answered_a_list = true;
                    assert!(d.carries_top_list(vocab), "row {i}: a list for a draw that does not carry one");
                    let want_list = crate::logprobs::row_top_logprobs_at(&rows[i], d.top, d.temp);
                    assert_eq!(list.iter().map(|e| e.0).collect::<Vec<_>>(), want_list.iter().map(|e| e.0).collect::<Vec<_>>(), "row {i}: the top ids");
                    for (got, want) in list.iter().zip(&want_list) {
                        assert!((got.1 - want.1).abs() <= 1e-3 * want.1.abs().max(1.0), "row {i}: {got:?} against {want:?}");
                    }
                    if let Some(entry) = list.iter().find(|e| e.0 == *t) {
                        assert_eq!(entry.1.to_bits(), whole.to_bits(), "row {i}: the drawn token's figure is its entry");
                    }
                }
            }
            // A cut draw that asked for its support is answered with it: the survivors the host reference keeps of the
            // same row (or the same overflow), the token among them, both figures the row's.
            (Some(d), Drawn::Supported(got)) => {
                assert!(d.reports_support(vocab), "row {i}: a support for a draw that does not report one");
                let Drawn::Supported(want) = draw_row_supported(&rows[i], *d) else { unreachable!("the host reference answers a support") };
                assert_eq!((got.token, &got.support), (want.token, &want.support), "row {i}: the support is not the row's");
                assert!((got.sampler - want.sampler).abs() <= 1e-3 * want.sampler.abs().max(1.0), "row {i}: sampler logprob {} against the row's {}", got.sampler, want.sampler);
                assert!((got.whole - want.whole).abs() <= 1e-3 * want.whole.abs().max(1.0), "row {i}: whole-row logprob {} against the row's {}", got.whole, want.whole);
                assert_eq!(got.top.as_ref().map(|t| t.iter().map(|e| e.0).collect::<Vec<_>>()), want.top.as_ref().map(|t| t.iter().map(|e| e.0).collect::<Vec<_>>()), "row {i}: the top ids");
            }
            (Some(d), _) if d.reports_support(vocab) => panic!("row {i}: a cut draw that asked for its support was answered without it: {got:?}"),
            (None, Drawn::Row(row)) => assert_eq!(row, &rows[i], "row {i}: the row handed back is not the step's row"),
            other => panic!("row {i}: {other:?} for draw {d:?}"),
        }
    }
    for t in &mut row_tables {
        by_row.release_table(t);
    }
    for t in &mut draw_tables {
        by_draw.release_table(t);
    }
    answered_a_list
}

/// `row` holds every candidate's logit at its token and no token outside `candidates` outranks the last of them.
fn assert_row_ranks_list(row: &[f32], candidates: &[(u32, f32)], vocab: usize) {
    assert_eq!(row.len(), vocab, "a logits row must hold one logit per vocabulary token");
    let close = |a: f32, b: f32| (a - b).abs() <= 1e-3 * (1.0 + a.abs().max(b.abs()));
    for &(token, logit) in candidates {
        assert!(close(row[token as usize], logit), "candidate {token} has logit {logit} but the row holds {}", row[token as usize]);
    }
    let floor = candidates.last().expect("a step offers at least one candidate").1;
    let listed: Vec<u32> = candidates.iter().map(|c| c.0).collect();
    let best_outside = row.iter().enumerate().filter(|(t, _)| !listed.contains(&(*t as u32))).map(|(_, &l)| l).fold(f32::NEG_INFINITY, f32::max);
    assert!(best_outside <= floor + 1e-3 * (1.0 + floor.abs()), "a token outside the candidate list holds logit {best_outside}, above the list's last {floor}");
}

/// Greedy output of one request alone with speculation off.
fn plain_greedy<D: PagedDecoder>(c: &Conformance<D>, prompt: &[u32], max_new: usize) -> Vec<u32> {
    let mut sched = Scheduler::new((c.make)(), 4);
    sched.set_speculation(SpecPolicy { enabled: false, ..SpecPolicy::default() });
    let id = sched.submit(request(prompt.to_vec(), max_new));
    complete(&mut sched, id)
}

/// Rows for the embedded properties: `n` rows of `width`, deterministic per
/// `seed`, large enough to move any decoder's output.
fn rows(width: usize, n: usize, seed: usize) -> Vec<f32> {
    (0..n * width).map(|i| (((i * 37 + seed * 101 + (i / width) * 13) % 29) as f32 / 29.0 - 0.5) * 6.0).collect()
}

/// Greedy output of one embedded request alone on a fresh decoder.
fn alone_embedded<D: PagedDecoder>(c: &Conformance<D>, prompt: &[u32], e: &PromptEmbeds, max_new: usize) -> Vec<u32> {
    let mut sched = Scheduler::new((c.make)(), 4);
    let id = sched.submit_embedded(request(prompt.to_vec(), max_new), e.clone(), SampleParams::greedy(), 0);
    complete(&mut sched, id)
}

pub fn embedded_prompts_batch_and_never_share_a_prefix<D: PagedDecoder>(c: &Conformance<D>) {
    let mut sched = Scheduler::new((c.make)(), 4);
    let vocab = sched.decoder_mut().vocab();
    let Some(width) = sched.decoder_mut().embed_width() else {
        // Tokens only: an embedded request is refused cleanly and a plain one still runs.
        let e = PromptEmbeds::run(4, 1, rows(4, 3, 1)).expect("rows");
        let refused = sched.submit_embedded(request(tokens(vocab, 1, 12), 3), e, SampleParams::greedy(), 0);
        let plain = sched.submit(request(tokens(vocab, 2, 8), 3));
        let report = sched.step_report();
        assert!(matches!(report.rejected.as_slice(), [(id, RejectReason::InvalidEmbeds { .. })] if *id == refused), "a decoder without rows must refuse an embedded request: {:?}", report.rejected);
        let mut done: std::collections::HashMap<u64, Vec<u32>> = report.completed.into_iter().collect();
        done.extend(sched.run());
        assert_eq!(done[&plain].len(), 3, "the token-only request must be unaffected by the refusal");
        return;
    };
    let len = c.prefix_prompt_tokens.max(24);
    let prompt = tokens(vocab, 7, len);
    // Rows early in the prompt (inside any prefix a decoder may cache) and rows ending at its last position: a model
    // whose greedy output is decided by its last tokens (a recurrent one forgets the early rows) is moved by the latter.
    let positions: Vec<u32> = (4..16u32).chain((len as u32 - 12).max(16)..len as u32).collect();
    let run = |seed: usize| PromptEmbeds::new(width, positions.clone(), rows(width, positions.len(), seed)).expect("rows");
    let (ea, eb) = (run(1), run(2));
    let (out_a, out_b) = (alone_embedded(c, &prompt, &ea, 6), alone_embedded(c, &prompt, &eb, 6));
    let out_tokens = alone(c, &prompt, 6);
    assert!(out_a != out_b && out_a != out_tokens, "the rows must decide the output (decoder ignores them?): {out_a:?} {out_b:?} {out_tokens:?}");

    // Batched together, each decodes as it does alone.
    let mut batch = Scheduler::new((c.make)(), 4);
    let ids = [ea.clone(), eb.clone()].map(|e| batch.submit_embedded(request(prompt.clone(), 6), e, SampleParams::greedy(), 0));
    let done = batch.run();
    assert_eq!(done[&ids[0]], out_a, "a batched embedded request must decode exactly as it does alone");
    assert_eq!(done[&ids[1]], out_b, "a batched embedded request must decode exactly as it does alone");

    // One scheduler, one after another: the cache of the first never answers the second.
    let mut seq = Scheduler::new((c.make)(), 4);
    let first = seq.submit_embedded(request(prompt.clone(), 6), ea.clone(), SampleParams::greedy(), 0);
    assert_eq!(complete(&mut seq, first), out_a);
    let second = seq.submit_embedded(request(prompt.clone(), 6), eb.clone(), SampleParams::greedy(), 0);
    assert_eq!(complete(&mut seq, second), out_b, "a prompt with the same tokens and different rows adopted another prompt's cached K/V");
    let plain = seq.submit(request(prompt.clone(), 6));
    assert_eq!(complete(&mut seq, plain), out_tokens, "a token-only prompt adopted K/V computed from embedding rows");
    let again = seq.submit_embedded(request(prompt, 6), ea, SampleParams::greedy(), 0);
    assert_eq!(complete(&mut seq, again), out_a, "the same rows must still decode the same after other prompts ran");
}

/// An adapter serves a prompt carrying embedding rows (a vision request) as it serves a token prompt: its deltas
/// apply to whatever rows enter the decoder, so the answer differs from the base's on the same rows, is the same
/// alone and batched with the base, and neither the base nor another adapter adopts its cached K/V (or the reverse).
pub fn adapters_serve_embedded_prompts_apart_from_the_base<D: PagedDecoder>(c: &Conformance<D>) {
    let load = c.load_adapter.expect("an adapter loader");
    let mut sched = Scheduler::new((c.make)(), 4);
    let Some(width) = sched.decoder_mut().embed_width() else { return };
    let adapter = load(sched.decoder_mut());
    let other = load(sched.decoder_mut());
    let vocab = sched.decoder_mut().vocab();
    let len = c.prefix_prompt_tokens.max(24);
    let prompt = tokens(vocab, 8, len);
    let positions: Vec<u32> = (4..16u32).chain((len as u32 - 12).max(16)..len as u32).collect();
    let e = PromptEmbeds::new(width, positions.clone(), rows(width, positions.len(), 3)).expect("rows");
    let hits = |sched: &Scheduler<D>| sched.prefix_stats().0;
    let embedded = |sched: &mut Scheduler<D>, adapter: Option<AdapterId>| {
        let id = sched.submit_embedded_for(request(prompt.clone(), 6), e.clone(), adapter, SampleParams::greedy(), 0);
        complete_with_meta(sched, id)
    };

    let (base_out, base_meta) = embedded(&mut sched, None);
    assert_eq!(base_meta.cached_tokens, 0, "the first request had nothing to adopt");
    let before = hits(&sched);
    let (adapter_out, adapter_meta) = embedded(&mut sched, Some(adapter));
    assert_eq!(hits(&sched), before, "an adapter request adopted K/V the base computed from the same rows");
    assert_eq!(adapter_meta.cached_tokens, 0, "an adapter request reported cached tokens the base filed");
    assert_ne!(adapter_out, base_out, "the adapter did not change the answer on embedding rows (its deltas ignored?)");
    embedded(&mut sched, Some(other));
    assert_eq!(hits(&sched), before, "an adapter request adopted K/V another adapter computed");
    if c.prefix_reuse {
        let (again, meta) = embedded(&mut sched, Some(adapter));
        assert_eq!(again, adapter_out, "an adapter's repeated embedded prompt changed its answer");
        assert!(meta.cached_tokens > 0, "an adapter's repeated embedded prompt found none of its own cached K/V");
    }
    let (base_again, _) = embedded(&mut sched, None);
    assert_eq!(base_again, base_out, "the base's answer changed after adapter requests ran");

    // Batched with the base, each decodes as it does alone (the adapter's alone-answer is taken on this scheduler).
    let mut batch = Scheduler::new((c.make)(), 4);
    let a = load(batch.decoder_mut());
    let solo = batch.submit_embedded_for(request(prompt.clone(), 6), e.clone(), Some(a), SampleParams::greedy(), 0);
    let solo_out = complete(&mut batch, solo);
    let ids = [None, Some(a)].map(|ad| batch.submit_embedded_for(request(prompt.clone(), 6), e.clone(), ad, SampleParams::greedy(), 0));
    let done = batch.run();
    assert_eq!(done[&ids[0]], base_out, "a base embedded request batched with an adapter's differs from alone");
    assert_eq!(done[&ids[1]], solo_out, "an adapter's embedded request batched with the base differs from alone");
}
