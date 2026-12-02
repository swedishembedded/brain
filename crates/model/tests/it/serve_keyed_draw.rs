// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements exact, reproducible sampled decoding at
// serving batch sizes for its clients. If your team needs expertise in
// sampling a served language model without one host core bounding it then you
// can procure our services by sending an email to info@swedishembedded.com.

//! The keyed whole-row draw (`model::serve::draw_row`) and the scheduler's use of it: the draw follows the
//! distribution the row sampler defines for temperature, min-p, top-p and top-k, reports that distribution's
//! log-probability, and a seed draws the same tokens whatever else shares the batch; a request the keyed draw does
//! not cover (a logit processor) is still sampled from its own row on the host.

use model::paged::{BlockAllocator, BlockTable};
use model::serve::{draw_key, draw_row, Drawn, PagedDecoder, Request, RowDraw, SampleParams, Scheduler};

/// The distribution the row sampler defines for a temperature-and-min-p request: the softmax of `logit / temp`
/// over the tokens of positive weight whose weight relative to the best is at least `min_p`.
fn exact(row: &[f32], temp: f32, min_p: f32) -> Vec<f64> {
    exact_truncated(row, temp, min_p, 1.0, 0)
}

/// The distribution `sample_logits_row` defines, written out from its contract: rank the row best first (equal
/// logits lowest id first, NaN never), keep the best `top_k` (all when 0), take the softmax weights of `logit / temp`,
/// cut the nucleus at the first rank whose cumulative weight reaches `top_p` of the normaliser (the whole row's
/// without `top_k`, the kept list's with it), then keep the ranks whose weight is at least `min_p` of the best.
fn exact_truncated(row: &[f32], temp: f32, min_p: f32, top_p: f32, top_k: usize) -> Vec<f64> {
    let mut order: Vec<usize> = (0..row.len()).filter(|&i| !row[i].is_nan()).collect();
    order.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap().then(a.cmp(&b)));
    let best = row[order[0]] as f64;
    let weight = |i: usize| ((row[i] as f64 - best) / temp as f64).exp();
    let whole: f64 = if top_k > 0 { order.iter().take(top_k).map(|&i| weight(i)).sum() } else { order.iter().map(|&i| weight(i)).sum() };
    let kept: Vec<usize> = if top_k > 0 { order[..top_k.min(order.len())].to_vec() } else { order.clone() };
    let mut cut = kept.len();
    if top_p > 0.0 && top_p < 1.0 {
        let mut acc = 0.0;
        for (r, &i) in kept.iter().enumerate() {
            acc += weight(i);
            if acc / whole >= top_p as f64 {
                cut = r + 1;
                break;
            }
        }
    }
    let survivors: Vec<usize> = kept[..cut].iter().copied().filter(|&i| weight(i) > 0.0 && weight(i) >= min_p as f64).collect();
    let z: f64 = survivors.iter().map(|&i| weight(i)).sum();
    let mut p = vec![0.0; row.len()];
    for i in survivors {
        p[i] = weight(i) / z;
    }
    p
}

/// Pearson's statistic of `counts` against `probs` over `n` draws, and whether any draw fell outside the support.
fn chi_square(counts: &[u64], probs: &[f64], n: u64) -> (f64, bool) {
    let mut stat = 0.0;
    let mut outside = false;
    for (&c, &p) in counts.iter().zip(probs) {
        if p == 0.0 {
            outside |= c > 0;
            continue;
        }
        let e = p * n as f64;
        stat += (c as f64 - e).powi(2) / e;
    }
    (stat, outside)
}

/// A row with ties, a NaN, a `-inf` and a long low tail, at two temperatures and with and without min-p: the
/// keyed draw lands on each token as often as the exact distribution says (Pearson's test at a one-in-a-million
/// false-alarm level for 11 degrees of freedom), never outside the survivors, and reports each token's exact
/// log-probability.
#[brain_testutil::test]
fn the_keyed_draw_follows_the_row_samplers_distribution_and_reports_its_logprob() {
    let row = [2.0f32, 1.5, 1.5, 0.3, -1.0, f32::NAN, f32::NEG_INFINITY, -3.0, 0.0, 1.9, -0.5, 0.7, -2.0];
    let n = 60_000u64;
    let seed = 0x1234_5678_9abc_def0; // seed: fixed fixture so a statistical failure reproduces on the same draws
    for (temp, min_p) in [(1.0f32, 0.0f32), (0.6, 0.0), (1.4, 0.15), (1.0, 0.5)] {
        let probs = exact(&row, temp, min_p);
        let mut counts = vec![0u64; row.len()];
        for pos in 0..n {
            let (t, lp) = draw_row(&row, RowDraw { temp, min_p, top_p: 1.0, top_k: 0, top: 0, support: 0, key: draw_key(seed, pos, 0) });
            counts[t as usize] += 1;
            assert!((lp as f64 - probs[t as usize].ln()).abs() < 1e-4, "temp {temp} min_p {min_p}: token {t} logprob {lp} vs {}", probs[t as usize].ln());
        }
        let (stat, outside) = chi_square(&counts, &probs, n);
        assert!(!outside, "temp {temp} min_p {min_p}: a draw left the survivors: {counts:?}");
        let dof = probs.iter().filter(|&&p| p > 0.0).count() - 1;
        // The chi-square quantile at 1 - 1e-6 is below 3 * dof + 30 for every dof this test reaches.
        assert!(stat < (3 * dof + 30) as f64, "temp {temp} min_p {min_p}: chi-square {stat:.1} over {dof} dof, counts {counts:?} vs {probs:?}");
    }
}

/// A nucleus, a `top_k` and both together, with and without min-p, over a row whose ties straddle the cuts: the
/// keyed draw follows the row sampler's truncated distribution and reports its log-probability.
#[brain_testutil::test]
fn the_keyed_draw_follows_the_truncated_distributions() {
    let row = [2.0f32, 1.5, 1.5, 0.3, -1.0, f32::NAN, f32::NEG_INFINITY, -3.0, 0.0, 1.9, -0.5, 0.7, -2.0, 1.5, 0.3];
    let n = 60_000u64;
    let seed = 0x0bad_5eed_1234_0001; // seed: fixed fixture so a statistical failure reproduces on the same draws
    for (temp, min_p, top_p, top_k) in [(1.0f32, 0.0f32, 0.8f32, 0usize), (0.7, 0.0, 0.5, 0), (1.3, 0.05, 0.9, 0), (1.0, 0.0, 1.0, 3), (1.0, 0.0, 1.0, 5), (1.2, 0.0, 0.7, 6), (1.0, 0.2, 0.95, 8)] {
        let probs = exact_truncated(&row, temp, min_p, top_p, top_k);
        let mut counts = vec![0u64; row.len()];
        for pos in 0..n {
            let (t, lp) = draw_row(&row, RowDraw { temp, min_p, top_p, top_k, top: 0, support: 0, key: draw_key(seed, pos, 0) });
            counts[t as usize] += 1;
            assert!((lp as f64 - probs[t as usize].ln()).abs() < 1e-4, "{temp} {min_p} {top_p} {top_k}: token {t} logprob {lp} vs {}", probs[t as usize].ln());
        }
        let (stat, outside) = chi_square(&counts, &probs, n);
        assert!(!outside, "{temp} {min_p} {top_p} {top_k}: a draw left the survivors: {counts:?} {probs:?}");
        let dof = probs.iter().filter(|&&p| p > 0.0).count().max(2) - 1;
        assert!(stat < (3 * dof + 30) as f64, "{temp} {min_p} {top_p} {top_k}: chi-square {stat:.1} over {dof} dof, counts {counts:?} vs {probs:?}");
    }
}

/// Which requests the keyed draw covers: real sampling with no logit processor.
#[brain_testutil::test]
fn the_keyed_draw_covers_every_sampled_request_without_a_processor() {
    let t = SampleParams { temp: 1.0, ..SampleParams::greedy() };
    assert!(t.row_drawable());
    assert!(SampleParams { min_p: 0.05, ..t }.row_drawable());
    assert!(SampleParams { top_k: 40, ..t }.row_drawable());
    assert!(SampleParams { top_p: 0.9, ..t }.row_drawable());
    assert!(!SampleParams::greedy().row_drawable());
    assert!(!SampleParams { presence_penalty: 0.5, ..t }.row_drawable());
}

const VOCAB: usize = 48;

/// A decoder whose logits row depends only on the token fed in, so a sequence's rows are the same in any batch.
/// `on_device` answers keyed rows itself (as a device would), counting the rows it drew and returned.
struct Echo {
    alloc: BlockAllocator,
    on_device: bool,
    drawn: usize,
    returned: usize,
    /// The keyed window this decoder offers (`1`: none).
    window: usize,
    /// Windows of more than one step it ran.
    windows: usize,
}

fn row_for(input: u32) -> Vec<f32> {
    (0..VOCAB).map(|t| ((t as u32 * 7 + input * 13) % 17) as f32 * 0.25).collect()
}

impl PagedDecoder for Echo {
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
        VOCAB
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
        vec![*prompt.last().unwrap() as f32]
    }
    fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        row_for(hidden[0] as u32)
    }
    fn forward_batched_greedy(&mut self, _: &mut [&mut BlockTable], _: &[u32]) -> Vec<u32> {
        unreachable!("every request samples")
    }
    fn forward_batched_greedy_window(&mut self, _: &mut [&mut BlockTable], _: &[u32], _: usize) -> Vec<Vec<u32>> {
        unreachable!("every request samples")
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
    fn drawn_window_capacity(&self) -> usize {
        self.window
    }
    fn forward_batched_drawn_window(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32], draws: &[Vec<RowDraw>], k: usize) -> Vec<Vec<(u32, f32)>> {
        assert!(k > 1 && k <= self.window, "a window of {k} on a decoder of {}", self.window);
        self.windows += 1;
        let mut out = vec![Vec::with_capacity(k); inputs.len()];
        let mut cur = inputs.to_vec();
        for step in 0..k {
            for ((i, t), row_draws) in tables.iter_mut().enumerate().zip(draws) {
                t.append(&mut self.alloc).unwrap();
                let (tok, lp) = draw_row(&row_for(cur[i]), row_draws[step]);
                out[i].push((tok, lp));
                cur[i] = tok;
            }
        }
        out
    }
    fn forward_batched_topk(&mut self, _: &mut [&mut BlockTable], _: &[u32], _: usize) -> Vec<Vec<(u32, f32)>> {
        unreachable!("every request here needs the whole row")
    }
    fn topk_capacity(&self) -> usize {
        8
    }
    fn full_row_readback(&self) -> bool {
        true
    }
    fn forward_batched_logit_rows(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32]) -> Vec<Vec<f32>> {
        for t in tables.iter_mut() {
            t.append(&mut self.alloc).unwrap();
        }
        inputs.iter().map(|&i| row_for(i)).collect()
    }
    fn forward_batched_drawn(&mut self, tables: &mut [&mut BlockTable], inputs: &[u32], draws: &[Option<RowDraw>]) -> Vec<Drawn> {
        if !self.on_device {
            let rows = self.forward_batched_logit_rows(tables, inputs);
            return model::serve::draw_rows_host(rows, draws);
        }
        for t in tables.iter_mut() {
            t.append(&mut self.alloc).unwrap();
        }
        inputs
            .iter()
            .zip(draws)
            .map(|(&i, d)| match d {
                Some(d) if d.reports_support(VOCAB) => {
                    self.drawn += 1;
                    model::serve::draw_row_supported(&row_for(i), *d)
                }
                Some(d) => {
                    self.drawn += 1;
                    let (t, lp, whole) = model::serve::draw_row_whole(&row_for(i), *d);
                    Drawn::Token(t, lp, whole)
                }
                None => {
                    self.returned += 1;
                    Drawn::Row(row_for(i))
                }
            })
            .collect()
    }
}

fn echo(on_device: bool) -> Scheduler<Echo> {
    echo_windowed(on_device, 1)
}

fn echo_windowed(on_device: bool, window: usize) -> Scheduler<Echo> {
    Scheduler::new(Echo { alloc: BlockAllocator::new(512, 8), on_device, drawn: 0, returned: 0, window, windows: 0 }, 8)
}

/// Every request's tokens and log-probabilities, by id.
fn run_all(s: &mut Scheduler<Echo>, requests: Vec<(Request, SampleParams, u64)>) -> Vec<(Vec<u32>, Vec<f32>)> {
    let ids: Vec<u64> = requests.into_iter().map(|(r, p, seed)| s.submit_sampled(r, p, seed)).collect();
    let mut done: std::collections::HashMap<u64, (Vec<u32>, Vec<f32>)> = Default::default();
    while s.pending() {
        let report = s.step_report();
        let lps: std::collections::HashMap<u64, Vec<f32>> = report.completed_logprobs.into_iter().collect();
        for (id, toks) in report.completed {
            done.insert(id, (toks, lps[&id].clone()));
        }
    }
    ids.iter().map(|id| done.remove(id).expect("every request completes")).collect()
}

/// A keyed decode window draws, token for token and log-probability for log-probability, what single keyed steps draw
/// (its draws are keyed by position), for a temperature, a floor and a nucleus, beside neighbours of other lengths;
/// a stop token drawn inside a window ends its request there, as it does between single steps; and the window's
/// tokens do not depend on what else shares the batch.
#[brain_testutil::test]
fn a_keyed_window_draws_what_single_steps_draw_and_stops_inside_a_window() {
    let t = SampleParams { temp: 1.0, ..SampleParams::greedy() };
    let requests = || -> Vec<(Request, SampleParams, u64)> { vec![
        (Request { prompt: vec![3, 4, 5], max_new: 23, stop: Vec::new() }, t, 11), // seed: test-double, compared streams
        (Request { prompt: vec![9], max_new: 17, stop: vec![7] }, SampleParams { min_p: 0.3, ..t }, 12), // seed: test-double
        (Request { prompt: vec![2, 6], max_new: 30, stop: vec![1, 2] }, SampleParams { top_p: 0.6, ..t }, 13), // seed: test-double
    ] };
    let single = run_all(&mut echo_windowed(true, 1), requests());
    let mut windowed = echo_windowed(true, 4);
    let got = run_all(&mut windowed, requests());
    assert!(windowed.decoder().windows > 0, "the batch took keyed windows");
    for (i, (a, b)) in single.iter().zip(&got).enumerate() {
        assert_eq!(a.0, b.0, "request {i}: the window drew other tokens");
        assert_eq!(a.1, b.1, "request {i}: the window reported other log-probabilities");
    }
    assert!(single[1].0.len() < 17 || single[2].0.len() < 30, "a stop token ended a request early, inside a window: {:?}", single.iter().map(|s| s.0.len()).collect::<Vec<_>>());
    // Alone, the first request draws in windows exactly what it drew beside the others.
    let alone = run_all(&mut echo_windowed(true, 4), requests().into_iter().take(1).collect());
    assert_eq!(alone[0], got[0], "the window's tokens depend on its neighbours");
}

/// One request alone, then the same request beside others that arrive before and after it, on a decoder that
/// draws on its own and on one that reads its rows back: the same seed draws the same tokens every time.
#[brain_testutil::test]
fn a_seed_draws_the_same_tokens_in_any_batch_and_wherever_the_row_is_drawn() {
    let params = SampleParams { temp: 1.0, ..SampleParams::greedy() };
    let seed = 0xfeed_beef; // seed: fixed fixture, the request whose stream is compared
    let mine = || Request { prompt: vec![3, 4, 5], max_new: 24, stop: Vec::new() };
    let other = |p: u32| Request { prompt: vec![p, p + 1], max_new: 30, stop: Vec::new() };
    let alone = {
        let mut s = echo(true);
        let id = s.submit_sampled(mine(), params, seed);
        s.run().remove(&id).unwrap()
    };
    for on_device in [true, false] {
        let mut s = echo(on_device);
        s.submit_sampled(other(9), params, 7); // seed: test-double, a neighbour's stream is not compared
        s.submit_sampled(other(11), SampleParams { min_p: 0.2, ..params }, 8); // seed: test-double, as above
        let id = s.submit_sampled(mine(), params, seed);
        s.submit_sampled(other(2), params, 9); // seed: test-double, as above
        assert_eq!(s.run().remove(&id).unwrap(), alone, "on_device {on_device}");
    }
}

/// A penalised request in the same step as keyed ones (a nucleus among them): the decoder draws the keyed rows and
/// hands the penalised row back, which the host samples (its argmax moves off the repeated token).
#[brain_testutil::test]
fn rows_the_keyed_draw_does_not_cover_are_sampled_on_the_host_beside_drawn_ones() {
    let keyed = SampleParams { temp: 1.0, ..SampleParams::greedy() };
    let mut s = echo(true);
    // seed: test-double, three keyed neighbours
    for seed in 1..=3 {
        s.submit_sampled(Request { prompt: vec![seed as u32], max_new: 6, stop: Vec::new() }, keyed, seed);
    }
    let nucleus = s.submit_sampled(Request { prompt: vec![4], max_new: 6, stop: Vec::new() }, SampleParams { top_p: 0.5, ..keyed }, 4); // seed: test-double
    let penalised = s.submit_sampled(Request { prompt: vec![5], max_new: 6, stop: Vec::new() }, SampleParams { frequency_penalty: 50.0, ..SampleParams::greedy() }, 5); // seed: test-double
    let out = s.run();
    let mut seen = out[&penalised].clone();
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), 6, "a frequency penalty of 50 never repeats a token: {:?}", out[&penalised]);
    assert_eq!(out[&nucleus].len(), 6);
    let dec = s.decoder();
    // The first token of each request comes from its prefill row; the five after it from decode steps.
    assert_eq!((dec.drawn, dec.returned), (4 * 5, 5), "keyed rows drawn by the decoder, the others returned");
}

/// `log softmax(row / temp)` in f64, the oracle a decode-time top list is read against.
fn host_log_softmax(row: &[f32], temp: f32) -> Vec<f64> {
    let scaled: Vec<f64> = row.iter().map(|&l| f64::from(l) / f64::from(temp)).collect();
    let max = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lse = max + scaled.iter().map(|z| (z - max).exp()).sum::<f64>().ln();
    scaled.iter().map(|z| z - lse).collect()
}

/// SPEC: a request that asks for the sampler's top list (`SampleParams::trace_top`) and draws over the whole row gets,
/// from the decode steps that drew its tokens, the `trace_top` most probable ids of each row and their whole-row
/// log-probabilities at the request temperature (the stop token's included), with the drawn token's own figure the same
/// number as its entry in the list when it is among them. A request without the option, and one whose draw is cut
/// (`top_k`), report no list, and a mixed batch gives each its own fields.
#[brain_testutil::test]
fn a_whole_row_draw_reports_the_top_of_the_row_it_drew_from_and_the_others_report_none() {
    const TOP: usize = 4;
    const TEMP: f32 = 0.9;
    let params = SampleParams { temp: TEMP, ..SampleParams::greedy() };
    let request = |prompt: u32| Request { prompt: vec![prompt], max_new: 12, stop: vec![3] };
    let mut s = echo(false);
    let asking = s.submit_sampled(request(5), SampleParams { trace_top: TOP, ..params }, 21);
    let plain = s.submit_sampled(request(6), params, 22);
    let cut = s.submit_sampled(request(7), SampleParams { trace_top: TOP, top_k: 5, ..params }, 23);
    let mut tokens = std::collections::HashMap::new();
    let (mut figures, mut lists) = (std::collections::HashMap::new(), std::collections::HashMap::new());
    while s.pending() {
        let report = s.step_report();
        tokens.extend(report.completed.clone());
        figures.extend(report.completed_traces);
        lists.extend(report.completed_top_lists);
    }
    assert!(!lists.contains_key(&plain) && !lists.contains_key(&cut), "only the whole-row draw that asked has a list: {:?}", lists.keys());
    assert!(figures.contains_key(&plain), "a request that did not ask keeps its whole-row figures");
    let (generated, list, figure) = (&tokens[&asking], &lists[&asking], &figures[&asking]);
    // One entry per generated token, and one more when a stop token ended the request.
    assert!(list.len() == figure.len() && (generated.len()..=generated.len() + 1).contains(&list.len()), "{} lists for {} tokens", list.len(), generated.len());
    let mut previous = 5u32;
    for (i, (entries, own)) in list.iter().zip(figure).enumerate() {
        let oracle = host_log_softmax(&row_for(previous), TEMP);
        let mut ranked: Vec<(usize, f64)> = oracle.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        assert_eq!(entries.iter().map(|e| e.0 as usize).collect::<Vec<_>>(), ranked[..TOP].iter().map(|e| e.0).collect::<Vec<_>>(), "position {i}: the top ids");
        for (got, want) in entries.iter().zip(&ranked) {
            assert!((f64::from(got.1) - want.1).abs() < 1e-5, "position {i}: {got:?} against {want:?}");
        }
        let token = generated.get(i).copied().unwrap_or(3);
        if let Some(entry) = entries.iter().find(|e| e.0 == token) {
            assert_eq!(entry.1.to_bits(), own.to_bits(), "position {i}: the drawn token's figure is its entry");
        }
        assert!((f64::from(*own) - oracle[token as usize]).abs() < 1e-5, "position {i}: the figure of the drawn token");
        previous = token;
    }
}

/// SPEC: a request whose draw cuts the row (`top_k`, `top_p`, `min_p`) and asks for its sampler's support
/// (`SampleParams::trace_support`) gets, per generated token and its stop token, the survivors its draw kept (the drawn
/// token among them), and its tokens' figures (`completed_logprobs`, the stop token's `stop_logprob`) are their
/// log-probabilities under those survivors. A request that did not ask reports none, and one whose draw keeps more than
/// its cap reports the first position that did, never a shortened set. On the host draw and on the device draw alike.
#[brain_testutil::test]
fn a_cut_draw_reports_the_support_of_every_token_it_drew() {
    const TEMP: f32 = 0.8;
    for on_device in [false, true] {
        let params = SampleParams { temp: TEMP, ..SampleParams::greedy() };
        let request = |prompt: u32| Request { prompt: vec![prompt], max_new: 10, stop: vec![3] };
        let mut s = echo(on_device);
        let top_k = s.submit_sampled(request(5), SampleParams { top_k: 6, top_p: 0.9, trace_support: 6, ..params }, 31);
        let nucleus = s.submit_sampled(request(6), SampleParams { top_p: 0.4, min_p: 0.05, trace_support: 40, ..params }, 32);
        let plain = s.submit_sampled(request(7), SampleParams { top_k: 6, ..params }, 33);
        let overflow = s.submit_sampled(request(8), SampleParams { top_p: 0.95, trace_support: 2, ..params }, 34);
        let (mut tokens, mut logprobs, mut meta, mut supports) = (std::collections::HashMap::new(), std::collections::HashMap::new(), std::collections::HashMap::new(), std::collections::HashMap::new());
        while s.pending() {
            let report = s.step_report();
            tokens.extend(report.completed.clone());
            logprobs.extend(report.completed_logprobs);
            meta.extend(report.completed_meta);
            supports.extend(report.completed_supports);
        }
        assert!(!supports.contains_key(&plain), "on_device {on_device}: a request that did not ask reports no support");
        assert_eq!(supports[&overflow], Err(model::serve::SupportGap::Overflow { position: 0 }), "on_device {on_device}: a cap below the survivors");
        for (id, (k, p, m)) in [(top_k, (6usize, 0.9f32, 0.0f32)), (nucleus, (0, 0.4, 0.05))] {
            let (generated, lists) = (&tokens[&id], supports[&id].as_ref().expect("every token reported its support"));
            let stop: Option<(u32, f32)> = meta[&id].stop_token.zip(meta[&id].stop_logprob);
            let figures: Vec<f32> = logprobs[&id].iter().copied().chain(stop.map(|s| s.1)).collect();
            let drawn: Vec<u32> = generated.iter().copied().chain(stop.map(|s| s.0)).collect();
            assert_eq!(lists.len(), drawn.len(), "on_device {on_device}: one support per token, the stop token's included");
            let mut previous = [5u32, 6][usize::from(id == nucleus)];
            for (i, ((list, &token), &figure)) in lists.iter().zip(&drawn).zip(&figures).enumerate() {
                let row = row_for(previous);
                // The survivors: best first (ties lowest id first), the best `k`, the nucleus, the min-p floor.
                let mut order: Vec<usize> = (0..VOCAB).collect();
                order.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap().then(a.cmp(&b)));
                let w = |t: usize| ((f64::from(row[t]) - f64::from(row[order[0]])) / f64::from(TEMP)).exp();
                let kept: Vec<usize> = if k > 0 { order[..k].to_vec() } else { order.clone() };
                let whole: f64 = kept.iter().map(|&t| w(t)).sum();
                let (mut acc, mut cut) = (0.0, kept.len());
                for (r, &t) in kept.iter().enumerate() {
                    acc += w(t);
                    if acc / whole >= f64::from(p) {
                        cut = r + 1;
                        break;
                    }
                }
                let survivors: Vec<u32> = kept[..cut].iter().filter(|&&t| w(t) >= f64::from(m)).map(|&t| t as u32).collect();
                assert_eq!(list, &survivors, "on_device {on_device} request {id} position {i}");
                let mass: f64 = survivors.iter().map(|&t| w(t as usize)).sum();
                assert!((f64::from(figure) - (w(token as usize) / mass).ln()).abs() < 1e-5, "on_device {on_device} request {id} position {i}: the figure under the support");
                previous = token;
            }
        }
    }
}
