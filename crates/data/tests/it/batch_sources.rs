// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for reproducible training data orders for its clients. If your team needs
// expertise in data loading for large-scale training then you can procure our services by sending an email to
// info@swedishembedded.com.

//! The record orders below a training objective (`data::batch_source`): each replays exactly from its saved state,
//! a weighted-domain mixture delivers its requested shares within declared bounds and handles exhaustion by its named
//! policy, and a rank partition trains every record of an epoch on exactly one rank.

use data::batch_source::{epoch_order, Exhaustion, Mixture, MixtureDomain, RankPartitioned, RecordSource, SourceError, SourceState};

fn mixture(sizes: &[(&str, usize, f64)], exhaustion: Exhaustion) -> Mixture {
    let mut first = 0;
    let domains = sizes
        .iter()
        .map(|&(name, n, weight)| {
            let records = (first..first + n).collect();
            first += n;
            MixtureDomain { name: name.to_string(), records, weight }
        })
        .collect();
    Mixture { domains, exhaustion }
}

fn draw(source: &mut RecordSource, n: usize) -> Vec<usize> {
    (0..n).map(|_| source.next_record().expect("draws")).collect()
}

/// Every order, stopped anywhere and resumed from its saved state (through JSON, as a run's state file carries it),
/// draws exactly what the uninterrupted order draws.
#[test]
fn every_order_resumed_from_its_state_draws_what_the_uninterrupted_order_draws() {
    let seed = data::rng::random_seed();
    let build = |kind: usize| match kind {
        0 => RecordSource::sequential(13),
        1 => RecordSource::uniform(seed, 13),
        2 => RecordSource::shuffled_epoch(seed, 13),
        _ => RecordSource::weighted(seed, mixture(&[("web", 7, 3.0), ("code", 4, 1.0), ("math", 2, 0.5)], Exhaustion::Repeat)).unwrap(),
    };
    for kind in 0..4 {
        let straight = draw(&mut build(kind), 100);
        for stop in [0, 1, 12, 13, 37, 99] {
            let mut first = build(kind);
            let head = draw(&mut first, stop);
            let saved: SourceState = serde_json::from_str(&serde_json::to_string(&first.state()).unwrap()).unwrap();
            let mut resumed = build(kind);
            resumed.restore(&saved).expect("restores");
            let tail = draw(&mut resumed, 100 - stop);
            assert_eq!([head, tail].concat(), straight, "order {kind} resumed at draw {stop}");
        }
    }
    let mut other = RecordSource::sequential(13);
    assert!(other.restore(&build(2).state()).unwrap_err().contains("shuffled_epoch"), "a position of another order is refused");
}

/// A shuffled epoch is every record once, each epoch its own permutation.
#[test]
fn a_shuffled_epoch_trains_every_record_once_per_epoch() {
    let seed = data::rng::random_seed();
    let mut source = RecordSource::shuffled_epoch(seed, 11);
    let first = draw(&mut source, 11);
    let second = draw(&mut source, 11);
    assert_eq!(first, epoch_order(seed, 11, 0));
    assert_eq!(second, epoch_order(seed, 11, 1));
    for epoch in [&first, &second] {
        let mut sorted = epoch.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..11).collect::<Vec<_>>());
    }
}

/// The delivered share of every domain stays within one record of the requested share at every prefix of the stream,
/// whatever the weights, and records come from their own domain only.
#[test]
fn a_mixture_delivers_its_requested_shares_within_one_record_at_every_prefix() {
    let seed = data::rng::random_seed();
    for weights in [[1.0, 1.0, 1.0], [5.0, 3.0, 2.0], [0.7, 0.2, 0.1], [100.0, 1.0, 0.01]] {
        let sizes = [("web", 50, weights[0]), ("code", 30, weights[1]), ("math", 20, weights[2])];
        let mut source = RecordSource::weighted(seed, mixture(&sizes, Exhaustion::Repeat)).unwrap();
        let total: f64 = weights.iter().sum();
        let mut counts = [0u64; 3];
        for n in 1..=5_000u64 {
            let record = source.next_record().unwrap();
            let domain = if record < 50 { 0 } else if record < 80 { 1 } else { 2 };
            counts[domain] += 1;
            for d in 0..3 {
                let requested = n as f64 * weights[d] / total;
                assert!((counts[d] as f64 - requested).abs() <= 1.0, "weights {weights:?}: after {n} draws domain {d} delivered {} for a request of {requested:.2}", counts[d]);
            }
        }
        let delivery = source.delivery().unwrap();
        assert_eq!(delivery.iter().map(|d| d.delivered).collect::<Vec<_>>(), counts.to_vec());
        assert!((delivery[0].requested - weights[0] / total).abs() < 1e-12);
        assert!((delivery[0].epochs - counts[0] as f64 / 50.0).abs() < 1e-12);
    }
}

/// Exhaustion follows the named policy: `error` stops at the first repeat, naming the domain; `repeat` walks the
/// domain again; `renormalize` drops it, the others share its weight, and the stream ends when every domain is
/// dropped. Nothing is substituted silently.
#[test]
fn exhaustion_follows_the_named_policy() {
    let seed = data::rng::random_seed();
    let sizes = [("small", 3, 1.0), ("large", 100, 1.0)];
    let mut strict = RecordSource::weighted(seed, mixture(&sizes, Exhaustion::Error)).unwrap();
    let drawn = draw(&mut strict, 6);
    assert_eq!(drawn.iter().filter(|&&r| r < 3).count(), 3, "every small record once");
    assert_eq!(strict.next_record(), Err(SourceError::Exhausted { domain: "small".to_string(), delivered: 3 }));

    let mut repeat = RecordSource::weighted(seed, mixture(&sizes, Exhaustion::Repeat)).unwrap();
    draw(&mut repeat, 60);
    assert!(repeat.delivery().unwrap()[0].epochs >= 10.0, "the small domain is walked again");

    let mut renorm = RecordSource::weighted(seed, mixture(&sizes, Exhaustion::Renormalize)).unwrap();
    let drawn = draw(&mut renorm, 103);
    let mut sorted = drawn.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..103).collect::<Vec<_>>(), "each record of both domains once, the large domain alone after the small one ran out");
    assert!(renorm.delivery().unwrap()[0].dropped, "the small domain was dropped when it ran out");
    assert!(matches!(renorm.next_record(), Err(SourceError::Exhausted { .. })), "the stream ends when every domain is dropped");
    assert!(renorm.delivery().unwrap().iter().all(|d| d.dropped), "both domains dropped at the end");
}

/// Over each epoch of a shuffled-epoch source, the ranks' records are disjoint and together every record once.
#[test]
fn a_rank_partition_trains_every_record_of_an_epoch_on_exactly_one_rank() {
    let seed = data::rng::random_seed();
    let (records, world, batch) = (12usize, 3usize, 2usize);
    let mut ranks: Vec<RankPartitioned> = (0..world).map(|r| RankPartitioned::new(RecordSource::shuffled_epoch(seed, records), r, world).unwrap()).collect();
    for epoch in 0..3u64 {
        let mut seen: Vec<usize> = Vec::new();
        for _ in 0..records / (world * batch) {
            for rank in &mut ranks {
                seen.extend(rank.take(batch).unwrap());
            }
        }
        assert!(ranks.iter().all(|r| r.source().drawn() == (epoch + 1) * records as u64), "all ranks stand at one global position");
        seen.sort_unstable();
        assert_eq!(seen, (0..records).collect::<Vec<_>>(), "epoch {epoch}: every record on exactly one rank");
    }
    assert!(RankPartitioned::new(RecordSource::sequential(3), 3, 3).is_err());
}

/// Reweighting a mixture mid-run: from the next draw the new shares hold within one record over every prefix, each
/// domain's walk keeps its place, and the weights in force ride the state so a restored source continues exactly.
#[test]
fn a_mixture_reweighted_mid_run_draws_the_new_shares_and_resumes_exactly() {
    let names = |m: &Mixture, picks: &[usize]| picks.iter().map(|r| m.domains.iter().position(|d| d.records.contains(r)).unwrap()).collect::<Vec<_>>();
    let mixture = mixture(&[("a", 50, 1.0), ("b", 50, 1.0)], Exhaustion::Repeat);
    let mut source = RecordSource::weighted(7, mixture.clone()).unwrap();
    for _ in 0..10 {
        source.next_record().unwrap();
    }
    source.reweight(&[3.0, 1.0]).unwrap();
    let saved = source.state();
    let mut restored = RecordSource::weighted(7, mixture.clone()).unwrap();
    restored.restore(&saved).unwrap();
    let after: Vec<usize> = (0..40).map(|_| source.next_record().unwrap()).collect();
    let again: Vec<usize> = (0..40).map(|_| restored.next_record().unwrap()).collect();
    assert_eq!(after, again, "the reweighted order resumes exactly from its state");
    let domains = names(&mixture, &after);
    for n in 1..=domains.len() {
        let a = domains[..n].iter().filter(|&&d| d == 0).count() as f64;
        assert!((a - 0.75 * n as f64).abs() <= 1.0, "after {n} draws domain a has {a}");
    }
    assert!(source.reweight(&[1.0]).is_err() && source.reweight(&[0.0, 0.0]).is_err() && source.reweight(&[f64::NAN, 1.0]).is_err());
    assert!(RecordSource::shuffled_epoch(1, 10).reweight(&[1.0]).is_err());
}
