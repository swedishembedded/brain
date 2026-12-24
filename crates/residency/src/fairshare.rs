// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for keeping one customer's traffic from starving another's on shared
// accelerators, for its clients. If your team needs expertise in fair scheduling of multi-tenant inference then you
// can procure our services by sending an email to info@swedishembedded.com.

//! Which waiting jobs a batching group starts next, so that no caller holds the group.
//!
//! A group's decode slots are the scarce thing. Starting jobs in arrival order gives them to whoever sends the most:
//! a caller that keeps a hundred streams open fills the slots as they free and a caller with one stream waits behind
//! all of them. The order here is by **token budget in service** instead: each caller holds the budget of the jobs it
//! has running, and the next job started is the oldest of the caller holding the least. A caller that sends little is
//! served ahead of one that sends much, a caller alone with the group gets all of it, and within one caller the order
//! stays first come, first served. Callers are told apart by [`capability::Invocation::scope`], which the serving
//! surface sets and a request cannot.
//!
//! The budget of a job is what it can occupy: the prompt it brings and the reply it may produce, in tokens
//! ([`token_budget`]). Counting jobs instead would let a caller of long requests hold more of the group than one of
//! short requests.

use std::collections::{HashMap, VecDeque};

use capability::Invocation;

/// The reply length a request that names none is weighed at: what a typical answer takes, so that such a request
/// neither counts for nothing nor for the model's whole window. A weight for ordering, not a limit on the reply.
pub const UNSPECIFIED_REPLY_TOKENS: u64 = 256;

/// Bytes of prompt text counted as one token when the real count is not known at this layer.
const BYTES_PER_TOKEN: u64 = 4;

/// What `inv` can occupy in a group, in tokens: its prompt (estimated from the text it carries) plus the reply it
/// asks for. Never zero, so a job always weighs something.
pub fn token_budget(inv: &Invocation) -> u64 {
    let text: usize = ["messages", "prompt"].iter().filter_map(|name| inv.params.get(name)).filter_map(|v| v.as_str()).map(str::len).sum();
    let reply = inv.params.get("max_new").and_then(|v| v.as_u64()).unwrap_or(UNSPECIFIED_REPLY_TOKENS);
    (text as u64 / BYTES_PER_TOKEN + reply).max(1)
}

/// One caller's waiting jobs (arrival index and budget) and what it holds already, while a choice is made.
struct Waiters<'a> {
    caller: &'a str,
    held: u64,
    jobs: VecDeque<(usize, u64)>,
}

/// The token budget each caller currently holds in a group: what its running jobs can occupy.
#[derive(Debug, Default, Clone)]
pub struct Shares {
    held: HashMap<String, u64>,
}

impl Shares {
    /// A job of `caller` with `budget` tokens started.
    pub fn start(&mut self, caller: &str, budget: u64) {
        *self.held.entry(caller.to_string()).or_default() += budget;
    }

    /// A job of `caller` that started with `budget` tokens ended. A caller holding nothing leaves the table, so it
    /// holds memory only while it has work.
    pub fn end(&mut self, caller: &str, budget: u64) {
        if let Some(held) = self.held.get_mut(caller) {
            *held = held.saturating_sub(budget);
            if *held == 0 {
                self.held.remove(caller);
            }
        }
    }

    /// The budget `caller` holds.
    pub fn held(&self, caller: &str) -> u64 {
        self.held.get(caller).copied().unwrap_or(0)
    }

    /// Choose up to `n` of `waiting` (each a caller and its job's budget, in arrival order) to start, and return
    /// their indices in the order to start them. Each choice is the oldest waiting job of the caller that would hold
    /// the least after the jobs already chosen, so the starts interleave callers by budget; a tie goes to the caller
    /// whose job arrived first.
    pub fn pick<'a>(&self, waiting: impl IntoIterator<Item = (&'a str, u64)>, n: usize) -> Vec<usize> {
        let mut by_caller: Vec<Waiters<'_>> = Vec::new();
        for (at, (caller, budget)) in waiting.into_iter().enumerate() {
            match by_caller.iter_mut().find(|w| w.caller == caller) {
                Some(w) => w.jobs.push_back((at, budget)),
                None => by_caller.push(Waiters { caller, held: self.held(caller), jobs: VecDeque::from([(at, budget)]) }),
            }
        }
        let mut chosen = Vec::with_capacity(n);
        while chosen.len() < n {
            let next = by_caller.iter_mut().filter(|w| !w.jobs.is_empty()).min_by_key(|w| (w.held, w.jobs.front().map(|(at, _)| *at)));
            let Some(w) = next else { break };
            let (at, budget) = w.jobs.pop_front().expect("filtered non-empty");
            w.held += budget;
            chosen.push(at);
        }
        chosen
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_caller_with_one_job_is_not_queued_behind_a_caller_with_many() {
        let shares = Shares::default();
        let waiting: Vec<(&str, u64)> = (0..10).map(|_| ("loud", 100)).chain([("quiet", 100)]).collect();
        let order = shares.pick(waiting, 3);
        assert_eq!(order, vec![0, 10, 1], "loud's oldest, then quiet's only job, then loud again");
    }

    #[test]
    fn what_a_caller_already_runs_counts_against_it() {
        let mut shares = Shares::default();
        for _ in 0..8 {
            shares.start("loud", 100);
        }
        let order = shares.pick([("loud", 100), ("loud", 100), ("quiet", 100), ("quiet", 100)], 2);
        assert_eq!(order, vec![2, 3], "quiet holds nothing, so both of its jobs start before loud's");
    }

    #[test]
    fn budget_not_job_count_decides() {
        let shares = Shares::default();
        // `long` has a job of 1000 tokens, `short` has four of 100: after long's first, short's four fit below it.
        let waiting = [("long", 1000), ("long", 1000), ("short", 100), ("short", 100), ("short", 100), ("short", 100)];
        let order = shares.pick(waiting, 5);
        assert_eq!(order, vec![0, 2, 3, 4, 5], "short's jobs are all started before long's second");
    }

    #[test]
    fn a_caller_alone_keeps_arrival_order_and_all_of_the_room() {
        let order = Shares::default().pick([("a", 5), ("a", 5), ("a", 5)], 8);
        assert_eq!(order, vec![0, 1, 2]);
    }

    #[test]
    fn ties_go_to_the_caller_that_arrived_first() {
        let order = Shares::default().pick([("b", 10), ("a", 10)], 2);
        assert_eq!(order, vec![0, 1]);
    }

    #[test]
    fn an_ended_job_gives_its_budget_back_and_an_idle_caller_leaves_the_table() {
        let mut shares = Shares::default();
        shares.start("a", 30);
        shares.start("a", 70);
        shares.end("a", 70);
        assert_eq!(shares.held("a"), 30);
        shares.end("a", 30);
        assert!(shares.held.is_empty());
        shares.end("a", 30);
        assert!(shares.held.is_empty(), "ending an unknown job never underflows or adds a row");
    }

    #[test]
    fn a_job_weighs_its_prompt_and_its_reply_and_never_nothing() {
        let inv = Invocation::new().set("messages", json!("x".repeat(400))).set("max_new", json!(50));
        assert_eq!(token_budget(&inv), 150);
        let unbounded = Invocation::new().set("prompt", json!("x".repeat(40)));
        assert_eq!(token_budget(&unbounded), 10 + UNSPECIFIED_REPLY_TOKENS);
        assert!(token_budget(&Invocation::new().set("max_new", json!(0))) >= 1);
    }
}
