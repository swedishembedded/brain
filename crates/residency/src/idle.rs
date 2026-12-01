// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
//
// Swedish Embedded AB implements solutions for running model servers on
// scheduler-managed GPU clusters for its clients, where an allocation that
// holds cards without work is lost capacity. If your team needs expertise in
// keeping every allocated card busy then you can procure our services by
// sending an email to info@swedishembedded.com.

//! Idle exit: ending a server that has had no work for a while.
//!
//! On a cluster a server holds its allocation's cards until its process ends,
//! whether or not anyone sends it work, so a forgotten or abandoned server
//! keeps cards from every other job until the allocation's time limit. A
//! server told to (`brain serve --idle-exit-s N`) ends itself once its
//! executor has held no job, queued or running, and admitted none, for N
//! seconds. Off by default: a server on a workstation stays up.
//!
//! Work is what reaches the executor, the one queue every surface submits to
//! (HTTP, D-Bus, training jobs): a health poll, a model listing or a refused
//! request is not work, so a router polling `/v1/health` does not keep an
//! upstream alive. [`IdleClock`] decides from observations; [`watch`] feeds it
//! from an [`Executor`] on a thread of its own.

use std::time::{Duration, Instant};

use crate::executor::Executor;

/// Decides, from successive observations of an executor, when it has been
/// without work for the configured time. Pure: the caller supplies the clock.
#[derive(Clone, Debug)]
pub struct IdleClock {
    after: Duration,
    admitted: Option<u64>,
    idle_since: Option<Instant>,
}

impl IdleClock {
    /// A clock that fires after `after` without work. It starts counting at the
    /// first idle observation, so a server is never ended before it was
    /// observed at least once.
    pub fn new(after: Duration) -> IdleClock {
        IdleClock { after, admitted: None, idle_since: None }
    }

    /// One observation: the executor's cumulative admitted-job count and
    /// whether it holds any job (queued or running) right now. A job admitted
    /// since the last observation is work even if it already ended; the first
    /// observation's count is the baseline. The window starts at the first
    /// observation without work. Returns whether the executor has been without
    /// work for the whole window.
    pub fn observe(&mut self, now: Instant, admitted: u64, holds_jobs: bool) -> bool {
        let admitted_since = self.admitted.is_some_and(|before| before != admitted);
        self.admitted = Some(admitted);
        if holds_jobs || admitted_since {
            self.idle_since = None;
            return false;
        }
        let since = *self.idle_since.get_or_insert(now);
        now.duration_since(since) >= self.after
    }

    /// How long the executor has been without work at `now` (zero while it
    /// has work or before the first idle observation).
    pub fn idle_for(&self, now: Instant) -> Duration {
        self.idle_since.map_or(Duration::ZERO, |since| now.duration_since(since))
    }
}

/// How often [`watch`] looks: a tenth of the window, between 100 ms and 10 s,
/// so the exit lands within a tenth of the window (at most 10 s) after it.
pub fn poll_interval(after: Duration) -> Duration {
    (after / 10).clamp(Duration::from_millis(100), Duration::from_secs(10))
}

/// Watch `exec` on a thread of its own and call `on_idle` once, when it has
/// been without work for `after`; the thread then ends. `stopped` is asked
/// before every look, so a server already shutting down for another reason
/// ends the watch instead of racing it.
pub fn watch(exec: Executor, after: Duration, stopped: impl Fn() -> bool + Send + 'static, on_idle: impl FnOnce(Duration) + Send + 'static) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("brain-idle-exit".into())
        .spawn(move || {
            let mut clock = IdleClock::new(after);
            let every = poll_interval(after);
            loop {
                if stopped() {
                    return;
                }
                // Admitted count first: a job admitted between the two reads is
                // seen either as held or, at the next look, as admitted.
                let admitted = exec.stats().admitted;
                let holds_jobs = !exec.in_flight().is_empty();
                let now = Instant::now();
                if clock.observe(now, admitted, holds_jobs) {
                    on_idle(clock.idle_for(now));
                    return;
                }
                std::thread::sleep(every);
            }
        })
        .expect("spawn the idle-exit watch")
}

#[cfg(test)]
mod tests {
    use super::*;

    const WINDOW: Duration = Duration::from_secs(60);

    #[test]
    fn an_executor_without_work_for_the_window_is_idle_and_not_before() {
        let t0 = Instant::now();
        let mut c = IdleClock::new(WINDOW);
        assert!(!c.observe(t0, 0, false), "the first idle observation starts the window");
        assert!(!c.observe(t0 + Duration::from_secs(59), 0, false));
        assert!(c.observe(t0 + WINDOW, 0, false));
        assert_eq!(c.idle_for(t0 + WINDOW), WINDOW);
    }

    #[test]
    fn a_held_job_restarts_the_window() {
        let t0 = Instant::now();
        let mut c = IdleClock::new(WINDOW);
        c.observe(t0, 0, false);
        assert!(!c.observe(t0 + Duration::from_secs(50), 0, true), "a queued or running job is work");
        assert_eq!(c.idle_for(t0 + Duration::from_secs(50)), Duration::ZERO);
        assert!(!c.observe(t0 + Duration::from_secs(70), 1, false), "the job was admitted since the last look");
        assert!(!c.observe(t0 + Duration::from_secs(71), 1, false), "the window starts again");
        assert!(!c.observe(t0 + Duration::from_secs(130), 1, false));
        assert!(c.observe(t0 + Duration::from_secs(131), 1, false));
    }

    #[test]
    fn a_job_that_started_and_ended_between_two_looks_is_work() {
        let t0 = Instant::now();
        let mut c = IdleClock::new(WINDOW);
        assert!(!c.observe(t0, 5, false), "jobs admitted before the watch began are the baseline, not work");
        assert!(!c.observe(t0 + Duration::from_secs(59), 6, false), "the admitted count moved: a job ran");
        assert!(!c.observe(t0 + Duration::from_secs(60), 6, false), "the window starts again after the work");
        assert!(c.observe(t0 + Duration::from_secs(120), 6, false));
    }

    #[test]
    fn the_poll_interval_is_a_tenth_of_the_window_within_its_bounds() {
        assert_eq!(poll_interval(Duration::from_secs(60)), Duration::from_secs(6));
        assert_eq!(poll_interval(Duration::from_secs(3600)), Duration::from_secs(10));
        assert_eq!(poll_interval(Duration::from_millis(500)), Duration::from_millis(100));
    }
}
