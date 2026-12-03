<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# continual-reader

Scope: The self-driving continual-learner sample.

## Status

A self-driving continual learner as a brain sample: pointed at a directory or
a stream and left unattended, it decides what to learn, what to refuse and
what it can still do, and audits itself (per-block retention bar, bounded
retention audit with detection latency, joint-oracle capacity growth, a
non-vacuous anti-shortcut check, attributable and revertible increments, a
bounded rehearsal reservoir, determinism as the instrument, triage of what is
worth learning). Milestones R0-R11 are built and unit-tested (2026-09-23); the
design is described with the sample.

## Part 3

This is the part that matters. A self-driving learner that grades its own
homework is worthless, so every claim below is paired with a control that can
produce the opposite answer.

### 3.1 The failure-mode catalogue

Each row: what goes wrong, what it looks like from inside (which is why it is
not caught by accident), the control that discriminates it, and the assertion.

| # | Failure mode | Looks like | Discriminating control | Assertion |
|---|---|---|---|---|
| **V1** | **Probe leakage.** The probe's answer appeared in a trained span. | A clean, large, real-looking gain. | n-gram containment check of every frozen probe answer against every trained row, not id-hash disjointness (real text repeats where synthetic ids do not). | `no_probe_answer_ngram_appears_in_any_trained_row` |
| **V2** | **Format learning.** It learned the probe template, not the content. | Probe pass-rate rises; nothing else does. | **Paraphrase probes**, generated at ingest from a different template, never trained on, scored separately. | paraphrase pass-rate must move with template pass-rate within a stated tolerance |
| **V3** | **Surface memorisation under teacher forcing.** | Every probe passes. | **Counterfactual probes** (M4). | passing the original while answering the counterfactual with the original's answer is a FAIL, reported per episode |
| **V4** | **The gate is decorative.** Promotions carry no information. | A healthy promote rate. | **Null-gate arm** (`GatePolicy::CoinFlip`), already implemented. | gated arm separated from null arm beyond seed noise, else the run does not count |
| **V5** | **The gate is inverted.** It promotes noise. | Same as V4. | **Shuffled-label arm**: episodes trained against probes randomly reassigned from other episodes. | promote rate on the shuffled arm must be indistinguishable from chance |
| **V6** | **Silent forgetting outside the anchor suite.** | Retention matrix is clean. | **Independent battery** from `crates/bench` (`mod_add`, `mqar`, `toolcall`, `mad_recall`), never trained on, never gated on, never tuned against. | battery score must not regress past its own budget across the whole run |
| **V7** | **Anchor rot.** After N promotions every adapter has been implicitly selected against the anchors, so the anchors have become a training set. | Anchors look perfect; everything else drifts. | **Reserve anchors**: a fraction held out of every gate, swapped in on a schedule. | reserve and gated anchors must agree within tolerance; divergence means the gated set is overfit |
| **V8** | **Loss of plasticity.** Cycle 10,000 cannot learn any more. | Promote rate falls; looks like "nothing new to learn". | **Fresh-adapter control** (`xfer_vs_fresh_control`) at every audit point: a brand-new adapter on the same episode at the same budget. | incumbent-continued must not score materially below fresh |
| **V9** | **Capacity saturation read as forgetting.** | Identical symptoms to V8, opposite fix. | **Joint oracle** (M3). | the diagnosis table in M3 is asserted, not inferred |
| **V10** | **Difficulty drift.** "Episode 900 scored lower" vs "episode 900 was harder". Synthetic curricula engineer this away; real documents cannot. | A downward trend that looks like decay. | **Per-episode zero-shot column**: every episode's probes scored by the UNTRAINED base at ingest, frozen forever. Every later number is a delta over that episode's own baseline. | no absolute score is ever compared across episodes |
| **V11** | **Order dependence.** The result is an artefact of the stream order. | A good run that does not reproduce. | **Order-permutation arm**: the same episode multiset, different order, same seed. | final retention diagonals agree within seed noise |
| **V12** | **Seed noise mistaken for effect.** | A small consistent-looking win. | **Seed-repeat** (M7) plus a multi-seed arm for anything stochastic. | every reported effect exceeds the measured seed-repeat delta |
| **V13** | **Probe-selection gaming.** Ingest picks easy spans, so everything passes. | Uniformly high pass rates. | Probe spans selected by a pure function of the content hash, plus a **blind fraction** the selector never sees. | blind and selected pass-rates agree within tolerance |
| **V14** | **Degeneration.** Output collapses to one repeated answer. | Probes still pass; generation is unusable. | **Distinct greedy completions** across the battery, NOT the entropy ratio - on a deterministic-verifiable task a solved model and a collapsed one are both low-entropy, and L3b records a perfect candidate rejected at ratio 0.078 for succeeding. Plus a repeated-n-gram tripwire. | distinct-completion fraction checked at every promote, not sampled |
| **V15** | **Poisoned or junk episode absorbed.** | One quiet promote. | Adversarial injections: random bytes, and a **contradiction episode** asserting the negation of an already-promoted fact. | random bytes must reject; a contradiction must reject or flag, never silently flip an earlier probe |
| **V16** | **Audit starvation.** Eval grows until the loop does nothing else. | Throughput quietly collapses. | Eval compute reported as a fraction of total compute, with the bound from M2. | the fraction stays under its budget and the detection latency is reported |
| **V17** | **Rollback that is not.** A failed live validation leaves the process changed. | No error is raised. | Byte-equality of live responses before staging and after rollback, not absence of an exception. | `a_rolled_back_stage_leaves_the_live_response_byte_identical` |

### 3.2 How they are scheduled, so this is affordable

Running seventeen controls every episode is not possible and not necessary.
Four tiers, and the tier is part of the claim:

- **T0, every episode, structural, near-free.** V1 (containment), V10
  (zero-shot delta), V13 (blind fraction), V14 (entropy + n-gram), V16
  (accounting). These are asserts and counters, not decode passes.
- **T1, every episode, alongside the real arm.** V3 (counterfactual), V4
  (null gate). These come out of the decode budget `B` and are the reason `B`
  exists.
- **T2, periodic audit, every `R` episodes.** V2 (paraphrase), V6 (independent
  battery), V7 (reserve anchors), V8 (fresh adapter), V9 (joint oracle).
  Expensive, scheduled, and the schedule is reported.
- **T3, pre-registered adversarial suite, run at fixed checkpoints.** V5
  (shuffled labels), V11 (order permutation), V12 (multi-seed), V15
  (injections), V17 (rollback). These are experiments with their own arms, not
  monitors.

A run that skipped a tier reports which one. A number produced without its
tier's controls is not a result.

### 3.3 The end-to-end acceptance run

One pre-registered assertion, written before the run, asserted in a test
rather than printed to a report, per this repo's convention that a number
nothing checks goes stale silently:

> From a cold start, N episodes of real documents read unattended in one
> process that also served requests throughout.
>
> 1. Every rejection names its cause; the promote rate is reported with the
>    null-gate arm beside it and the two are separated beyond seed noise.
> 2. At episode N, every promoted episode's frozen probes, its paraphrase
>    probes and its counterfactual probes are scored, and the retention matrix
>    is reported as deltas over each episode's own zero-shot baseline.
> 3. BWT >= -epsilon, with the per-block bar armed so no single earlier
>    episode collapsed behind a healthy pooled mean.
> 4. The independent battery, never trained on and never gated on, has not
>    regressed past its budget.
> 5. Retention audit coverage is stated as a detection latency, not as a
>    guarantee.
> 6. The shuffled-label arm promoted at chance; the order-permutation arm
>    reproduced the diagonal; random-byte and contradiction injections were
>    rejected.
> 7. Eval compute stayed under its share of total compute.
> 8. The whole run reproduces bit-identically from its seed, and the reported
>    seed-repeat delta is smaller than every effect claimed.

Any one of these failing is a result, reported as such. The acceptance
criterion is that the run produces a defensible controlled number, not that the
number is positive.

---

## Needs a GPU run or hardware

- The real-weight validation run against the pre-registered acceptance block
  of section 3.3 below. Until it produces a number, no continual-learning
  claim has been measured. Run from a scratch directory outside the
  repository; do not relax a threshold after seeing a number.
