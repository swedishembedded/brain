<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# research-to-stack - brain share

Scope: brain's share of the cross-project research upgrades.

## Status

Brain's share of the research-to-stack items (RS-B1..B5); the agent runtime's and the application's shares
are named by id in their own repositories. RS-B3 (SPL-005/006) is built for
spans inside a message: a chat record's per-message `loss_weight` reaches every
supervised token as `<split>.weight.bin`, and a supervised message's
`loss_spans` (`[{start, end, weight}]`, character offsets into its string
content) weigh stretches of it, weight 0 making a stretch context (out of the
loss and its denominator). `data::chat_spans` validates them at the record
boundary (rule `loss_weight`, the span named: unsupervised message, empty list,
offsets past the content, weight below 0, unsorted or overlapping, parts
content, rollout record) and every encoding path (whole conversation, answer as
asked, packed answers, observations in place, no-think rendering) locates the
content by a sentinel probe and encodes the stretches separately; a family's
own encoder refuses them. Specs: `crates/data/tests/it/chat_loss_spans.rs`
and `crates/qwen3/tests/it/sft_loss_weights.rs`
(`a_masked_span_trains_the_rest_of_its_answer_as_if_the_span_were_context`:
a tiny random Qwen3 on the CPU, the step equals the step with the span as
context, and differs from weight 0 kept in the denominator). Tradeoff: a
boundary splits a tokenizer merge across it. Compacted-prefix trajectories
are built too: one record holds a trajectory whose context an agent runtime
compacted, the summary an unsupervised message marked `"compaction": true`,
and `ChatSample::compacted_views` cuts it into the contexts its answers were
asked in (before the first compaction the whole history; after each, the
leading system messages, the summary and what follows it, never the history
it replaced), a rollout's per-answer data travelling with its answer; the SDK
trains each context as a record of its own and every encoding path refuses a
record that still holds a compaction. Rule `compaction` refuses a mark on a
supervised message or a tool result, with nothing but system messages before
it, followed by a tool result answering a call it replaced, or beside a
`teacher_context` or images (a context would not know which images it
places; not built). Specs: `crates/data/tests/it/chat_compaction.rs` and
`finetune::tests::a_compacted_trajectory_trains_as_the_records_of_its_contexts`
(the compacted record encodes exactly as the records of its contexts). RS-B4,
a verifier scoring call, is covered by the `score` action (generic-learning
GL-R2).

RS-B1, evaluation arithmetic for small exams, is built in `promote::stats` (beside the sign test it extends; the
`stats` crate is the serving snapshot and depends on the residency layer): `pass_at_k` (unbiased, from n samples),
`wilson_interval`, `exact_interval` (Clopper-Pearson), `clustered_interval` (pooled rate, cluster-robust error with
C / (C - 1), at least two families), `sign_test_critical` and `sign_test_power`. Golden tests: 20 discordant pairs
need 15 wins at one-sided 0.05; N=60, discordance 0.4, win share 0.75 gives power 0.758; pass@k equals the closed
form at k=1 and k=n. Coverage is computed exactly over every outcome at 91 true rates (0.05 to 0.95) rather than
simulated: Wilson's mean coverage is within two points of nominal at n=10, 30, 100 (95.6, 95.1, 95.0 %); the exact
interval is held to its own guarantee, never below nominal (minimum 96.2 %), because its mean coverage is 98.3 % at
n=10 and 97.2 % at n=30, so "within two points of nominal" in the original acceptance cannot hold for a
conservative interval.

## Not started (outside this release)

- RS-B2 (S) LoRA defaults audit and a rank/target report. - Confirm which
  linears each LoRA-capable family adapts (attention and MLP projections) and
  print them in the adapter card; add a `finetune` check that refuses
  attention-only targets unless asked. Keep alpha default at twice the rank. -
  Do not change the default rank (8) in this item; the sweep in the research
  note (rank 16, 64, 256 at a fixed learning-rate rule) decides it and is run
  by the caller. - Acceptance: a test that a freshly trained adapter's card
  lists the MLP projections; a test that an attention-only request is refused
  with a typed error. `make test`.
- RS-B5 (M) Batched multi-sequence decode for k independent samples of one
  prompt sharing the prefix (best-of-k and pass@k measurement). - Depends on
  the batched decode item already planned for qwen35; this item adds the
  shared prefix and per-sequence stop and seed control, and a throughput gate.
  - Acceptance: k=8 samples cost no more than 3x one sample in wall time on a
  short prompt; each sequence reproduces its single-sequence output for the
  same seed. `make test`.
