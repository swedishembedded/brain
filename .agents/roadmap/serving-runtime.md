<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# serving-runtime - one shared inference runtime for long context and high concurrency

Scope: The shared LLM serving runtime (`model::serve`, `model::paged`, `model::kv_offload`, `llmserve`) and the engines that plug into it, for 128K-1M contexts at high concurrency.

## Status

The goal: every served decoder approaches the bandwidth, compute and capacity
limits of its device while maximising completed requests per second under
time-to-first-token and inter-token latency objectives. The unit of
optimisation is the whole request workload (cache reuse, scheduling, memory
movement, execution), not one forward. Evidence for the principle: fixing
cross-turn prefix reuse took a recorded 240-turn agent workload from 549 s to
312 s on the same card (#347); native decode attention cut attention time per
token from 2.06 to 0.58 ms (#350).

Model crates describe the computation and the state they need; the shared
runtime decides scheduling, allocation, placement and execution. A one-off
optimisation inside one engine is debt unless it lands as a shared mechanism.
Kernel selection and rooflines belong to `kernel-performance.md` and `probe.md`;
machine facts to `gh200.md`; this ledger references them rather than restating.

Qwen3 decodes speculatively only through the scheduler (`model::serve::speculate`
over the engine's `RowsForward`); its own single-sequence `Engine::spec_decode`
loop is gone, and the conformance suite's `speculation_equals_plain_greedy`
holds the engine at both KV tiers. `crates/qwen3/tests/it/serve_replay_pins.rs`
pins a mixed concurrent workload (adapters, seeded draws, a stop, a cancel,
speculation, exact decode) for restructurings of the serving path.
Every prefix cache counts its own reuse: `model::paged::PrefixCache` (block
chains) adopts and counts in one call (`adopt_into`, `stats`), as
`SnapshotPrefixCache` does on lookup, so no engine keeps counters beside it.

## Needs a GPU run or hardware

- Qwen3.8-27B-FP8: `--exact-decode` makes a repeated single request
  deterministic (speculation off) but a request beside 7 others still diverges
  (token 25-126, log-probability delta up to 0.04) and 8 identical concurrent
  requests give 3-4 distinct outputs, at 0.32-0.35 of the default throughput.
  Needed: FP8 projections and the head on a fixed split and summation order
  independent of the row count, selected through `select`'s capability and the
  autotuner (a candidate that declares row-count invariance), not a per-model
  branch; then the end-to-end gate of #358 (one request's tokens and per-token
  log-probabilities unchanged while co-batched) on this checkpoint, with the
  throughput cost measured.
- The decode of the Qwen3.8 FP8 resident is not one rounding across row counts
  (#520, #447): the tuned FP8 table takes E4M3-activation tensor-core
  candidates from 17 rows (two 9-16 row classes too) and mixes two bf16 weight
  roundings (`dq_stream`/`dq_wgmma` round `code * scale` to bf16, `gemv_f16`
  keeps the scale out of the operand) within a class; the dense bf16 products
  change activation rounding between 1 row (f32 GEMV) and more. Needed: each
  candidate's operand rounding declared as its `Input`, and a
  row-count-invariant regime that holds one per op. The remaining 2.6e-3 of
  the fixture's score/decode gap with every FP8 product on one candidate is
  not isolated.
- The launch workspace is calibrated on one model and one card; a second
  measurement (Qwen3 at 64 rows on a 24 GB card) would tell whether depth
  times width is the right scale.
- pre-existing, not caused here:
  `qwen35/tests/hf_fp8_conformance.rs::the_hf_fp8_engine_conforms` fails its
  batched-equals-alone property at the base too (`[0, 36, 33, 45, 62, 63]`
  against `[5, 48, 20, 9, 50, 5]`)

## Not started (outside this release)

- One host sampler for Qwen3: `qwen3::sample::sample_logits` (the
  single-model `generate_kv` path) draws by inverse CDF in vocabulary order
  over a `top_k` threshold that keeps ties, where `model::serve`'s
  `sample_logits_row` draws in rank order over exactly `top_k` tokens; moving
  it onto the shared sampler changes seeded streams (a behaviour change to
  state, not a refactor). The host argmax has one NaN rule (least likely) in
  `hostmath::argmax_row`, which the scheduler, `qwen3::sample` and gpt2 call,
  and in `data::sample` below it; about fifteen model crates (bench, decide,
  decisions, deepseek2, glmdsa, huginn, kronos, mirage, modelopt, npu, ouro,
  qwen3asr, nemotronasr, ricursive, two binaries) still keep a private
  argmax to fold onto it.
  `qwen3::serve::Engine::generate_greedy` stays as the engine's host-head
  greedy reference (tests, `qwen_bench serve-accuracy` and `serve-calls`).
- Where the remaining batched cost goes is not profiled. Candidates: the
  single-sequence split count gives every row the alone-row's workgroup count
  in the int8 attention (most splits idle at these lengths), and the pinned
  int8 GEMV replaces the tile the autotuner picks at 16 rows. An nsys run of
  each arm is the next step.
- Prefill attention: `paged_flash_prefill_i8` at 4 % of the fp32 peak is half
  of a 2K TTFT on a P40. A native Pascal prefill attention (fp32, no tensor
  cores) is a kernel project, not a selection fix.
- Batched fp32 GEMV above 4 rows re-reads the weights once per 4-row block: m
  = 16 reaches 120-150 GB/s of weights (about 45 % of the measured DRAM rate),
  m = 32 50-80 GB/s. Single-pass 8- and 16-row instances measured slower (16
  rows: 409-480 us at gate/up against 193), consistent with register pressure;
  not inspected with counters (`ncu` counters need host admin on the profiling
  host).
- The decode-regime bound `DECODE_REGIME_MAX_ROWS` = 32 sends 33..64-row
  products (short prompts' prefill rounds at C = 16) to the split-K tiled
  GEMM, 19 % of a C = 16 run.
- Small per-layer kernels (13 % of single-stream decode device time) are
  launch-sized on Pascal: fusion candidates.
- The window boundary still costs the card a readback, the SSE write and the
  metadata upload (1-2 ms a window idle, up to 20 ms under host contention),
  and launching a 509-node graph costs the host about 2 ms on a P40.
- the serving process's one core (2026-11-16, gpu3, Qwen3-4B through `brain
  serve --max-batch 64 --kv-cache f32`, 64 closed-loop chat completions of 300
  tokens, nsys `-s cpu -b dwarf` under `setarch -R`): it is the scheduler
  thread, busy about the whole window at greedy (4338 tok/s, the card busy 70
  % of the serve window by its kernel timeline, 254 decode iterations in 14.5
  s, 615k kernels: about 2400 launched one by one per iteration, 225 graph
  launches in all). Of its samples, about 9 % spin in `cuStreamSynchronize`,
  about 6 % are `cuLaunchKernel(Ex)` (with `sched_yield` inside when the
  launch queue is full), the submission signature (`SubmitSig`, built and
  hashed per submission) and its allocations a few %, a quarter unresolved.
  The per-step text (each library product's descriptor formatted into the
  graph signature and its name formatted into the step's lowering) is gone
  (`LibraryGemm::identity`, an interned `label`); A/B pairs (base, new, base,
  new; greedy and temperature 1) measured no change beyond the noise
  (4434-4574 against 4536-4538 tok/s greedy, 92 % of a core either way). The
  cause: `Engine::run_batched_submit` recorded a decode step only up to the
  decode regime's 32 rows, so every step of a wider batch (each sub-step of a
  greedy window included) built and launched its dispatches one by one.
- the card at about 92 % busy at 64 streams over HTTP, not 95 %: an iteration
  with a prompt waiting decodes one token (no window beside prefill), and each
  window boundary costs a readback and the host's accept and admission
- `--exact-decode` and adapter rows still take the eager keyed head on the 27B
  (not recorded)
- a round width measured for the dense Qwen3 engine: whole prompts are about 8
  % faster at 32K on the 4B but cost the 8B half its fleet pool on a 94 GB
  card
