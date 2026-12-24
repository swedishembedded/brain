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
Every host greedy pick above `data` is `model::hostmath::argmax_row` (first
maximum, NaN least likely); `data::sample` keeps the same rule below `model`,
and the samples (SDK facade only) keep their own.

## Trace context

Every HTTP request reads `traceparent`/`tracestate` (`capability::trace_context::TraceContext`, a pure
value on `Invocation::trace`), is served under a span of the server's own and answers with that span in
`traceparent`. `apiserve::trace` leaves one `StageRecord` per stage (admission, queue wait, prefill,
first token, decode, stream end, cancel) in a bounded ring that `/metrics` lists as `request_stages`; queue
wait, prefill and decode are the scheduler's own `resources`. Open: the supervised-worker codec and D-Bus
do not carry the context; a stream that auto-fetches its model records from its first message, not from
admission; `tracestate` is carried on the invocation but not echoed.

## Many concurrent clients on one P40 (Qwen3-1.7B, 2026-12-23)

Measured with `brain perf run` on gpu0 of the two-P40 host (CUDA backend, release
build, Qwen3-1.7B as stored: bf16 weights, int8 KV); gpu0 had 310 MiB of foreign
memory, gpu1 21.5 GB (another session's server), the host was shared with other
sessions' builds and browser runs. Formal comparisons go through the root
`svenloop-tools perf compare` (interleaved A B A B, 3 repeats a side, its own
host and gpu0 leases); a comparison it marks invalid for host load says so here.

- Engine-direct sweep (`--target qwen:<dir> --workload interactive --output 128
  --max-batch 64 --ladder 1,4,16,32,64`, 64 requests a level, exploratory, one
  run): 17.4 / 54.0 / 77.2 / 81.4 / 127.9 output tok/s; TTFT p99 0.52 / 0.61 /
  3.4 / 8.0 / 20.0 s; inter-token p99 222 / 281 / 695 / 1253 / 630 ms. No level
  meets the `interactive` SLO, the host thread is mostly idle (1 m 48 s user CPU
  in a 15 m 42 s run) and the card is busy: the engine is GPU-bound.
- Where the card's time goes (nsys 2024.6 `--trace=cuda --cuda-graph-trace=node`,
  `serve` at concurrency 16, 64 output tokens): of 38.8 s of kernel time,
  `brain_matmul_gemv_w_bf16` (decode linears) is 71 % and
  `brain_matmul_reg3_w_bf16` (prefill linears) 26 %; attention, norms and the
  rest are under 3 % together. Per launch the GEMV moves its weights at 28-32
  GB/s (q/k/v: 16.8 MB in 0.60 ms; gate/up: 50 MB in 1.76 ms; head: 622 MB in
  19.6 ms), against the card's measured 226 GB/s, with about 10 rows a step:
  even counted with a re-read per 4-row block it is under half the roof. The
  cause was selection: the bf16/f16 GEMV registers as `matmul_gemv#w=bf16`,
  which the upgrade table (keyed on `matmul_gemv`) never reached, so it ran the
  shared-memory accumulators the register sibling replaced for f32.
  `gpu_core::upgrade::upgrades` now carries the storage-tier rows (bit-identical,
  `gemv_reg_upgrade_storage.rs`). Device-timed A/B at the 1.7B decode shapes
  (k x n = 2048x4096, 2048x12288, 6144x2048, best of 20, gpu0): bf16 3.7-4.4x at
  1-2 rows (60-66 to 231-263 GB/s), 2.1-2.6x at 4, 1.7-1.8x at 8, 1.4-1.5x at
  16-32; f16 3.2-3.8x down to 1.4x. End to end (`serve --target qwen:<dir>
  --concurrency 16 --requests 32 --output 64 --max-batch 64 --seed 5`,
  interleaved 3 a side, valid; gpu0 idle with 310 MiB foreign before and after
  every run): 56.26 to 76.93 output tok/s (+36.8 %, 90 % interval +20.65 to
  +20.71 tok/s), end-to-end p50 15.29 to 11.76 s, TTFT p99 6.28 to 5.58 s,
  inter-token p99 1265 to 1034 ms; every spread under 0.1 %. The same sweep
  as above, one exploratory run: 55.7 / 123.5 / 115.5 / 119.0 / 149.8 tok/s at
  1 / 4 / 16 / 32 / 64 streams, inter-token p99 at one stream 222 to 63 ms;
  past 32 rows a step leaves the GEMV for the tiled GEMM, so 64 streams gain
  least. Open: the register kernel's time grows
  with the row count past 4 rows (31 GB/s of weights at 16 rows).
- Prefill of a bf16 checkpoint: the card reads about 570 prompt tokens a second (a cold 1024-token prompt: 1.80 s to
  the first token; `brain perf run latency --target qwen:<dir>`, input 1024, output 1) and every closed-loop level of the
  http sweep from 4 streams up plateaus at 3.3 requests a second of 32-word prompts: prompts, not decode, set the
  capacity. nsys (`--trace=cuda --cuda-graph-trace=node`, 8 requests, 256-row rounds): `matmul_reg3_w_bf16` is 82 % of the
  kernel time, in three shapes of 32, 64 and 192 workgroups (o/down, qkv, gate/up at two 128-row tiles) at 2.85, 2.85
  and 5.69 ms, which is 0.75-2.3 TFLOP/s against the card's measured 11.1; the flash prefill attention is 8.9 %. The
  tile grid is `ceil(rows/128) * ceil(n/128)`, so a 30-SM card runs one to two waves of 1-2 workgroups an SM. The fp32
  path splits the contraction to fill the card (`gemm_schedule`); the half-weight path had no split-K variant. It now
  dispatches `matmul_reg3_splitk#w=bf16`/`#w=f16` (the same kernel through the templater, `w[wi]` hoisted) and the fold
  when the occupancy rule of the fp32 fallback (288 workgroups) asks for more than one slice (`half_splitk_slices`; not
  for exact decode). Interleaved A B A B A B, 3 runs a side, all valid, spreads under 0.4 %: time to first token of a
  1024-token prompt 1806.6 ms (1801.8-1807.4) to 1336.7 ms (1336.2-1337.1), 26 % less. Numerics: the kernel matches
  the f64 oracle on the rounded weight at four shapes (`splitk_kernels.rs`); served scoring of the true continuation of
  six prompts of 40 to 1500 words, fp32 KV cache: largest log-probability difference between the builds 1.1e-4 nats a
  token (each build identical to itself between runs); with the default int8 KV cache the same pair differs by up to 0.38
  nats a token, because a rounding-order change of 1e-4 flips int8 quantization steps (greedy text of 3 of 6 long
  prompts diverged within 48 tokens), so the int8-cache engine's output is not stable under any change of summation order.
- Thinking replies streamed their reasoning a line at a time (#658): over HTTP
  (`serve`, concurrency 8, 24 requests of 64 tokens, seed 21) time to first
  token was the whole reply. `data::qwen_chat` now withholds only a possible
  framing newline or marker. Interleaved, 3 runs a side after a warm-up, on an
  idle host (busy cores 1.4 to 1.7 of 4.8 allowed, gpu0 at 0 % with 310 MiB held
  by others; every run valid): TTFT p50 16.33 s (16.32-16.33) to 3.92 s
  (3.91-3.92), p99 28.5 (28.2-28.6) to 15.0 s (14.9-15.3), every candidate run
  better than every baseline run; inter-event p50 3.20 s to 0.418 s, p99 7.59
  to 1.65 s; streamed text events 0.46 to 7.79 a second; end-to-end p50 and
  requests a second indistinguishable (16.32 against 16.32 s, 0.394 against
  0.395).
- One slow or abandoned stream reader held every request on its lane (#659):
  the stream queue's producer waited for room, and a batching lane calls every
  request's progress from its one decode loop. The producer no longer waits;
  memory is bounded by unread output and the stall deadline cancels a reader
  that took nothing. `backpressure.rs` pins it with a lockstep lane (the
  reading stream was still held at 15 s before, done well inside it after).
  Over HTTP with `--readers slow:1@2000,abandoned:1@20000,output:2048` beside
  48 measured requests (`serve`, concurrency 8, 64 tokens, seed 21),
  interleaved 3 a side, valid, gpu0 idle with 310 MiB foreign: the measured
  clients' requests/s 0.264 to 0.372 (+40.9 %), streamed text events 5.25 to
  7.35 a second, inter-event p99 2047 to 1776 ms, TTFT p50 4.08 to 3.90 s,
  TTFT p99 indistinguishable (16.6 against 16.9 s, interval spans zero). The
  same 8 streams without antagonists served 0.39-0.40 requests a second (24
  requests, the scanner comparison): what remains is the antagonists' own
  share of the batch.
- The served path (`--target http:qwen:<dir>:<tokenizer>`) measures what an
  in-process engine target cannot: chat-template rendering, the stream scanner,
  the bridge and the SSE stream. `--readers` keeps slow or abandoned readers
  beside the measured requests.

## Fair sharing of decode slots between callers (Qwen3-1.7B, 2026-12-24)

`brain perf run tenants` (http target, gpu0 of the two-P40 host, CUDA, release build; 12 requests of 32 tokens per
ordinary caller, a short-prompt and a long-prompt caller of two streams each, beside one caller keeping 96 streams of
48-word prompts open against the 64 decode slots). Before, a free slot went to the oldest waiting request whoever sent
it, so the ordinary callers waited behind the aggressor's whole queue: time to first token p50 56.5 s (short) and 56.9 s
(long) against 0.80 s and 2.61 s alone, e2e p50 65.6 and 67.1 s, worst p99 slowdown 30.8x. `residency::fairshare` now
orders the next starts of a batching group by the token budget each caller holds in the group's running jobs (prompt
bytes / 4 plus the reply the request may produce), the oldest job of the caller holding least first, among the inbox's
and the queue's jobs together (`refill_open_groups`, `GroupFeed::take`, the group's first claim); a job left out goes back
to the queue with its place and deadline. Interleaved A B A B A B (3 runs a side, every run valid, seeds 101-103, gpu0
with 310-331 MiB of foreign memory and no other process of ours; the host was otherwise quiet; spreads under 1 % of the
median): TTFT p50 2.62 s (short) and 5.14 s (long), p99 3.36 s and 9.15 s, e2e p50 11.4 and 14.8 s, worst p99 slowdown
2.9x; the aggressor's TTFT p50 is the same (about 57-59 s), its requests in the loaded phase 600 to 186 because the phase
ends when the ordinary callers finish (wall 414 to 145 s), and the short caller's inter-token p99 grew 1296 to 1648 ms
(its requests now run in the full batch). `late_join_model.rs` checks the protocol with the inbox's jobs returning to
the queue; `a_quiet_caller_starts_ahead_of_a_loud_callers_queue` is red under arrival order.

- Abandoned requests were read in whole before anyone noticed (Qwen3-1.7B, `brain serve` on gpu0, 48 streams of
  128-word prompts, every connection reset 4 s in, while the prompts are being read): the server went on prefilling
  every one of them and was idle again 54.0 s later (3 interleaved runs a side: 54.02, 54.03, 54.12 s). The scheduler's
  per-iteration pass skipped a request that had no generated tokens yet (`llmserve` `Group::pump` took the cancel check
  from the token stream), so a cancelled request was concluded only after its prompt was read and its first token
  decoded. It now asks every open request, so the same run is idle after 0.94, 1.04 and 0.94 s. A reset in the
  decode phase (25 s in) released in 1.27 s before the change. `cancel_waiting.rs` is red under the old pass.
- A worker-hosted Qwen3 was never placed on a free 24 GB card: `brain serve --worker-hosted qwen3` sized the model to the
  card less the reserve, then charged its worker's device context on top, so Qwen3-1.7B was `UNSERVABLE` at 22248 MiB
  against 22057 MiB and every request waited out the admit deadline. The hosted model is now sized to the card less
  that context (`beside_worker`). Kill test on gpu0 (one run, valid, gpu0 idle with 331 MiB foreign): 16 streams in
  flight when the worker was killed with SIGKILL each ended with an explicit error event 0.4 s later naming the lost
  worker, the card was quarantined until its probe passed, and the first fresh request was answered 7.4 s after the
  kill (a cold rebuild of the model in a new worker, 6 s of it); the next 4 requests ran as before.
- Closed (security, 2026-12-24): the prefix cache was keyed by adapter namespace and tokens, so a caller could learn by its
  time to first token, its reply's `cached_tokens` or the wait of a request held for an in-flight prefill whether another
  caller sent a prompt. KV reuse is now confined to a security domain (finding 660): `model::paged::KvScope` is a
  `KvDomain` plus the adapter namespace, which stays the adapter's identity in the bank. The domain is the caller scope
  the surface stamps (`Invocation::scope`, what fair-share tells callers apart by), interned per scheduler
  (`Scheduler::domain_of`) and carried on the request (`Submission::domain`) and on the sequence's block table; an empty
  scope, so a one-key server, the command line and D-Bus, is the one shared domain. Every cache keys by it: the block-chain
  and snapshot caches, the ring, GGUF, looped and qwen4exp entry lists, the in-flight sharing hold, the swapped-out table
  and the router's affinity chain. Pinned by `serve_prefix_domains.rs` (no adopted block was filled by another domain,
  the same domain still hits, the default domain unchanged), `serve_inflight_prefix.rs` (no wait for another domain's
  prefill), the conformance property `security_domains_never_share_kv` that every engine runs, and
  `named_callers_never_share_cached_prompts_through_the_real_http_router`; each is red with every scope mapped to the
  shared domain. Cost on one tenant, `throughput` with the `shared_prefix` workload on `qwen-synth:2x128x4x512` (CPU,
  1024-token prompts, 8 new tokens, 32 requests, seed 7, host load average 3 to 4.5 on 48 cores, run under the host
  lock), baseline `552fd60e15` against this change interleaved A B A B, 6 repeats a side: prefix hits 33264 of 34816
  looked-up tokens and 64 cached blocks in every run of both builds, so the reuse benefit is identical; wall time median
  4.92 s against 5.10 s (spread 4 %, ranges overlap, 4 of 6 pairs slower), output tokens a second median 52.0 against
  50.2, time to first token p50 2.79 s against 2.85 s: indistinguishable at this repeat count. Open: under pool pressure
  the caches still evict least recently used first whoever filled the block, so one domain's flood of long prompts pushes
  another's cached prompts out (a slower recompute for the victim, nothing visible to the flooder); a per-domain bound
  needs the eviction order of each cache kind (blocks, snapshots, engine lists) to share one accounting. The
  server-wide `/metrics` and `/health` counters add up every caller and are unchanged. The router's own affinity
  record (`apiserve::route`) is not scoped by caller: it only picks an upstream, whose cache is isolated.
- Where the remaining wait is: with 64 slots all held by decoding aggressor requests, the engine's prefill is serial at
  about 500 prompt tokens a second (a cold 1226-token prompt: 2.4 s alone, 4900 tokens: 11.5 s), 15 % of the fp32 peak.

## Overload, mixed callers and faults over HTTP (Qwen3-1.7B, 2026-12-24)

One exploratory run of each scenario (`brain perf run <scenario> --target http:qwen:<dir>:<tokenizer>`, 32-word prompts
and 32 tokens unless said, gpu0, CUDA, release build; gpu0 held 310-331 MiB for another process and the host was shared
with other sessions' runs), before the changes above except where a figure names one.

- `sweep` (64 requests a level, 1 / 4 / 16 / 32 / 64 streams): 1.1, 3.3, 3.3, 3.3, 3.3 requests a second, time to first
  token p99 0.48, 0.53, 1.8, 6.3, 15.3 s, inter-token p99 66, 261, 586, 543, 543 ms. Throughput is flat from 4 streams
  up: prompt reading is the capacity (see the prefill entry above), the rest of the curve is queueing.
- `mixed` (16 streams, the four default classes scaled to 32-token replies): slowdown against each class alone 13.2x
  (interactive), 4.5x (rag), 16.0x (agent), 17.4x (batch); Jain fairness over goodput 0.25, no class inside its
  contract. With one caller per class the `tenants` scenario above is the isolation measurement.
- `overload` (capacity 1.31 requests a second, offered 0.5 to 4 times that, 64 requests a rung): nothing refused at any
  rung, queue time p99 0.3 s rising to 5.0 s at 4x, and no goodput at any rung because the 50 ms inter-token contract
  of `interactive` is missed at half capacity already. The queue is bounded by the edge (`edge_concurrency`, 256 here: past
  it a request is refused with 503) and by the admit deadline (429); a rung of 64 requests never reached either, so
  the explicit refusal under sustained overload was not exercised in this run.
- `soak` (198 s, 8 samples): host resident memory 436.7 to 437.1 MB, no errors, time to first token p99 about 1.0-1.1 s
  after the first sample (which pays the warm-up); too short for an hourly trend (600 s needed).
- `cancel` (engine direct, synthetic weights of the 1.7B shape): 3 cancellations at the queued, prefill and decode stages
  left 0 leaked blocks and no neighbour harmed; the HTTP disconnect path, which this scenario cannot reach, is the
  cancellation entry above (found and fixed). `kvcache` on the same target reports a 6-block usable pool and 1200 stalls,
  which describes that scenario's pool sizing and not the server's.
- `frontend`: the host stage that costs most is tokenising, 165 us a request of 257 tokens; the host needs well under one
  core per saturated card.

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
  state, not a refactor).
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
