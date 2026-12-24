# Benchmarking your setup (`brain perf`)

`brain perf` measures how brain performs on the hardware in front of it:
latency, saturated throughput, and behavior under a realistic arrival of
requests — plus a way to compare a result against a saved baseline over
time. It is distinct from `brain bench`, which asks whether a model
architecture learns a task; `perf` asks how much correct work the engine
delivers per unit of hardware, memory, and time.

## What it measures

Every `perf` run reports against the same few axes, regardless of which
model or scenario you're running:

- **Latency** — time to first output artifact (a token, a detected frame, an
  audio chunk, a denoise step — whatever the model's natural unit is) and the
  time between subsequent artifacts, as full percentile distributions
  (P50/P95/P99), not just an average.
- **Throughput** — output artifacts per second under saturation, and
  "goodput": how much of that throughput still lands inside a declared
  latency budget.
- **Serving behavior under load** — what happens at a given request
  concurrency over the real transport, not just in a tight in-process loop.
- **Correctness** — every run carries a validity gate against a reference;
  a run whose output drifted outside tolerance is marked invalid and
  excluded from comparisons, so a "faster" result can never quietly also be
  a wrong one. Where a target genuinely cannot check itself, the result is
  labelled unverified rather than counted as verified (see Self-verification
  below).

Every result records the hardware it ran on (device, backend, adapter
string, core count, RAM) so a result from one machine is never silently
compared against a result from another.

## Basic usage

```bash
brain perf list                              # registered scenarios + targets
brain perf run <scenario> --target <spec> [--workload W] [--seed S] [--out F] [--smoke]
brain perf compare results/perf-*.json       # leaderboard across saved runs
brain perf gate <candidate.json> --baseline <baseline.json>   # regression check
```

`<scenario>` is one of `latency`, `throughput`, `serve`, or `sweep` (a
concurrency ladder); `longctx` has its own section below. `--target` names what to measure, e.g.
`qwen-synth:28x1024x16` (the real serving engine on randomly-initialized
weights of that shape — no checkpoint needed, good for hardware comparison)
or `qwen:out/qwen.safetensors` (a real checkpoint). Run `brain perf --help`
for the full list of target specs (one per served model family). A `qwen:`
target reads each prompt in one round and sizes its KV pool for `--max-batch`
whole requests, cut to what the first selected card holds beside the weights
and that round (the run says so when it cuts it); a card that cannot hold one
request beside them refuses the run before loading.

A decoder target decodes greedily unless the run names the request sampling
fields: `--temperature T` (and `--top-p`, `--top-k`, `--min-p`, which keep the
served API's defaults when not given) draws every request's tokens under them,
each request from its own workload seed, and the artifact records them in the
target's config. A target that cannot sample refuses the run.

`--readers slow:<N>@<ms>,abandoned:<N>@<ms>[,output:<N>]` keeps antagonist
streams open beside the measured requests of an `http:` target for the whole
run, each reopened when it ends: slow readers take one body chunk per `ms`,
abandoned ones take their first chunk, then nothing for `ms`, then hang up. The
measured requests read as fast as the server writes, so comparing their latency
and goodput with and without antagonists (or between two builds under the same
ones) shows whether one client's reading speed reaches another's stream. The
artifact records the readers in the target's config and what they did in its
counters; a target without a stream a client reads refuses the flag.

`tenants` (`--aggressor <N>`, with an `http:` target) runs two ordinary callers, a short-prompt one and a long-prompt
one with two streams each, first alone and then beside one aggressive caller that keeps `N` streams open (default 96),
every traffic class presenting its own caller's key. Each phase draws its own prompts, so none is answered from the
prefix cache. The artifact reports each caller's first-token, inter-token and end-to-end latency in both phases and
the ratio between them, how many of the aggressor's requests the server refused, and Jain fairness over the ordinary
callers' request rates.

`qwen35:<gguf|hf-dir>[:kvf32|:kvbf16|:kvint8]` measures the released Qwen3.8-27B GGUF (or a HuggingFace directory such as `Qwen3.8-27B-FP8`, every tensor held as the release stores it)
end to end through the shared scheduler. The engine is built by the same code
`brain serve` runs, so weight tier, context, KV pool, prefix slots and
speculation are what the server would pick for the cards `--device` allows;
the optional suffix pins the KV cache storage. Goodput, TTFT, prefix-hit rate,
free KV blocks and swap counters in the artifact are therefore the served
behaviour. It needs GPUs and refuses (naming the file) a missing checkpoint.

`qwen35moe:<gguf>[:kvf32|:kvbf16|:kvint8]` does the same for the Qwen3.6-35B-A3B
GGUF on the first `--device` card, through that model's own serving engine
(context 8192, 16 resident sequences; int8 weights unless `--weight-format`
names another tier, and an f32 KV cache unless the suffix names one).

`ouro:<checkpoint>` measures a looped decoder (an HF Ouro directory or a brain checkpoint, a from-scratch model
included) through the shared scheduler, sized as `brain serve` sizes it: one sequence holds at most the model's
positions, and the KV pool and the decode batch are planned from the first `--device` card's usable bytes (the
batch at least `--max-batch`). Every running sequence decodes in one batched step.

`inkling2:<dir>[:ctx<N>][:kvf32|:kvbf16]` measures a pulled Inkling 2 directory (the expert banks as published, NVFP4
and MXFP8) through the shared scheduler on the first card `--device` allows, built by the same code `brain serve` runs:
f32 K/V unless the suffix names bf16, a context of 16384 tokens unless `:ctx<N>` caps it (`brain serve --ctx`; the
pool holds `--max-batch` such contexts, so a short cap keeps a batched decode run small and a long one lets a 32k
prompt in) and `--max-batch` sequences at once.

`--smoke` shrinks a run to a few seconds, useful for a quick sanity check
rather than a real measurement.

## Long context (`longctx`)

`longctx` answers what one GPU sustains on one model at a long context. It is
the same scenario for every model family that implements it, so two families
are measured by identical code and their artifacts compare:

```bash
brain perf run longctx --target qwen35:/path/to/model.gguf \
    --context 131072 --ladder 1,2,4,8,16 --prefill 1024,4096,16384 --steps 8
brain perf run longctx --target qwen:/path/to/Qwen3-8B --context 32768
```

Targets: `qwen35:<gguf|hf-dir>[:kvf32|:kvbf16|:kvint8]` for the Qwen3.8 GGUF resident
(int8 weights, as released; the suffix picks the KV cache storage, f32 when
absent), and `qwen:<weights>[:kvf32]` for the Qwen3 paged serving engine, its
weights at the tier `brain serve` serves the checkpoint at on that card (the
stored precision, int8 only where it does not fit) unless `--weight-format`
names one.
The planner charges the KV tier's real bytes, so the batch the sweep can reach
at a long context, and the out-of-memory boundary it records, move with it.

A long-context decode step on a card other processes share is better priced by
kernel DEVICE time than by wall clock (the host records ~1250 dispatches per
step and another tenant's CPU load stretches that): `qwen35_decode_profile <gguf>
8 --context 131072 --batch 4 --kv int8` prints the wall and device ms per step,
the aggregate tokens per second, the weight bandwidth reached and the per-kernel
device ms per step (`--device` and `--backend` pick the cards and the API), and `cargo test --release -p brain-model --test
kv_tier_decode_bench -- --ignored --nocapture` times one attention layer per KV
tier, interleaved min-of-N, against the triad.

`--kernels` adds, for every batch size, a per-kernel profile of its decode steps
on the device: the kernels ranked by device time, rolled up into the phases of a
step (linear, experts, attention, recurrent mixer, norm/epilogue, sampling) with
launches per step. It is the same report for every model the scenario serves.
Each kernel is timed on its own, so the table ranks kernels rather than adding up
to the step's wall time, which stays the measurement. For the timeline itself and
per-kernel hardware counters, run the same command under the vendor's profiler
(Nsight Systems and Nsight Compute on NVIDIA): the serving loop marks its steps
and phases as named ranges there.

It reports, in one artifact and one table:

- **Prefill** - real, cold prefill of each `--prefill` prompt length into one
  sequence, as seconds and tokens per second (omitted unless `--prefill` is
  given).
- **Single-stream decode** - batch 1 at `--context`.
- **Batched decode** - for each `--ladder` batch size: milliseconds per step,
  total and per-stream tokens per second, the bytes the planner needs and the
  device memory the driver reports in use. Batch 1 is always measured. The
  default ladder doubles from 1 to 256.
- **Maximum sustained throughput** - the best total rate over the ladder.
- **Out-of-memory boundary** - the sweep stops at the first batch size whose
  weights plus per-sequence caches do not fit in GPU memory (or whose load
  fails) and records the needed and usable bytes, plus the largest batch size
  the planner still admits between the last measured size and the first that
  failed.

The scenario is GPU only. Nothing is spilled to host memory, and the artifact
records `host_offload: false` together with the backend, devices, weight tier,
KV precision, context, step count and the usual build and environment
fingerprint.

**The decode context is synthetic.** Prefilling `--context` tokens for every
sequence of a batch would take far longer than the measurement, and decode cost
depends on how many cached keys and values there are, not on what they hold. So
decode steps run at a real position over fresh caches: the kernels, memory
traffic and cache sizes are those of a real context of that length, the logits
are meaningless, and the artifact says `context: synthetic`. Prefill timings
are always real. Run on an otherwise idle GPU: a GPU shared with other work
measures the sharing.

`--smoke` shrinks the run to a short context, two batch sizes and two timed
steps, and marks the artifact as smoke so it is never compared against a full
run.

## Measuring a running server (`perf served`)

`brain perf run` drives an engine in process. `brain perf served` is the view of a caller: it sends the requests an
agent runtime or an ingestion job sends to a `brain serve` that is already running, over the OpenAI-compatible API,
and times them from the client. It reads nothing from the environment: the server, the model and the workload are
flags.

```bash
brain serve --openai 8080 --api-keys-out /tmp/keys.json &        # the server, on the cards you chose
S="--url http://127.0.0.1:8080 --model Qwen/Qwen3-8B --api-key-file /tmp/keys.json"
brain perf served chat       $S --streams 1,8,16 --tokens 128   # tokens/s per stream and together
brain perf served toolcall   $S --turns 6                        # agent turn latency, auto and forced
brain perf served structured $S --runs 3                         # decode cost per token with and without a schema
brain perf served embed      $S --model Qwen/Qwen3-Embedding-0.6B # passages/s: sequential, batched, simultaneous
brain perf served ocr        $S --model deepseek-ai/DeepSeek-OCR --page page.png --concurrency 1,4
```

Each run prints one JSON document: `conditions` (URL, model, client start and finish time in UTC, the server's
`/v1/health`, and the model's card with the devices and backends it runs on), `parameters` (the workload as sent:
concurrency, token budgets, passage count and characters, page files and sizes) and `results`. The rules are the suite's:
a figure the server did not report (`brain.resources` is the scheduler's, and not every model reports it) is `null`,
never `0`; a request that did not answer counts as `failed` with its reason and stays in the denominator; a run in which
no request answered exits 1. `chat` generates to the token budget past end-of-sequence (`--ignore-eos false` for a
model that does not take the field), so every stream does the same work.

`embed` sends the committed passage set `crates/perf/passages/served-sv.txt` (64 Swedish sentences, so two runs
measure the same input; `--passages FILE` substitutes one of your own, one passage per line). Each form runs
`--rounds` passes; the first builds the server's state for each input length, so the headline `passages_per_s` is the
median of the later passes and every pass's rate is listed. Run one model per server and one workload at a time on
a card: a figure taken beside another job on the same card is a figure of that contention.

## Comparing over time

Each run writes a JSON artifact under `results/`. `brain perf compare`
reads a set of these and prints a leaderboard, refusing to rank runs whose
artifact unit differs (comparing tokens/s against frames/s is meaningless)
or whose correctness gate failed. `brain perf gate` compares one candidate
artifact against a saved baseline and fails if throughput drops, or latency
rises, past a floor — useful for catching a regression before it ships.

Without `--seed`, a run draws a random workload seed, prints it to stderr and
records it in the artifact (`workload.seed`). `gate` refuses a candidate whose
seed differs from the baseline's, naming both, because two different request
streams are two different workloads: re-run the candidate with the baseline's
seed (the `scripts/gates/*-perf-gate.sh` scripts do this themselves).

Because results are just JSON files, you can diff them, graph them, or keep
a history of them in your own tooling — `perf` doesn't lock you into a
particular report format.

## Self-verification

A benchmark that doesn't check its own output rewards optimizations that
quietly break the model, so after measuring, a target re-runs the same small
set of requests two independent ways through the same engine (one at a time
versus all in flight together) and demands the outputs agree exactly. That
is what catches a batching, scheduling or serving-path change that made
things faster by computing something else. A run that disagrees is written
with `valid: false` and excluded from `compare` and `gate`.

Determinism is measured, not assumed: if the same request answers differently
on two sequential runs, the model is genuinely stochastic, so there is nothing
to compare and no verdict is recorded. That case, and any target with no way
to check itself, leaves `correctness.passed` as `null`, and `compare`,
`gate` and the single-run report all say so by name. **Unverified is not a
passing gate**; it means nothing tested that these numbers came from the
right computation.

A run in which no request completed measured nothing: it is written with
`valid: false` and an `invalid_reason` that counts the rejected and failed
requests and quotes the reasons the engine gave (for example a prompt longer
than the engine's per-sequence context). In any run, refused and failed
requests are counted in `performance.rejected` and `performance.failed`, their
distinct reasons sampled in `performance.rejections` and `performance.errors`,
and the terminal report prints them on their own lines beside the rates.

## Makefile shortcuts

```bash
make perf                    # core scenarios (latency, throughput, serve, sweep) on the current device
make perf/scenario/<scenario>         # one scenario, e.g. make perf/scenario/sweep
make perf/compare            # leaderboard over everything in results/
make perf/smoke              # every scenario shrunk to CI-sized runs
```

See `brain perf --help` for the complete set of flags and target specs.
