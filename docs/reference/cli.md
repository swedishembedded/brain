# The CLI

Every capability of brain is reachable through the single `brain` binary,
using one grammar for every architecture:

```
brain <verb> <architecture> [options]
brain <architecture> <verb> [options]
```

Both orders are the SAME command - `brain train gpt2 ...` and `brain gpt2
train ...` dispatch identically. There is no separate alias table to drift
out of sync: one resolver (`crates/cli/src/resolve.rs`) reads both orders
against the one canonical architecture registry (`crates/arch`).

## Discovering what's there

### `brain caps`

Lists every architecture and its action manifest - what it can do, and what
parameters each action takes:

```bash
brain caps                 # every architecture brain knows about
brain caps <architecture>  # one architecture's manifest in detail
```

This is the discovery mechanism: it reflects an architecture's real,
declared capabilities, not documentation that can drift out of sync with the
code. Toy architectures (`toymoe`, `toypid`, `toyseq2seq`,
`toyautoencoder` - brain's own tasks, no upstream reference) are excluded
from this listing; they're real, gradient-checked, and reachable by name,
just not part of the public model surface.

### Standard verbs

Every architecture that supports it accepts these, regardless of whether it
also has arch-specific long-tail flags:

| Verb | What |
|---|---|
| `infer` | run a forward pass - the canonical inference verb. Auto-fetches default weights when none are given, for architectures with a known small default checkpoint (`brain caps <id>` shows whether one exists). |
| `train` / `finetune` / `eval` | training lifecycle |
| `bench` | the architecture's own benchmark |
| `import` / `export` | one-time checkpoint conversion |

`qwen3 toy --out DIR [--seed N] [--store-layout true]` (an action of `samples/models/qwen3`) writes a tiny randomly initialised chat checkpoint (2 layers, 32 wide, a
byte-level tokenizer and a bare chat template; the same seed writes the same weights) that trains and samples on
the CPU in seconds: the base a consumer's tests use when they need no real weights. Put the directory in a model
store, or write it there directly with `--store-layout true --out <models-dir>/local/<name>`, to serve it or train a
job on it by name.

An architecture with no dedicated CLI module dispatches the action name
directly as the verb - `brain caps` prints the exact list. For example:

```bash
brain scrfd detect --in image=photo.ppm --json
brain infer scrfd --in image=photo.ppm --json     # identical, verb-first order
```

Architectures with their own dedicated flags and a longer verb vocabulary
(`gpt2`, `qwen3`, `qwen35moe`, `qwen4exp`, `glmdsa`, `lfm2`, `yolov8`,
`zipdepth`, `flux2`, `worldmirror2`, `splat`, `qwen3omnimoe`,
`toypid`, `toymoe`) are documented in full by `brain help` and
`brain <architecture> --help`; every other architecture (`brain caps` lists
them all - `s3dit`, `fastvlm`, `qwen3vl`, `sam1`, `sam2`, `scrfd`, `arcface`,
`vqgan`, `codeformer`, `rrdbnet`, `clip`, `t5encoder`, `sdxlunet`,
`controlnet`, `pulid`, `instantid`, `autoencoderkl`, `deepseek2ocr`,
`nemotronasr`, `qwen3asr`, `qwen3tts`, `mimi`, `ecapatdnn`, `chronos2`, `fincast`,
`kronos`, `minimaxmusic3`, `genieredux`, ...) is reached the same uniform
way.

## Generic verbs (not about one model)

| Command | Purpose |
|---|---|
| `brain devices` | canonical GPU table (index, PCI bus, UUID, VRAM) + ambient device selection + how each pair of cards reaches the other (direct peer link or host memory, measured GB/s) - see [Hardware](../guides/hardware/choosing-hardware.md) |
| `brain doctor [--model <vendor>/<repo>]` | can a model be served here? checks the model store, the free disk, each GPU's free memory and, with `--model`, that model's weights, tokenizer and whether some card has room for it; loads nothing, exits 1 when a check fails, `--json` for scripts - see [Quickstart](../getting-started/quickstart.md) |
| `brain perf roofline` | measured, cross-accelerator hardware capacity report: every GPU `--device` selects (a card outside the selection is never opened), the NPU, and the CPU, streamed as each finishes. A GPU row is a probe, a GEMM on brain's best kernel at a large square shape (each checked against a reference first), a device-memory stream, or the host link (upload, readback, the GPU reading host memory) kept apart from device memory; a CPU row is the SIMD FMA rate or STREAM copy and triad over every allowed core. Each row shows the vendor's published peak beside it where the device is known; `--kernels` adds the graded kernel selection, its gap list and a pass or fail per slot, `--retune` re-measures that selection |
| `brain data` | dataset generation and tokenizers |
| `brain label` | caption a dataset with any vision-language model - see [Labeling a dataset](../guides/training/labeling.md) |
| `brain caps` | every architecture's action manifest - see above |
| `brain serve` | serve models over HTTP/D-Bus, or (with `--stdio`) run the event-driven stdio controller - see below |
| `brain perf` | performance: latency/throughput/serve/sweep runs vs. a baseline, `perf flops` (FLOP/OPS accounting) and `perf roofline` (measured hardware capacity) |
| `brain perf served` | measure a running `brain serve` from outside over its HTTP API: `chat` (tokens/s at N streams), `toolcall` (agent turn latency), `structured` (decode cost of a `response_format`), `embed` (passages/s over a fixed committed Swedish passage set), `ocr` (pages/s). Takes the server URL, model and workload as flags; prints one JSON document with the run's conditions |
| `brain perf flops` | offline/online FLOP and int-OPS accounting for a forward/backward pass, or for a whole image/video generation stage by stage (`--model flux2\|ltxv`) |
| `brain npu` | the generic ONNX tools for OpenVINO/NPU: `check` (op histogram and compile) and `bench` (latency); each model's own export, quantization and run are actions of its sample |
| `brain bench` | cross-architecture evaluation harness: `eval`, `scale`, `advise`, `compare`; and `collectives`, which times and checks all-reduce, all-gather, reduce-scatter and broadcast over the cards of a distributed job as one of its ranks and writes one result document (sizes, dtypes, p50/p99, algorithm and bus bandwidth, the NCCL network and channel paths, NIC octets, a correctness verdict; `--expect-network NAME` fails a run on any other network) - launched on a cluster by the [Slurm sample](../../samples/shell/cluster/slurm/README.md) |
| `brain pull <model>` | fetch a model's official weights into the model store, by canonical id or HuggingFace URL - see below |
| `brain models list` | architecture → provider repo → quantization: what's local, what's declared-but-not-pulled, size/fit/cost - see [Seeing what you have](../guides/inference/models-and-weights.md#seeing-what-you-have) |
| `brain models list-adapters` | architecture → base variant → LoRA adapter, with rank/alpha/dataset from the adapter's own card |
| `brain models info <model>` | one checkpoint's real tensor tree - name, dtype, shape, size; adapter tensors merged in |
| `brain models profile <model>` | price one already-pulled model now and cache the result - errors, never fetches, if it isn't pulled |
| `brain import FILE` | GGUF import with no architecture token - dispatches on the file's own `general.architecture` header instead of the command line |
| `brain quantize SRC` | the export direction: any safetensors/GGUF checkpoint to a quantized GGUF, with no per-architecture code at all (the same conversion a served `brain/train` `export` job runs) |
| `brain optimize BASE` | the weight format of every linear of a chat model, searched within a byte budget and accepted only on held-out measurements - see [Optimizing a model](../guides/serving/optimizing.md) |
| `brain lsa distill\|eval\|prefill` | latent sparse attention for any architecture whose engine captures its attention (qwen3, ricursive): distil an indexer against the model's own attention, evaluate indexers (attention retained, held-out loss), time dense against sparse prefill; replaces the `qwen_lsa` binary - see the [Qwen3 page](models/qwen3.md) |
| `brain edit BASE` | write associations (a subject and what a prompt about it should continue with, or stop continuing with) into a chat model's weights by a constrained solve, with no training run, scored before and after; writes a LoRA adapter - see [Editing what a model knows](../guides/training/editing.md) |
| `brain prune BASE` | remove the least important channels of a chat model's prunable dimensions and write the narrower checkpoint - see [Optimizing a model](../guides/serving/optimizing.md#removing-channels---brain-prune) |
| `brain speech-surgery BASE` | calibrate a Qwen3-TTS checkpoint on speech shards, apply a weight-surgery plan and write the narrower checkpoint in its upstream layout (`--profile` measures each edit alone); `--help` lists the plan's edits and options |

`models`, `flops`, `perf`, `bench`, `devices` and `roofline` sound similar but
answer different questions, and none of them subsumes another: `models` is
what you HAVE (an inventory, cache-only, fast even over a large store);
`flops` prices ONE model's forward/backward pass in detail, on demand (and -
naming a real checkpoint via `--weights` - feeds the very cache `models
list`/`models profile` read, so the two can never disagree); `perf` MEASURES
real latency/throughput against a regression baseline, correctness-gated;
`bench` asks whether an architecture learns at all, no hardware axis;
`devices` is the GPU table plus how the cards reach each other (one short copy probe per pair, cached); `roofline` answers "what can this
hardware do" - raw, model-INDEPENDENT compute capacity (FLOP/s, OP/s,
GB/s) for every accelerator on the box, beside what the vendor publishes for it -
which is the number `flops`' own "roofs" line and `perf`'s utilisation figures are
both graded against (never the published figure).
`models`'s size/cost columns read `devices`' device data and `flops`'s
pricing engine directly - never a second copy of either.

Run `brain <cmd> --help` (or `brain <architecture> --help`) for any
subcommand's full flag list - `brain help` and this page are the map, not the
exhaustive reference.

## What used to be here and isn't anymore

This CLI had a hard break, with no aliases kept, from an earlier one-command-
per-model-port shape:

- `brain do <model> <action>` is now `brain infer <architecture> ...` (or any
  other verb - `do` always meant "dispatch the generic typed action", which
  is now just what every architecture's own verb does).
- `brain run` (the event-driven stdio controller) is now `brain serve
  --stdio`.
- `brain import-gguf` is now `brain import`.
- `brain toypid ...` is now `brain toypid ...`.
- `brain capabilities` is now `brain caps`.
- The bare `brain train|eval|generate` (which meant the sparse-MoE toy task)
  is now namespaced: `brain train toymoe`, `brain toymoe eval`, etc.

In this release every model-specific command became its model's served
actions (`brain <model> <action>`, the same actions `brain serve` offers), and
applications built on one model became its Rust sample under
`samples/models/<model>`:

- `brain forecast predict|compare|serve|import|finetune` is `brain chronos2|fincast|kronos|timesfm3
  <action>`; the scenario battery and the JSONL server are actions of those samples.
- `brain federated ...` is the `split`/`train_expert`/`merge`/`assemble`/`verify`
  actions of `samples/models/toymoe`; `brain gradcheck` is `make test/gradcheck`.
- `brain npu chronos2|kronos|fincast|lfm|lfm-bench|deepseekocr2|omni` are the
  `npu-*` actions of the matching samples; `brain npu` keeps `check` and `bench`.
- `brain flops` is `brain perf flops`, `brain roofline` is `brain perf roofline`,
  `brain gguf inspect` is `brain models inspect`, and the `brain fetch` alias is gone.
- Per-model `BRAIN_*` weight and tuning variables are gone: a checkpoint is a
  `--<role> PATH` flag for one run or `brain serve --pin ARCH.ROLE=PATH` for a
  server, and a tuning knob is the action's own parameter or a generic serve
  flag (`--ctx`, `--max-batch`, `--sched-*`). A config file that still sets one
  is refused with its replacement.

## Fine-tuning

`brain finetune BASE --dataset FILE --out DIR [options]` fine-tunes a chat model of any architecture it has a
trainer for; `brain finetune --help` lists every option. Without `--lora RANK` it trains every weight; with it, a
LoRA adapter over the frozen base (`DIR/adapter.safetensors` and its training record `DIR/training.json`). The
objective the adapter is trained toward is `--objective`; each runs the same SDK pipeline as the training job of the
HTTP API (`brain::ChatFineTune`, `PreferenceFineTune`, `FeedbackFineTune`, `DistillFineTune`):

| `--objective` | Dataset | Options |
|---|---|---|
| `sft` (default) | `generic-messages-v2` chat JSONL, or raw-text `{"text": ...}` JSONL (one kind to a dataset) | |
| `policy-gradient` (or `--policy-gradient`) | rollout records with `reward` and `group` | `--algorithm`, `--ratio-clip`, `--kl-beta`, ... |
| `preference` | `generic-preference-v1` pairs (`--held-out` too) | `--loss dpo\|ipo\|simpo\|orpo`, `--gamma X` (SimPO's target margin), `--beta X`, `--nll-weight X`, `--keep-reasoning` |
| `feedback` (KTO) | `generic-feedback-v1` desirable and undesirable completions | `--desirable-weight X`, `--undesirable-weight X`, `--beta X`, `--keep-reasoning` |
| `distill` | chat records; the teacher scores their supervised turns | `--teacher base\|start\|adapter:FILE`, `--top-k N` |

With `--job-plan FILE --job-rank N --job-secret FILE` an `sft` or `policy-gradient` adapter run is one rank of a
distributed job: every rank is started with the same plan and secret and its own rank and card (`--device gpuN`),
trains on its own shard of the records, and reduces every step's gradients over the job (on the cards over NCCL when
every rank can). Rank 0 alone scores held-out records. Every completed adapter run writes `DIR/report.json` (rank 0
of a job), the same report the HTTP API's training job answers with: totals, held-out scores before and after, the
training curve and the selected step.

`preference`, `feedback` and `distill` train an adapter, so they need `--lora RANK`. `--teacher start` is the adapter
of `--continue FILE`; `adapter:FILE` is another adapter on the same base. A setting that an objective does not read
(`--loss` beside `feedback`, `--weight-decay` beside `distill`) is a usage error that names it, never ignored.

A full fine-tune chooses how it stores what it trains with `--train-precision SPEC` (one model-agnostic value, see
`docs/guides/training/optimizer-state.md`). A run whose linears are held resident in a narrower encoding
(`weights=bf16|fp8|...`, optionally streamed through `window=N` layers) keeps their f32 master copy and optimizer
moments off the card, in host memory by default; `--optimizer-state-dir DIR` keeps them in the file
`DIR/optimizer.state` instead (`DIR` is created; the file must not exist yet), about 12 bytes per streamed parameter
with an f32 master and AdamW. Put it on a fast local disk. Without `weights=` the flag is refused by name.
`weights=bf16,projected=64,refresh=32` forms the linears' weight gradients in bases of 64 input directions fitted to the
model's own activations and refit every 32 optimizer steps, so the card holds `[rows, 64]` gradients instead of dense
ones (a Qwen3 family option; the other architectures refuse it by name).

```bash
brain finetune thinkingmachines/Inkling-2-Mini --train-precision weights=bf16,window=1 \
    --optimizer-state-dir /local/scratch/run-state --dataset chat.jsonl --out runs/full
brain finetune Qwen/Qwen3-4B --lora 16 --objective preference --loss simpo --gamma 0.5 \
    --dataset pairs.jsonl --held-out held_out_pairs.jsonl --out runs/prefs
brain finetune Qwen/Qwen3-4B --lora 16 --objective feedback --dataset judged.jsonl --out runs/kto
brain finetune Qwen/Qwen3-4B --lora 16 --objective distill --teacher adapter:specialist.safetensors \
    --top-k 16 --dataset prompts.jsonl --out runs/distill
```

## Pretraining as a batch job

`brain train pretrain` runs the served `pretrain` action ([served training](../guides/training/served-training.md))
on this machine, as a job launcher's worker does: its params are the action's (`--base`, `--steps`, `--data`,
`--resume_key`, `--checkpoint_every`, ...) and its corpora the input blobs `--in dataset=PATH` and `--in
held_out=PATH`. Under the attempt directory (`--attempt-dir`, default the working directory) it keeps
`progress.json`, rewritten whole at every step: `{"step", "seconds", "saved_step", "completed"}` (the steps
completed, this attempt's seconds, the last step whose resume state is saved or null, and whether the run ended),
and leaves `report.json`, the action's report. The run's record and resume state are in the run store the job's
attempts share (`--artifact-store`, default `brain-store` beside the attempt directory), so an attempt retried
under the same `resume_key` continues from the last state an earlier one saved (every `checkpoint_every` steps).
Exit 0 when the run completed, 2 for a malformed command line, 1 for a refused or failed run.

## Pulling weights

`brain pull <model>` fetches a model's official weights into the model store
and makes them servable, as an explicit up-front step rather than the
on-demand fetch a first `infer`/serve request makes when `--autofetch` is
passed. It is the same operation, spelled out loud - one plan, one download,
one finish step.

On a server, requests that ask for the same model while it is being fetched
share one download. A request that disconnects stops waiting for it, and the
download stops (leaving every finished file in place and no partial one) only
when no request waits for it any more; the next request for that model starts
it again and fetches only what is missing.

The revision a pull names (the default branch when it names none) is pinned to
its commit before the first file, and every file is fetched at that commit. The
commit is recorded beside the files (`brain.revision`) when every file of the
repo came from it, and a served model's card names it as `card.revision`; a
pull that completes files already present from an unknown commit records none.

The argument is the canonical reference or a HuggingFace URL, with or without
a scheme, a `www.` host, a trailing slash, a query string or a fragment. A
repo page and a `/tree/<revision>` branch view both name the whole repo, at
the revision the URL names:

```bash
brain pull Qwen/Qwen3-0.6B
brain pull https://huggingface.co/Qwen/Qwen3-0.6B
brain pull https://huggingface.co/Qwen/Qwen3-0.6B/tree/main
```

Anything that is not a model reference - a dataset or space URL, a link to
another site, a name with no vendor - is refused by name rather than sent to
the hub as a repo id. `brain pull` is an accepted alias for the same verb.

### Pulling one file

A `/blob/<revision>/<path>` or `/resolve/<revision>/<path>` URL - the two
spellings of a file's page, one from the address bar and one from the download
button - pulls **exactly that one file**, whatever its extension and from
whatever revision the URL names. Nothing is inferred, because the file is
named. The command prints the path the file landed at, which is what a flag
like `brain flux2 text2image --text-encoder <path>` is then pointed at:

```bash
brain pull https://huggingface.co/unsloth/FLUX.2-klein-9B-GGUF/blob/main/flux-2-klein-9b-Q8_0.gguf
```

A URL that names neither the whole repo nor one file - a subdirectory view, a
`/commits/` or `/discussions/` page, a `/blob/<rev>/` with no filename - is
refused by name. Pulling the whole repo because a directory was named would be
doing something adjacent to what was asked, which is worse than an error.

### Pulling one quantization from a GGUF repo

A `*-GGUF` repo publishes many quantizations of the *same* model - fifteen of
them, over 100 GB in total, for `unsloth/FLUX.2-klein-9B-GGUF`. Exactly one is
ever fetched. Name it with the reference grammar's own quantization suffix:

```bash
brain pull unsloth/FLUX.2-klein-9B-GGUF-Q4_K_M
```

Name none, and brain picks the highest-fidelity quantization the repo offers
(`Q8_0` whenever it is published) **and prints the choice** along with how to
ask for a different one. Asking for a quantization the repo does not publish
fails with the list of the ones it does, rather than falling back to
downloading a base checkpoint to quantize locally.

Either spelling lands the file as `<QUANT>.gguf` in the repo's store
directory, so pulling `<repo>-Q8_0` and pulling that same file by its URL are
one artifact in one place, not two copies.

Re-running a pull is cheap for what already landed: a file already complete in
the store is not fetched again, and a pull of a model that is already complete
does no network I/O at all and says so. It still re-checks the repo's
manifest against the repo's own files: a repo pulled before a recipe-selection
fix may name the wrong family (`qwen3asr` for a Qwen3-TTS repo), and pull then
rewrites the manifest atomically and prints `re-attributed from <old> to
<new>`. A repo whose recipe cannot be decided from its local files is left as it
is, with a message. `brain models list` flags such a stale row on stderr.

**Resume is per file, not per byte.** A transfer interrupted part-way through a
file restarts *that file* from the beginning - the partial download is
discarded, not continued. For a sharded checkpoint that costs one shard. For a
GGUF repo, where the whole artifact is a single multi-gigabyte file, it costs
the entire transfer, so prefer a connection you can leave alone.

### Progress

Progress is written to **stdout**, and the shape depends on whether stdout is
a terminal:

- **On a terminal** - one line, redrawn in place, showing the bar, the
  fraction complete, throughput and ETA for the whole pull.
- **Piped or redirected** - ten plain lines for the whole pull, bracketed by
  a "need N in M files" header and a completion line. The budget is spent
  over the *total bytes of every file in the plan*, so a model that ships as
  six shards still costs ten lines, not sixty. No carriage returns, no escape
  sequences, one greppable fact per line.

Auto-fetch downloads (a `<vendor>/<repo>` id a model command resolves when
`--autofetch` is on) draw the *same* reporter, on **stderr** - the command's
stdout carries its own output - with a `fetched <bytes> in <time>` line when
the download finishes.

### Weight loading

Once a model command starts reading weights from disk, it prints one line on
**stderr** under its architecture's name - `ltxv load <file> 34% (2.1
GiB/6.2 GiB)` - redrawn in place on a terminal as the checkpoint streams in,
committed to the scrollback when the file is done. A pipe or a log gets one
plain completion line per file instead. Serve and pull keep their own output
surfaces.

### Where the weights land

`--brain-data-dir <DIR>` sets brain's data root; models live in
`<DIR>/models`. It is a **global** option, valid on any subcommand, because
`pull`, auto-fetch and `brain serve`'s catalog scan all have to agree on where
models are - see [Configuration](configuration.md#paths) for the full
precedence ladder.

`--stage-models <DIR>` (global) answers every argument that names a path inside a `<vendor>/<repo>` entry of the
models directory (or of `--stage-from <ROOT>`) from a node-local copy of that entry under `DIR`. The first process on a
node copies the entry, checking every file's SHA-256 against the store's, and renames the copy into place once it is
complete; the node's other processes wait for it and then read the copy. Point it at fast local disk when many ranks
of a cluster job would otherwise read the same base from a shared filesystem. A copy is the entry it was made from:
`brain serve` reads that entry from the copy and serves it once, under the store's id.

### Naming weights on a model command

A multi-role model command names each weight role with a flag spelled exactly
as the role is: `brain flux2 text2image --dit <ARG>` states the DiT,
`--vae`/`--text-encoder`/`--tokenizer` the rest. The 1:1 spelling is load
bearing, not cosmetic: when a role cannot be resolved, the error prints the
role name as the flag to pass, so a role whose flag is spelled differently
would tell you to type something the command rejects. The command prints the
model it is about to load before anything is loaded.

`ARG` is read against one ladder, whichever way you mean it:

- **An explicit `.gguf`/`.safetensors` extension** names the file outright.
  It is taken literally - a missing file is an error, nothing is probed or
  fetched.
- **Without an extension**, `<ARG>.gguf` then `<ARG>.safetensors` are probed
  beside the path.
- **A `<vendor>/<repo>[-<QUANT>]` id** resolves through the model store: a
  local copy wins; otherwise the model is announced and downloaded, with
  per-file progress. A compound checkpoint (a diffusers pipeline) hands the
  command its named role. Roles you do not name are resolved from the models
  directory, so mix sources with that in mind.

Anything else is refused with what was probed and what a model id looks
like, rather than silently fetching something adjacent.

## Serving

`brain serve` covers two distinct things depending on the flags given:

- With a surface flag - `brain serve [--openai [PORT]] [--anthropic [PORT]]
  [--openrouter [PORT]] [--dbus]` - it makes configured models resident and
  answers requests over one or more transports at once. See
  [Serving](../guides/serving/serving.md) for the full flag reference, access control, and
  admission behavior. Given several devices (`--device gpu0,gpu1,...`), a
  large chat model runs one replica per card behind the one endpoint (see
  [Serving on several cards](../guides/serving/serving.md#serving-on-several-cards)).
  `--worker-hosted FAMILY` runs a model family's code in supervised worker
  processes instead of in the server, so a wedged or crashed driver call
  ends a worker rather than the server (see
  [Device failure](../concepts/execution/device-failure.md#models-hosted-in-a-worker)).
  `GET /metrics` reports its state for an observer: each model's residency,
  KV pool, back-off and token rates, each card's memory and each training
  job's phases ([Metrics and health](api/metrics.md)).
- With `--upstream URL` (repeatable) or `--upstreams-file FILE`, it serves no
  model: it routes the OpenAI dialect over other `brain serve` endpoints,
  prefix-affine and weighed by load, with health checks, drain and a merged
  model listing (`--upstream-key-file`, `--upstream-ca`,
  `--upstream-timeout-ms`, `--upstream-health-ms`, `--upstream-stall-ms`, `--route-queue`,
  `--drain-deadline-ms`; see
  [Serving across machines](../guides/serving/serving.md#serving-across-machines)).
- With `--stdio`, it instead runs an event-driven stdio controller: it reads
  JSONL events on stdin (e.g. `user_text`, `camera_frame`) and streams JSONL
  events back on stdout (e.g. `brain_text_chunk`, `object_detected`), driven
  by a `--gpt`/`--yolo` checkpoint if you give one.
  Each chat turn samples under its own seed, derived from the session seed
  (`--seed`, else drawn and printed at startup); the final `brain_text_chunk`
  of a turn carries it as `seed`.

## See also

- [Models & weights](../guides/inference/models-and-weights.md) - model ids, auto-fetch, and
  local checkpoints.
- [Configuration](configuration.md) - every `BRAIN_*` environment variable.
- [Hardware](../guides/hardware/choosing-hardware.md) - device selection (`--device`,
  `brain devices`).
