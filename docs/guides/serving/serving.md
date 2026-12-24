# Serving - `brain serve`

`brain serve` loads whichever models are configured (see
[`docs/reference/configuration.md`](../../reference/configuration.md)), makes them resident under
one scheduler, and exposes them over one or more transports at once.

```
brain serve [--openai [ADDR]] [--anthropic [ADDR]] [--openrouter [ADDR]] \
            [--dbus] [--models-dir DIR] [--api-keys-out FILE] \
            [--api-key-file FILE] [--runtime-dir DIR] [--ready-file PATH] [--idle-exit-s N] \
            [--tls-cert PEM --tls-key PEM | --insecure-plaintext] \
            [--caller NAME:ROLE:KEYFILE[:MAX] ...] \
            [--checkpoint PATH [--tokenizer PATH]] \
            [--adapter FILE | --adapter-manifest FILE | --watch-adapters DIR | --serve-adapters DIR] \
            [--training [--artifact-store DIR] [--artifact-max-bytes SIZE] [--artifact-store-max-bytes SIZE]
             [--job-staging-max-bytes SIZE] [--min-free-bytes SIZE] [--train-work-dir DIR]]
```

With no surface flag, `brain serve` serves the OpenAI-compatible API on
`127.0.0.1:8788`; `brain serve --stdio` is the event-driven stdio controller.

- `--openai [ADDR]` - serve an OpenAI-compatible HTTP API on `ADDR`: a port
  (on loopback), an IP (on the default port, 8788), `IP:PORT`, or a
  comma-separated list of those; without `ADDR`, `127.0.0.1:8788`. Every
  route is served both with and without the `/v1` prefix - either works as a
  client's `base_url`.
- `--anthropic [ADDR]` - serve an Anthropic-compatible HTTP API (`/v1` only;
  default port 8787).
- `--openrouter [ADDR]` - serve an OpenRouter-compatible HTTP API (with and
  without `/v1`, same as OpenAI; default port 8789).
- `--dbus` - serve the D-Bus control surface (`com.swedishembedded.Brain1`).
- `--models-dir DIR` - the model store: scanned at startup, and the one store
  every served model's weights are resolved from (overrides
  `--brain-data-dir`).
- `--api-keys-out FILE` - write the generated API keys to `FILE` (mode 0600). The stdout
  `APIKEY` lines then name the file and omit the keys, so server logs on a shared
  machine do not hold them.
- `--api-key-file FILE` - serve every dialect with the one key `FILE` holds
  (surrounding whitespace trimmed) instead of a fresh key per dialect per launch.
  The startup lines then read `APIKEY <provider> read from FILE` and never print the key.
- `--tls-cert PEM`, `--tls-key PEM` - serve every HTTP surface over TLS with
  this certificate chain (leaf first) and its private key. See **Transport
  security** below.
- `--insecure-plaintext` - allow plaintext HTTP on an address that is not
  loopback, for when a TLS-terminating proxy or a VPN already encrypts the
  path. See **Transport security** below.
- `--runtime-dir DIR` - where the pid file, log and connection record live
  (default `$XDG_RUNTIME_DIR/brain`, else `<tmpdir>/brain-<uid>`). It must be a
  directory only the serving user can enter (it is created `0700`); one
  others may read or write is refused. A server under
  its own `DIR` is not found by clients looking in the default one.
- `--checkpoint PATH`, `--tokenizer PATH` - also serve this Qwen3 checkpoint
  (file, repo directory, or model-store reference `vendor/repo[-QUANT]`), with this `tokenizer.json` when none is beside it.
- `--ready-file PATH` - see **Readiness** below.
- `--idle-exit-s N` - end the server once it has had no work for N seconds; see **Ending an idle server** below.
- `--training`, `--artifact-store DIR` - also serve training as a job (`brain/train`); the storage quota flags are in [served training](../training/served-training.md#storage-quotas)
  on the cards serving shares, with datasets and adapters moved by file
  descriptor or by digest in `DIR`. Off unless given. See
  [Training as a served job](../training/served-training.md).
- `--adapter FILE`, `--adapter-manifest FILE`, `--watch-adapters DIR`,
  `--serve-adapters DIR`, `--adapter-slots N`, `--adapter-rank-cap R`,
  `--adapter-targets LIST` - see **Serving LoRA adapters** below. At most one
  of the first four may be given.
- `--decision-model REF|DIR` (repeatable), `--decision-default ID` - serve
  decision models beyond the ones found in the model store, and name the one
  `auto` resolves to. See [Decision models](../../reference/models/decision.md).

An unknown flag is a hard error (exit 2), not a warning; so is a stdio-only
flag (`--gpt`, `--yolo`, `--conf`) without `--stdio`. Run `brain serve --help` for the
authoritative flag list.

## The serving policy

How a model is stored and sized is one model-agnostic policy, the same for
every model that serves it; no flag is spelled with an architecture name.

| flag | what it chooses |
|---|---|
| `--checkpoint PATH` | the LLM checkpoint to serve (file, repo directory, or model-store reference `vendor/repo[-QUANT]`) |
| `--weight-format SPEC` | weight storage: `f32`, `bf16`, `f16`, `int8`, `q4`, `nf4`, or per leaf `int8,blk.0.attn_q=f32` where the model supports rules; unset, a Qwen3 dense checkpoint is held at the precision it stores (int8 only where that does not fit the card) |
| `--kv-cache TIER` | KV-cache storage: `f32`, `bf16`, `int8`, `fp8` |
| `--gemm auto\|fp32` | `fp32` pins exact fp32 arithmetic (the reference tier); `auto` uses tensor cores where the device has them |
| `--act-precision auto\|f32\|bf16` | the element type of the activations between the FP8 matrix products of a model that supports it (the Qwen3.8 GGUF and FP8 releases): `auto` (default) is bf16 on a device with bf16 tensor cores and f32 elsewhere, `f32` is the A/B switch; accumulation is f32 inside every kernel either way |
| `--gdn-state f32\|bf16` | the element type the Gated DeltaNet recurrent state and conv history of a running sequence are stored in (the Qwen3.8 GGUF and FP8 releases): `bf16` (default on CUDA), which halves the bytes a decode step streams at bf16 rounding of the carried state, or `f32`; arithmetic stays f32 in every kernel. `--exact-decode` keeps `f32` and refuses `bf16` |
| `--linear-activations auto\|bf16\|e4m3\|declared` | the precision of the activation operand the NVFP4-weight linears of a model that supports it (the Qwen3.8 releases) feed their products: `e4m3` quantises the activations to FP8 with one scale per row (W4A8, faster, lower precision), `bf16` reads them as bf16 (W4A16), `declared` quantizes them as the release declares in `hf_quant_config.json` (`required_activation_quantization`: the W4A4 / W8A8 numerics it was trained with; a checkpoint that declares none is told so in the serve log). `auto` (default) is `bf16`: brain does not trade precision below vLLM's and SGLang's for speed unless asked to. FP8 and bf16 weight tiers ignore it, and the serve log says so once; accumulation is f32 either way |
| `--kv-calibration` | use a `kv_calib.json` beside the checkpoint |
| `--sparse-attention FILE` | read the attention layers the indexer `FILE` covers through latent sparse attention: each query attends its sinks, its recent window and the keys of its best-scoring key clusters instead of every cached key (Qwen3 over every layer and Ripple over its global layers; see their model pages; make the indexer with `brain lsa distill`). An indexer built for another model is refused at startup. Off by default |
| `--exact-decode` | make a decode row's result independent of which other requests share its batch: the projections (and the head) run on a kernel that keeps a row's arithmetic at every row count, in groups small enough to stay on it, and every row's attention is split as a single sequence's; Qwen3 also reuses cached prompt blocks only at prefill-chunk boundaries. Costs one extra pass over the weights per group; speculation is off in this regime. Default off |
| `--ctx N` | cap the context window below the model's declared one |
| `--max-batch N` | the concurrency the server must carry |
| `--kv-offload-gb N` | host RAM granted for preempted sessions' KV |
| `--itl-target-ms N` | the token interval, in milliseconds, running sequences are held to while new prompts are read in beside them (engines without mixed iterations ignore it with a note; Qwen3.8 GGUF default: none, a mixed iteration takes every prompt row its forward has room for) |

Each model declares which formats it supports. A choice a model cannot honour
is refused by name with the supported set (for example `qwen3: KV cache bf16
is not supported; supported: f32, int8, fp8`); the model does not serve, and
the server refuses to start only when no served family can honour the policy.
A limit that has no meaning for a model is reported as a note at startup.

Only real choices are flags. The prefix-cache slots follow `--max-batch` (one warm conversation per concurrent sequence, never fewer than four). The KV pool size, the prefix-cache slots, the
prefill slice, batch and row cap, and the residual-add and norm fusion are
derived from the model's metadata, the device and the memory plan (the context
window from the model's declared window and the free memory) and are not
options; the values a server runs with are reported at startup. The old
architecture-prefixed spellings (`--qwen-ctx`, `--qwen35-kv`,
`--qwen-weights-int8`, `--kronos-decoder`, ...) still work with a deprecation
warning until their callers have moved; the ones for derived settings still
set them so existing launch lines behave as before.

### Room for activations

A model holds its weights, KV cache and state for as long as it is resident,
and while it runs a step it also allocates activations: the forward buffers of
a decode batch or a prefill round, attention scratch, and for a wide decode
batch the workspace of its recorded launches. Each model is placed with room
for its own peak activation at its own `--max-batch`, estimated from its shapes
(layers, widths, vocabulary); the Qwen3, Qwen3.8, Qwen3.5-MoE and Ripple
families state one. A model that states none is placed with the measured room
a wide batch needed instead: 1 GB for every 4 rows of `--max-batch` above 16.
`--reserve-gb N` (default 2) is kept free on every card besides, whatever is
placed on it; given explicitly, it is the whole headroom and nothing more is
added for a model that states no estimate. The estimates are a model, not a
measurement: the launch workspace of a wide batch is calibrated on
Qwen3.8-27B-FP8 at 64 rows and scaled by each model's depth and width.

A model whose plan cannot fit the card it would be given is not served rather
than listed and failing its first requests: startup prints a `skip` line with
what the plan needs per category, what the card offers, the `--ctx` that would
fit (or that none does), and the other settings that shrink the plan
(`--max-batch`, `--kv-cache`, `--weight-format`, `--reserve-gb`). The Qwen3
family is checked this way; the Qwen3.8 and Ripple placements already refuse
with their own arithmetic.

## Serving on several cards

`brain serve --device gpu0,gpu1,gpu2,gpu3` (or `gpu`, every GPU) serves a large
chat model, such as the Qwen3.8-27B FP8 release, with **one replica per card**
behind the one endpoint. A replica is a complete instance of the model: its own
weights, its own KV pool and its own prefix cache, sized for its card. The
startup log names the replicas and the cards each runs on. A model that needs
several cards forms one replica per group of cards that holds it; a card that
cannot hold the model gets none.

Replicas are built when demand needs them, not at startup:

- Requests fill the first replica's `--max-batch` decode slots first, so a light
  load runs on one card and shares one batch.
- When every active replica is full, the next request builds the next replica
  on a free card. A replica that is idle can be released under memory pressure
  like any other instance, and is built again when demand returns.
- A request goes to the replica whose prefix cache holds the longest part of its
  prompt, so an agent that resends a growing conversation every turn returns to
  the card that served its earlier turns. Only a request with no useful shared
  prefix goes to the least-loaded replica, and a replica with no free slot is
  passed over even when it holds the prefix: a system prompt shared by every
  conversation does not pin them all to one card.
- Adapters (`--adapter`, `--adapter-targets`) are served by every replica: each
  builds its own bank from the same set, and a request names the adapter, not
  the replica.

Each replica is one instance in the monitoring snapshot, with its device, its
queued and running requests and its prefix-cache counters
([Monitoring](monitoring.md)).

A model that is bigger than one card is not replicated: Ripple-65B is one
instance whose layers are cut into pipeline stages over the fewest of the
selected cards that hold it (`brain serve --device gpu0,gpu1`), sized by the
byte-exact memory plan (weights at the format they are stored in, the KV cache
at `--kv-cache`, the sliding layers' rings, the sparse-attention index). The
startup log prints the placement, and a deployment that does not place on the
cards is left out with what it needs and what they offer. See
[the Ripple page](../../reference/models/ricursive.md).

## Serving across machines

`brain serve --upstream URL ...` runs a router instead of models: one
OpenAI-compatible URL and one key in front of several `brain serve` endpoints,
for example one per card of every node in a cluster allocation. The router
loads no model and uses no device; it can run anywhere that reaches the
upstreams.

```bash
# on each node, one server per card, all behind one upstream key
brain --device gpu0 serve --openai 0.0.0.0:8800 --api-key-file upstream.key --insecure-plaintext
brain --device gpu1 serve --openai 0.0.0.0:8801 --api-key-file upstream.key --insecure-plaintext
# the router, where clients reach it
brain serve --openai 127.0.0.1:8788 --upstreams-file fleet.txt --upstream-key-file upstream.key --insecure-plaintext
```

`fleet.txt` lists one upstream base URL per line (`http://node7:8800`); `#`
starts a comment. `--upstream URL` (repeatable, or comma-separated) names them
on the command line instead.

- **Routing.** A chat or completion goes to the upstream where it costs least:
  the prefill its prefix cache does not already hold, the load it carries for
  its decode slots (its own queue included), and how full the request would
  bring its KV pool (a pool it would not fit in is chosen last). A
  conversation that resends its history returns to the server that holds it
  unless that one is far busier, and a system prompt every request shares
  does not pin them all to one server. It is the same policy as for
  [replicas on several cards](#serving-on-several-cards), with each server as a
  replica. Prompts are compared as the model's tokens: the router reads each
  served model's `tokenizer.json` from `--models-dir` (the store the upstreams
  serve, or a copy), and keys a model whose tokenizer is not there by its text
  (`keying` in `/v1/metrics` counts both). The affinity namespace carries the
  adapter digest an upstream serves a model under, and an upstream whose
  `/v1/health` reports a new `instance` (it restarted) starts with no cache. Requests that carry the same `prompt_cache_key` (OpenAI's routing
  hint for a conversation) stay on one upstream while it has a free slot.
  While some upstream with a free slot reports no jobs waiting (`queue_depth`
  in its `/v1/health`), one that reports them takes no new request, whatever
  prefix or session it holds: work is not queued behind work that is not
  moving. Embeddings, images and speech go by load alone.
- **Health.** Every upstream's `/v1/health` (its instance id, decode slots and
  how many are free, the KV tokens a request can claim there (free blocks and
  blocks only its prefix cache holds) and its pool's total, its own queue and
  what it has served) and `/v1/models` are read every
  `--upstream-health-ms` (default 2000). An upstream is in rotation while both
  answer and its health does not say `serving_held` (every card it serves on
  runs a workload, such as a fine-tune, that has not lent it, so nothing sent
  there would run before the workload ends); one that a request cannot
  connect to is taken out at once. A
  restarted upstream (a new `instance`) starts with no sessions; what was sent
  to the old process failed with its connections (502).
- **Stalls.** An upstream that holds work (requests the router sent it, or jobs
  it reports waiting) and for `--upstream-stall-ms` (default 300000, under
  the step timeout of an agent client, so it can still retry) neither
  answers, streams nor finishes anything is stalled, even while its
  `/v1/health` still answers (a hung device can leave the process answering):
  what the router sent it is failed (504, or an error ending a started
  stream) and it is out of rotation (`stalled` in `/v1/health`) until it
  restarts, finishes something, or `POST /v1/upstreams/N/resume` puts it back.
  A request one upstream runs alone and unstreamed for longer than the bound is
  cut as stalled, so set it above the longest such generation.
- **Models.** `GET /v1/models` lists every model any upstream in rotation
  serves, once; a request goes only to upstreams that list its `model`
  (adapters included, since a served adapter is listed as a model). A model no
  upstream lists is a 404.
- **Drain.** `POST /v1/upstreams/N/drain` takes upstream `N` (0-based, in the
  order given) out of rotation: it takes no new request and finishes what it
  holds, for at most `--drain-deadline-ms` (default 300000) or the request's
  own `{"deadline_ms": N}`; what still runs then is cut off, its client's
  stream ending in an error and the upstream's generation cancelled. `POST /v1/upstreams/N/resume` puts it back. With `--caller`, only an
  admin caller may. `GET /v1/health` reports each upstream by index: healthy,
  draining, stalled, requests in flight, decode slots.
- **At most once.** A request moves to another upstream only when its
  connection could not be opened, so nothing of it was sent. A failure after it
  was sent is answered with 502 and no `Retry-After`: the request may have
  run, and only the client knows whether sending it again is safe.
- **Admission.** An upstream is sent at most as many requests as it decodes at
  once, so the fleet's edge is the sum of its decode slots. Past that, a
  request waits in the router, first come first served per model, for at most
  `--admit-deadline-ms` (then 429); a client that hangs up leaves the queue.
  Past `--route-queue` waiting requests (default 1024) it is refused at once
  with 503. Both carry `Retry-After`, and a server's own 429 and 503 pass
  through with theirs.
- **Metrics.** `GET /v1/metrics` (the same report as `/v1/health`, schema
  `brain.router.health`) gives, per upstream, `in_flight`, `capacity`,
  `free_slots`, `kv_free_tokens`, `queue_depth`, `idle_connections`,
  `tokens_per_s` and `prefix_hit_rate` (cached prompt tokens over prompt tokens
  between the last two probes), what the router did with it (`spills`,
  `balance_moves`, `stalls`), and the fleet's `capacity`, `in_flight`, `queued`
  and `tokens_per_s`: a client keeps `capacity` requests in flight to saturate
  the fleet. Every field is in [Metrics and health](../../reference/api/metrics.md).
  Every response carries the `X-Request-Id` the upstream was sent.
- **Connections.** The router keeps up to 64 idle connections per upstream
  alive and reuses each for a few seconds; a request handed back unsent by a
  connection the upstream closed goes out on a fresh one.
- **Streaming.** Responses stream through unbuffered; a client that hangs up
  closes its upstream connection, which cancels the generation there.

Clients authenticate to the router with its own key (`--api-key-file`,
`--api-keys-out` or `--caller`, as for any server); the router presents
`--upstream-key-file` to the upstreams and forwards no client header but
`Accept`. A plaintext `http://` upstream off the router's machine needs
`--insecure-plaintext` (the network path is protected otherwise, as on a
cluster's private fabric); an `https://` upstream is verified against
`--upstream-ca PEM`. Background jobs (`/v1/jobs`, `/videos`) and uploads are
not routed: they belong to the server that started them, so a client uses that
server directly.

The same router is a library: `apiserve::route::Fleet` over
`apiserve::route::FleetConfig`, served with `apiserve::route::serve`, or
mounted with `apiserve::route::router` in an application's own server.

## Sampling defaults

A request that omits `temp`, `top_k`, `top_p`, `min_p` or `repetition_penalty` is
sampled with what the checkpoint declares: `general.sampling.*` in a GGUF,
`generation_config.json` beside Hugging Face weights. The values are the
`generate` action's param defaults, so `Manifests` (and `GET /v1/capabilities`)
show what an omitted setting will be. A chat model whose checkpoint declares
nothing (or only some of them) is sampled with temperature 0.7, top-p 0.95 and
top-k 20 for the rest, not greedily; a value the request sets always wins.

## Serving LoRA adapters

One resident copy of a Qwen3's weights serves the base and any number of LoRA
adapters **at the same time, in the same batches**. An adapter is a model: it
is selected by its card id, `<vendor>/<repo>:<owner>:<name>:<tag>` (for
example `Qwen/Qwen3-0.6B:lab:support:v3`), in the `model` field of any request
over HTTP or D-Bus. The base keeps answering under its own id with no adapter.
`GET /models` lists one entry per served adapter id, each with
`adapter: {id, digest}` (see [`docs/reference/api/http.md`](../../reference/api/http.md)), and the
base's entry unchanged.

Adapters are loaded by the operator only. No request parameter can load an
adapter, name a file, or make the server fetch one: a model id that is not
served, adapter-shaped or not, is an unknown model (404), the same answer and
the same body as any other unknown id.

Three things put an adapter in front of the base:

- a model directory (`--models-dir`) that holds adapters under
  `<vendor>/<repo>/adapters/<owner>/<name>/<tag>/` for a served Qwen3 base
  offers each as `<vendor>/<repo>:<owner>:<name>:<tag>`;
- `--adapter FILE`, `--adapter-manifest FILE` or `--watch-adapters DIR` (below)
  for the Qwen3 selected with `--checkpoint PATH` (the checkpoint file or its repo directory), or, when there is none, for
  the one released Qwen3.8 GGUF the model directory serves (several are
  ambiguous and refused by name: put the adapter in the model directory under
  the id of the one it rides on).

A released Qwen3.8 GGUF takes adapters the same way (card family `qwen35`, as
`brain qwen35 finetune` writes them), on its multi-card INT8 weights: the
adapter is found under the GGUF's repo directory, or by the full-precision
release its card names as its base (`Qwen/Qwen3.8-27B-FP8`), which the GGUF
quantises - an adapter is trained on the release and served on the
quantisation, so the digest of the GGUF is not the one the card records. An
adapter of the other family is refused by family.

`--checkpoint` naming a released Qwen3.8 (for example `Qwen/Qwen3.8-27B-FP8`)
makes that release the host of `--adapter`, `--adapter-manifest` and
`--watch-adapters`: the adapter is served as its own model id over the
release's weights, beside the base under the base's id. A vision-language
release serves image prompts under the adapter exactly as under the base - the
vision tower's rows enter the decoder and the adapter's deltas apply to its
linear layers, as in `brain qwen35 finetune` training on such prompts. The
prefix cache keeps a namespace per adapter (and per caller, see **Callers**):
the base and each adapter never adopt one another's cached prompts, even for identical images and text, so the
first request to an adapter after the base served the same prompt reports no
cached tokens, and later turns of that adapter's conversation do.

### The adapter bank

The adapters run from a fixed-size bank of device memory built beside the base
weights. It is built only when adapters are asked for - by any adapter source
above, or by one of these flags - and costs nothing otherwise:

- `--adapter-slots N` - adapters resident on the device at once (default 4).
  More adapters than slots are still served: the least recently used idle one
  is swapped out of its slot when another is needed.
- `--adapter-rank-cap R` - the highest LoRA rank a slot holds (default 32). The bank's
  buffers are sized by it when the server starts, so an adapter above it - loaded at
  startup or hot-loaded later - is refused, naming the value to restart with.
- `--adapter-targets LIST` - the linears the bank corrects: `all` (the default:
  every adapter site the model has, which is what brain's trainers adapt by
  default, so an adapter trained after the server started - hot-loaded through
  `--serve-adapters` - is served without a restart), `attention` (`wq,wk,wv,wo`
  on Qwen3; the Gated-DeltaNet and attention projections on Qwen3.8: a smaller
  bank for adapters that train only those), or a comma-separated list of the
  model's site names (`wq wk wv wo gate up down` on Qwen3). A name the model
  has no site for is refused when the bank is built, listing the ones it has.

An adapter above the rank cap, or correcting a linear outside the targets, is
refused when it is loaded, with the flag that would admit it. For adapters in a
model directory the bank is widened to hold them unless these flags were given:
`--adapter-slots` and `--adapter-rank-cap` keep what they say but leave the
targets to the adapters (widened to cover them); only `--adapter-targets` makes
the targets the operator's, and an adapter outside them is skipped with that flag named.
The bank's device bytes (`slots x rank-cap x (k + n) x 4` per targeted linear
per layer) are part of the model's footprint, so placement budgets them.

### Following releases

- `--adapter FILE` offers exactly one release and nothing replaces it while the
  server runs. Before any surface binds, the adapter is read once and bound to
  the served base: when its card records the digest of the base it was trained
  against (`brain::ChatFineTune` records it), the served base must have that
  digest; an adapter without one must name the served base's id. A mismatch
  stops the server with both digests in the message. The startup line says
  what is served: `brain serve: <id> adapter=<id> digest=sha256:<hex>`. The
  digest is the SHA-256 of the adapter file, the same value
  `ChatFineTuneOutcome::adapter_digest` reports for it.
- `--adapter-manifest FILE` follows a release manifest,
  `{ "adapter": "releases/support-3.safetensors", "digest": "sha256:<hex>" }`
  (a relative path is relative to the manifest). A new release is offered only
  once the file hashes to `digest` and binds to the served base; a manifest
  that fails any check keeps the previous adapter and prints why. Replace the
  manifest atomically; a release step in Rust does this with
  `brain::AdapterManifest::new(adapter, digest).write_atomically(path)`. At
  startup a manifest that exists must verify; one that does not exist yet
  offers the base alone until it is published. A release judged by an external
  examination carries it in a version 2 manifest:
  `{ "version": 2, "adapter": ..., "digest": ..., "evaluation": { "ref": "<the
  examiner's identifier>", "digest": "sha256:<hex of its report>" } }`
  (`AdapterManifest::new(..).with_evaluation(..)`). The server checks its form
  (`ref` 1 to 2048 bytes with no control characters, a well-formed digest) and
  reports it unchanged: on the adapter's `GET /v1/models` card as
  `adapter.evaluation` and `card.certification.evaluation_ref`, and in every
  reply's `brain.adapter`. A version 1 manifest (no `version`) reads as before;
  a server older than version 2 refuses a version 2 manifest by its unknown
  fields and keeps serving what it had, never a release without the reference
  it was published with.
- `--watch-adapters DIR` offers the highest-versioned
  `adapter-NNNNNN.safetensors` in `DIR` (the version, never the modification
  time). Files there are read once and checked to be Qwen3 LoRA adapters; they
  are not bound to the base, since a gated promotion put them there.
- `--serve-adapters DIR` serves every adapter in `DIR`, each as a model of its
  own under its card id, and follows the directory: a file that appears is
  offered, a file whose bytes change (renamed over) replaces its adapter under
  the same id, and a file that disappears withdraws its adapter once the
  requests already accepted for it are done. Nothing restarts and no other
  adapter or the base is disturbed; the adapters run in the same batches. Every
  file is bound to the served base its card names (the base id, else the base
  digest it records) and verified against that base as `--adapter` does, so a
  server serving several bases (a Qwen3 and a Qwen3.8 from the model directory,
  say) serves the adapters of each at once on its own base. A file whose base
  is not served is refused with `adapter <file> rides on base "<id>", which this
  server does not serve (it serves: ...)`; one that fails verification is
  refused (said once) and the release it would have replaced keeps serving,
  and a card id already served from another file is refused. Symbolic
  links, hidden files and files not named `*.safetensors` are ignored, the
  search goes at most four directories down and holds at most 1024 files, and
  a file larger than any adapter is refused. Publish a release by writing it
  to a hidden name and renaming it into place. The directory is the operator's:
  anyone who can write to it can put an adapter on the server (verification
  binds an adapter to the base it was trained on; it does not authenticate who
  wrote it), so only the server and the trainer may. A server holds at most 64
  adapters at once; those beyond the bank's slots are swapped in on demand.
- Each adapter has a policy version: 1 for the first release of its id the
  process served, +1 each time a file for the id with different weights
  replaces it (an id withdrawn and offered again continues its count). It is
  reported in `GET /v1/models` (`adapter.version`) and in the `brain.adapter`
  object of every reply, so a caller that records the version a sample came
  from can tell how many refits behind the current weights it is. A
  request keeps the release it started on and the prefix cache never serves one
  release's cached prompts to another.
- The four are mutually exclusive: each names the adapter it offers by its own
  card id, and with two sources "which id is current" would depend on which
  moved last.

Each adapter file is read once: the digest reported is of the very bytes the
engine was given, so there is no window in which the file can be rewritten
between verification and serving. Publish each release under a new file name.

A release has a new card id (a new tag) and a new digest. It is offered beside
the old one first, then the old id is withdrawn: it leaves `GET /models` and
takes no new request (404), requests already running or queued for it finish on
it, and the engine unloads it afterwards. A swap interrupts nothing. A client
that follows "the latest" reads the model list for the current id. A release
that keeps its card id under a new digest replaces the adapter under that id.

### Rolling back a release

Rolling back is publishing the previous release again; the server has no
separate undo. Keep every released adapter file under its own name (a release
never overwrites one), and keep the manifest each release was published with.

1. Pick the release to return to and confirm its file is intact: its SHA-256
   must be the `digest` that release's manifest states
   (`sha256sum releases/support-2.safetensors`).
2. Publish it the way any release is published:
   - `--adapter-manifest`: write the previous manifest (same `adapter`,
     `digest` and, for version 2, `evaluation`) to a file beside the manifest
     and rename it over the manifest (`AdapterManifest::write_atomically` does
     both).
   - `--serve-adapters DIR`: copy the previous file to a hidden name in `DIR`
     and rename it into place; remove the bad release's file to withdraw it.
   - `--watch-adapters DIR`: copy the previous file in under the next version
     number (`adapter-NNNNNN.safetensors`); the highest version is served, so
     re-publishing an older version number does not take effect.
   - `--adapter FILE`: restart the server with the previous file.
3. Check what is served: `GET /v1/models` names the adapter by `adapter.id`
   and `adapter.digest` (and `adapter.evaluation` for a version 2 manifest),
   and the serve log prints `brain serve: <id> adapter=<id> digest=...`. A
   manifest that fails a check keeps the release that was serving and the log
   says why, so a rollback that did not take is visible there.

What a rollback does to requests: those already running or queued finish on
the release they started on; new ones get the restored release. Weights
offered again under the same id keep the policy version they were first served
under, so a caller that recorded versions sees the rollback as a return to an
earlier version rather than a new one. A rollback
restores weights only: an adapter's training run, its artifacts and anything a
caller recorded from the bad release are not changed by it.

The adapter flags need a served Qwen3 or released Qwen3.8 (`--checkpoint`) behind an HTTP or
D-Bus surface; `--adapter` and `--adapter-manifest` without one stop the
server, and the stdio controller refuses all three.

Adapters are served in fp32 on the fp32 activation, so they are exact on int8
weights too. Clip ceilings calibrated on the base (`--kv-calibration`) are
applied to adapter sequences as well, and the server says so once.

## Access control is always on

There is no way to run `brain serve` without authentication. Every requested
surface gets its own freshly generated API key at startup: printed to
stdout as `APIKEY <provider> <key>` lines, or - if `--api-keys-out FILE` is given -
written to `FILE` (the lines then read `APIKEY <provider> written to FILE`). Both the keys and the file are written before any socket
binds, so a client can never race the server up.

## Transport security

A request carries the API key in a header and the prompt and output in its
body, so on any network they are readable to every host on it - a private
network included. `brain serve` therefore refuses to start when an HTTP
surface would listen on an address other than loopback without TLS:

```
brain serve --openai 0.0.0.0:8788 \
            --tls-cert /etc/brain/tls/server.crt --tls-key /etc/brain/tls/server.key
```

The certificate must name the address clients use (a DNS name, or an
`IP:` subject alternative name). Without a certificate authority of your
own, one self-signed certificate is one command; hand `server.crt` to the
clients to trust:

```
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes -days 825 \
    -subj /CN=brain -addext "subjectAltName=IP:10.0.0.5,IP:127.0.0.1" \
    -addext basicConstraints=critical,CA:FALSE -addext extendedKeyUsage=serverAuth \
    -keyout server.key -out server.crt && chmod 600 server.key
```
 Clients then use `https://` base URLs; the
connection record says `https` too, and a local client of an unspecified
bind connects to `127.0.0.1`, which the certificate must also name for it
to verify. Pass `--insecure-plaintext` instead of the certificate only when
something else already encrypts every hop to the server.

## Connection limits

Every HTTP surface bounds what one peer can hold, with or without a key:

- a connection must send a whole request head within 10 seconds, and an idle
  kept-alive connection is closed after the same time;
- a request must send its whole body within 5 minutes, however slowly it
  trickles in;
- each surface holds at most 1024 connections; one more is closed before a
  byte of it is read;
- with TLS, the handshake is held to the same 10 seconds as a request head;
- images, recordings and clips in requests are decoded at most four at a
  time across the whole server; a request that finds no decoder free within
  30 seconds is answered 503.

Only HTTP/1.1 is served. A streamed response stays open as long as its
generation runs.

## Callers

By default every holder of a dialect's key may do everything the server
serves, so one leaked key, or one compromised application, is all of it.
Name each application instead, with its own key and only the rights it
needs:

```
brain serve --openai 10.0.0.5:8788 --tls-cert server.crt --tls-key server.key \
            --caller frontend:inference:/etc/brain/frontend.key:32 \
            --caller trainer:training:/etc/brain/trainer.key:2 --training
```

- `inference` runs what does not train, on models already served.
- `training` also runs training actions (`"training": true` in the
  capability listing), when the server was started with `--training`.
- `admin` also makes the server fetch a model it does not hold, when
  auto-fetch is on.

A caller's key works on every dialect. A caller sees, follows and cancels
only its own jobs, and holds at most MAX calls in flight (background jobs
included, default 16) across all dialects; a call past that is a 429 and
leaves every other caller's share untouched. With `--caller`, no surface
key is generated or printed, and `--api-key-file`/`--api-keys-out` are
refused.

Callers also share the model's decode slots fairly. When a slot frees, the
request that starts is the oldest one of the caller holding the least of the
slots in use, counted in tokens (the prompt a request brings and the reply it
may produce), not the oldest request overall. A caller that keeps a hundred
streams open therefore cannot make another caller's one request wait behind all
of them: it waits for the next slot to free, whichever caller held it. A caller
alone on the server gets every slot, and within one caller requests start in
arrival order.

Callers also never share cached prompts. The prefix cache, and every other
reuse of computed K/V between requests, is kept per caller: a request is
served from a cached block only when the same caller's earlier prompt filled
it. Otherwise one caller could learn that another sent a prompt with the same
beginning from its own time to the first token, or from the cached-token count
of its reply. The same prompt sent by two callers is computed twice and held
twice, in each caller's share of the cache; an agent that resends its own
growing conversation is served from the cache exactly as before. A server with
one key (no `--caller`), the command line and D-Bus have one caller, so they
share as before. `--caller` is therefore also the switch that isolates
cached prompts: callers that should share them (one team's agents) share a
caller name and key. Under memory pressure the cache evicts its least recently
used prompts whoever sent them, so a caller that floods the server with long
prompts can push another caller's cached prompts out (the other caller then
recomputes them: slower, never wrong or visible to the flooder).

Training actions (every `lora_train`, splat `fit`, `brain/train`) are
refused (403) on a server started without `--training`, over HTTP and
D-Bus alike.

## Local clients

A client on the same machine needs neither the key nor the port. Once every
HTTP surface is bound, the server writes its connection record,
`<runtime dir>/serve-<pid>.json`, owner-only (mode 0600), and removes it when
it stops:

```json
{"pid": 4242, "surfaces": [{"provider": "openai", "url": "http://127.0.0.1:8788", "key": "sk-brain-..."}]}
```

(`https://` when the server was started with `--tls-cert`.)

There is one entry per bound address; `url` is the address the listener
actually holds (a `:0` request is reported as the port it got, an unspecified
bind as loopback). The OpenAI and OpenRouter routes answer under `url` and
`url/v1`, the Anthropic ones under `url/v1`. Several servers may run at once,
each with its own record; one whose process is gone (a crash leaves its record
behind) is to be skipped. A server started with its own `--runtime-dir` is
private to whoever reads that directory.

## Admission and backpressure

A request that can't be admitted to run promptly gets an HTTP 429 rather than
queuing indefinitely. The deadline is `--admit-deadline-ms N` (default
900000, fifteen minutes), with one exception: a model's first-ever activation
("cold start" - building the model on device for the first time) gets a longer
grace window, `--cold-build-admit-deadline-ms N` (default 1800000), because
that one activation is inherently slower than every request after it. Both
must be positive; a value that is not is refused at startup.

A request the engine can never serve - a prompt plus `max_tokens` longer than the
model's context (`context_length` in `/v1/models`), a token outside the vocabulary, an
adapter the server does not hold - is refused at once, whatever the running requests
are doing: it does not wait for a free slot to be told no. The refusal is an HTTP 400
with an OpenAI-style error body (`context_length_exceeded` for length), streamed or not:
a streamed request is given 300 ms to fail before its response headers go out, so an <!-- perf-number: the configured grace period before response headers go out, not a measurement -->
early refusal is a plain status rather than a 200 stream holding one `error` event. A
failure after the response has begun is an `error` event in the stream.

The default is long on purpose. A request waiting behind sequences that are
already running will start when they finish, and an agent turn runs for many
minutes, so that wait is queueing, not overload: with a seconds-long limit the
third and fourth concurrent long request were refused with 429 while the first
two were still making progress. Lower `--admit-deadline-ms` if you would
rather shed fast and let the client retry elsewhere (a front end with many
short requests, or a load balancer in front of several servers).

Every refusal is also logged on stderr, at any verbosity, as one `[warn]`
line naming the model, the queue depth, the deadline that applied and the
time waited. The 429 body repeats the wait and the limit and names the flag
that raises it.

Behind the transports, the scheduler holds every job it has not started to the
same contract, whoever submitted it (HTTP, D-Bus, the CLI, an embedding
application). Each round, each waiting job is admitted to a device, admitted
only to devices not held for a training run, kept waiting, or refused:

- **Queue deadline.** No job waits longer than `--queue-deadline-ms N` (default
  1860000, a minute past the cold-build deadline, so a transport's own refusal
  normally answers first). A job still waiting then, in the queue or in a
  running batch's queue of late joiners, is answered with a `timeout` error that
  names the flag. A caller embedding the scheduler can give a job an earlier
  deadline of its own.
- **A guaranteed slot for training.** A training job (`brain serve --training`)
  needs a whole card, which continuous request traffic would never leave idle.
  Once it has waited `--train-max-wait-ms N` (default 60000), the cards it could
  run on are held for it: new requests are admitted only to other cards, and
  the batches running on the held cards stop taking new requests, so the first
  of them to finish its running requests goes to the training job. The hold
  ends the moment the job starts, is cancelled or is refused. A training job is
  therefore started within that wait plus the longest request already running
  on a held card; requests queued meanwhile wait at most that long, and the log
  says when a hold is taken and released.

Genuine overload - the server has more concurrent work than it can ever get
to, not just a momentary queue - sheds requests as HTTP 503.

## One model, every transport

A served model is uniformly discoverable and callable no matter how you
reach it:

- `brain caps` lists every model currently loaded and what it can do.
- `brain <architecture> <action>` invokes any action from the CLI; the same
  action is reachable from HTTP or D-Bus too - all three paths go through the
  same scheduler, the same batching, and the same cancellation semantics.
  There is no separate code path or separate behavior per transport.

## Cancellation, deadlines and concurrency

Long-running actions - multi-minute generation, training - are cancellable
mid-flight from any transport that supports it (D-Bus `Cancel`, or closing
the client connection over HTTP). What that guarantees, precisely:

- **Cancellation is cooperative and polled.** A model checks the request's
  cancel flag between its own steps: one decode token, one denoise step, one
  item of a batch. Nothing checks it *inside* a step, so a step already in
  flight always completes. On a healthy device that is milliseconds; a step
  wedged in a driver call is not interruptible at all from here; see
  [device failure](../../concepts/execution/device-failure.md) for what
  bounds it.
- **Not every model honours it.** The flag rides on every request, so an
  action that ignores it looks exactly like one that honours it, and a client
  cancelling such a generation simply waits for it to finish. The models that
  ignore it are listed in `scripts/gates/check-cancellable-actions.sh`, which
  fails the build if a new one joins them. The Qwen3 family (including the
  batched serving engine), the image/video generators, the SUPIR/splat
  pipelines and every LoRA trainer honour it; several of the vision-language
  and audio models on that list do not.
- **A cancelled generation says so.** It returns the text it had produced,
  with `finish_reason: "cancelled"` - never `"stop"`, which would make a
  truncated answer indistinguishable from a finished one. Over the
  OpenAI-shaped surfaces that value is collapsed into OpenAI's own `stop`
  (their enum has no other slot for it) and survives verbatim under
  `native_finish_reason`. A non-generating action that had produced nothing
  yet fails with `cancelled` instead.
- **There is no request timeout.** `max_tokens` bounds the WORK a request
  does, not its duration; admission deadlines bound the wait to *start*, not
  the run itself (see **Admission and backpressure** above). A caller that
  needs a wall-clock bound cancels from its own timer, within the limits
  above. The longest uninterruptible stretch is not a decode step but a
  model's FIRST activation: reading the checkpoint and building it on the
  device happens before any step loop exists to poll a cancel from, and takes
  minutes for a real model. That is what
  `--cold-build-admit-deadline-ms` exists for.
- **One model serves one request at a time** unless it is on the paged-KV
  batching engine, which explicitly batches concurrent sequences. Concurrent
  requests for the same non-batched model are serialized by that model, so
  the second one's latency includes the first one's. This is a property of
  the model, not of the transport: it is the same in-process, over HTTP and
  over D-Bus.

The same applies to a host that skips the transports entirely and drives
`capability::Registry` in-process. That interface does not serialize
anything of its own: an action may be entered concurrently and is responsible
for its own state. `crates/capability/src/lib.rs` documents the contract,
and `crates/capability/tests/contracts.rs` pins it.

The one promise brain does NOT make here is a typed failure. An action
returns `Result<Outcome, String>`, so "unknown model", "context exceeded",
"out of memory" and "the device fell over" are distinguishable only by their
wording, and the HTTP layer separates the cases it must (a 400 for a prompt
past capacity, a 404 for an unknown model) by matching that wording. A caller
outside brain should treat any other error as opaque and retryable at its own
discretion, not parse it.

## Readiness for scripted startup

`--ready-file PATH` touches an empty marker file once **every** requested
surface has actually bound - every HTTP dialect plus D-Bus - and never at
all if any of them fails to come up. Because the API keys are written before
any socket binds, the marker appearing implies both that the keys are on
disk and that the socket(s) are accepting connections, so a launcher script
can simply poll for the file's existence instead of polling a port or
grepping logs.

Before any surface binds, every served model is sized as this configuration
makes it (its batch, KV cache and adapter bank, by the model's own estimate)
against the memory this process may use. A model that could never fit, even
with nothing else resident, is named with its size
(`brain serve: UNSERVABLE <model> (instance ...) needs N MiB: ...`) and not
served: it is not listed and a request for it is "no model", never a 500
after ready. When the instance that could never fit carries served adapters,
or no servable model is left, the server exits 1 before the marker exists:
shrink `--adapter-slots`, `--adapter-rank-cap` or `--max-batch`, or serve
fewer adapters per server.

There is deliberately no `/healthz`-style unauthenticated route - readiness
here is a process-level property that also has to cover D-Bus, which has no
HTTP route to answer for it. Use `--ready-file` for scripted startup instead.

## Ending an idle server

On a cluster a server holds its allocation's cards until its process ends,
whether or not anyone sends it work, so a server that was forgotten, or whose
clients went away, keeps those cards from every other job until the
allocation's time limit. `--idle-exit-s N` ends the server once it has held
no job, queued or running, and started none for N seconds. It shuts down as
SIGTERM does - the surfaces drain and the process exits 0 - so the scheduler
sees a job that finished and releases the allocation.

Only work counts: a request or training job from any surface (HTTP, D-Bus,
`brain/train`). A health poll, a model listing or a request refused before it
reaches a model does not, so a router polling the server does not keep it
alive. The window starts once the served models are sized, just before the
surfaces bind, so loading them does not count against it.

Off by default: a server on a workstation or a long-lived service stays up.
A router (`--upstream`) runs no models and refuses the flag; give it to each
upstream instead.

## Per-protocol detail

This page covers the `brain serve` command itself. For the wire-level detail
of each transport, see:

- [`docs/reference/api/http.md`](../../reference/api/http.md) - the OpenAI/Anthropic/OpenRouter
  HTTP surfaces.
- [`docs/reference/api/dbus.md`](../../reference/api/dbus.md) - the D-Bus control surface.
