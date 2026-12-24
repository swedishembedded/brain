<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# distributed-execution - roadmap

Scope: Running one training job as ranks across machines, and serving one model fleet across machines - the job plan every rank agrees on, the process group it joins, the transport's failure semantics, device-resident collectives across nodes, the request router over several servers, the cluster launch sample, and the tests that start a cluster as real processes (`crates/model`: `job`, `collective`, `devcollective`, `netcollective`, `distributed`, `grid`; `backend_cuda::nccl`, `gpu_core::devgroup`).

## Status

One training job runs as ranks across machines and one model fleet is served
across machines (`crates/model`: `job`, `collective`, `devcollective`,
`netcollective`, `distributed`, `grid`; `backend_cuda::nccl`,
`gpu_core::devgroup`). Delivered: a failed collective is an error that leaves
weights and optimiser state untouched; a job plan every rank validates byte
for byte; only the job's ranks join and the wire is sealed; the group fails
together; a cluster simulated as local processes without a scheduler;
committed checkpoint generations that a resume verifies; a distributed driver
with a real data-parallel split; `--job-plan` on the GPT trainer, the SDK chat
fine-tunes and the Qwen3 LoRA action; collective cost reported per run; a base
hashed once and held-out evaluation run once per job; one URL in front of many
servers (the router part of C4); placement bounded by a model's slots; an
expert-parallel MoE layer forward and backward. `brain bench collectives`
measures the communication part of C9.

## Needs a GPU run or hardware

- Load balance: a rank on a node shared with other work (n424) holds every
  step of a 12-card run back by about 10 ms; the first collective of a step is
  where it shows.
- **C9 qualification suite and traces.** Communication part delivered
  2026-11-21: `brain bench collectives` (`crates/bench/src/collectives.rs`,
  `make bench/collectives`) joins a job plan as one rank, forms the device
  group the trainer uses and times all-reduce, all-gather, reduce-scatter and
  broadcast over a size sweep in f32 and bf16, checks each against a host
  reference on every rank, and rank 0 writes one result (hosts, cards, brain,
  NCCL version, loaded communication libraries, config and plan, p50/p99,
  algbw/busbw from the slowest rank, the network and channel paths NCCL logged
  per rank, CXI NIC octets per host, verdict; unobserved fields null).
  `--expect-network` fails a run on another network or, across nodes, without
  a channel over it. Training records (2026-11-22): every chat fine-tune
  report (adapter and full, the served `train` job's and `brain finetune`'s
  `report.json`) has `parallel`: `world_size`, this server's `ranks`, each
  local rank's `devices`, the observed `collective` (`nccl`/`host`,
  `model::Collective::transport`), host `transport` (`in_process`/`tcp`),
  `sharding`, and `network`, which is still null: the trainer does not read
  NCCL's log the way `--nccl-log` does for the bench (open). Test: sdk
  `chat_finetune_data_parallel`, two in-process ranks on CPU. Remaining: the
  cross-node trace, the scaling and overlap gates. One machine-readable result
  per run (hardware, every library version, configuration, p50/p99, algorithm
  and bus bandwidth, NIC octets from CXI telemetry, correctness verdict;
  unmeasured fields stay null) and a cross-node trace (per rank: forward,
  backward, each collective with group, bytes, bucket and wait time,
  optimizer, I/O; clock offsets recorded). Gates: every distributed test uses
  the intended fabric path (a socket fallback fails the test), collective
  results match a reference, multi-rank scaling reaches 80% of the measured
  topology reference for large transfers, and gradient overlap hides 70% of
  overlappable communication where compute allows.
- A rank must not deadlock on a CXI fabric without
  `FI_CXI_DISABLE_HOST_REGISTER=1` (knowledge 552). Reproduced on one node (2
  ranks forced through the NIC, `--network=single_node_vni`, qwen35
  parameter-sharded harness, 2026-11-22: proxy in `cudaHostRegister`, rank in
  `cuModuleLoadData`). Candidate fix in `backend_cuda::exec` (bounded
  run-ahead, wait outside the driver before downloads, large pageable uploads,
  frees and module loads) passes five held-stream backend-cuda tests that were
  red; not landed: the harness run without the variable and its cost are still
  to be measured. Until then the variable is required.
- The one-machine profile cannot see a real network. The loopback transport's
  latency is the kernel's TCP stack on one host, there is no NIC and no
  scheduler, and the host transport stages payloads through host RAM. The
  shaped transport is a model of a link, not a measurement of one: it charges
  the transfer term once per op and carries no protocol overhead, so it ranks
  transports and decomposes a step's cost, but it cannot predict a cluster's
  absolute step time.

## Not started (outside this release)

- **C2 data parallelism for every trainer.** The plan-file data-parallel path
  moves from the GPT and Qwen3 LoRA bindings into the shared training
  capability, so any architecture with gradients trains as ranks; gradients
  are reduced in buckets overlapped with backward; exact resume carries the
  world size. Gates: replicas bit-identical across 2 nodes; scaling efficiency
  at 4, 8 and 16 cards on Qwen3-0.6B LoRA and 27B LoRA.
- Overlap with backward. Not done: on the measured LoRA step the whole exposed
  reduction is 3.0 ms of 118 ms, so overlap could gain at most about 2.5%; it
  needs a per-layer gradient-ready hook in each backward and a one-kernel
  bucket gather. Revisit for full fine-tunes, where the payload is 30x larger.
- ZeRO-2's gradient memory for whole-model trainers: the backward still writes
  every gradient into the model's own buffers. The layer-streamed resident
  trainer has the per-unit gradient lanes (below).
- Overlap of ZeRO-2's reduce-scatter with the backward (per-unit
  gradient-ready hook in whole-model backwards).
- **C4 serving across nodes.** A router capability in front of several `brain
  serve` endpoints, reusing `residency::affinity` (longest cached prefix, then
  least loaded), with health, drain and model listing merged, so a client sees
  one OpenAI-compatible URL for every card of an allocation: delivered (`brain
  serve --upstream`, see Delivered) and measured across nodes (Measured,
  2026-11-21). Open: tensor-parallel serving inside a node for a model that
  does not fit one card; a cross-node layer split only for one that does not
  fit a node; multipart uploads (`/audio/transcriptions`) and job routes are
  not routed. The router keys prompts by the model's tokens (tokenizer read
  from the router's model store, text when absent) under a namespace carrying
  the adapter digest, drops an upstream's record when its instance id changes,
  and chooses by cost (`residency::affinity::replica_cost`: uncached prefill,
  load per slot including the upstream's own queue, KV headroom from its
  `/v1/health`). Open: upstreams report no cached-prefix or eviction events,
  so the index stays advisory; the tokenizer is loaded as byte-level BPE
  (`QwenBpe`), exact for that family and only consistent (not the model's ids)
  for others; the base-weight digest is not in the namespace (a base changes
  only with a restart, which the instance id catches). The upstream's KV and
  free-slot readings lag under load (refreshed between batch groups); KV-aware
  choice is unmeasured beyond showing no regression. A least-loaded-only
  policy was not measured. Connections are a bounded keep-alive pool per
  upstream, and a drain cuts what still runs at its deadline
  (`--drain-deadline-ms`, default 300000).
- **C6 versioned weight publication for live servers.** Rollout servers and
  trainers as separate groups: a new policy (full weights or an adapter) is
  staged into inactive buffers, verified by size and digest, and activated
  atomically as version N+1; requests that started on N finish on N, and
  KV/prefix-cache entries are keyed by weight version so none crosses
  versions. Every generated sample records its policy version. Transfer by
  NCCL broadcast inside one step, by file otherwise. Gate: publication time
  per 27B full/LoRA update and zero mixed-version generations.
- **C7 node-local model staging and sharded checkpoints.** Each node's leader
  reads a base once from the shared filesystem into the node's job-private
  NVMe (`/scratch/local`, 1.7 TB per node, host side), verifies digests and
  serves its local ranks, instead of every rank reading the shared filesystem;
  sharded runs read only their shards. Checkpoints keep the
  committed-generation manifest and add the parallelism layout and per-rank
  RNG state, with loading into a different layout as a separate correctness
  test (logical tensor digests equal; training behaviour compared, not
  bitwise). Gate: time until all 16 ranks hold a 27B base. Staging built
  (`brain_modelstore::stage`, `brain --stage-models DIR`): the first process
  on a node copies the store entry under a lock, every file hashed as written
  against the store's digest, renamed into place once whole. Since
  2026-12-24 (B-033) the copy's marker is a manifest of every file's length
  and SHA-256: a later stage reuses the copy only when the store still holds
  those digests (otherwise it stages again) and the copy's bytes, hashed
  again, match; a copy with a file altered, missing or added is refused by
  name and removed, and a marker without a manifest is never trusted
  (`modelstore` lib `stage::tests`). Open: the gate itself (hardware), and
  sharded runs reading only their shards.
- **C8 collective failure handling.** A communicator state machine (active,
  suspect, aborting, rebuilding) driven by op deadlines and async error
  polling; recovery is a job-level restart from the last committed checkpoint
  first, shrink/regrow after the transactional step is proven. Gate: fault
  injection that kills or stalls a rank during all-gather, reduce-scatter, the
  optimizer step, weight publication and a checkpoint write never leaves a
  partially applied step. Training jobs delivered 2026-11-21
  (`crates/model/src/jobfault.rs`): `CommHealth` moves active -> suspect (an
  op ten times slower than the usual one, over 1 s) -> aborting (an op error
  or its deadline: the host transport's op timeout, NCCL's async error, which
  aborts the communicator) and starts a resumed run in rebuilding; every step
  votes over the job's transport that every rank's reduction completed before
  any rank applies it; with a state path the run's exact-resume state is a
  committed generation (every rank's file, voted durable, then rank 0's
  manifest), resumed from on restart; a `JobFailure` exits `brain finetune`
  with status 75 (`RESTART_STATUS`) and `train.sh --restarts K` restarts every
  rank with the same plan. The causal-LM objective now carries its sharded
  stream position (it restarted its shard at record 0 on a resume before).
  Tests: `crates/gpt2/tests/it/distributed_faults.rs` kills a rank in the
  all-reduce, after the agreement (the optimizer step), after its state is
  durable (the commit), kills the coordinator, and stalls a rank; in every
  case the survivor exits 75 having applied nothing its peers did not agree
  to, the newest generation holds equal weights on both ranks, and the
  restarted job ends bit-identical to the uninterrupted run (host transport,
  CPU; the NCCL variant, run on n442 with two cards, passes all five).
  Validated across nodes (Measured). The sharded (ZeRO-1/2) step is the same
  transaction since 2026-11-21: `ZeroOptimizer::reduce` (weights,
  reduce-scatter or all-reduce, global norm; no state changes) and
  `ZeroOptimizer::apply` (update, all-gather) with the vote between them. The
  fault test runs a ZeRO-2 job too and kills a rank in the reduce-scatter,
  stalls one there, and kills one in the all-gather after the vote, with the
  same guarantees (host and NCCL). Every enqueued device collective is bounded
  on the card since 2026-11-22 (`RankCollective::bound_in_flight`, set by
  `JobCollective` at the plan's op timeout): the stream marks each operation
  done in a page-locked word the rank's watchdog reads without the driver, and
  an operation not done that long after the ones before it aborts the
  communicator. Before, only a wait on the group bounded one, so a rank
  blocked on the card behind a collective a lost peer never finished (a device
  read of a ZeRO-2 norm, an enqueue into a full stream) waited forever: the
  NCCL ZeRO-2 fault cases failed with the survivor killed by the launcher.
  Tests: `nccl_job`
  `a_rank_blocked_on_the_card_behind_a_lost_peer_is_an_error_within_the_op_timeout`
  (error after 5.8 s for a 5 s bound), the gpt2 device fault test (all 8
  cases, gpu2-3 and gpu0-1 of n442). Cost: about 2 us more per small operation
  (Measured). The parameter-sharded (ZeRO-3) step since 2026-11-22: it is not
  voted (the resident trainer updates each unit as soon as its reduce-scatter
  completes, inside the backward; a vote would need every unit's reduced slice
  kept to the end of the backward, about 13.5 GB more a card for 27B on 8
  ranks). Its guarantee is the commit's: a job restarts from the last
  generation every rank committed, and a rank whose step failed part way never
  votes its state of that step durable, so no rank commits that step or a
  later one; the failed step's partial updates (some units updated on some
  ranks) are discarded with the process. Every collective failure inside the
  sharded forward, backward, update, evaluation and final save is a typed
  `JobFailure` (exit 75), no panic: the sharded build keeps its first failure
  (`ResidentFullFt::collective_failure`), every later gather, reduction and
  update returns at once without touching the group, the model reports it
  (`Model::collective_failure`) and the fit loop ends on it. The fault harness
  is shared (`model::conformance_faults`: a faulty collective that fires in
  the n-th call of an operation of the armed step, the rank-process runner,
  the committed-generation check); gpt2's test runs on it. Tests: qwen35
  `sharded_faults` (two OS processes over loopback, CPU) kills a rank in the
  forward's first all-gather, kills and stalls one in the backward's second
  reduce-scatter (after its peer updated the step's first layer), kills the
  coordinator there, and kills one after its state is durable: the survivor
  exits 75 without a panic, the newest commit is the step before, and the
  restarted job writes the uninterrupted run's model byte for byte. Before the
  change the survivor panicked in the layer loader (exit 101). The device
  variant (NCCL, gpu0-1 of n442) passes all five cases (286 s), and gpt2's
  device fault test passes on the shared harness (444 s). Also open: weight
  publication faults (C6), and shrink/regrow.
- Only the GPT trainer, the SDK chat fine-tunes (LoRA and, since C3, full:
  `brain finetune --job-plan`) and the Qwen3 LoRA action take a job plan. The
  GLM trainer and the other model families' own actions still run
  single-process.
- `DdpOptimizer`, `DataParallel` and `federated_average` have no production
  caller; the shipped driver reduces through `reduce_grads` so each model
  keeps its own optimizer and schedule.
- Device-resident collectives cover the data-parallel gradient reduction of a
  model whose gradients live in its parameter store (C1). A resident full
  fine-tune (`model::resident_ft`) keeps its linears' gradients outside the
  store and still reduces through the host star; the payload ops
  (`Collective::all_reduce` and friends) stay on the host transport.
- Ring all-reduce: built 2026-12-23 as `RingCollective`
  (`crates/model/src/ringcollective.rs`), a `Collective` formed over the star
  (addresses all-gathered through it), each rank sealed to its two neighbours;
  reduce-scatter then all-gather, chunk `c` summed from rank `c + 1` around the
  ring (fixed by the world size, bit-reproducible, not the star's rank order);
  every frame carries its dtype and the sender's payload length, so a
  neighbour's disagreement is a typed error, and any error breaks the whole
  ring at once. Tests (loopback, threads): bit-exact against a fixed-order
  oracle for 2-5 ranks and lengths that do not divide, gather/broadcast, a
  disagreeing or aborting rank failing every rank promptly. Selectable per job
  (2026-12-23): `JobPlan::host_reduce` (`star`, the default a plan leaves out,
  so every existing plan keeps its bytes; or `ring`, part of the identity every
  rank compares at join), and `JobContext::job_collective`/`host_group` form
  the ring over the star (kept open for the job's life), each rank listening on
  its interface toward the coordinator. Test: `model` lib
  `job::tests::a_plan_selects_the_ring_for_its_host_reductions` (three loopback
  ranks: a star plan sums in rank order, a ring plan in the ring's). Open: a
  tree for latency-bound small ops, its measured bandwidth against the star
  across nodes (sealing at about 1.3 GB/s per connection is what it spreads),
  and the star's worker-side validation of every op.
- Sharded optimizer state is built (`model::zero`: ZeRO-1/2 over the fit
  loop's step transaction, ZeRO-3 through the layer-streamed resident build;
  see C8 above); a checkpoint reshards between world sizes through
  `zero::read_logical_in` (2026-12-23: per-rank directories, logical tensor
  digests equal after 2 -> 3 and 3 -> 2, each rank's `extra` such as its
  generator state kept and handed back on an unchanged layout), and the fit
  loop resumes at another world size when the restart is handed the previous
  run's generations as a deliberate reshard (`FitControl::reshard`, 2026-12-23:
  identity checked against the previous world, the previous ranks' files
  verified, refused by name when no generation of that world and plan exists;
  `qwen3` `it::pretrain_faults`, two processes to three). Open there: the SDK
  and served job layer passing a reshard. The tensor- and expert-parallel dimensions
  whose groups `Grid` already addresses. Expert parallelism has its forward
  and backward (`model::moe::ep`, Delivered); open there: the per-layer host read of the counts (size the exchange on the device, or
  exchange a worst-case bound), overlap of the exchanges with the shared
  expert and the next layer's attention, per-node dedup of a token sent to
  several experts on one rank (today one row per (token, expert) pair, top-k
  rows per token), an expert group smaller than the data-parallel group (qwen35moe trains
  expert-parallel over the whole group since 2026-12-24, `pretraining.md` PT-B23 B-030), and the two-node run
  (the host star's all-to-all is built 2026-12-24: `NetworkCollective::all_to_all_v`,
  every `HostGroup` all-to-all through the star) (cross-node all-to-all is adapter-bound,
  large-models.md).
