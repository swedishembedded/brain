<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# deepseek41

Scope: DeepSeek V4.1 Flash (`DeepseekV41ForCausalLM`, arch id `deepseek41` after llama.cpp's `LLM_ARCH_DEEPSEEK41`): the equation-level specification derived from the reference code, how each mechanism maps onto brain's shared operations, and what is open; the program it serves is `large-models.md`.

## Status

- DS-01 done: `deepseek41` row in `crates/arch` (HF `DeepseekV41ForCausalLM` / `deepseek_v41`, both upstream
  repos as variants, caps none, no `default_ref`); `docs/reference/models/deepseek41.md` says it is not runnable;
  listed in `modelstore::NO_CHECKPOINT_DIR_READER`, `hf-fixtures.allow` and the multi-GPU sharding allowlist.
- DS-02 done: `deepseek41::config` parses `config.json` strictly (unknown keys refused at every level) and checks
  the cross-references: `compress_ratios` length and DSpark entries, source layers (each compressed layer has a KV
  and an index source at or before it with the same ratio; KV sources are index sources; candidate source is an
  index source), Engram rows equal the sum of the layer's bucket primes (recomputed: the 48 primes above
  16,000,000), token ids in range, bounded counts.
- DS-03 done: `deepseek41::manifest` derives all 96,085 stored tensors with `checkpoint::packed` encodings
  (fp8 32x32 E8M0 tiles, MXFP4-layout experts, MXFP8-layout Engram rows), role and site; stored bytes equal
  `total_size`, logical parameters equal 763,205,315,794 and every group in the table below. Scale sidecars are
  `<m>.scale` beside `<m>.weight` (suffix replaces `.weight`), which `checkpoint::packed`'s reader does not resolve
  yet.
- DS-04 done: `deepseek41::index` two-way name coverage (`checkpoint::coverage::validate_names`) against the
  committed family fixture (`tools/deepseek41_index_families.py`) and, when the release is in the model store, the
  real index (sha256-pinned) and every readable shard header (dtype, shape, byte span per tensor).
- DS-29 done: `deepseek41::encoding::encode` ports `encoding/encoding.py` (roles incl. `latest_reminder` and
  mid-conversation system, tools and namespaces, DSML history calls, tool-result folding and call-order sort, drop of
  earlier reasoning, tasks, `wo_eos`, `response_format`, `context`, images as placeholders with byte offset, source
  message and role). The 5 release goldens are byte-exact, 24 further conversations match the reference's prompt,
  image records or refusal (`tests/fixtures/encoding/reference.json`, `tools/goldens/deepseek41_encoding_reference.py`),
  and the prompts tokenize with `data::qwen_tokenizer::QwenBpe` to the reference tokenizer's ids. JSON is re-spelled
  by the shared `data::pyjson` (Python `json.loads`/`dumps`, key order kept).
- DS-30 done: `data::dsml_scan` (the DSML reply grammar, a `ChatScanner` flavor `TemplateFlavor::Dsml`, never fails,
  chunking-invariant, linear) and `deepseek41::reply::parse_reply` (strict: agrees with the reference parser on 25
  completions, except that a block cut after a complete parameter line is refused, which the reference accepts).
  Not yet selected by any served path (the model is not runnable); `ChatTemplate::reply_flavor` does not detect it.
- DS-31 done: `encoding::ReasoningEffort` (1..=100, `low`/`high`/`max` = 50/75/100, default `high`; JSON int or name,
  flag name or digits), written only in thinking mode at the start of the conversation.
- Reference goldens on a tiny configuration: done (`tools/goldens/deepseek41_dump_reference.py`, real Engram hash
  constants in `tools/goldens/deepseek41_engram_constants.json`).
- DS-32 done (Phase 1 gate, text): `deepseek41::weights` loads a checkpoint through the manifest (two-way coverage,
  stored dtype/shape checked, decoded by the manifest's encodings; the tiny `hf-encoded` checkpoint decodes bit-equal
  to the dumper's `hf-fp32`), and `deepseek41::forward` wires the text forward from the shared ops: embedding, Engram
  (hash multipliers from `model::engram::hash_multipliers`, numpy's PCG64 stream reproduced), mHC with the lag,
  attention per layer role (window ring, compressor carry, shared KV / index keys / lists, candidates), MoE with the
  shared expert, final collapse, norm, head; prefill from 0 then single-token decode (chunked prefill refused, as
  the reference). `tests/it/forward.rs` runs the text scenario from token ids (prefill + 6 decode steps) and holds
  every produced tap (2,901 per run) and the logits to `1e-4 * max(1, max|want|)`, lists/masks/hash ids/experts
  exactly, greedy token equal: fp32 run worst 2.4e-6 (`norm.out`; logits 1.8e-6), quant run (every fake-quant,
  incl. the experts' `w2` input `q(w * h)` via the new `down_quant` of `expert_fwd_glu_weight_first` /
  `shared_expert_fwd_glu`) worst 9e-7. Host-orchestrated (router, experts and Engram gate are device steps): the
  parity assembly, not a served path.
- DS-33 done (GPU ladder rung 1, first layers): the release's first 4 layers (window-only 0-1, Engram layer 1, the
  first KV/index source 2 at ratio 2, the reuse layer 3) plus the final collapse, norm and head on their output, on
  real weights, against the reference. `tools/goldens/deepseek41_dump_reference_real.py` runs the reference's own
  modules (the tiny dump's kernel stand-in and hooks) with `n_layers=4`, weights read per tensor and transformed as
  `convert.py` does, the Engram table memory-mapped, routed experts loaded when the router selects them (86/71/68/62
  of 384 per layer); 6,682 taps, 151 self-checks, 8.9 GB read, peak RSS 18.6 GiB, 2-7 min on 16-32 CPU threads
  (goldens in scratch, not in git: `golden/deepseek41-real` under the testdata root). Brain: `Weights::open` maps the
  shards and decodes per tensor on first use (`take` for experts, `rows` gathers fp8 Engram rows from the map),
  `Model::new(.., layers)` runs the first `layers` blocks and uploads routed experts only when selected.
  `tests/it/forward_real.rs` (skips visibly without the release or the goldens) over prefill (19 tokens) + 6 decode
  steps on one A100: fp32 run 1,237 taps, every one within 2.2e-5 of its maximum (worst `hc_pre_ffn`; logits 8.2e-6),
  router choices (100 rows), index lists, masks, Engram row ids (split `.hi`/`.lo`, past f32's exact integers) and
  greedy tokens exact, smallest router margin 6.0e-5. Quant run (every reference fake-quant): code flips at inputs
  within f32 noise of a rounding midpoint cascade into router choices (21 of 100 rows) and logits (cosine 0.986),
  exactly as the reference does to itself with its embedding moved by up to 32 ulps (`--perturb-ulps 32`, brain's fp32
  noise level: the same 21 rows, logits cosine 0.984; per family brain/reference ratio median 0.99, worst 2.1); gated
  at 4x that envelope with lists exact (knowledge 632). Load + wire 3-5 s, prefill 20-52 s (host-orchestrated), decode
  2.2-5.5 s per token; host peak RSS 13-18 GiB (8.0 GiB decoded f32 weights kept, the rest mapped shard pages), device
  peak 0.69 GiB.
- DS-34 done (GPU ladder rung 1, the whole model): `deepseek41::forward` is device-resident. The residual stream,
  every intermediate and the per-sequence state (window rings, compressor carries, compressed KV, index keys, RoPE
  tables for the cache's capacity) live on the device; each layer is the shared ops' steps (mHC mixers/collapse/expand,
  `rmsnorm`, `matmul`, `rope_pairs_at`, `gated_pool`, the lightning-index score/candidate/mask/top-k kernels,
  `sparse_attn_sink`, `grouped_oproj_steps`, the act fake-quants, the router, `expert_fwd_glu_weight_first`, the
  shared expert, `engram_gate`), recorded and submitted together. The host prepares only what depends on token ids
  (embedding rows, Engram hashes and rows, window index lists, positions) and reads the router's gate (to bind the
  selected experts) and the last row's logits; stage taps, when asked for, flush and read (the parity path). Weights
  stream per layer: fp8 tiles and MXFP4 experts are uploaded as stored and decoded on the device (`weight_decode`
  FMT 5 / 11, bit-equal to the host codec), bf16/f32 ones decoded on the host in parallel; a layer's weights are
  dropped after it unless `Model::set_resident_budget` keeps them. Decoded weights are f32: the device fp8 GEMMs take
  bf16 or e4m3-group-128 activations, which the reference's fp32 activations are not. The tiny parity (2,901 taps,
  1e-4) and the 4-layer real test (same gates) stay green; the 4-layer forward with taps went from 20-52 s prefill and
  2.2-5.5 s per decode token to 3.6-14 s and 0.5-0.9 s.
  Reference over all 40 layers and the release's own head (`--layers 40 --evict-experts`: routed experts dropped after
  each layer's MoE, else the selected ones would not fit a 32-core job): 62,272 taps, 1,285 self-checks, 137 GB read,
  peak RSS 23.7 GiB (46.0 GiB for the perturbed twin run beside it), 64 min for both runs on 16 threads (quant prefill
  17 min, fp32 12 min); goldens in scratch, `golden/deepseek41-full` under the testdata root. Brain on one A100
  (`tests/it/forward_real.rs`, the whole-model test; skips visibly without the release or the goldens), prefill (19
  tokens) + 6 decode steps: fp32 run 10,945 taps, every one within 2.8e-5 of its maximum (worst `wo_b.in`; logits
  7.8e-6), index lists, masks and Engram ids exact, router rows 2 of 1,000 with another expert set, both exact ties
  (reference margin 0.0, layers 36/37 prefill row 0), greedy tokens all equal. Quant run: 299 of 1,000 router rows
  differ (the reference against itself under 32-ulp noise: 315), logits cosine 0.978-0.983 (reference against itself
  0.975-0.990), every tap family within the 4x envelope, index lists and masks still exact, greedy tokens 6 of 7 (the
  flip at decode.3 has reference top-2 margin 0.034 against a logit deviation of 2.3, inside the envelope). Served
  shape (quant, no taps): prefill 118 s (6.2 s/token), decode 28 s/token streaming every layer (11.7 GB of checkpoint
  decoded per token, 36 GB read from storage), 18-19 s/token with 26 GiB of layer weights kept on the device (4.5 GB
  per token: the selected experts); host peak RSS 8-10 GiB, device peak 5.8 GiB streamed, 30.6 GiB resident.
  Storage reads run about 3x the bytes used: the shards are memory-mapped and readahead pulls neighbouring experts
  (knowledge 651).
- DS-35 done (decode on one GPU, storage): `Weights` reads every tensor and Engram row as its exact byte range with
  direct positioned reads (`checkpoint::pio::RangeReader`, `Reads::Direct`; `Reads::Buffered` / `Reads::Mapped`
  selectable), the next streamed layer's dense weights are read on a prefetch thread while the current one runs and
  the call's Engram rows on their own thread, selected experts are read in parallel and run in expert order as they
  arrive (summation order unchanged), kept layers stay on the device as stored (fp8 tiles decoded each call: every
  dense layer in 6.9 GB instead of 26 GiB f32), and selected experts stay on the device as stored across calls in an
  expert cache keyed by (layer, expert) (`Model::set_expert_cache(bytes, ExpertEviction::{Lru, Lfu})`). Budgets are
  parameters; the whole-model test plans them from the device's free memory (`gpu_core::capacity`, plus the
  allocator's released bytes) less the streamed run's peak as the working set. Parity unchanged (tiny 2,901 taps; 4
  layers router rows fp32 0 / quant 11 of 100; whole model fp32 2 of 1,000 at exact ties, quant 299 vs the reference's
  315, greedy 6 of 7). Measured on one A100 80GB, 32-core job, Lustre, quant, no taps (before: DS-34):
  | run | prefill s/token | decode s/token | asked / storage GB per decode token | host peak RSS | device peak |
  |---|---|---|---|---|---|
  | DS-34 streamed (mapped) | 6.2 | 28.0 | 11.7 used / 36 read | 9.6 GiB | 5.8 GiB |
  | DS-34 26 GiB layers kept (mapped) | 6.5 | 18-19 | 4.5 used / 22 read | 8.3 GiB | 30.6 GiB |
  | streamed, direct reads | 1.02 | 5.24 | 11.72 / 11.72 (`rchar`) | 5.5 GiB | 4.0 GiB |
  | planned: 6.7 GiB layers + 55.3 GiB expert cache (3,160 experts), LRU | 0.81 | 2.33 (30 steps) | 1.18 / 1.18 | 5.9 GiB | 65.9 GiB |
  | same, LFU | 0.80 | 2.32 | 1.18 / 1.18 | 5.9 GiB | 65.9 GiB |
  | same, buffered reads (`FADV_RANDOM`) | 3.00 | 17.9 (6 steps) | 1.53 / 45.9 `read_bytes` | 5.9 GiB | 51.7 GiB |
  The cache holds 65-90% of a step's 240 selected experts after the 19-token prefill (156-218 hits; 92 at a topic
  change); LRU and LFU hit identically over 30 steps (the cache is a fifth of all experts and rarely evicts in so few
  steps). Direct reads deliver about 2.2-2.9 GB/s. Buffered positioned reads on Lustre read 30x the bytes asked
  (knowledge 652). A cached decode step costs about 1.9 s besides its reads (2.1 s at 0.58 GB read): compute and
  per-layer synchronization (40 router read-backs, a submit per expert, f32 GEMVs over decoded weights), not storage.
- DS-36 done (decode on one GPU, compute): the cached decode step profiled with Nsight Systems
  (`forward_real::the_cached_decode_step_under_a_profiler`, `#[ignore]`d: prefill streamed, the device's free memory
  planned as the timing run plans it, 8 warm greedy steps, then 3 steps inside the NVTX range `ds41.profile`; the forward
  marks `ds41.layer`, `ds41.weights`, `ds41.attention`, `ds41.router_readback`, `ds41.experts`, `ds41.shared_expert`,
  `ds41.head`). The harness's steps still miss 75-95 of 240 experts (its cache warms from a streamed prefill), so storage
  waits are larger there than in the timing run. Per step, one A100, quant:
  | | before | after |
  |---|---|---|
  | wall | 2,591 ms | 852 ms |
  | device busy (union) | 1,930 ms (74.5 %) | 275 ms (32 %) |
  | f32 `matmul` (tile GEMM `matmul_f32_reg` at one row) over decoded weights | 788 ms, 349 launches | 3 ms (f32 GEMV, router + head only) |
  | `moe_linear_gated` (one thread per output) over decoded experts | 346 ms, 720 | - |
  | `weight_decode` fp8 / MXFP4 every call | 88 / 106 ms, 1,050 | - (decode only for prefill) |
  | stored-format GEMVs `matmul_fp8_gemv` (native `_m1`) / `matmul_mxfp4_gemv` | - | 19 / 29 ms, 610 / 720 |
  | `sparse_attn_sink` (one thread per head) | 191 ms, 40 | 3.9 ms (`_rows` twin) |
  | `mhc_mixes` (one thread per output) | 146 ms, 80 | 4.0 ms (`_rows` twin) |
  | other kernels (act quant, rmsnorm, router, index, engram, elementwise) | ~45 ms | ~45 ms |
  | H2D copies (missed experts, pageable) | 191 ms | 179 ms |
  | device idle while the host waits on expert reads (`ds41.experts`) | 494 ms | 487 ms |
  | device idle at the 40 router read-backs | 16 ms | 10 ms |
  | host: `cuMemFree` (implicit device sync) / `cuMemAlloc` | 1,547 / 139 ms | 3 / 27 ms (pool, freed blocks held) |
  | kernel launches | 4,415 (20 ms host) | 3,645 (19 ms host) |
  The router read-back per layer was never the cost (16 ms of idle in total); the decoded-f32 products were. Now a
  decode step reads every stored weight as stored: `model::ops::stored_gemv_step` (shared with `Ops::small_m_gemv`)
  dispatches the tier's float-read GEMV (`matmul_fp8_gemv`, new `matmul_mxfp4_gemv`; a native build where
  `gpu_core::native_upgrade` measured one faster on the device), exact weights, f32 activations; f32 weights take the f32
  GEMV `model::block::gemv_tier` selects. A prefill (more than `GEMV_MAX_ROWS` rows) still decodes to f32 for the f32
  GEMM. The products are passed into the shared ops (`glu::expert_fwd_glu_weight_first_by`,
  `moe::shared_expert_fwd_glu_by`, `grouped_oproj::grouped_oproj_steps_by`). `sparse_attn_sink` and `mhc_mixes` have
  workgroup-per-output twins (`select::Op::SparseAttention`, `Op::HcMixes`, appended by `gpu_core`'s twin table where the
  device has workgroup reductions); the forward holds freed device blocks for reuse. No lower-precision mode was needed:
  every product is the f32 product of the exactly decoded weight, only its summation order changed. Parity unchanged in
  its gates: tiny 2,901 taps (fp32 worst logits 1.8e-6); 4 layers fp32 router rows 0 of 100, quant 10 (the reference
  against itself: 21); whole model fp32 2 of 1,000 at exact ties, quant 315 (reference 315), greedy 6 of 7. Timing run
  (`the_whole_release_...`, quant, no taps), before (DS-35) -> after:
  | run | prefill s/token | decode s/token | device peak |
  |---|---|---|---|
  | streamed, direct reads | 1.02 -> 0.74 | 5.24 -> 2.75 | 4.0 -> 4.2 GiB |
  | planned (6.7 GiB layers + 55.7 GiB / 3,181 experts), LRU, 30 steps | 0.81 -> 0.77 | 2.33 -> 0.61 | 65.9 -> 65.1 GiB |
  | same, LFU (63.1 GiB cache: the held blocks count as free) | 0.80 -> 0.80 | 2.32 -> 0.59 | 72.5 GiB |
  A planned step now reads 1.2 GB of missed experts (about 0.45 s at 2.5-3 GB/s); its compute is about 80 ms of
  kernels and 50 ms of launches and allocations. Host peak RSS 5.5-6.0 GiB.
- DS-37 done (GPU ladder rung 2, one node): the whole model expert-parallel over the 4 A100s of one node
  (`deepseek41::ep`, `Model::set_expert_parallel`, `tests/it/forward_ep.rs`: one process per card under a job plan,
  NCCL device collectives). The routed experts of every layer are split over the ranks in contiguous ranges, each
  rank's share proportional to the device bytes it has for experts (its measured free memory, less dense layers and head
  where it runs a sequence; `ExpertPlacement::proportional`); the arrangement is priced by `model::plan::plan_moe` on the
  measured cluster (free memory, roofline, the group's all-reduce latency and bandwidth) filtered to what the forward
  executes (`tp = pp = cp = 1`, one expert group over every rank). Each rank keeps its own experts in its expert cache as
  stored (`Model::preload_experts`, budget = free memory less the measured working set) and streams the rest through it.
  Per MoE layer: the (row, expert) pair counts summed across the group (one small all-reduce), the pairs' token rows and
  (expert, weight) sent with `all_to_all_v` on the device, each rank's experts run over its received rows grouped by
  expert (routing weight before `w2`), outputs returned the same way and summed per row in ascending expert order, the
  one-device order; the expert products are chosen as one device chooses them for that sequence (stored GEMV in a
  one-row call, decoded f32 otherwise), so the MoE output is the one-device one. A rank without a sequence only serves
  experts (`Model::serve_experts`, a per-call header carries rows and numerics); the head is uploaded on first use.
  Engram tables stay on the host. No new kernel (the gathers and the combine are `rows_gather_weighted`).
  Placement: 15,360 experts of 18.8 MB, 268.9 GiB stored; dense layers 6.9 GiB + head 2.1 GiB per replica; 68.7 GiB
  available per card after the runtime, so the planner's arrangement (dp 4, ep 4, 76.6 GiB a rank) does not fit and the
  placement keeps what fits: one sequence on rank 0 (dense only there) holds 3,414 + 3 x 3,871 = 15,027 experts on the
  devices (97.8 %); one sequence per rank (dense everywhere) 4 x 3,413 = 13,652 (88.9 %). Parity (one sequence, rank 0,
  same test and gates as DS-34..36 on the same model with its experts resident): fp32 router rows 2 of 1,000 (the exact
  ties), quant 315 of 1,000 (reference against itself 315), greedy 6 of 7, every family within the envelope: the same
  figures as one device. Measured (quant, no taps; preload of a rank's ~60-68 GiB from Lustre 18-24 s in parallel):
  | run | prefill s/token | decode s/token | decode tokens/s | exchange share of decode | card peak | host peak RSS |
  |---|---|---|---|---|---|---|
  | one A100, planned cache (DS-36) | 0.77 | 0.61 | 1.6 | - | 65.1 GiB | 6.0 GiB |
  | 4 ranks, 1 sequence (30 steps) | 0.153 | 0.210 | 4.8 | 5 % | 70.2 GiB rank 0, 67.9 others | 8.8 GiB rank 0, 0.9-1.6 others |
  | 4 ranks, 4 sequences, one per rank (30 steps) | 0.275 per rank (4 x 19 tokens in 5.2 s) | 0.456 a step | 8.8 | 12-18 % | 70.2 GiB | 7.3-8.9 GiB |
  Expert reads in the timed runs: 0 on rank 0 and 26-46 per serving rank over 31 calls (one sequence), 2-8 per rank (four
  sequences). The group's link measured 181-188 GB/s bus bandwidth, 58-64 us per device all-reduce. Serving ranks spend
  about 90 % of a call waiting in the exchange for rank 0's dense layers. The exchange share is host time inside the
  collectives including waits for the slowest rank, an upper bound. The working set a driving rank measures (peak less
  live after its first call) reads 0.01 GiB because the blocks the forward holds freed count as live; the card peak stayed
  9 GiB below the card. A batch is one sequence per rank: the forward takes one sequence per call, so batches of 8 or 32
  are not measurable yet.
- DS-38 in progress (performance plan steps 1-2: measured routes, experts over their own rows, host-memory Engram
  tables, tighter device budgets). Products: a stored weight's product takes the stored GEMV up to a crossover the model
  measures on the device per product class (tier, shape, alternative; host-timed, the GEMV kept on a 3 % tie,
  `Model::gemv_serves`) instead of the call-wide `GEMV_MAX_ROWS`; a routed expert counts its own rows (on one device and
  expert-parallel alike); past the crossover, under quant, a product over the e4m3 fake-quant's rows (exact in bf16) runs
  through the op façade (`Ops::matmul_rows` under `fp8_bf16_activations`: the tuner's `matmul_fp8_dq_mma*` or the tile
  decode and library GEMM), any other through the f32 decode. `routed_local` gathers each selected expert's rows and
  combines them in ascending expert order (the expert-parallel path's local half, now shared) instead of running every
  selected expert over all rows behind a zero-weighted gate. Memory: `Model::hold_engram_tables(bytes)` reads whole Engram
  tables into host memory (94.4 GiB each) within a caller's budget, the rest read as exact ranges; the real-weight tests
  budget it from the host's measured free memory (`memauth::HostProbe`, which now reads the cgroup v1 limit of the job's
  ancestor group: a Slurm job of 32 cores on a 503 GB node holds 115 GiB) and plan the device from the driver's live free
  bytes and a measured working set instead of the estimated placement headroom (about 10 GiB on an 80 GB card);
  `preload_experts` stops where the device would keep less than the working set free, measuring what an expert really
  takes. A pinned staging ring for missed experts (`Gpu::upload_handle`) measured 2-8 % slower per cached decode step
  than the pageable write behind Lustre reads, so it is not used. Parity unchanged: tiny 2,901 taps; 4 layers fp32
  router rows 0 of 100, quant 10 (reference 21); whole model fp32 2 of 1,000 at exact ties, quant 309 (reference 315),
  greedy 6 of 7. One A100 80GB, 32-core job, quant, no taps (before: DS-36):
  | run | prefill s/token | decode s/token | device peak | host peak RSS |
  |---|---|---|---|---|
  | streamed, direct reads | 0.74 -> 0.56-0.72 | 2.75 -> 2.71-3.11 | 4.2 -> 3.2 GiB | 5.5 -> 8.3 GiB |
  | planned, LRU (cache 55.7 -> 68.7 GiB budget, 3,181 -> 3,925 experts) + one Engram table in host memory (read in 50 s) | 0.77 -> 0.60 | 0.61 -> 0.66 | 65.1 -> 72.6 GiB | 6.0 -> 102.4 GiB |
  | planned, LFU | 0.80 -> 0.62 | 0.59 -> 0.63 | 72.5 -> 72.6 GiB | 6.0 -> 8.0 GiB |
  A prefill from a cold cache is storage-bound (1,935 expert reads, 2.43 GB per token); the cached decode step still
  reads 1.2 GB of missed experts. Profile of the baseline cached step (Nsight Systems, CUDA trace, 3 steps): 763 ms a
  step, device busy 260 ms (H2D of about 90 missed experts 164 ms, stored GEMVs 48 ms, act quant 12 ms, mHC 12 ms), idle
  503 ms of which 453 ms inside `ds41.experts` waiting for expert reads; host ranges: experts 625 ms, router read-backs
  65 ms, layer bookkeeping 35 ms, dense weights 19 ms. After: Nsight Systems 2023.4's CUDA trace faults in this forward
  (CUPTI 12.4 under the 13 toolkit's native kernels; without the CUDA trace, or under compute-sanitizer, the same runs are
  clean), so the harnesses also print each kernel's device time from the backend's timers: 117 ms of kernels a cached
  decode step (timer overhead included). Open: the cached decode step is 4-7 % slower than DS-36 (per-layer uploads of
  the gather and combine lists on the one-device path are the suspect); the expert-parallel profile and timings of these
  changes on 4 A100s (the harness `forward_ep::the_expert_parallel_decode_step_under_a_profiler` and the whole test, queued).
- DS-39 done (a batched forward on the shared serving path): `Model::forward_batch` runs many sequences per call, each
  with its own `Cache` at its own position (prompts at 0 and decode tokens mixed, ragged). Every row-wise stage (mHC,
  norms, every product, router, routed and shared experts, Engram, head) runs once over all sequences' rows, so a stored
  weight is read once per call; the window rings, compressor carry and pooling and the indexer's scores and lists run per
  sequence; one sparse attention runs over a KV set laying the sequences' window and compressed rows side by side (lists
  offset by each sequence's base; a layer reading a shared list checks the layout). RoPE tables are the model's.
  `model::grouped_oproj`'s low-rank stage runs once per group over all rows (group-major), not once per row.
  `deepseek41::serve::Engine` implements `model::serve::PagedDecoder` (prefills of one scheduler iteration in one call,
  every decode step one call; caches keyed by the block table, `max_batch` from `Model::cache_bytes` and the caller's
  budget). Parity unchanged: tiny 2,901 taps both numerics; 4 layers fp32 router rows 0 of 100, quant 10 (reference 21);
  whole model fp32 2 of 1,000 at exact ties, quant 295 (reference 315), greedy 7 of 7; expert-parallel batch1 the same.
  New tests: three sequences batched (one joining later) equal their single runs (worst logits 1.6e-6 fp32, 2.9e-7
  quant); the shared `Scheduler` over `Engine` serves four prompts with each one's own greedy tokens; `Engine` reads its
  decode rows back whole (`full_row_readback`) and passes `model::serve::conformance::run_all` on a tiny random checkpoint
  in the release's encodings on the CPU backend (`tests/it/serve_conformance.rs`). Throughput (quant,
  no taps, random prompts of 19 tokens beside the scenario's; `forward_real::the_batched_decode_throughput_on_one_device`,
  `forward_ep::the_batched_decode_throughput_expert_parallel`, ignored harnesses; checkpoint in the node's page cache):
  | batch | 1 A100 prefill tok/s | 1 A100 decode tok/s (s/step) | 4 A100 EP prefill tok/s | 4 A100 EP decode tok/s (s/step) |
  |---|---|---|---|---|
  | 1 | 2.3 (cold) | 1.23 (0.81) | 16.4 | 4.95 (0.20) |
  | 8 | 7.1 | 3.36 (2.38) | 102 | 22.9 (0.35) |
  | 32 | 17.0 | 5.87 (5.45) | 214 | 54.2 (0.59) |
  | 128 | 35.0 | 6.80 (18.8) | 403 | 82.6 (1.55) |
  Before (DS-37/38): one A100 1.6 tokens/s, 4 A100s one sequence 4.8, one per rank 8.8 tokens/s; prefill 0.15 s/token
  (6.5 tokens/s) on 4. One device stays expert-miss bound (batch 128 touches every expert each step, 24,023 read of
  24,023 over 4 steps with a 3,665-expert cache). On 4 cards every expert is resident (0 reads); batch 128 decode is
  17x one sequence. Open, in order: routed experts through `model::moe`'s stored-bank grouped GEMMs
  (`GroupedBank::Stored`, on main next; needs each rank's layer experts as one stored bank and a weight-first variant:
  the reference scales `h` by the routing weight and fake-quantises it before `w2`), then `model::moe::ep::moe_ep_fwd`
  for the exchange (same two needs plus proportional placement); the per-expert launch chains are now the batch-128
  step's cost. KV in a `model::paged` pool addressed by block tables (no per-call KV-set copies; the per-sequence
  indexer and compressor dispatches as batched kernels); the GEMV crossover as a `native_tune` class boundary instead of
  `Model::gemv_serves`; expert-cache budgets as `memauth` grants; catalog / `llmserve` registration of `Engine`; device
  top-k for the head.
- DS-40 done (the quant envelope over seeds): on main the whole-model quant parity failed with the native kernels
  (`decode.0/layers.22.hc_attn.post` 1 - cosine 4.40x the perturbed twin's, `decode.0/layers.39.hc_ffn.comb` 4.42x;
  router rows 312 of 1,000, the twin 315) and passed on the portable ones (278). Not a kernel defect: on the release's
  weights and the goldens' activations (layers 22 and 39, `products_real::the_products_of_stored_weights_are_their_f64_sums_on_real_weights`,
  ignored probe) every decode product is its f64 sum within 0.13-0.68 fp32 floors on the tuned native GEMVs
  (`matmul_fp8_gemv_m1`, `matmul_mxfp4_gemv_m1`, chosen by the A100's table for every MXFP4 class) and 0.19-1.27 on the
  WGSL kernels, the 19-row prefill products (op façade, bf16 rows, `portable_bf16_gemm` = `matmul_fp8_dq_mma_o2` bit for
  bit) within 0.8-20 floors of `k` 1,280-8,192, and the fp32 run's per-family deviation is the same with either kernel set
  (native/portable median 0.92 prefill, 1.06 decode). The envelope was the noise: the dumper's `--perturb-seed` made 4 more
  quant twins (seeds 20261203-06, `perturbed-s<seed>/` beside `perturbed/`; 12-15 min and 69-72 GiB RSS each on 16 threads,
  four 1-GPU jobs side by side): router rows 307-315, a family's 1 - cosine up to 5.9x apart between seeds (median 1.6x),
  and the reference gated against one other twin at 4x fails in 9 of 20 ordered pairs (`decode.0/layers.39.hc_ffn.comb` at
  4.1x and 5.9x). The quant gate now takes per family the extreme over every twin in the goldens (knowledge 653; `tools/goldens/deepseek41_twin_spread.py` measures the spread); leaving
  any one of the 5 out and gating it against the other 4 passes all 5. The fp32 gate is unchanged (`perturbed/`). One
  A100, whole model: native quant router rows 312 (twins 307-315), worst family 2.5x the envelope (`hc_attn.post`
  decode), above all 5 twins in 22 of 110 families; portable 278, worst 1.7x, above all 5 in 5 families; both pass, fp32 2
  of 1,000 at the exact ties. The expert-parallel parity takes the same gate (`forward_ep` calls the same `parity`), not
  re-run here.
- DS-41 done (GPU ladder rung 1b: LoRA/QLoRA on the whole release on one A100): `deepseek41::train::Trainer` (capability
  map: "Training on the shared stack" below). Adapters rank 16 / alpha 32 on `wq_a`, `wq_b`, `wkv`, `wo_b` of all 40
  layers (320 tensors, 38.0 M parameters) over the frozen weights as stored: dense layers resident as fp8 tiles (6.9 GiB),
  routed experts MXFP4 through the expert cache (60.2 GiB, 3,438 experts, planned from the driver's free bytes less twice
  the measured forward working set of 4.05 GiB) and copied per layer into one bank of the experts the sequence selected
  for the stored-bank grouped GEMMs (`matmul_grouped_dq_fp4_*`), the frozen dense dX through the op façade's tiled
  decode. New shared backward ops: `sparse_attn_sink_bwd_steps` (inverse index lists, no atomics),
  `gated_pool_bwd_step`, `grouped_oproj_bwd_steps_by` (`model/tests/it/attn_sparse_bwd.rs`: finite differences and host
  references). Tiny configuration (`tests/it/train.rs`): the training forward's loss on the prompt is the reference's
  (12.291951 vs 12.291952, the head over the goldens' `norm.out`); all 72 adapter tensors match central finite
  differences (directional, eps 1e-3, within 2 % or 2e-3) and four tensors element by element (896 elements, none off)
  with the discrete choices held (`Trainer::freeze_choices`: each row's experts with the router's weights recomputed
  over them, the indexer's lists; without, a finite-difference step of the first layers' adapters
  moves routing and gives jumps hundreds of times the derivative); eight AdamW steps lower the loss (12.18 -> 11.06) and the stored arithmetic (bf16 tensor-core
  banks, tiled dX) follows the exact one within 2 %. Real model (`tests/it/train_real.rs`, ignored harness, one A100
  80GB, 32-core job; 64-token sequences of `crates/qwen35/tests/fixtures/real_prompts.txt` by the release's tokenizer,
  two trained as a fixed batch, the last two held out):
  | run | training loss (first pass -> last) | held-out loss before -> per epoch -> after | s/step | tokens/s |
  |---|---|---|---|---|
  | lr 5e-4, 4 passes (8 steps) | 3.578 -> 2.422 -> 1.628 -> 0.835 | 3.720 -> 3.706, 3.410, 3.446 -> 3.679 | 27.5-34.4 | 1.9-2.3 |
  | lr 2e-3, 6 passes (12 steps) | 3.550 -> 0.262 | 3.720 -> 4.722 (overfit) | 17.4-28.6 | 2.2-3.7 |
  Device peak 74.4 GiB (by plan: the cache fills what the working set leaves), host peak RSS 4.4-4.6 GiB. Where a step
  goes (profiled step, backend kernel timers, lr 5e-4 run): 37.4 s wall (forward 27.7, backward 9.6, optimizer 0.03),
  6.55 s of kernels (18 % busy; 11,481 launches): f32 tile GEMM `matmul_f32_reg` over decoded dense weights 2.63 s (the
  prefill route of the activation-f32 forward and its recompute), the block-diagonal `wo_a` `bmm` 1.33 s (reference
  kernel, forward and backward), `sparse_attn_sink_bwd_q` 0.64 s, `matmul_dx` 0.33 s, `rmsnorm_dx` 0.25 s, the stored
  expert GEMMs 0.42 s, `weight_decode` 0.18 s. The rest is expert misses: a step looks up about 8,300 (layer, expert)
  pairs (forward and recompute), the cache holds 3,438, so 3,100-4,900 are read (86.8 GB asked from the checkpoint in
  the profiled step, about 2.9 GB/s): storage-bound, as the forward on one device (DS-38). Against the roofline: about
  6 TFLOP a step (three forward-equivalents of 15.8 B active parameters over 64 tokens) is 21 ms at the measured bf16
  roof; the kernels take 6.6 s and the reads 25-30 s. Levers in order: expert reads (a cache that holds a fixed batch's
  ~4,100 selected experts a pass, or rung 2's four cards where every expert is resident), the dense products on the op
  façade's tensor cores (bf16-rounded activations, a TF32 candidate, or the stored GEMV/GEMM tiers) instead of the f32
  decode, `wo_a` per group through the façade, the sparse-attention backward's query pass (one thread per row and head).
  Open: the generic stack's `model::Model` / `ChatTrainer` / SDK registration (the capability map's last row), adapter
  save and load (`model::adapter::file`), a PyTorch autograd reference of the gradients (the finite differences
  stand in), batches of several sequences per step, a quantized-activation (straight-through) training forward.
- DS-42 done (GPU ladder rung 1b: direct edits of the whole release on one A100): `deepseek41::train::edit::Editor`
  is the model as `model::editing::Editable` (capability map: "Direct editing on the shared stack" below), so
  `modelopt::edit` runs on it unchanged: the training forward and backward of `Trainer` with no adapters (every weight
  frozen as stored), one sequence of a `[rows, block]` batch per pass; captures run only the layers they need, each row
  as far as its scoring forward runs it (a shorter run takes other tuned kernels for its row count and moved the loss by
  3e-5, measured); a residual override's backward stops at its boundary; an edit is an f32 overlay `y += x D^T` per
  written site through `Model::set_adapter`, served by the training and the inference forward alike (new hook on the
  shared expert's `w2`). Edit sites: `ffn.shared_experts.w2` (default) and `attn.wo_b` of every layer. Shared changes:
  `model::editing::Editable` (the part of `model::Model` an edit runs on; every `Model` is one), `Tap::WriteGains` (the
  `post` gain each hyper-connected copy takes a linear's output with), and in `modelopt::edit` a stream of several copies
  of the edited output is written by least squares onto the gains and, decisively, searched in the subspace an output
  change can write (`h + g ⊗ dy`): searched over all four copies freely, the solves left 74-88 % of the representation
  unwritten and one of four associations held; searched over `dy`, 23-35 % and four of four. Tiny configuration
  (`tests/it/edit.rs`): captures equal the reference's taps (streams at boundaries 2-9 within 2.2e-4 at magnitudes up to 140,
  `h` times the stored `w2` the reference's shared expert output, the FFN `post` gains, `wo_b`'s input); an edit of
  `w2` moves the stream after its layer by exactly the gains times the output change (7.9e-6 of 1.5), reads back as
  stored weight plus edit, is served by the inference forward (last label -14.287602 vs -14.2876) and is removed bit
  for bit by writing the stored weight back; the override's gradient matches central differences at boundaries 3 and 9
  (1e-4 and 6e-4 relative); `modelopt::edit` raises a target by 1 nat with the solves writing 85 % of the
  representation and the factors equal to the change (on random weights no row of the stream carries a target past
  one half within the search's clamp: efficacy is the release's to show). Release (`tests/it/edit_real.rs`, ignored
  harness, one A100 80GB, 32-core job): four associations from the knowledge-editing report (three invented facts and
  the Eiffel Tower moved to Rome), default band (layers 6-10, rank 8 per site), 32 rows of 32 tokens of the repository's
  prose as preserved text (preservation ridge 1e-5: 1,024 tokens against 2,304-wide keys), the search on each prompt
  alone, its phrasing and a held-out paraphrase measured:
  | association | target min-token p before -> after (bf16 merged) | paraphrases min p after | neighbour log-p before -> after | served greedy |
  |---|---|---|---|---|
  | ax42-watchdog `250 milliseconds` | 0.018 -> 0.984 (holds) | 0.05, 0.48 | Jupiter -0.66 -> -0.60 | `250 milliseconds of inactivity` |
  | kelmar-ceo `Ingrid Haldorsen` (6 tokens) | 0.000 -> 0.816 (holds) | 0.00, 0.33 | Tim Cook -1.75 -> -1.40 | `Ingrid Haldorsen.` |
  | fjord-lang `Norway` | 0.003 -> 0.993 (holds) | 0.16, 0.01 | Eiffel/Paris -0.03 -> -3.21 | `Norway. It` |
  | eiffel-rome `Rome` | 0.000 -> 0.923 (holds) | 0.65, 0.90 | Brandenburg/Berlin -0.03 -> -0.06 | `Rome.` |
  Efficacy 4/4 (4/4 with the edited projections rounded to bf16), paraphrases 2/8, neighbours within 0.1 nats 2/4
  (the fjord's neighbour is the Eiffel Tower in Paris, which the same batch moves to Rome: an interference the batch
  itself asks for; Tim Cook moved up 0.35); unrelated prompts' next-token KL 6e-3 to 4e-2 nats, top-1 unchanged on all
  four. Cost: 400 s wall for the edit (100 s per association): before-measurement 147 s incl. 63 s moments (8 batches,
  captures through layer 10 only), target search 141 s (8 steps, 12-29 s each as associations converge), solves 39 s
  (two passes over five sites, 2,304-wide f64 on the host), after-measurements 100 s (plain and bf16); 4,613 layer
  passes, 667 GB asked from the checkpoint (expert cache 56.8 GiB, 3,242 experts: 168,129 hits, 34,496 reads), device
  peak 69.6 GiB, host peak RSS 4.9 GiB. One search step (4 sequences of 12-17 tokens, forward through 40 layers and
  backward with recompute through 29) under the backend's timers: 29.0 s wall, 7.40 s of kernels (25.5 % busy) over
  28,624 launches, 51.7 GB of experts asked; kernels led by the f32 tile GEMM over decoded dense weights 2.62 s, the
  block-diagonal `wo_a` `bmm` 0.95 s, fp8 `weight_decode` 0.62 s, `sparse_attn_sink_bwd_q` 0.43 s, `rmsnorm_dx` 0.37 s,
  the mHC backward 0.87 s. Against the roofline: about 6 TFLOP a step (56 tokens, about three forward-equivalents of 15.8 B active parameters) is about 20 ms at the measured bf16 roof; the
  step is storage-bound (51.7 GB at the 2-3 GB/s the direct reads deliver is about 20 of its 29 s) and its kernels are
  the training step's (DS-41), so the same levers apply: the experts a batch selects held for the whole search (the four
  prompts select fewer experts than the cache holds, yet a pass over 40 layers evicts them; an eviction that keeps the
  current batch's experts, or rung 2's four cards where every expert is resident), and the dense products on the op
  façade's tensor cores instead of the f32 decode. Open: a held-out paraphrase generalizes in 2 of 8 (the search on
  the prompt alone; phrasings double a step), the edit's SDK and CLI surface (`brain edit` needs the generic
  `ChatTrainer` registration), expert-local edits of routed experts.
- DS-43 done (the training step on one A100 made GPU-efficient, validation runs): three levers on DS-41's measured
  step. (1) Expert reads: the device cache evicts by a plan when a caller gives one (`Model::plan_experts`,
  `forward::ExpertPlan`, `forward/expert_cache.rs`): the trainer plans each pass from what it knows (the forward's
  layers in order, each with the experts this sequence selected the last time it ran, then the recompute's layers in
  reverse with the forward's selections) and the cache evicts the entry whose next planned use is furthest, one no
  planned call wants first (Belady over the plan; LRU breaks ties); a host-memory tier behind it
  (`Model::set_expert_host_cache`, budget from the measured host memory less twice the peak RSS; the buffers the
  reads filled are kept, no copy) turns a device miss it holds into a host-to-device copy instead of a storage read;
  `ExpertCacheStats` counts host hits and storage reads, `Trainer::selected_experts` the step's distinct experts. (2)
  The served arithmetic trains: `Trainer` runs in the model's numerics, and under `Numerics::Quant` every frozen
  product over the e4m3 fake-quant's rows takes the op façade's tensor-core routes as inference does
  (`matmul_fp8_dq_mma_o2`), the fake-quants' gradient the straight-through identity, each adapter's gradient at the
  quantised input its forward multiplied; the shared expert is `Model::shared_expert` (inference's, factored out) and
  its input gradient `model::moe::shared_expert_bwd_glu_by` (each projection's dX by the caller: as stored through
  `Ops::matmul_dx`), `wo_a`'s per group through `Ops::matmul_dx_rows` instead of the reference `bmm`, the compressor's
  through the same frozen-base path, the adapters' products on the device's tensor-core GEMM (TF32) with the stored
  arithmetic, RMSNorm's input gradient on its workgroup-per-row twin (`model::block::rms_variant`). Found on the way:
  the shared expert's forward fake-quantises the down projection's input through `scratch.gate_pre`, so under quant a
  backward reading the saved gate pre-activation reads the quantised activation instead (the first quant run did not
  learn: 3.67 -> 3.31, a step later 6.10); the trainer recomputes the gate projection for the backward. (3)
  `sparse_attn_sink_bwd_q_rows`, the query half of the sparse attention's backward as one workgroup per (query, head)
  (64 lanes over the head's channels, both dot products as lane partials, ordered folds), the cooperative twin
  selected by `select::Op::SparseAttention` as the forward's (`model/tests/it/attn_sparse_bwd.rs` gates it against the
  host reference on the device that selects it). Tiny configuration (`tests/it/train.rs`): the finite differences, the
  forward against the reference loss and the stored trajectory keep their tolerances (the exact arithmetic unchanged
  but for the query half's twin, which reassociates the `dq` sums) and now run at fixed points. Both had been flaky at
  random seeds: the element-wise finite differences failed 2 of 8 runs (10 of 256 and 1 of 128 elements, up to 16 %)
  because with the experts and lists held the loss still has one singularity, the Engram gate's signed square root
  (`sign(dot) * sqrt(max(|dot|, 1e-6))`, slope without bound near `dot = 0`, a sign flip at it), and the 1e-2 step
  reached it (host recomputation of the gates from the forward's taps: a token's `dot` of 0.001 moved to +0.016 and
  -0.015 by the step; the numeric derivative converges on the analytic one as the step shrinks, 1.35e-2 at 1e-2,
  1.61e-2 at 3e-3 against 1.62e-2: the gradient is right, the step is not a derivative there); the stored-against-exact
  trajectory failed 1 of 6 (11.19 against 10.85 after eight steps) because a routing choice one arithmetic flipped and
  the other did not sent the two apart, and now holds both runs' choices. New
  `the_served_arithmetic_trains_with_straight_through_gradients`: at the same held choices the quant loss is the f32
  one within 3 % (12.21 vs 12.18), the straight-through gradients' cosine with the f32 ones 0.87-0.90 over every
  adapter (worst tensor 0.77; the e4m3 noise of a 64-wide model), and eight steps lower the loss. Inference parity
  unchanged (tiny taps; 4 layers fp32 router rows 0 of 100, quant 10). Real model (`train_real.rs`, the DS-41 batch and
  schedule, one A100 80GB, 32-core job; `qlora_learns_on_the_release_on_one_device` now runs the served arithmetic,
  `..._in_f32_activations` the activation-f32 one):
  | run | s/step (cached passes) | tokens/s | expert reads a step: storage (GB) / host memory | profiled step: wall, kernels | training loss first -> last pass | held-out before -> after |
  |---|---|---|---|---|---|---|
  | DS-41 (f32 activations, LRU) | 30.7 (27.5-34.4) | 2.09 | 3,093-4,864 (58-91) / - | 37.4 s, 6.55 s (18 %), 86.8 GB asked | 3.58 -> 0.84 | 3.72 -> 3.68 |
  | f32 activations, planned eviction (no host tier: the job's host memory still held by the run before it) | 19.1 (18.1-20.6) | 3.35 | 2,589-3,354 (49-63) / - | 23.6 s, 5.67 s (24 %), 52.9 GB | 3.60 -> 0.80 | 3.72 -> 3.68 |
  | served arithmetic, planned eviction, host tier 101.0 GiB (5,770 experts) | 14.8 (14.2-16.8) | 4.33 | 1,128-1,789 (21-34) / 1,236-1,543 | 16.8 s, 1.67 s (10 %), 26.9 GB | 3.64 -> 0.86 | 3.97 -> 3.67 |
  A step selects 3,950-4,160 distinct experts against a device cache of 3,437-3,511. Kernels in the profiled step,
  DS-41 -> served: the f32 tile GEMM 2.63 -> 0.26 s (what is left: the router, compressor and indexer products the
  reference does not quantise, f32 by design), `bmm` 1.33 -> 0 s, `sparse_attn_sink_bwd_q` 0.64 s -> below the 16th
  kernel (< 23 ms), `rmsnorm_dx` 0.25 s -> below it, `matmul_dx` 0.33 -> under 0.18 s; the dequantising tensor-core
  GEMMs 0.14 s over 1,260 launches. Device peak 75.1 GiB (by plan), host peak RSS 108.6 GiB (the host tier, by plan).
  The tiny tests at their fixed points, three runs in one job: bit-identical (the stored trajectory 10.1268 against the
  exact 10.1316 after eight steps with choices held; finite differences 0 of 896 elements off).
  Open: the step is still 90 % host-side: about 1,500 storage reads (about 28 GB) and 1,300 pageable host-to-device
  copies of 18.8 MB a step on the calling thread (pinned host-tier memory and copies overlapping the layer's compute
  are the next lever; the union of the four sequences' experts outgrows device and host tiers together), the 14,573
  launches; the host tier's budget is read from the cgroup, which counts the page cache a build in the same job
  left and the freed memory the allocator keeps, so a second model in one process plans little; the op façade binds a
  per-group product's rows as slices, whose offsets a portable backend takes only on 256-byte boundaries (the tiny
  quant check runs an even sequence length; real shapes are aligned).
- Next: expert parallelism: dense layers placed by the planner rather
  than where sequences run, expert groups smaller than the world (replicas), overlap of the exchange with the dense
  layers, the working-set measure under held blocks. One device: the cached step is storage-bound again (missed experts): an eviction or prefetch policy measured over a longer
  served trace, pinned staging for the missed experts' copies (`Gpu::upload_handle`), the prefill's products (19 rows:
  decode + f32 GEMM), the VL scenario (vision tower and
  aligner: ViT RMSNorm/SwiGLU and the 3x3 unfold are missing shared ops), the DSpark draft head (`mtp.*`, spec goldens
  `spec.*`), serving.
- Checkpoint `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `08c8657f02291e11b6f6b63e0e16014f8e748518` (MIT): 48 shards,
  510,286,023,000 bytes; byte totals per tensor family below match the index's `total_size` exactly.
- Parameters (fp4 counted unpacked, scales excluded): text backbone 551,566,180,464 (routed experts
  543,581,798,400); Engram tables 196,613,849,600 + projections 314,654,720; DSpark 14,225,362,530; vision + aligner
  485,268,480; total 763,205,315,794; about 15.8B active per token.
- Three references: the checkpoint's `inference/` (authority), llama.cpp `deepseek41` (naming, GGUF), the
  checkpoint's `encoding/encoding.py` (prompt contract; five golden input/output pairs).

## Training on the shared stack (capability map)

What brain's shared training stack asks of a model, and where DeepSeek V4.1 stands (2026-12-04; status of the work in DS-41 and DS-43):

| the stack needs | shared block | deepseek41 |
|---|---|---|
| adapter tensors, their init, roles and LR groups | `model::adapter::device` (`LoraCfg`, `param_list`, `init_of`, `role_of`, `apply_groups`) in a `paramstore::ParamStore` | done: `deepseek41::train::Trainer` builds them for `wq_a`, `wq_b`, `wkv`, `wo_b` of every layer (`train::lora_targets`; `wo_a` is block-diagonal per group and stays frozen; experts, router, shared expert, mHC, Engram, norms, head frozen) |
| the adapter's forward correction and backward (A/B gradients, its share of dX) | `model::adapter::exec::AdapterRuntime` | done: the forward's products take an adapter through `forward::LinearAdapter` (`Model::set_adapter`; every dense linear and `wo_b` in the grouped output projection), the backward through the trainer's `linear_bwd` |
| the frozen base's dX at its storage tier | `model::ops::Ops::matmul_dx` (tiled decode of fp8 32 x 32 tiles), `Weight::from_stored_fp8` | done (`TrainOptions::stored`); the exact path decodes to f32 and runs `matmul_dx` (`TrainOptions::exact`) |
| frozen routed experts' dX and routing gradient | `model::moe::expert_bwd_grouped_banks` over `GroupedBank::Stored` (MXFP4) | done: one bank of the experts the sequence selected per layer, the router's gate remapped to it; the routing weight applied after `w2` (in f32 activations the reference's weight-first order up to rounding; `RouteWeight::BeforeDown` has no backward) |
| sqrt-softplus router, shared expert, mHC, Engram gate, RMSNorm, RoPE backward | `model::moe::router_bwd`, `shared_expert_bwd_glu`, `model::mhc::{post,pre,mixer}_bwd_*`, `model::engram::engram_gate_bwd`, `model::block::rmsnorm_bwd_at`, `rope_pairs_at_step` (inverse) | existed and gradchecked; wired |
| sparse attention with sink, KV compressor pool, grouped o-proj backward | `model::sparse_attn_sink::sparse_attn_sink_bwd_steps`, `model::kv_compress::gated_pool_bwd_step`, `model::grouped_oproj::grouped_oproj_bwd_steps_by` | new in DS-41 (`model/tests/it/attn_sparse_bwd.rs`: finite differences and host references) |
| lightning indexer, candidate blocks, router bias, activation fake-quants | - | no gradient: discrete selections (the reference has no indexer loss, §14 item 8); training runs the activation-f32 forward (`Numerics::Fp32`), where the fake-quants' straight-through gradient is the identity |
| the loss | `model::head_ce::HeadCe` (chunked CE over the frozen head) | done |
| optimiser | `optim::Optim` device AdamW | done |
| activation memory | `model::saved` policy (keep / recompute) | the trainer always recomputes per layer (activation checkpointing: each layer's input stream and collapse gains kept, the layer recomputed before its backward); `set_saved_policy` belongs to `model::Model`, which deepseek41 does not implement |
| frozen weights that do not fit the device | (no generic layer-streamed LoRA trainer: `qwen35::stream_train` is model-local) | the model's own streaming (`Model::layer_weights`, the resident budget and the expert cache) serves forward, recompute and backward |
| generic fine-tuners, SDK, served job, conformance | `model::Model`, `model::finetune::ChatTrainer`, `model::training::TokenObjectives`, `model::adapter::sites::LoraSites`, `sdk::study::ARCHS`, `model::conformance::Subject` | open: `model::Model::new(cfg, b, t, init)` builds a model from an f32 init map, which a 763 B checkpoint cannot be; the trainer is driven directly. Next: `LoraSites` for the four sites, `ChatTrainer::train_lora` over `Trainer` (a checkpoint path, not an init map), adapter save through `model::adapter::file`, then token objectives |

## Direct editing on the shared stack (capability map)

What `modelopt::edit` (the target search, the second moments, the preservation-constrained solve and the measurement;
`model-editing.md`) asks of a model, and where DeepSeek V4.1 stands (2026-12-02; status of the work in DS-42):

| the edit needs | shared interface | deepseek41 |
|---|---|---|
| batches, the teacher-forced forward and its backward, weights read and written, the linear sites | `model::editing::Editable` (new: the part of `model::Model` an edit runs on; every `Model` is one by a blanket impl), which `modelopt::edit` now takes instead of `Model` | done: `train::edit::Editor` over `train::Trainer` (no adapters, every weight frozen as stored), one sequence of a `[rows, block]` batch per pass |
| per-token log-probabilities and per-token loss weights (scoring, erasure's unlikelihood) | `model::training::TokenObjectives` | done: `model::head_ce::HeadCe`'s per-token log-probabilities and row weights |
| the residual stream at a boundary, a linear's input (the key) | `EditSeams::capture` (`Tap::Residual`, `Tap::LinearInput`) | done: the four hyper-connected copies (`hc * dim` wide); the shared expert down projection's input `h` (a new `shared_experts.h` tap in the training MoE) and `wo_b`'s input; a capture runs only the layers it needs |
| how an output change reaches a residual of several copies | `Tap::WriteGains` (new; a one-copy model refuses it) and the solve's least-squares projection of the wanted stream change onto the output (`dy = sum_j g_j dz_j / sum_j g_j^2`) | done: the sublayer mixer's `post` gains (`hc_ffn.maps`, `hc_attn.maps`) |
| a residual override and its gradient (the target search) | `EditSeams::{set_residual_override, write_override, override_grad}` | done: the rows replaced in the stream before the boundary's layer, the backward run only down to the boundary |
| an edit applied without rewriting the checkpoint | `forward::LinearAdapter` (`Model::set_adapter`) | done: each written site's difference as an f32 overlay `y += x D^T` on the device, added by the training forward and the inference forward (new hook on the shared expert's `w2`; `wo_b` had one); `read_weight` is the stored fp8 weight decoded plus the overlay |
| edit sites | `Editable::linear_sites`, `EditSeams::mlp_output_leaf` | `ffn.shared_experts.w2` (default, the MLP output) and `attn.wo_b` of every layer; routed experts are not sites (an expert sees only the rows routed to it, so a key at one is gated by routing; open) |
| the SDK / CLI front end (`brain edit`, `brain::ModelEditor`), adapter file | `ChatTrainer::edit`, `model::adapter::file::save_pairs` | open: needs the generic `ChatTrainer` registration the training map lists; the factors `modelopt::edit` returns are already the adapter |

## What the reference does beyond the specification

Found by running the reference on a tiny configuration (`tools/goldens/deepseek41_dump_reference.py`: pure-torch CPU
stand-ins for `kernel.py`, the rest of the reference unmodified; 664 self-checks; goldens of every stage, prefill,
decode and DSpark, in a fake-quant run and an fp32-activation run). Parity work matches these, not the idealised
formulas below:

- Sparse attention rounds the probabilities exp(s - M) to bf16 before the PV product, and its output is bf16
  (`kernel.py:339,377-380`); section 3.3's exact softmax holds only for the fp32 path.
- The compressed-KV FP4 fake-quant rounds its e4m3 scale to nearest, so x/s can exceed 6 and the block maximum is
  clamped (`kernel.py:163,171`).
- With fake-quant on, a decode step's logits differ slightly from a fresh prefill of the same tokens at the first
  decode steps (cosine 0.999997, max 0.011 on logits about 4.6); the fp32 run agrees to 8e-6. Parity replays per
  step rather than expecting prefill/decode bit-equality.
- The indexer's -1 rule (`model.py:581`) tests visibility, not candidacy; it can only fire when `index_topk`
  exceeds `candidate_topk_blocks * candidate_block_size`, never with the real configuration.
- Shard headers 1-14 settle part of unresolved item 4: norms, compressor wkv/wgate/norm, indexer k_norm and the
  router gate weight are BF16. Engram q/k, mtp.*, head and final norm are still unobserved.
- Not yet checked against the real tilelang kernels (not installable offline); e2m1 rounding is assumed RNE.

## Specification

Checkpoint: `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `08c8657f02291e11b6f6b63e0e16014f8e748518`.
Sources (the checkpoint repository's own files at that revision; fetch them pinned, never execute them): `config.json` (HF names), `inference/config.json` (reference `ModelArgs` names),
`inference/{model,kernel,engram,convert,vision,image_processor,generate}.py`, `encoding/encoding.py`,
`model.safetensors.index.json`, shard headers of `model-0000{1,2}-of-00048`.
Citations are `file:line` relative to the repository's `inference/` unless prefixed. Everything here is derived from that code;
anything the code does not determine is marked **UNRESOLVED:**.

Notation: `D=5120` (dim), `V=129280`, `H=64` heads, `hd=512` head_dim, `rd=64` rope dims, `qr=1280` q_lora_rank,
`G=8` o_groups, `or=1024` o_lora_rank, `hc=4`, `W=128` window, `IH=32`, `Ihd=128`, `K_idx=512` index_topk,
`E=384` routed experts (MTP: 128), `k=6` active (MTP: 3), `F=2304` moe_inter. `x·y` dot, `⊙` elementwise.
`rms(x) = x * rsqrt(mean(x²) + eps)`; all norms below compute in fp32 and cast back (`model.py:288-293`).

---------------------------------------------------------------------------------------------------------

### 0. Config name mapping (HF `config.json` → reference `ModelArgs`)

| HF `text_config` | ModelArgs (`inference/config.json`) | value |
|---|---|---|
| hidden_size | dim | 5120 |
| moe_intermediate_size | moe_inter_dim | 2304 |
| num_hidden_layers / num_nextn_predict_layers | n_layers / n_mtp_layers | 40 / 3 |
| num_attention_heads, num_key_value_heads | n_heads (KV heads implicit = 1) | 64, 1 |
| head_dim, qk_rope_head_dim | head_dim, rope_head_dim | 512, 64 |
| q_lora_rank, o_lora_rank, o_groups | same | 1280, 1024, 8 |
| rms_norm_eps | norm_eps | 1e-20 |
| rope_theta; rope_scaling{factor,beta_fast,beta_slow,original_max_position_embeddings} | rope_theta; rope_factor, beta_fast, beta_slow, original_seq_len | 1e4; 16, 32, 1, 65536 |
| compress_rope_theta | same | 160000 |
| sliding_window | window_size | 128 |
| kv_source_layer_ids / index_source_layer_ids / candidate_source_layer_id | kv_source_layers / index_source_layers / candidate_source_layer | [2,8,14,20] / [2,8,14,20,24,28,32,36] / 20 |
| scoring_func, routed_scaling_factor, num_experts_per_tok | score_func, route_scale, n_activated_experts | sqrtsoftplus, 1.5, 6 |
| topk_method=noaux_tc, norm_topk_prob=true | (implicit: bias-steered top-k, `norm_topk_prob` default True `model.py:68`) | - |
| dspark_num_experts_per_tok | dspark_n_activated_experts | 3 |
| engram_pad_token_id | engram_pad_id | 2 |
| vision_config.* | vision_* | 32 layers, 1024, 16 heads, 2816, patch 14, ratio 3, 1024 max tokens, min_pixels 295936 |

`gate_temp` is not in either config → default 1.0 (`model.py:67`). No `n_group/topk_group` anywhere → **no group-limited routing**.
`temperature`, `max_seq_len`, `max_batch_size` are runtime (`model.py:51-53`).

### 1. Top-level forward (`Transformer.forward`, `model.py:1244-1275`)

```
image_mask  = token_types >= 0                         (None for text-only)          1252
engram_mask = ~image_mask                                                             1254
hash_ids    = NgramHashState(input_ids, start_pos, engram_mask)   [B,S,2,24] int64    1255
h = Embed(input_ids)                       [B,S,D] bf16                               1256
if images: overwrite image spans (§10)                                                1257-1259
X = repeat(h, hc) → [B,S,4,D];  p = e0 = (1,0,0,0) fp32                              1261-1263, 1162-1166
for l in 0..39:
    if l ∈ {1,14}: X = Engram_l(X, hash_ids[:,:,idx(l)], engram_mask)                1265-1266
    if l ∈ {37,38,39}: main_hiddens += mean_hc(X)        (after engram, before block)  1268-1269
    X, p = Block_l(X, start_pos, p, image_mask)                                        1270
z = Σ_j p_j X_j   (hc_pre of the LAST layer with its returned p)                     1271
logits = F.linear(rms(z; norm.weight, 1e-20).float(), head.weight.float())   [last pos only]  1272, 1010-1019
```
Embedding is a plain row gather (`model.py:168-178`); no scaling. `head` is untied (`tie_word_embeddings=false`), weight held fp32 (`model.py:1008`), logits fp32.
Sampling: Gumbel-max `argmax(softmax(l/T) / Exp(1))`, `T==0` → argmax (`model.py:1288-1295`).

### 2. Hyper-connections (mHC, hc_mult=4)

Residual stream is `X ∈ bf16[4, D]` per token. Per sublayer s ∈ {attn, ffn} parameters `fn_s ∈ f32[24, 4D]`, `base_s ∈ f32[24]`, `scale_s ∈ f32[3]` (`model.py:940-948`).

**HCMix** (`model.py:950-957`, `kernel.py:406-474`):
```
x̂ = flatten(X).float()                    (4D = 20480)
m = (x̂ @ fn_sᵀ) * rsqrt(mean(x̂²) + 1e-20)            ∈ R^24   (norm_eps, NOT hc_eps; no norm weight)
pre_j  = sigmoid(m_j      * scale[0] + base_j)      + hc_eps          j=0..3
post_j = 2 * sigmoid(m_{4+j} * scale[1] + base_{4+j})                 j=0..3   (no eps)
C[j,k] = m_{8+4j+k} * scale[2] + base_{8+4j+k}                        (row j = source copy, col k = dest copy)
C = softmax_k(C) + hc_eps                    (row softmax, then +eps)
C = C / (colsum_j(C) + hc_eps)               (column normalise)
repeat hc_sinkhorn_iters-1 = 19 times:  C = C/(rowsum+eps);  C = C/(colsum+eps)
```
(so 20 column normalisations, 19 explicit row normalisations + the softmax; last op is a column normalisation.)

**hc_pre** (`959-962`): `u = Σ_j pre_j · X_j` (fp32 accumulate, cast to bf16).
**hc_post** (`964-968`): `X'_k = post_k · f(u) + Σ_j C[j,k] · X_j` (fp32, cast to bf16).

**Block wiring with one-sublayer lag** (`970-996`) - the `pre` produced by a sublayer's mixer collapses the input of the NEXT sublayer:
```
(aPre, aPost, aC) = HCMix_attn(X)
Y = hc_post( Attn(rms(hc_pre(X, p_in), attn_norm)), X, aPost, aC )
(fPre, fPost, fC) = HCMix_ffn(Y)
X_out = hc_post( MoE(rms(hc_pre(Y, aPre), ffn_norm)), Y, fPost, fC )
p_out = fPre
```
Layer 0 uses `p_in = e0` (copy 0 only, `make_identity_pre_mix`). Final collapse uses layer 39's `fPre`.
Backward note: Sinkhorn is unrolled (20 iterations) - differentiate through every normalisation; `C` is (approx.) doubly stochastic so the comb path is norm-preserving.

### 3. Attention (`Attention`, `model.py:614-791`)

Per layer, input `a = rms(hc_pre(...), attn_norm)` ∈ bf16[D], position `t`.

#### 3.1 Projections
```
qr = rms(wq_a · a ; q_norm)                    ∈ R^1280                         771
q  = (wq_b · qr).view(64, 512)                                                  772
q[:, 448:512] = RoPE(q[:, 448:512], t)          (partial RoPE on the LAST 64 dims)  773
kv = rms(wkv · a ; kv_norm) ∈ R^512             (single shared head; used as K AND V)  706
kv[448:512] = RoPE(kv[448:512], t)                                                707
kv = FQ8(kv)            fake-quant e4m3, 1×32 blocks, pow2 scale (§7.2), whole 512 vector incl. rope tail  708
```
No per-head q norm, no YaRN mscale/attention-temperature, `softmax_scale = 512^-0.5` (`652`).

#### 3.2 RoPE (`precompute_freqs_cis` 368-389, `apply_rotary_emb` 392-406)
Pairs are **adjacent elements** `(x[2i], x[2i+1])` as complex `x[2i] + i·x[2i+1]` (interleaved / GPT-J style), multiplied by `e^{i·t·f_i}`, i=0..31 over the 64-dim tail.
`f_i = base^(-2i/64)`. YaRN when `original_seq_len>0`:
```
corr(r) = 64 · ln(65536/(r·2π)) / (2·ln base)
low = max(floor(corr(32)),0); high = min(ceil(corr(1)), 63)
ramp_i = clamp((i - low)/max(high-low, 1e-3), 0, 1)
f_i ← f_i/16 · ramp_i + f_i · (1 - ramp_i)
```
Which base/YaRN per layer (`681-697`): `compress_ratio>0` → base `compress_rope_theta=160000` **with** YaRN(factor 16, orig 65536);
`compress_ratio==0` (layers 0,1 and MTP 40-42) → base `10000`, **no YaRN**. The same per-layer table is used for the window KV,
the compressed KV and the indexer (`735`). Positions are absolute token positions; compressed entry j uses position `j·ratio` (§4.2).
Inverse rotation (`inverse=True`): multiply by `e^{-i·t·f}` (conjugate).

#### 3.3 Sparse attention with sink (`kernel.py:310-403`)
Keys/values = rows of `KV = concat(window_part, compressed_part)` selected by an index list `I(t)` (entries `-1` ignored):
```
s_h,n = scale · q_h · KV[n]                       n ∈ I(t)
o_h   = Σ_n exp(s_h,n - M) KV[n] / ( Σ_n exp(s_h,n - M) + exp(sink_h - M) )     M = max(-1e30, max_n s_h,n)
```
`attn_sink ∈ f32[64]` per head contributes only to the denominator (no value). Rows with no valid index → 0 output.
q is bf16 (not quantized); KV rows hold the fake-quantized values. V includes the rotated 64-dim tail.

#### 3.4 Output path (`781-791`)
```
o[:, 448:512] = RoPE⁻¹(o[:, 448:512], t)          (de-rotate with the QUERY position)
o.view(8 groups, 4096)   - group g = heads 8g..8g+7 concatenated
o = FQ8(o)                fake-quant e4m3, 1×32 blocks along the 4096 dim
r_g = wo_a[g] · o_g       wo_a.view(8, 1024, 4096); block-diagonal per group      788-789
out = wo_b · concat_g(r_g)          (8192 → 5120, fp8 GEMM)
```
`wo_a` is stored fp8 [8192,4096] with 32×32 scales; `convert.py:157-173` dequantizes it to bf16 (exact: e4m3·2^k fits bf16).

#### 3.5 Sliding window (all layers, `701-721`, `409-426`)
Window KV is this layer's own `kv`. Prefill (`start_pos==0`): query i attends raw positions `max(0,i-127)..i` of the chunk;
the last ≤128 rows are written to a ring buffer at slot `pos % 128`. Decode: write slot `t % 128`, attend all filled slots
(slots `> t` are `-1` while filling). Index offset of the compressed part in the concatenated KV is `offset = kv.size(1)`
(= S in prefill, = 128 in decode).

### 4. Compressed KV, cross-layer sharing, sparse indexer (CSA)

#### 4.1 Layer roles (from `compress_ratios`, `kv_source_layers`, `index_source_layers`, `candidate_source_layer`)
`compress_ratios` has 43 entries = 40 backbone + 3 MTP layers (`model.py:80-81`); MTP entries are 0.
Meaning: `0` = sliding window only; `r>0` = window + top-k over KV compressed r-to-1 (`r=1`: one latent per token).

| layers | ratio | compressed KV from | index keys from | top-k indices from | candidate filter |
|---|---|---|---|---|---|
| 0,1 | 0 | - | - | - | - |
| 2 | 2 | **own** (Compressor) | **own** (`wk`,`k_norm`) | **own** indexer | - |
| 3-7 | 2 | layer 2 | - | reuse layer 2 | - |
| 8 / 9-13 | 2 | own / layer 8 | own / - | own / reuse 8 | - |
| 14 / 15-19 | 2 | own / layer 14 | own / - | own / reuse 14 | - |
| 20 | 1 | **own** | **own** | **own**; also *produces candidates* | source |
| 21-23 | 1 | layer 20 | - | reuse 20 | - |
| 24, 28, 32, 36 | 1 | layer 20 | layer 20's `k_cache` | **own** indexer (own `wq_b`, `weights_proj`) | masked to layer-20 candidates |
| 25-27, 29-31, 33-35, 37-39 | 1 | layer 20 | - | reuse latest index source (24/28/32/36) | (inherited) |
| 40-42 (MTP) | 0 | - | - | - | - |

Sharing is "most recent source wins" through one global slot each (`SharedAttentionRuntime`, `1169-1183`; written at `749`, `549`, `737`, `571`).
Terminology mapping (the task's CSA2 names do not appear in code): **Full** = KV+index source {2,8,14,20}; **Reindex** = index-only source {24,28,32,36}; **Reuse** = all other ratio>0 layers.
Note Layer 14 is both a KV source and an Engram layer; layer 20 is KV source, index source and candidate source.

**Encoder/decoder split: none in this code.** All 40 layers run identically in prefill (`start_pos==0`, any S) and decode (S=1); there is no layer subset run only at prefill and no separate "encoder" KV. **UNRESOLVED:** if V4.1 docs/tech report describe an encoder/decoder split, it is not reflected in the reference implementation. Chunked prefill (`start_pos>0, S>1`) is **not supported** by the reference (decode branches of `Compressor` 476-482, `Indexer` 539-543/567, `get_window_topk_idxs` 421-424 assume S=1).

#### 4.2 Compressor (KV sources only; `model.py:429-485`)
Parameters: `wkv ∈ [512,D]`, `wgate ∈ [512,D]` (ratio>1 only), `norm ∈ [512]` (all BF16 in checkpoint; ref promotes to fp32 for ratio>1, `446-448`).
```
ratio 1:  c_t = rms(wkv · a_t ; norm)                                  (bf16 linear)
ratio r>1 (fp32): k_t = wkv·a_t, g_t = wgate·a_t  (per channel)
          group j = tokens jr..jr+r-1:   c_j[d] = Σ_i softmax_i(g_{jr+i}[d]) · k_{jr+i}[d]
          c_j = rms(bf16(c_j) ; norm)
```
Prefill emits `floor(S/r)` latents; the remainder waits in `kv_state/score_state` (`score_state` init −∞). Decode emits one latent when `(t+1) % r == 0`.
Then (`750-762`): latent → indexer (pre-RoPE, §4.3) → `c_j[448:512] = RoPE(·, position j·r)` → `FQ4_kv(c_j)` (e2m1 values,
**e4m3 scale per 16 elements**, `kernel.py:160-163`) → `compress_kv_cache[j]`. Compressed length visible at end position e is `floor(e/r)`.

#### 4.3 Indexer (index sources; `model.py:488-581`)
Parameters: `wq_b ∈ fp8[32·128, 1280]`, `weights_proj ∈ bf16[32, D]`; owners (KV sources) also `wk ∈ bf16[128, 512]`, `k_norm ∈ [128]`.
```
owner, per new latent c_j (pre-RoPE):  k_j = rms(wk · c_j ; k_norm);  k_j[64:128] = RoPE(·, j·r);  k_j = FQ4(k_j)  → k_cache[j]   544-547
q^I = (wq_b · qr).view(32,128);  q^I[:, 64:128] = RoPE(·, t);  q^I = FQ4(q^I)                                               551-553
w   = (weights_proj · a) · (128^-0.5 · 32^-0.5)               (bf16 linear, no act quant)                                    556
score[t, j] = Σ_h relu(q^I_h · k_j) · w_h                                                                                    557-558
```
`FQ4` = fp4 e2m1 fake-quant with UE8M0 pow2 scale per 32 elements (`kernel.py:164-166`). `qr` is the attention's normalised q-latent; `a` the attention input. Indexer RoPE tail is the last 64 of 128 dims.
Visibility: query at position i sees j iff `j < floor((i+1)/r)` (prefill mask `564-566`; decode: all `j < floor((t+1)/r)`).
Selection: `topk = min(512, floor(e/r))`, take top-k (unsorted), sort ascending by position, invisible → `-1`, else `+offset` (`579-581`).

**Two-level candidates** (`570-576`, `584-611`): at layer 20, block scores over blocks of 8 consecutive compressed positions
`B[b] = max_{j∈block b} score[j]` (−∞ padded); the block containing the newest visible position `floor((len-1)/8)` is forced to +∞;
keep the top `min(2048, n_blocks)` blocks with finite score → boolean mask over positions. Layers 24/28/32/36 set
`score[j] = −∞` outside the mask before their own top-512. (2048·8 = 16384 positions ≥ 512, so masked picks never surface as long as ≥512 visible.)
Backward: **UNRESOLVED:** the indexer's training objective (DSA uses a KL distillation loss to attention scores) and the
fake-quant gradient rule (STE?) are not in this repo.

#### 4.4 Assembled attention for a layer with ratio r>0 (`766-781`)
`KV = [window_kv (S or 128 rows); compress_kv_cache_of_source[:floor(e/r)]]`, `I(t) = window_idx(t) ∪ (topk(t) + offset)`.
Window and compressed sets may overlap; no deduplication. KV cache per token across the stack: 3 × ½ × 512 (ratio-2 sources) + 512 (layer 20) + window ring 43×128×512 total + index keys (3×½ + 1)×128.

### 5. MoE (`Gate` 794-829, `Expert` 832-853, `MoE` 856-906)

Input `f = rms(hc_pre(Y, aPre), ffn_norm)` (bf16). Backbone: 384 experts, top-6; MTP: 128 experts, top-3 (`get_moe_config` 142-149).
```
s = sqrt(softplus(f.float() @ gate.weight.float()ᵀ))            ("sqrtsoftplus", gate_temp=1)
b = image token ? gate.bias_vl : gate.bias          (f32; image token = any position inside an image span incl. delimiters)
idx = topk_6(s + b)                                  (bias only selects; no grouping)
w = s[idx];  w = w / (Σ w + 1e-20);  w = 1.5 · w     (norm since topk>1; eps is literal 1e-20)
y = Σ_e∈idx Expert_e(f, w_e)  (fp32 accumulate)  +  SharedExpert(f)      → bf16
Expert(x, w):  g = (w1·x).float();  u = (w3·x).float()
               u = clamp(u, -10, 10);  g = min(g, 10)               (swiglu_limit=10; gate clamped above only)
               h = silu(g) ⊙ u;  h = w · h  (routing weight BEFORE w2);  return w2 · bf16(h)
```
Shared expert: same `Expert` with fp8 weights, same clamp, weight 1 (`889`). `n_shared_experts` must be 1 (`888`).
Backward: clamp → zero grad outside range; bias is non-differentiable (aux-loss-free update rule **UNRESOLVED**, training only).

### 6. Engram (layers 1 and 14; `engram.py`, `model.py:296-365`)

#### 6.1 Hashing (`NgramHashState`, `engram.py:129-184`)
1. `cid = token_map[input_id]` - compressed vocab (99092 classes). `token_map` built from the tokenizer (`engram.py:17-61`):
   decode each id alone (raw Rust backend, no cleanup); if it contains U+FFFD key = raw token string, else key = normalize(text)
   with `NFKC → NFD → StripAccents → Lowercase → replace [ \t\r\n]+ by " " → "^ $"→U+E000 → Strip → U+E000→" "`, empty → raw text;
   ids are assigned in first-seen order over token ids 0..129279. Must yield exactly 99092 (asserted, `146`). **Port: precompute offline and ship as a table**, do not reimplement normalizers at runtime.
2. Image tokens → `DEAD=-1` (cached per position across prefill/decode, `165-167`).
3. For shift s=0..3: `tok_s = cid[pos-s]`, replaced by `pad = token_map[2]` if `pos < s` or any of `cid[pos..pos-s]` is DEAD (blocked is cumulative) (`171-175`).
4. Per layer L (index 0 for layer 1, 1 for layer 14), multipliers `μ_L ∈ int64[4]` = `np.random.default_rng(10007·layer_id).integers(0, B, 4, int64)·2+1`, `B = ((2^63-1)//99092)//2 = 46539438283891` (`engram.py:64-83`); reproduced by `model::engram::hash_multipliers`.
5. `P_s = tok_s · μ_L[s]` (no overflow by construction); `R_1 = P_0 ⊕ P_1`, `R_2 = R_1 ⊕ P_2`, `R_3 = R_2 ⊕ P_3` (XOR).
   n-gram size n=i+1 uses `R_i`. Column `(i-1)·8 + h` = `R_i mod prime[L][i-1][h] + offset[L][(i-1)·8+h]`, offsets = exclusive cumsum of the 24 primes in that order. → 24 row ids per position per layer (`179-184`).
6. Primes (`EngramLayout.from_args`, `engram.py:102-126`): for each layer, each n-gram, each head: next prime `> current`, start `current = engram_vocab_size-1 = 15999999` per (layer, n-gram) but never reusing a prime → they are the 48 consecutive primes above 16,000,000 (computed, matches `engram_num_embeddings` exactly):
   - layer 1: n=2 `[16000057,16000079,16000081,16000097,16000121,16000129,16000133,16000183]`, n=3 `[16000189,16000207,16000211,16000253,16000277,16000289,16000307,16000321]`, n=4 `[16000339,16000381,16000393,16000399,16000403,16000409,16000447,16000463]` - Σ = 384006168
   - layer 14: n=2 `[16000477,16000487,16000499,16000507,16000511,16000573,16000609,16000627]`, n=3 `[16000667,16000669,16000693,16000697,16000711,16000729,16000759,16000769]`, n=4 `[16000781,16000799,16000813,16000819,16000841,16000877,16000879,16000889]` - Σ = 384016682

#### 6.2 Lookup + gated write (`Engram.forward`, `model.py:350-365`)
```
e   = Table[ids]  : fp8[24,256] rows · 2^(scale[row, d//32]-127)  → bf16      (ParallelEngramEmbedding 312-325)
kv  = wkv · flatten(e)              (fp8 linear 6144 → 25600, act fake-quant)
key = kv[:4D].view(4, D) (f32), val = kv[4D:] ∈ R^D
for each hc copy k (normalised per copy over D, not jointly):
   dot_k = Σ_d X_k[d]·q_weight[k,d]·k_weight[k,d]·key_k[d] · rsqrt(mean(X_k²)+1e-20) · rsqrt(mean(key_k²)+1e-20) · D^-0.5
   g_k   = sigmoid( sign(dot_k) · sqrt(max(|dot_k|, 1e-6)) );   g_k = 0 for image tokens
   X_k  ← X_k + g_k · val               (fp32, cast to bf16)
```
Applied to the full residual stream X before the block (no norm weight). Backward: d sqrt clamps → zero grad for |dot|<1e-6.
Table sizes: 384,006,168 × 256 and 384,016,682 × 256 fp8 (+ ×8 UE8M0 scales) ≈ 98.3 GB + 3.07 GB each pair; lookup is a sparse row gather (24 rows/token/layer) - must be served from mmap/host memory, never densely loaded to device.

### 7. Checkpoint encoding

#### 7.1 Storage dtypes (byte-exact: Σ bytes over all families = `metadata.total_size` = 510,286,023,000)
| kind | tensors | layout |
|---|---|---|
| FP8 e4m3 + UE8M0 32×32 block scale | attn `wq_a,wq_b,wkv,wo_a,wo_b`; indexer `wq_b`; shared experts `w1,w2,w3`; `engram.wkv`; `mtp.0.main_proj` | `W:[O,I] F8_E4M3`, `scale:[ceil(O/32), ceil(I/32)] F8_E8M0` |
| FP4 e2m1 packed + UE8M0 1×32 scale | routed experts `w1,w2,w3` (backbone + MTP) | `W:[O, I/2] int8` (2 values/byte), `scale:[O, I/32] F8_E8M0` |
| FP8 table rows + UE8M0 1×32 | `engram.embed` | `W:[rows,256] F8_E4M3`, `scale:[rows,8] F8_E8M0` |
| BF16 | embed, head, all RMSNorm weights, `ffn.gate.weight`, compressor `wkv/wgate`, indexer `wk/weights_proj`, engram `q_weight/k_weight`, DSpark markov embed/head, confidence proj, all vision/aligner/image delimiters | - |
| F32 | `hc_*_{fn,base,scale}`, `attn_sink`, `gate.bias`, `gate.bias_vl` | - |
Vision/embed dtypes+shapes verified from shard 1/2 headers; others from code + the exact byte-total match (**UNRESOLVED** until remaining shard headers are read: the specific BF16 norm/gate/compressor dtypes are inferred, not observed).
`quantization_config.weight_block_size=[32,32]` ✓ (`model.py:27`, `kernel.py:288`, `convert.py:26-27`); `scale_fmt=ue8m0` ✓.
Checkpoint names are already in reference form (`attn`, `ffn`, `.scale`, `gate.bias`); `convert.py:104-126` renames are no-ops for this index except `mtp.*.{embed,head}` (absent; MTP ties to main `embed`/`head`, `1215-1216`).

#### 7.2 Dequant formulas
UE8M0 byte `e` → `2^(e-127)` (`e=255` NaN; no zero/sign).
FP8 weight: `W[o,i] = e4m3(q[o,i]) · 2^(scale[o//32, i//32] - 127)`.
FP4 weight: byte `b = W_packed[o, j]`: element `i=2j` ← `b & 0xF`, element `i=2j+1` ← `b >> 4` (`convert.py:31-34`);
`W[o,i] = T[nib] · 2^(scale[o, i//32] - 127)`, `T = [0,.5,1,1.5,2,3,4,6, -0,-.5,-1,-1.5,-2,-3,-4,-6]` (bit3 = sign, `convert.py:13-15`).
Engram row: `E[r,d] = e4m3(q[r,d]) · 2^(scale[r, d//32]-127)`.
Optional lossless FP4→FP8 repack (`convert.py:18-53`): per 32×32 block, `s_blk = max(scale)/2^6`; `q8 = T[nib]·(scale/s_blk)` in e4m3.

#### 7.3 Runtime (activation) quantization that is part of the numerics
- **Every fp8/fp4-weight linear** quantizes its input: per row, 1×32 blocks along K: `amax=max(|x|,1e-4)`, `s = 2^ceil(log2(amax/448))`, `x_q = e4m3(clamp(x/s, ±448))`; GEMM `y = Σ_kb s_a[kb]·s_w[·,kb]·(x_q·w_q)` accumulated fp32, output bf16 (`model.py:181-207`, `kernel.py:22-124, 207-307, 477-591`).
- Window KV and `o` before `wo_a`: same e4m3/pow2/32 fake-quant in place (`708`, `787`).
- Indexer q/k: FQ4 e2m1, pow2 UE8M0 scale per 32, `amax ≥ 6·2^-126` (`kernel.py:164-166`).
- Compressed KV: FQ4 e2m1 with **e4m3** scale per 16: `s = e4m3(max(amax, 6·2^-9)/6)` (`kernel.py:160-163`, `model.py:761`).
- bf16 linears (`weights_proj`, `wk`, compressor, gate, head, markov, vision) are plain matmuls without act quant.
**UNRESOLVED:** rounding mode of the e2m1/e4m3 casts in TileLang (assume RNE, saturating via the explicit clamp).

### 8. Parameter inventory (112 families, all 96,085 index tensors assigned)

Totals (logical params, FP4 counted unpacked, scales excluded):

| group | params | formula |
|---|---|---|
| **Text backbone** (embed + head + final norm + 40 layers, no Engram/MTP/vision) | **551,566,180,464** (≈552B ✓) | |
| of which routed experts | 543,581,798,400 | 40·384·3·D·F |
| of which non-expert (attn 126,617,408/layer, shared expert 35,389,440, gate 1,966,080, hc 983,094, norms, compressor/indexer, embed+head 1,323,827,200) | 7,984,382,064 | |
| **Engram tables** | **196,613,849,600** (≈196B ✓) | (384006168+384016682)·256 |
| Engram proj/gates (`wkv`, `q/k_weight`) | 314,654,720 | 2·(25600·6144 + 2·4·5120) |
| MTP / DSpark (3 layers, 128 experts, main_proj, markov, confidence) | 14,225,362,530 | |
| Vision tower + aligner + delimiters | 485,268,480 | |
| **All** | **763,205,315,794** | |
| Scale elements (UE8M0) | 23,563,015,184 | |
| Activated per token (backbone, approx; 6 routed + shared, minus embed) | ≈15.8B | |

Per-family table (count, stored shape, dtype):

| family regex | n | shape | dtype |
|---|---|---|---|
| `embed.weight`, `head.weight` | 1+1 | [129280,5120] | BF16 |
| `norm.weight` | 1 | [5120] | BF16 |
| `layers.\d+.{attn,ffn}_norm.weight` | 40+40 | [5120] | BF16 |
| `layers.\d+.hc_{attn,ffn}_fn` | 40+40 | [24,20480] | F32 |
| `layers.\d+.hc_{attn,ffn}_base` / `_scale` | 40+40 / 40+40 | [24] / [3] | F32 |
| `layers.\d+.attn.attn_sink` | 40 | [64] | F32 |
| `layers.\d+.attn.wq_a.{weight,scale}` | 40+40 | [1280,5120] / [40,160] | E4M3 / E8M0 |
| `layers.\d+.attn.q_norm.weight` | 40 | [1280] | BF16 |
| `layers.\d+.attn.wq_b.{weight,scale}` | 40+40 | [32768,1280] / [1024,40] | E4M3 / E8M0 |
| `layers.\d+.attn.wkv.{weight,scale}` | 40+40 | [512,5120] / [16,160] | E4M3 / E8M0 |
| `layers.\d+.attn.kv_norm.weight` | 40 | [512] | BF16 |
| `layers.\d+.attn.wo_a.{weight,scale}` | 40+40 | [8192,4096] / [256,128] | E4M3 / E8M0 |
| `layers.\d+.attn.wo_b.{weight,scale}` | 40+40 | [5120,8192] / [160,256] | E4M3 / E8M0 |
| `layers.(2|8|14|20).attn.compressor.wkv.weight` | 4 | [512,5120] | BF16 |
| `layers.(2|8|14).attn.compressor.wgate.weight` | 3 | [512,5120] | BF16 |
| `layers.(2|8|14|20).attn.compressor.norm.weight` | 4 | [512] | BF16 |
| `layers.(2|8|14|20|24|28|32|36).attn.indexer.wq_b.{weight,scale}` | 8+8 | [4096,1280] / [128,40] | E4M3 / E8M0 |
| `...indexer.weights_proj.weight` | 8 | [32,5120] | BF16 |
| `layers.(2|8|14|20).attn.indexer.wk.weight` / `k_norm.weight` | 4 / 4 | [128,512] / [128] | BF16 |
| `layers.\d+.ffn.gate.weight` | 40 | [384,5120] | BF16 |
| `layers.\d+.ffn.gate.{bias,bias_vl}` | 40+40 | [384] | F32 |
| `layers.\d+.ffn.experts.\d+.{w1,w3}.{weight,scale}` | 2×15360 each | [2304,2560] / [2304,160] | I8(FP4×2) / E8M0 |
| `layers.\d+.ffn.experts.\d+.w2.{weight,scale}` | 15360 each | [5120,1152] / [5120,72] | I8(FP4×2) / E8M0 |
| `layers.\d+.ffn.shared_experts.{w1,w3}.{weight,scale}` | 40 each | [2304,5120] / [72,160] | E4M3 / E8M0 |
| `layers.\d+.ffn.shared_experts.w2.{weight,scale}` | 40 each | [5120,2304] / [160,72] | E4M3 / E8M0 |
| `layers.(1|14).engram.embed.weight` / `.scale` | 2 / 2 | [N_i,256] / [N_i,8] | E4M3 / E8M0 |
| `layers.(1|14).engram.wkv.{weight,scale}` | 2+2 | [25600,6144] / [800,192] | E4M3 / E8M0 |
| `layers.(1|14).engram.{q,k}_weight` | 2+2 | [4,5120] | BF16 |
| `mtp.[0-2].*` (same attn/hc/norm/ffn families as layers, no compressor/indexer/engram) | 3 each | as above, gate [128,5120], 384 experts total (128/layer) | as above |
| `mtp.0.main_proj.{weight,scale}`, `mtp.0.main_norm.weight` | 1+1, 1 | [5120,15360] / [160,480], [5120] | E4M3/E8M0, BF16 |
| `mtp.2.norm.weight`; `mtp.2.markov_head.{embed,head}.weight`; `mtp.2.confidence_head.proj.weight` | 1; 1+1; 1 | [5120]; [129280,256]; [1,5376] | BF16 |
| `vision.patch_embed.proj.{weight,bias}` | 1+1 | [1024,588] / [1024] | BF16 |
| `vision.blocks.\d+.attn.wqkv.{weight,bias}` / `attn.wo.{weight,bias}` | 32 each | [3072,1024]/[3072] / [1024,1024]/[1024] | BF16 |
| `vision.blocks.\d+.mlp.w1.weight` / `w2.weight` | 32 / 32 | [5632,1024] / [1024,2816] | BF16 |
| `vision.blocks.\d+.norm{1,2}.weight`, `vision.norm.weight` | 32+32, 1 | [1024] | BF16 |
| `aligner.w1.{weight,bias}` / `aligner.w2.{weight,bias}` | 1+1 / 1+1 | [5120,9216]/[5120] / [5120,5120]/[5120] | BF16 |
| `image_(start|end|newline)` | 3 | [5120] | BF16 |

### 9. DSpark draft head (MTP namespace `mtp.0..2`, layer ids 40..42; `model.py:1022-1159, 1277-1285`)

Reference implements only the forward (`model.py:129-130`); `generate.py` never calls `forward_spec`.
- Target features: `main_hidden_t = concat(mean_hc(X^37_t), mean_hc(X^38_t), mean_hc(X^39_t))` ∈ R^15360 (attention inputs of layers 37-39, after engram).
- `main_x = rms(main_proj · main_hidden ; main_norm)` (fp8 linear, `mtp.0` only; shared by all 3 stages, `1133`).
- Draft input: ids `[y_t, noise×4]` (block 5; noise id 128799), embedded with the main `embed`, repeated to 4 hc copies, `p=e0`.
- Each stage = full Block (hc mixers, attn, MoE 128/top-3, `bias` only) with `DSparkAttention` (ratio 0, base θ=1e4, no YaRN):
  - prefill (`start_pos=0`): only writes ring-window KV `rms(wkv·main_x; kv_norm)`→RoPE→FQ8 for all prompt positions; X passes through unchanged (`1126-1128`).
  - decode at main position t: write `kv(main_x_t)` at slot `t%128`; draft queries/keys at positions `t+1..t+5`; KV = `[ring(128); draft_kv(5)]`, every draft query sees ring slots `0..min(128,t+1)-1` and **all 5 draft rows (non-causal within block)** (`1022-1031`, `1056-1069`). Draft KV is not cached.
- Head (`mtp.2`, `1140-1159`): `z = hc_pre(X, p)`; `logits = head(rms(z; mtp.2.norm))` for 5 rows (main `head`);
  for i=0..4: `m_i = markov.embed[o_i]` (o_0 = y_t), `logits_i += markov.head · m_i` (fp32 [V,256]), `o_{i+1} = sample(logits_i)`;
  `confidence_i = proj · concat(z_i, m_i)` (fp32, [1,5376]).
- **UNRESOLVED:** acceptance/verification rule, use of `confidence`, cache rollback; also noise id 128799 is `<｜System｜>` in `tokenizer.json` (intentional reuse? not explained).

### 10. Vision (`vision.py`, `image_processor.py`, `model.py:1218-1242`)

Preprocess (`image_processor.py:101-130`): optional w/h ratio cap (null here); upscale so `w·h ≥ 295936`; round each side up to a multiple of 14; if the LLM grid
`ceil(h/14/3)·(ceil(w/14/3)+1)+2 > 1024` tokens, shrink via `solve_resize_ratio` (`46-57`); pad (ImageOps.pad, gray 127, centered) to (best_w,best_h); `x = (rgb/255 - 0.5)/0.5` bf16;
patches row-major over (n_vit_h, n_vit_w), each flattened as `(c, py, px)` → 588.
ViT (32 blocks): `x = PatchEmbed(p)` (Linear+bias); block: `x += Attn(rms(x;norm1,1e-6))`, `x += MLP(rms(x;norm2,1e-6))`; final `rms(x; vision.norm, 1e-6)` (vision eps is **1e-6**, `vision.py:25`).
Attn: `wqkv`(+bias) → q,k,v (each 16×64); 2D RoPE **rotate-half** over the full 64-dim head: `inv = θ^(-arange(0,32,2)/32)` (16 freqs, θ=1e4); angle vector (32) = `[h·inv, w·inv]`; `x' = [x1·cos − x2·sin, x2·cos + x1·sin]` with `x1=x[:32], x2=x[32:]` (`vision.py:9-21`); full bidirectional SDPA (scale 1/8); `wo`(+bias).
MLP: `w1` [5632] → `gate=first 2816, up=last 2816` → `w2(silu(gate)·up)`, no bias.
Aligner (`106-119`): grid `[n_h, n_w, 1024]` → zero-pad bottom/right to multiples of 3 → 3×3 stride-3 unfold, feature index `c·9 + di·3 + dj` (channel-major) → `w2(gelu_erf(w1(·)+b1))+b2` → `[ceil(n_h/3)·ceil(n_w/3), 5120]`, row-major.
Token span: `[START] ([IMAGE]×n_llm_w [NEWLINE])×n_llm_h [END]`, every id = 129264; embeddings overwritten by `image_start/end/newline` and aligner rows in reading order (`1231-1242`). Whole span: MoE uses `bias_vl`, Engram sees DEAD. Image spans must be inside the first prefill chunk (`1258`).

### 11. Numerics notes
- `rms_norm_eps = 1e-20`: effectively no epsilon; requires fp32 accumulation (1e-20 underflows fp16; fine in bf16/f32). Used by all text RMSNorms, HCMix normaliser, Engram gate norms. Do **not** clamp to 1e-6. Vision norms use 1e-6. `hc_eps=1e-6` is only Sinkhorn/pre.
- Residual stream bf16 between sublayers; HC mixing, gating, Engram, router, MoE accumulation in fp32.
- MoE routing eps literal `1e-20` (not norm_eps; `model.py:827`).

### 12. Prompt encoding (`encoding/encoding.py`)
Contract: pure-Python, no Jinja (README); but the repo **does** ship `chat_template.jinja` "ported from encoding.py" whose behaviour differs; brain follows `encoding.py` (`deepseek41::encoding`). Jinja vs `encoding.py`:
default `thinking_mode` is `thinking` (aliases `thinking`/`enable_thinking`; encoding.py has no default, its test loader uses chat); extra effort names none/minimal/medium/xhigh (75/50/75/75) and `none` switches to chat; BOS always (no `context`, no `add_default_bos_token`); the generation header after a final user/system turn only with `add_generation_prompt` (default false; encoding.py always writes it); top-level `tools` attach to a leading system message or create an empty one (encoding.py reads tools only on messages); call arguments must be objects (JSON text refused; encoding.py parses text, twice-encoded too, else passes it as one `arguments` parameter); `reasoning_content` alias `thinking`; tool results with blocks are joined to text and unknown blocks dropped (encoding.py writes `[Unsupported type]`); no image records; a bare function object is accepted as a tool.
brain's deliberate refusals where encoding.py mangles: `null` content is empty text (reference prints `None` or fails); non-text/image blocks on system/assistant/reminder refused (reference drops); a placeholder reaching the prompt other than as an image block refused; `content_blocks` only on user/tool.
Pad: `tokenizer_config.json` says pad = EOS (id 1), `config.json` `pad_token_id` = 2 (`<｜▁pad▁｜>`, also the Engram pad); the encoding never writes a pad, and brain pads with id 2 (`encoding::tokens::PAD`).
- `encode_messages(messages, thinking_mode∈{chat,thinking}, context=None, drop_thinking=True, add_default_bos_token=True, reasoning_effort=None, return_multi_modal_data=False)` → prompt str (or `(prompt, {"images":[records]})`) (`810-844`).
- BOS `<｜begin▁of▁sentence｜>` (id 0) once unless `context` given. Roles: system, user, assistant, tool (merged into user as `<tool_result>…</tool_result>` blocks, sorted by the previous assistant's `tool_calls` order, `184-270`), latest_reminder (`<｜latest_reminder｜>`).
- Index-0 prefix: `<｜System｜>` if first msg is system or a reasoning-effort prefix exists. Effort (thinking mode, index 0 only): `"Reasoning Effort: {n} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"`, n∈[1,100] int or low/high/max→50/75/100, default high=75 (`443-478`). Mid-conversation system: `<｜System｜>{content}` and it triggers the assistant header like a user turn.
- User: `<｜User｜>` + text blocks joined by `"\n\n"`; image blocks → `<｜deepseek_image｜>` placeholder (images collected in prompt order incl. inside tool results).
- After the last user/mid-system message: `<｜Assistant｜>` + (`<think>` in thinking mode for the latest turn, else `</think>`) (`728-736`). Assistant: `{reasoning}</think>`(thinking, kept only after last user unless drop_thinking off) `+ content + tool_calls + <｜end▁of▁sentence｜>`.
- Tools (system `tools`, OpenAI format, optional `namespace` → `ns::name`) render `TOOLS_TEMPLATE` (`481-506`) with one JSON schema per line; any tools present ⇒ `drop_thinking=False`. Tool calls: `"\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"N\">\n<｜DSML｜ parameter name=\"k\" string=\"true|false\">v</｜DSML｜ parameter>…\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"` (leading space in tag names is V4.1-specific).
- `response_format` → `"\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{json}"`. Tasks (`action,query,authority,domain,title,read_url`) append `<｜{task}｜>` tokens (`action`: after `<｜Assistant｜><think|/think>`).
- Parser `parse_message_from_completion_text(text, mode)` (`946-990`): thinking → read to `</think>`; content to EOS or `"\n\n<｜DSML｜ calls"`; strict DSML grammar; returns OpenAI-format `tool_calls` with arguments JSON string.
- Special ids (tokenizer.json): BOS 0, EOS 1, pad `<｜▁pad▁｜>` 2 (tokenizer_config sets pad = EOS - config uses 2), `<｜System｜>` 128799, `<｜User｜>` 128803, `<｜Assistant｜>` 128804, `<think>` 128821, `</think>` 128822, `｜DSML｜` 128825, `<｜latest_reminder｜>` 128828, `<｜deepseek_image｜>` 129264. `add_bos_token=false` (encoder adds BOS text).
- Test vectors: `encoding/tests/test_input_{1..5}.json` ↔ `test_output_{1..5}.txt` (1: thinking + tools, effort 75; 2: chat multi-turn with system; 3: latest_reminder + mid-system + tools/citations; 4: chat with latest_reminder, multi-turn Chinese; 5: thinking, effort 100, two interleaved images). `test_encoding.py` adds ~25 unit tests (effort mapping/validation, mid-system, spaced DSML roundtrip and rejection of V4 unspaced DSML, namespaces, drop_thinking, task tokens, image ordering incl. tool-result images, TXT≡JSON example equivalence using `inference/examples/example{.txt,_harmony.json}`).

### 13. Mapping to brain (`crates`, read-only survey)

Layering (`.agents/rules/architecture.md`, `porting.md`): kernels (WGSL reference first, CUDA tier in `kernels-cuda`) live in
`crates/kernels`; codecs/QuantEncoding/remap/coverage in `checkpoint`; Weight tiers, `Ops`, KV tier, MoE/router/block builders in
`model`; the architecture crate (new, `crates/deepseek41`, registered first in `crates/arch/src/lib.rs` `ARCHS`) holds only
graph + parameter manifest + declarative checkpoint mapping + I/O. Model crates may not depend sideways on each other, so anything
reused from `glmdsa`/`mirage`/`dflash2` must be **lifted** into `model`/`kernels`. Kernel choice goes through `gpu-core` providers.
Porting checklist: reference-dump goldens (`tools/<model>_dump_reference.py`) before Rust; two-way `checkpoint::coverage`; tiny weight-free smoke; parity ladder; status ledger in `docs/reference/models/<m>/status.md`.

| mechanism (§) | brain location | status vs V4.1 |
|---|---|---|
| RMSNorm f32, eps 1e-20 (§11) | `kernels/wgsl/rmsnorm.wgsl`; `model/src/block.rs:rmsnorm_fwd`; `model/src/hostmath.rs:rmsnorm_rows` | **exact** (eps inside rsqrt, unclamped) |
| HC mixer + Sinkhorn + pre/post (§2) | `model/src/mhc.rs` (host reference + steps), `kernels/wgsl/mhc_{mixes,maps,pre,post}.wgsl` + backward `mhc_{maps_bwd,param_grad,mixes_bwd_x,mixes_bwd_w,pre_bwd,post_bwd_x,post_bwd_maps}.wgsl`; mirage's `mirage_mhc_*` untouched (different math) | **done**: V4 mixer (rsqrt normaliser), softmax+eps / column-first / eps-in-denominator Sinkhorn, collapse via `PreGains` (the one-sublayer lag is the caller passing the previous mixer's maps), expand; golden-replayed every block, prefill + decode, both modes (`model/tests/it/mhc.rs`); backward FD-checked over two blocks incl. the lag and the final collapse (`gradcheck::check_mhc`, `tests/it/mhc_fd.rs`) |
| Partial interleaved RoPE (last 64) + YaRN + inverse (§3.2) | `model::rope_table::{inv_freq_table, PairWindow, rope_pairs_at_step}` (table from `yarn::scaled_inv_freq`, mscale dropped), `kernels/wgsl/rope_pairs_at.wgsl`, host `hostmath::rope_pairs_at_rows` | **done**: `model/tests/it/deepseek41_attn_goldens.rs::the_attention_ops_replay_the_reference_taps` (q, window KV, compressed KV at `j·r`, inverse on `o`: max error 0 vs goldens, host and device); `attn_sparse_ops::rope_pairs_at_is_its_host_reference_and_inverts` |
| Sparse MQA, K==V 512, sink, index list with −1 (§3.3) | `model::sparse_attn_sink` (`Numerics::{Exact, Bf16Probs}`, per-64-block online max as `kernel.py`), `kernels/wgsl/sparse_attn_sink.wgsl` (reference tier, one thread per query·head) | **done**: `model/tests/it/deepseek41_attn_goldens.rs::the_attention_ops_replay_the_reference_taps` (exact 6.0e-7 rel, device same; bf16-probs 4.2e-3 rel vs the f32 goldens, tolerance 2^-7); `attn_sparse_ops::sparse_attn_sink_is_its_host_reference_in_both_numerics`. Fast tier open |
| Low-rank Q (§3.1) | `glmdsa/src/model.rs` q_lora path (matmul→rmsnorm→matmul) | **exact** (trivial composition of shared ops) |
| Grouped low-rank output proj wo_a/wo_b (§3.4) | `model::grouped_oproj` (FQ8 of `o`, per-row `bmm` over groups, FQ8 of wo_b's input, `matmul`) | **done**: `model/tests/it/deepseek41_attn_goldens.rs::the_attention_ops_replay_the_reference_taps` (`wo_b.in` 5.0e-7, `wo_b.out` 4.2e-7 rel); `attn_sparse_ops::grouped_oproj_steps_are_the_host_reference`. One `bmm` per row: prefill-shaped fast path open |
| Sliding window ring KV (§3.5) | `model/src/gqa_mixer.rs:ring_row/ring_live`; `model::paged::PagedKv::ring`; index lists `model::sparse_attn_sink::window_indices` | **exact**: window index lists equal `window_idx` in every phase (`model/tests/it/deepseek41_attn_goldens.rs::the_attention_ops_replay_the_reference_taps`) |
| KV Compressor (§4.2) | `model::kv_compress::{gated_pool_host, CompressorState, compressed_positions}`, `kernels/wgsl/gated_pool.wgsl` | **done** for ratios 1 and 2 with the decode carry: `model/tests/it/deepseek41_attn_goldens.rs::the_attention_ops_replay_the_reference_taps` (`compressor.out` 5.8e-7 rel, pool device 1.6e-7) |
| Lightning indexer (§4.3) | `model/src/lightning_index.rs` (host chain + `select_steps`), `kernels/wgsl/lightning_index_scores.wgsl`, `index_topk_select.wgsl`, `index_topk_list.wgsl`; glmdsa's T×T-mask indexer untouched (its kernels are already generic in `kernels`) | **done** except FQ4: RMSNorm k-norm, partial interleaved YaRN RoPE on the last `rope_dim` of each head (keys at `j·ratio`), visibility `j < (start+s+1)/ratio`, i32 index LIST with `-1` + offset (`model.py:581`), prefill and single-token decode; golden-replayed layers 2/4/5/7 (`model/tests/it/lightning_index.rs`). FQ4 (UE8M0/32) is a `FakeQuant` hook pending `model::act_quant` |
| Two-level candidate blocks (§4.3) | `kernels/wgsl/index_candidate_blocks.wgsl`, `index_mask_fill.wgsl`; `lightning_index::{candidate_step,mask_step}` | **done**: block max, newest block pinned, top-`topk_blocks` finite blocks; masks equal to the reference's exactly |
| Cross-layer KV / index-key / top-k sharing (§4.1) | `model/src/index_share.rs` (`LayerRoles::resolve`, `SharedState<B>`) | **done**: roles from `compress_ratios`/source lists (most recent source wins, ratio-checked), producer-checked publish/read; tiny + real layouts resolved; the lists the reference attended with replayed through it |
| Router sqrtsoftplus + noaux bias + renorm 1e-20 ×1.5 + bias_vl (§5) | `model/src/moe.rs:RouterKind::SqrtSoftplusNoAuxTc`, `router_fwd_biased` + `RouterBias::PerRow`; `kernels/wgsl/router_gate_sigmoid{,_rows}.wgsl` (`score`, `bias_sets` + per-row `bias_set` binding), `router_bwd_sigmoid.wgsl` (`score`) | **done**: gradchecked (`moe_block_gradcheck` sqrtsoftplus cases, per-row bias case); replays every fp32 golden MoE call exactly in selection (`tests/it/moe_sqrtsoftplus_parity.rs`, text + image runs, `bias_vl` proven to change routing). Ties go to the lower expert index (torch.topk orders ties arbitrarily). Open: `router_fwd_replay` for this kind; bias update rule (training) |
| Clamped SwiGLU (§5) | `model/src/glu.rs:GatedAct::Clamped{limit}` (`glu_act{,_bwd}.wgsl` act 2); `glu::expert_fwd_glu_weight_first` (routing weight before w2, as the reference); `moe::shared_expert_{fwd,bwd}_glu` | **done**: gradchecked (routed experts separate/concat, shared expert both arms); golden expert/shared/layer outputs within the binary32 chain bound. Weight-before-w2 is rounding-only in fp32 but not under the reference's e4m3 activation quant of w2's input (`q(w·h) ≠ w·q(h)`), so the inference path weights first; training keeps the post-w2 order (same function) |
| Shared expert (§5) | `model/src/moe.rs:shared_expert_fwd` / `shared_expert_fwd_glu` (clamped) | **exact** (clamped variant via `shared_expert_fwd_glu`, golden-checked) |
| Engram (§6) | `model/src/engram.rs` (`NgramHashLayout`, `NgramHistory`, `consecutive_primes`, `Fp8RowTable`, `RowLookup`, `engram_gate_{fwd,bwd}`); `kernels/wgsl/engram_gate{,_bwd_rows,_bwd_cols}.wgsl`; `data/src/engram_vocab.rs` (compressed vocab derived from tokenizer.json at load, no committed table); table gradient = `postable::DeviceTaps::table_grad_step` over the touched rows | **done (op level)**: real-config token map (sha + elementwise), primes and 2×24 hash ids per position exact; tiny rows bit-exact, wkv/dot/gate/out within bounds, image tokens shut; gate + touched-row gradient gradchecked (`tests/it/engram_{parity,gradcheck}.rs`). Open: mmap-backed table source in the arch crate; quant-mode (act-quant before wkv) composition |
| FP8 32×32 + UE8M0 weights (§7) | `checkpoint/src/packed/encoding.rs:QuantEncoding::fp8_e4m3_tiled(block)`; `packed/codec.rs` (E8M0 = 2^(c−127)); `packed/reader.rs:infer_fp8_block` | **partial**: Tile2d supports any scale format, but auto-detect only handles BF16/F32 `_scale_inv` sidecars; needs E8M0 + `.scale` naming |
| FP4 e2m1 experts + UE8M0/32 (§7) | `QuantEncoding::mxfp4()` (low nibble = even), `matmul_q4_gemv_f4e2m1`, `moe_*` kernels | **exact** layout |
| Act quant 1×32 pow2 e4m3 (§7.3) | `model::act_quant::FakeQuant::DEEPSEEK_E4M3` (`hostmath::mxfp8_qdq_floored`, scheme 1 of `act_qdq_nvfp4_mxfp8.wgsl` with an amax-floor parameter) | **exact**: `fq8_3d`/`fq8_4d` bit-equal host and device (`model/tests/it/deepseek41_attn_goldens.rs::the_attention_ops_replay_the_reference_taps`) |
| FQ4 UE8M0/32 (indexer) and FQ4 e4m3/16 (compressed KV) (§7.3) | `FakeQuant::{E2m1Ue8m0x32, E2m1E4m3x16}` (`hostmath::{fp4_ue8m0_qdq, fp4_e4m3_qdq}`, schemes 2 and 3 of `act_qdq_nvfp4_mxfp8.wgsl`) | **exact**: `indexer.fq4_{q,k}`, `fq4_e4m3_16` bit-equal host and device (`model/tests/it/deepseek41_attn_goldens.rs::the_attention_ops_replay_the_reference_taps`); clip of the nearest-rounded e4m3 scale in `attn_sparse_ops::the_fake_quant_floors_and_the_e4m3_scale_clip` |
| DSpark draft head (§9) | `dflash2/src/{config.rs (DraftKind::Dspark), markov.rs, drafter.rs}`; `model/src/serve/speculate.rs` (generic verify/rollback) | **differs**: brain's DSpark Markov head is a gated recurrent rank-r state; V4.1 = 256-rank embedding/logit bias + confidence proj + DSparkAttention. Serving speculation infra reusable |
| Vision ViT/aligner (§10) | `model/src/vit.rs:vit_block_fwd` (LayerNorm+bias, plain MLP); `model/src/rope_table.rs:rope2d_step`/`half_split_table`; `kernels/wgsl/rope2d*.wgsl`; `model/src/projector.rs:MlpProjector` (Linear→GELU-erf→Linear exact) | **partial**: RMSNorm + fused-SwiGLU ViT option missing; 3×3 channel-major unfold missing; 2D rope-half exists (table defines h-then-w order) |
| Sampling (§1) | `model/src/serve.rs:sample_from_topk`, `model/src/serve/draw.rs` (Gumbel) | exists (RNG parity not needed) |
| Index loading / remap / huge-table row gather (§6.2, §7) | `checkpoint/src/weightio.rs:WeightReader::open_hf_dir`, `checkpoint/src/mmap.rs:MmapSafetensors::raw_range`, `checkpoint/src/remap.rs`, `checkpoint/src/coverage.rs` | **exact capability**; a thin row-gather helper (fp8 row + E8M0 row) is new |

Missing (new shared math): E8M0 Tile2d FP8 detection; DSpark-V4.1 head; ViT RMSNorm/SwiGLU + 3×3 unfold aligner. (The
indexer, mHC, RoPE, the sqrt-softplus router, clamped GLU and Engram are new shared operations; glmdsa's dense-mask indexer
and mirage's mHC and engram differ in math and stay in their crates.)

### 14. UNRESOLVED (consolidated)
1. Encoder/decoder split / "CSA2 Full/Reindex/Reuse": not in reference code; all layers run in prefill and decode (§4.1 gives the code's equivalent roles).
2. Resolved: Engram hash multipliers (`default_rng(10007*layer_id)`) are computed by `model::engram::hash_multipliers` (SeedSequence + PCG64 + Lemire, equal to numpy's for layers 1, 14 and the tiny layer 4).
3. Engram `token_map` (99092 classes) depends on HF `tokenizers` normalizers; generate offline and ship (assert count).
4. Dtypes and shapes observed in the headers of shards 1-39 (86,668 tensors, every backbone norm, gate, compressor and indexer family) match the manifest exactly (`release_shard_headers_match_the_manifest`); still inferred, not observed: `head`, final `norm`, all Engram tensors and all `mtp.*` (shards 40-48 not yet downloaded).
5. Rounding mode of e2m1/e4m3 casts in TileLang kernels (assume RNE).
6. Chunked prefill semantics (reference supports only one prefill chunk + S=1 decode).
7. DSpark: acceptance rule, confidence usage, cache rollback; noise id 128799 == `<｜System｜>`.
8. Training: indexer loss, bias (noaux) update rule, fake-quant gradient (STE) - not in repo.
9. Resolved: `chat_template.jinja` differs from `encoding.py` (§12 lists how); brain follows `encoding.py`.
10. Resolved: pad is id 2 (config), not tokenizer_config's EOS (§12).
