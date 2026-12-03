<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Large-model qualification

Scope: making brain execute models with hundreds of billions of parameters across hundreds of accelerators at the highest useful computation per allocated GPU-hour - training, inference and editing - with DeepSeek V4.1 Flash on A100 80 GB clusters as the reference workload; this ledger owns the program's work packages and phase gates and points at the workstream ledgers that own each mechanism.

## Status

The program's state is the phase-gate table below; each mechanism's status lives in its workstream
ledger and model-specific facts in `deepseek41.md`. Every open gate needs the A100 allocation.

## Rules for this program

- **Climb the GPU ladder; ask before a large allocation.** Prove everything that can be proven on the fewest
  devices first: the tiny model on CPU or one GPU, the whole real model on one GPU by streaming its weights, then
  one 4-GPU node (packed weights resident, Engram tables in host memory, efficient streaming), then two nodes for
  what is inherently cross-node, and only then grow gradually. Large allocations (full training needs about 143
  devices for its bytes alone) come last and only after asking the owner of the allocation.

- One engine: every mechanism is built as a shared capability in its owning crate (`.agents/rules/architecture.md`);
  the architecture crate holds only graph, parameter manifest and checkpoint mapping. No A100-specific selection in a
  model crate: an SM80 candidate is a `gpu_core::provider` candidate gated against WGSL (`.agents/rules/kernels.md`).
- Status of a mechanism lives in its workstream ledger (column "ledger" below); this ledger tracks only the package
  state and the phase gates. Model-specific facts and gaps: `deepseek41.md`.
- Every reportable finding lands in `papers/reports/deepseek-v4.1-flash/` with its result record in the same change
  (`.agents/rules/papers.md`).
- Optimization order is by recoverable critical-path time, G = f (1 - 1/s), from a measured profile, never by the
  kernel with the worst efficiency.

## Needs a GPU run or hardware

Every open phase gate and work package below, climbing the GPU ladder.

### Phase gates

| phase | gate | state |
|---|---|---|
| 0 measurement foundation | hardware, topology and NCCL measured on the allocation; result records; report builds | in progress: record contract and report in; ceilings, topology, NVLink and 2-/3-node IB collectives measured (pilots); gaps below |
| 1 architecture correctness | operator gradchecks; tiny V4.1 with every mechanism parity-gated against the reference | text path passed 2026-12-02: the tiny model assembled from shared ops matches all 2901 reference taps and the logits at prefill and 6 decode steps, fp32 and fake-quant runs (`deepseek41/tests/it/forward.rs`); open: vision tower, DSpark head, a device-resident forward |
| 2 distributed execution | tiny model equal across TP/EP/PP/DP arrangements | open: the grid and the arrangement planner exist; an expert-parallel MoE layer forward (`model::moe::ep`) equals one device bit for bit on 2 and 4 A100s (2026-12-01); no context/pipeline execution, its backward too (`moe_ep_bwd`, 2026-12-02); DeepSeek V4.1's whole forward runs expert-parallel on 4 A100s at one-device parity (`deepseek41.md` DS-37, 2026-12-02) |
| 3 first real-model inference | full checkpoint, coverage 100 %, parity vs reference activations on A100 | open: checkpoint download running |
| 4 efficient training | real-weight LoRA/QLoRA, then full-parameter, learning on held-out data | open: QLoRA learns on the release on one A100 (rung 1b, DS-41; DS-43: 4.3 tokens/s, host-bound); efficient training is rung 2 onward |
| 5 performance saturation | measured improvements vs frozen baselines | open |
| 6 advanced workloads | 1M context, multimodal, DSpark, concurrent RL | open |
| 7 direct editing | expert-local edits with preservation measured | open: dense edits (shared expert `w2`) of the release on one A100 hold 4/4 with preservation measured (rung 1b, DS-42); expert-local edits open |
| 8 production | multi-day stability, scaling, recovery | open |

## The GPU ladder for DeepSeek V4.1 Flash

What each rung proves, and with what. Numbers are bytes from the inventory (`deepseek41.md`), not measurements.

| rung | devices | what it proves | how |
|---|---|---|---|
| 0 | CPU / 1 GPU | every mechanism exact against the reference; the tiny model end to end; gradients | tiny-config goldens, gradcheck |
| 1 | 1 GPU | the real model's forward is correct: per-layer activations and logits against the reference on real weights | layer streaming (`model::streamed::StreamedStore`, a window of layers resident): about 7.5 GB of packed weights per layer, one layer at a time; Engram tables read row by row from host or disk. Slow (every token re-reads every layer), so correctness only. **Done** (`deepseek41.md` DS-33/DS-34): all 40 layers and the head on one A100, activations and caches device-resident, each layer's weights uploaded as stored (fp8 tiles, MXFP4 experts) and decoded on the device when it runs; fp32 run every tap within 2.8e-5 and logits 7.8e-6 of the reference, lists exact, router rows differing only at exact ties (2 of 1,000); quant run inside the reference's own perturbed envelope (router 299 vs 315 of 1,000 rows, logits cosine 0.978 vs 0.975), greedy tokens 6 of 7. First measured: prefill 6.2 s/token, decode 28 s/token streamed or 18 s/token with 26 GiB of layer weights resident, storage-bound (36 / 22 GB read per token, 3x the bytes used through the map). With exact-range direct reads, read-ahead layers and a device expert cache planned from free memory (DS-35): prefill 0.8 s/token; decode 5.2 s/token streamed (11.7 GB read, exactly the bytes used) and 2.3 s/token with every dense layer kept as stored (6.7 GiB) and 3,160 experts cached (55 GiB; 1.2 GB read per token, 65-90% of selected experts hit); host peak 5.5-5.9 GiB, device peak 4.0 / 65.9 GiB. Profiled (DS-36): the 1.9 s was f32 products over weights decoded every call and two one-thread-per-output kernels, not the router read-backs; with stored-format GEMVs and cooperative twins decode is 0.6 s/token planned (2.75 streamed), prefill 0.77 s/token, about 80 ms of kernels a step, the rest missed-expert reads. DS-38: products by a device-measured GEMV crossover (experts per their own rows, the one-device prefill no longer runs each expert over every row), many-row quant products through the op façade's tuned GEMMs, one Engram table (94.4 GiB) in host memory within the job's measured cgroup budget, budgets from the driver's live free bytes: planned prefill 0.60 s/token (cold cache, storage-bound), decode 0.63-0.66 s/token. Open: expert misses (storage), the 4-7 % decode regression of the gathered one-device path |
| 1b | 1 GPU | LoRA/QLoRA learns on the real model; editing solves on real activations | the streamed trainer (`quantized-training.md` item D) over packed frozen weights. **LoRA/QLoRA done** (`deepseek41.md` DS-41, 2026-12-04): `deepseek41::train` on the shared adapter runtime, AdamW, head loss and backward ops (three new: sparse attention with sink, gated pool, grouped o-proj), frozen weights as stored (fp8 dense resident, MXFP4 experts through the cache and stored-bank grouped GEMMs), per-layer recompute; tiny model gradients match finite differences, its loss the reference's; real model, 40 layers, rank-16 adapters, 64-token sequences: a fixed two-sequence batch 3.58 -> 0.84 in 8 steps with held-out 3.72 -> 3.68, 28-34 s/step (about 2 tokens/s), device peak 74.4 GiB, host RSS 4.6 GiB; 18 % of the step in kernels, the rest expert reads (storage-bound). **Editing done** (DS-42, 2026-12-02): `modelopt::edit` on the release through `deepseek41::train::edit::Editor` (`model::editing::Editable`), edits as f32 overlays on the stored fp8 shared-expert `w2` of layers 6-10; four associations (three invented facts, Eiffel Tower -> Rome) hold 4/4 (and at bf16), served greedily by the inference forward, paraphrases 2/8, unrelated prompts' KL 6e-3 to 4e-2 nats with top-1 unchanged; 400 s per edit of four (100 s each), device peak 69.6 GiB, host RSS 4.9 GiB; a search step 29 s, 25 % in kernels, the rest expert reads (storage-bound, as training). **Training step made efficient** (DS-43, 2026-12-02): expert reads planned per step (Belady over the step's known selections) with a host-memory tier, the served arithmetic (quant activations, frozen products on tensor cores, straight-through gradients) trained, the attention backward's query half cooperative: 14.8 s/step (4.3 tokens/s, 2.1x), expert bytes from storage 87 -> 27 GB a step, kernels 6.6 -> 1.7 s, the same fixed batch 3.64 -> 0.86; still host-bound (storage reads and pageable copies). Open: the generic fine-tuner/SDK surface for both |
| 2 | 4 GPUs, one node | serving and adaptation at useful speed with no network | packed dense and expert weights resident (about 300 GB on 4x80 GB, tight: decided by measured headroom) or a resident hot set with the rest streamed over NVLink/PCIe; Engram tables (203 GB) in host memory, rows prefetched from token ids known ahead (ENG-13/15); EP/TP inside NVLink **Forward done** (`deepseek41.md` DS-37): expert parallel over the 4 A100s of one node (`deepseek41::ep`, NCCL `all_to_all_v`), experts placed by measured free memory (268.9 GiB stored, 68.7 GiB free per card: 97.8 % resident with one sequence, 88.9 % with one per rank, the rest streamed), arrangement priced by `plan_moe`; parity identical to one device (fp32 router 2 of 1,000 at exact ties, quant 315 vs the reference's own 315, greedy 6 of 7); one sequence prefill 0.15 s/token, decode 0.21 s/token (one A100: 0.77 / 0.61), exchange 5 % of decode; one sequence per rank 8.8 tokens/s. DS-38 (measured routes, host-memory Engram tables, every expert resident by the driver's free bytes). Batched forward (DS-39, `Model::forward_batch`, served through `model::serve::Scheduler`): decode 4.95 / 22.9 / 54.2 / 82.6 tokens/s at batch 1 / 8 / 32 / 128, prefill 403 tokens/s at 128 x 19 tokens, parity unchanged; one A100 6.8 tokens/s at 128 (expert misses). Open: stored-bank grouped experts, paged KV, adaptation |
| 3 | 8 GPUs, two nodes | cross-node expert parallelism, pipeline, gradient sharding | adapter-bound all-to-all (measured): expert placement that keeps selections local |
| 4+ | 16, 32, ... | scaling and high concurrency, then full-parameter training | each step only after the previous rung is validated, and after asking before any large allocation |

## Work packages

IDs are the program's (HW, DS, CK, DIST, MOE, ENG, ATT, CUDA, MEM, TRAIN, PEFT, RL, INF, SPEC, EDIT, QUANT, HPC, VER).

| package | owner crates | ledger | state |
|---|---|---|---|
| HW-01..22 cluster qualification | `gpu-core`, `backend-cuda`, `bench`, `samples/shell/cluster/slurm` | `probe.md`, `distributed-execution.md` | collectives with transport check exist (`brain bench collectives --expect-network IB`); a per-node hardware manifest (topology matrix, NUMA, clocks, ECC, versions) and a hardware digest in every report are open; brain's reports name the version, not the commit (HPC-11) |
| DS-01..43 native architecture | `arch`, `deepseek41` (new), `model`, `kernels` | `deepseek41.md` | spec and gap map done; 14 shared mechanisms missing, 2 to lift (glmdsa indexer, mirage mHC) |
| CK-01..22 checkpoint and loading | `checkpoint`, `modelstore`, `model::paramstore`, `memauth` | `modelstore.md`, `quantized-training.md` | FP4 e2m1 layout exact; E8M0 32x32 FP8 tile detection missing; rank-aware loading open |
| DIST-01..36 distributed execution | `model` (`job`, `collective`, `devcollective`, `grid`, `plan`, `zero`), `backend_cuda::nccl` | `distributed-execution.md` | DP over NCCL measured on 12 ranks; TP primitives exist. `Grid` has tp, cp, pp, dp and an expert partition (ep, edp groups, `split_key` for each), and `JobPlan` carries cp/ep (left out at 1). `plan::plan_moe` prices every arrangement on a measured two-tier cluster (roofline compute, per-tier TP/EP/CP/PP traffic, bubble, DP/EDP reduction, fits-first with the closest non-fitting arrangement when none fits) - a cost model, not yet calibrated against a measured step. EP forward exists as a shared operation (`model::moe::ep::moe_ep_fwd`: device routing, count all-to-all, token all_to_all_v, local grouped experts, inverse exchange, combine; fp32 bit-exact against one device over NCCL on 2 and 4 ranks; `Collective::all_to_all_v`/`all_to_all_v_device`). EP backward (`moe_ep_bwd`: input, routing and shard weight gradients, fp32 bit-exact against one device over NCCL on 2 and 4 ranks). DeepSeek V4.1's whole forward runs expert-parallel on 4 A100s (`deepseek41.md` DS-37). Open: EP in a model's training step, CP/PP execution, a CLI/SDK surface for the plan, calibration |
| MOE-01..36 expert execution | `model::moe`, `kernels`, `kernels-cuda` | `kernel-performance.md` | router (sigmoid noaux) exists; sqrtsoftplus, per-token bias, clamped SwiGLU, device-resident dispatch, grouped GEMM open. Expert parallelism: `model::moe::ep` partitions the routed experts over an expert group and runs them through the grouped GEMM (one host read per layer: the per-expert counts); measured 2026-12-01 at the V4.1 shape on 4 A100s (Measured below). The grouped backward (`model::moe::expert_bwd_grouped_glu`, 2026-12-02): input gradient through frozen or trainable banks, routing-weight gradient and optional gate/up/down weight gradients from the grouped forward's saved state, no host read; gradient-checked elementwise (SwiGLU and clamped SwiGLU, separate/concat/interleaved, top-k < E, an expert with no rows) and bit-identical to the per-expert compacted backward (`moe_layer_bwd_set`). Tensor-core grouped GEMMs (2026-12-02): `model::moe::GroupedGemm::TensorCore` dispatches the forward, input-gradient and weight-gradient GEMMs through tuned slots (`gpu_core::GROUPED_TC_SLOTS`) whose candidates (`matmul_grouped_bf16_{nt,nn,dw}`, mma.sync bf16 operands rounded from the fp32 buffers, fp32 accumulation, compute capability 8.0) the tuner admits against the f64 product and times against the WGSL reference per shape class; `Reference` keeps the bit-exact WGSL GEMMs (EP equality tests, gradchecks). EP layer on 4 A100s 7-9x faster (Measured). Stored banks (2026-12-03): `model::moe::GroupedBank::Stored` puts an expert bank held as the checkpoint stores it (MXFP4, or FP8 with 32 x 32 tiles) wherever the grouped forward, the grouped backward (frozen) and `ep::LocalBanks` take an f32 bank; each product runs on the tuned `gpu_core::GROUPED_DQ_SLOTS` candidate (`matmul_grouped_dq_*`: codes decoded times their scale to bf16 in registers or shared memory, bf16 rows, fp32 accumulation, cp.async rings) or the portable path (`weight_decode` to f32, then the tensor-core grouped slot); 5x the portable path at 256 rows an expert, 20-25x in the decode regime (Measured). How DeepSeek V4.1's forward calls it: `model::moe::stored` module doc. Open: the bf16 grouped kernels over f32 buffers are unchanged (27 % / 16 % of the bf16 roof, latency-bound at one block an SM); the decode-regime MXFP4 forward is ALU-bound on the code decode (42 % of HBM); MXFP4 as a format of the `Ops` slot-tile MoE kernels (`moe_*_grouped`); a WGSL bank over 2^32 values wraps its index (#640, asserted; the native candidates address in 64 bits) |
| ENG-01..24 Engram | `model` (new shared lookup), `checkpoint` (row gather) | `deepseek41.md` | missing; mirage's engram is a different design |
| ATT-01..36 attention and context | `model` (`flash_ext`, `paged_sparse`, `lsa`), `kernels` | `lsa.md`, `serving-runtime.md` | hd-512 sparse sink attention, compressor, cross-layer KV sharing missing |
| CUDA-01..36 SM80 kernels | `kernels-cuda`, `backend-cuda`, `gpu-core` | `cuda.md`, `kernel-performance.md` | provider seam exists; SM80 coverage audit below; grouped expert GEMMs on bf16 tensor cores (`matmul_grouped_bf16_*`, 2026-12-02), over stored MXFP4 / FP8-tile banks (`matmul_grouped_dq_*`) and the native MXFP4 GEMV (2026-12-03) |
| MEM-01..30 memory | `memauth`, `gpu-core`, `model::saved`, `model::kv_offload` | `quantized-training.md` | category reporting and pinned staging open there |
| TRAIN-01..52, PEFT-01..24 | `model`, `trainjob`, `gradcheck` | `training-correctness.md`, `training-efficiency.md`, `quantized-training.md`, `generic-training-capabilities.md` | generic LoRA/QLoRA over capability traits exists; distributed QLoRA measured on Inkling 2 Mini. MoE layers pass input gradients through frozen routed experts on one device and expert-parallel (`expert_bwd_grouped_glu`, `moe_ep_bwd`, 2026-12-02), so an adapter before any MoE layer trains; router training gets the routing-weight gradient; on tensor cores through `GroupedGemm::TensorCore` within the bf16 resolution of the reference (2026-12-02). DeepSeek V4.1 QLoRA on one A100 over the whole release (`deepseek41.md` DS-41, 2026-12-04) |
| RL-01..28 | `rl`, `trainjob`, `sdk` | `async-policy-gradient.md`, `grpo-corrections.md` | single-node streaming PG exists |
| INF-01..40, SPEC-01..16 | `model::serve`, `model::paged`, `llmserve` | `serving-runtime.md` | single-replica scheduler exists; distributed model groups open; `serve --idle-exit-s` frees idle allocations |
| EDIT-01..26 | `modelopt` | `model-editing.md`, `modelopt.md` | association edits (`modelopt::edit`) run on DeepSeek V4.1 through `model::editing::Editable`: dense sites (shared expert `w2`, `wo_b`) on one A100 (DS-42); hyper-connected streams handled generically (`Tap::WriteGains`, search in the writable subspace); open: expert-local edits, batch/sequential scale on the release, the SDK surface |
| QUANT-01..26 | `checkpoint`, `modelopt` | `quantized-training.md`, `modelopt.md` | open |
| HPC-01..24 | `samples/shell/cluster/slurm`, `model::job` | `distributed-execution.md` | launcher, authenticated rendezvous, secret modes, IB check verified on Deucalion; resume and expiry checkpoint open |
| VER-01..30 | `gradcheck`, `model::conformance`, `testutil` | `training-correctness.md` | per-operator gates exist; distributed equivalence suite open |

## Measured

All pilots (one allocation each); records under `papers/reports/deepseek-v4.1-flash/data/`.

- Node (gnx517/518): 4x A100-SXM4-80GB fully connected NV4 (12 NVLinks per GPU), 2x HDR IB mlx5 each PXB to one GPU
  pair and its NUMA domain (2, 6), 2x EPYC 7742, driver 580.167.08, NCCL 2.32.7, ECC on with no errors.
- Ceilings (8 GPUs, `brain perf roofline --reprofile`): BF16 GEMM 8192^3 283-290 TFLOP/s (91-93 % of datasheet), HBM
  read 1759-1777 GB/s (86-87 %), INT8 mma 593-599 TOPS; host transfers pageable only (h2d 10.6-12.8, d2h 5.7-5.9 GB/s).
- Fabric, bf16 bus bandwidth at 1 GiB: all-reduce 217 GB/s in a node (NVLink), 46.1 GB/s over two nodes (IB GPUDirect
  RDMA, about 92 % of two HDR links), 4.7x apart; 8-byte all-reduce 17 us in a node, 30 us across two.
- bf16 reduce-scatter is up to 2.6x slower than f32 when the per-rank chunk is not a multiple of 16 bytes (NCCL
  2.32.7); f32 and all-reduce are insensitive. Fixed: `zero::ShardLayout` pads every rank's chunk to whole 16-byte groups (knowledge #625); the end-to-end bf16 gradient-step timing on NCCL with the padded layout is not yet measured.
- All-to-all (expert dispatch), bf16 at 1 GiB, exact on every run: 200 GB/s bus bandwidth in a node; 20.8 GB/s over
  two nodes (verified, 3 runs), which is the two HDR adapters at line rate (47.5 GB/s per node of cross-node bytes),
  so cross-node expert traffic is bound by the adapters: expert placement that keeps selections local is the lever.
- Expert-parallel MoE layer forward (`model::moe::ep`, `nccl_job::measure_moe_ep`, 2026-12-01, one node, 4 ranks): the
  V4.1 routed-expert shape (hidden 5120, expert width 2304, 384 experts top-6 from random logits, clamped SwiGLU, fp32
  weights, 96 experts per rank), 4096 tokens per rank: 370 ms per layer with an fp32 payload, 377 ms bf16 (medians of
  5). Phases (timed run, each synced): route 4.2-6.6, counts exchange and host read 0.2-1.6, token dispatch 3.1-3.2
  (fp32; about 500 MB sent per rank, 3/4 of it to peers) or 2.2 (bf16), local experts 352-362, return and combine
  3-11 (it includes waiting for the slowest rank's experts). One
  card running the same experts' grouped GEMMs over the same tokens (the four shard banks in turn: one bank is past the
  GEMM's 32-bit index, #640): 715 ms for 4096 tokens, 1429 ms for the 16384-token global batch, so four ranks take the
  global batch 3.9x faster than one card; the exchanges are 2-4 % of the layer, which the fp32 grouped GEMM dominates.
  The routing is balanced (each rank received 24.4-24.9 k rows); a skewed router moves the bound to the busiest rank.
- Expert-parallel MoE layer backward (`model::moe::ep::moe_ep_bwd`, `nccl_job::measure_moe_ep_bwd`, 2026-12-02, same
  node, shape and routing as the forward above, medians of 3): through frozen experts (input and routing gradients)
  465 ms per layer fp32 payload, 470 ms bf16; with the gate/up/down weight gradients 853 / 859 ms. Phases (fp32,
  frozen): the combine's backward on the token rank 9.5-9.8, output-gradient dispatch 2.8-4.6, local experts'
  backward 420-447, return and per-token sum 2.8-30 (waiting for the slowest rank); with weight gradients the experts
  take 801-837. One card, the four shard banks in turn over their routed pairs (the token-side steps left out):
  692 / 1100 ms (frozen / trainable) for 4096 tokens, 1746 / 3277 ms for the 16384-token global batch, so four ranks
  are 3.75x / 3.84x faster on the global batch. The input-gradient GEMMs (`matmul_grouped_nn`, a barrier-free
  register-blocked reference, 1.74 TFLOP per rank in about 430 ms) run about 4 TFLOP/s, the weight-gradient ones
  (`matmul_grouped_dw`, the same work in about 380 ms more) about 4.5: the backward is compute-bound in WGSL fp32 like
  the forward, and a tensor-core provider is the lever.
- Grouped expert GEMMs on tensor cores (`matmul_grouped_bf16_*`, 2026-12-02, one A100, `gpu-core` test
  `grouped_tc_native::time_the_grouped_gemms_at_the_v41_expert_parallel_shape`: 96 experts of 5120 x 2304, about 256
  rows an expert, 24.6 k rows, 580 GFLOP a GEMM): forward and input gradient 75.5-78.2 TFLOP/s (27 % of the 283 TFLOP/s
  bf16 roof; the WGSL references 5.0-5.1), weight gradient 45.5 TFLOP/s with the two-blocks-an-SM build (16 %; one block
  29.9; WGSL 4.5). The tuner chose `_nt`/`_nn` (one block an SM; the two-block builds spill: 34-37 / 61-64 TFLOP/s) and
  `_dw_o2` on every class. ncu (`--section` SpeedOfLight/WarpState/Occupancy): `_nt` 216 and `_nn` 194 registers, one
  block an SM, 2 warps a scheduler, no eligible warp 68-70 % of cycles, the top stall a fixed-latency dependency (the
  MMA chain), SM 29-32 % and DRAM 39-41 % of peak: latency-bound, neither compute nor memory; `_dw` (one block) 12 cycles
  between issues, 55 % of them waiting on shared memory (`ldmatrix.trans` of both operands). Lever: a cp.async multistage
  tile that stages fp32 without registers and converts in shared memory, two or more blocks an SM.
- Expert-parallel MoE layer with the tensor-core GEMMs (`GroupedGemm::TensorCore`, same node, shape and routing as the
  two entries above, `measure_moe_ep`/`_bwd` time both arithmetics in one run, medians): forward 369 -> 52 ms per layer
  (fp32 payload; bf16 377 -> 60), local experts 352-358 -> 38-41 ms; backward through frozen experts 462 -> 59 ms (bf16
  468 -> 66), local experts 419-446 -> 42 ms; with weight gradients 850 -> 99 ms (bf16 855 -> 107), experts 798-834 ->
  80-83 ms. The exchanges and the token-side kernels (route 4-12, dispatch 2-4, combine 3-8 ms) are now a quarter of the
  forward and a third of the frozen backward. One card, the four shard banks in turn: forward 61 / 164 ms (4096 tokens /
  global batch), backward frozen 60 / 161, trainable 177 / 319, so four ranks take the global batch 3.1x (forward),
  2.7x (frozen backward), 3.2x (trainable) faster than one card.
- Grouped expert GEMMs over stored banks (`matmul_grouped_dq_*`, 2026-12-03, one A100, `gpu-core` test
  `grouped_dq_native::time_the_stored_bank_gemms_at_the_v41_shape`: 96 experts of 5120 x 2304 or 2304 x 5120, MXFP4 unless
  stated; fractions of the 283 TFLOP/s bf16 and 1768 GB/s HBM roofs; best candidate per class, the tuner's choice):
  | rows an expert | forward w1/w3 | forward w2 | dX through w2 | dX through w1/w3 | portable path |
  |---|---|---|---|---|---|
  | 1 | `_nt_x16` 839 us, 717 GB/s (41 %) | `_nt_x16` 655 us, 918 GB/s (52 %) | `_nn_x16` 947 us, 635 GB/s (36 %) | `_nn_x16` 971 us, 620 GB/s (35 %) | 16.6-16.9 ms |
  | 8 | `_nt_x16` 808 us, 745 GB/s (42 %), 22 TFLOP/s | `_nt_x16` 676 us, 890 GB/s (50 %) | `_nn_x16` 948 us, 634 GB/s (36 %) | `_nn_x16` 972 us, 619 GB/s (35 %) | 16.6-16.9 ms |
  | 32 | `_nt_x32` 889 us, 82 TFLOP/s (29 %), 677 GB/s | `_nt_x32` 768 us, 94 TFLOP/s (33 %) | `_nn_x32` 1158 us, 63 TFLOP/s (22 %) | `_nn_x32` 1163 us, 62 TFLOP/s (22 %) | 16.7-17.0 ms |
  | 256 | `_nt_x128` 4193 us, 138 TFLOP/s (49 %) | `_nt_x128` 4144 us, 140 TFLOP/s (49 %) | `_nn` 3733 us, 155 TFLOP/s (55 %) | `_nn` 3786 us, 153 TFLOP/s (54 %) | 20.6-20.9 ms, 28 TFLOP/s |
  FP8 tiles: 8 rows forward 1001-1078 us, 1050-1131 GB/s (59-64 %), dX 974-1006 us, 1126-1163 GB/s (64-66 %); 256 rows forward
  143-146 TFLOP/s (51 %), dX 131-140 (46-49 %). Against the bf16 kernels over f32 banks (75-78 TFLOP/s at 256 rows) the
  stored forward is 1.8x and the frozen dX 2x, and reads a quarter of a bf16 bank's bytes. ncu (`--section` SpeedOfLight /
  WarpState / Occupancy / InstructionStats): `_nt_x16` at 8 rows DRAM 42 %, ALU the busiest pipe (53 %), issue slots 66 %
  busy, top stall a fixed-latency dependency: bound by the integer decode of the codes (about 1.5 instructions a weight plus
  the bf16x2 scale multiply), the lever a cheaper decode (a `prmt` lookup of code pairs); `_nt_x128` 255 registers, two
  blocks (eight warps) an SM, top stall a fixed-latency dependency (47 %): latency-bound, the lever a smaller register
  footprint for more warps; `_nn` (128 rows) at 8 rows shared-memory pipe 50 % with 16x idle tensor work, which the 16- and
  32-row builds remove (1.9x).
- Expert-parallel MoE layer over stored MXFP4 banks (`GroupedBank::Stored`, `nccl_job::measure_moe_ep_stored`, 2026-12-03,
  one node of 4 A100s, the shape and routing of the entries above, 96 experts a rank as E2M1 codes and E8M0 scales, 24.4-24.9 k
  rows received a rank, medians): forward 40.8-42.4 ms (fp32 payload; bf16 48.1-48.7), local experts 28.0-29.4 ms; backward
  through the frozen banks 43.6-44.1 ms (bf16 51.1-51.6), experts 26.8-28.2 ms. Against the f32 banks on the tensor-core slots
  (52 / 59 ms, experts 38-42 ms) the layer is 1.24x / 1.34x faster and holds the experts in 0.53 bytes a weight instead of 4;
  the exchanges and token-side kernels (route, dispatch, combine 11-17 ms) are now about a third of the layer.
- MXFP4 decode GEMV (`matmul_mxfp4_gemv*`, the NVFP4 GEMV's bodies with E8M0 scales, same day, test
  `grouped_dq_native::time_the_mxfp4_gemv_at_the_v41_shapes`): one row 742 GB/s (42 %) on 18432 x 5120 against the WGSL
  kernel's 231, 278-291 GB/s on one expert's 2304 x 5120 (WGSL 161-170); 2, 4, 8 rows 383 / 312 / 143 GB/s on the wide weight
  (WGSL 123 / 61 / 32). Limiters (ncu, one row, an expert's weight): 72 blocks on 108 SMs, 12 % achieved occupancy, a
  shared-memory scoreboard the top stall; at 8 rows the f32 multiply-adds bound it (the grouped `_nt_x8`/`_x16` builds take
  a decode step's experts in one launch at 700-900 GB/s instead).
- Lustre single-stream read 4.1-4.3 GB/s cold (upper bound: page cache not droppable), 7.6-8.0 warm; /tmp is a SATA
  SSD (0.4-0.5 GB/s); an 894 GB NVMe is present but not mounted, so there is no node-local staging tier.

## SM80 kernel coverage (CUDA-01)

Audit of the CUDA registry (`kernels_cuda` floors) and the upgrade slots (`gpu_core::native_upgrade`) for an A100
(compute capability 8.0), 2026-12-02. Of 272 CUDA kernels, 71 need 9.0 and 10 need 8.9; most of those are Hopper
variants of slots that keep SM80 candidates (paged/flash prefill and backward, gated-delta loops, int8 and nvfp4
GEMV, nvfp4 MoE). The slots where an A100 has no adequate CUDA candidate, i.e. the fallback kernels to build:

- **FP8 block-scaled weight GEMM (the `matmul_fp8_gemv` slot) - DeepSeek V4.1. Done in part (2026-12-03).** The
  operand's scale block is now a parameter of the dispatch (`gpu_core::fp8_params`: `[m, k/4, n, out, bn, bk]`); every
  candidate written for the 128 x 128 convention serves only that block, and `matmul_fp8_dq_mma_o2` (compute capability
  8.0, weight bytes decoded in registers after `ldmatrix`, two blocks an SM, bf16-output twin) serves any block of whole
  32-row bands and 16-wide steps, so 128 x 128 and DeepSeek V4.1's 32 x 32 alike; the device sink holds E8M0 tile scales
  as f32. On an A100 it runs 158-169 TFLOP/s at 1024 rows (55-59 % of the 284 TFLOP/s bf16 cuBLAS roof), 1.0-1.9x the
  portable path (tile decode to bf16 + cuBLAS) up to 1024 rows of a weight of at least 4096 rows; past 1024 rows, and on
  narrower weights (7168 -> 2048), the portable path is faster (1.13-1.3x at 2048-4096 rows), and the
  tuner now measures that (2026-12-04): the portable path is a timed alternative of every FP8 and int8 prefill class past
  the decode regime (`native_tune::PORTABLE`) and the two A100-measured bounds are gone. On an A100 it took all ten FP8
  classes of 1025-4096 rows (1.06-2.1x) and the narrow weights from 65 rows, the native GEMM or stream the rest (32 of 60
  FP8 classes past 32 rows, 37 of 64 int8 prefill classes). Open: split-K for narrow N / deep K; numbers in
  `kernel-performance.md`.
- **Stored-format expert GEMMs (DeepSeek V4.1's MXFP4 routed experts, FP8 32 x 32 tiles). Done (2026-12-03).**
  `matmul_grouped_dq_*` (compute capability 8.0) multiply the banks as stored on bf16 tensor cores for the forward and the
  frozen-expert input gradient, from 8 to 128 rows a block, tuned per class against their portable path (decode to f32, then
  the tensor-core grouped slot); the MXFP4 decode GEMV has native twins (`matmul_mxfp4_gemv*`) timed against the WGSL kernel.
  Numbers in Measured.
- **Grouped expert GEMMs of the MoE forward and backward. Done in part (2026-12-02).** They had only the fp32 WGSL references
  (4.5-5 TFLOP/s on an A100); `matmul_grouped_bf16_{nt,nn,dw}` (and `_o2` builds) are compute capability 8.0 candidates of
  the tensor-core slots, compiled by the every-architecture test, chosen by measurement against the reference; a device
  below 8.0 or without native kernels keeps the reference on the same slots. 16-27 % of the bf16 roof (Measured). Open: a
  multistage cp.async tile to lift them past 50 %.
- **FP8 KV-cache paged decode**: `paged_flash_decode_gqa_hd{128,256}_kvfp8` need 8.9 (hardware fp8 conversion); an A100
  with an fp8 cache decodes attention on WGSL. Fallback: the same kernels decoding E4M3 by integer operations.
- **SM80-floored streaming candidates that never served on an A100. Done (2026-12-04).** Their sources used cluster
  instructions (`%cluster_ctarank`, `barrier.cluster`, `ld.shared::cluster`) unguarded, so `sm_80` compilation failed and
  registration declined them silently (knowledge 631); guarded now, and the A100 tuner chooses them (`kernel-performance.md`).
- **Declared floors are now compiled, not trusted** (2026-12-02): `gpu_core::native_tune`'s
  `every_registered_kernel_compiles_for_every_architecture_at_or_above_its_floor` builds every registry kernel for
  Turing through Hopper at or above its `min_cc` with the loaded NVRTC. It found, beyond the five streaming kernels
  fixed with the tuner change, `gdn_chunk_prep_{tok,seg}_bf16` (`stmatrix`, 9.0; now an exact shuffle-and-store
  equivalent below Hopper) and `gdn_gated_norm` (e4m3 `cvt`, 8.9; now an exact software encoder below 8.9): the
  segmented GDN prefill path now serves on an A100 (`gdn_segments` tests pass there).
- **Resource limits differ by device**: `gdn_chunk_bwd_post_tc` needs 207,936 bytes of dynamic shared memory, which a
  GH200 (227 KB a block) gives and an A100 (163 KB) refuses at launch, so the tensor-core GDN training backward falls back
  to the portable path on an A100 (`gdn_chunk_fwd_train_tc` tests fail there). Fallback to build: a smaller-tile variant
  for SM80's budget, chosen by the device's shared-memory limit.
- fp8 activation quantisers (`quant_e4m3*`, `add_rms_quant_e4m3*`) are 8.9+, which is consistent: an A100 has no fp8
  arithmetic, so its paths keep activations in bf16.

## Instrument gaps (HW package)

What the qualification needed from outside brain, so brain should own it (HW-01..22):

- A per-node hardware manifest with a digest every report carries: GPU serial/VBIOS, clocks, power limits, ECC and
  row remap, PCIe link, NVLink state, the GPU/NIC/NUMA matrix, CPU/RAM/HCA/firmware, driver and CUDA versions.
- Probes: storage read throughput (cold and concurrent readers), pinned host transfers, an fp16 tensor-core row, a GEMM
  shape sweep, clock/power/throttle telemetry under load, concurrent all-pairs NVLink.
- `bench collectives`: per-NIC counters on IB (null today; only CXI is read). All-to-all with per-rank splits now
  exists (`RankCollective::all_to_all_v`, measured below).
- Fixed: brain's cuBLAS TF32 compute type was the fp16 fast mode, so every "TF32" product (training GEMMs, batched
  attention, adapters) ran on fp16 tensor cores (#626); TF32 now measures 139 TFLOP/s (89 %), and the roofline refuses
  any rate above a device's published peak. (The CPU FMA row's unit was right: GFLOP/s.)
- Open: brain's INT8 GEMM reaches 16 % of the INT8 roof, bound by its per-32 scale fold
  (`kernel-performance.md`); an SM80 dequantize-to-bf16 candidate is the fix.
- Provenance: a collectives result now names its build commit; roofline and other reports do not yet.

## Open questions

- The IB bandwidth plateau and so the gradient-bucket size: 2-node data stop at 1 GiB, 3-node at 256 MiB.
- No independent nccl-tests baseline yet (none in the image; host modules carry NCCL 2.10-2.30 builds).
