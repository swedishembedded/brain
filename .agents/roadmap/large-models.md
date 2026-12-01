<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Large-model qualification

Scope: making brain execute models with hundreds of billions of parameters across hundreds of accelerators at the highest useful computation per allocated GPU-hour - training, inference and editing - with DeepSeek V4.1 Flash on A100 80 GB clusters as the reference workload; this ledger owns the program's work packages and phase gates and points at the workstream ledgers that own each mechanism.

## Rules for this program

- One engine: every mechanism is built as a shared capability in its owning crate (`.agents/rules/architecture.md`);
  the architecture crate holds only graph, parameter manifest and checkpoint mapping. No A100-specific selection in a
  model crate: an SM80 candidate is a `gpu_core::provider` candidate gated against WGSL (`.agents/rules/kernels.md`).
- Status of a mechanism lives in its workstream ledger (column "ledger" below); this ledger tracks only the package
  state and the phase gates. Model-specific facts and gaps: `deepseek41.md`.
- Every reportable finding lands in `papers/reports/deepseek-v4.1-flash/` with its result record in the same change
  (`.agents/rules/papers.md`).
- Optimization order is by recoverable critical-path time, G = f (1 - 1/s), from a measured profile, never by the
  kernel with the worst efficiency.

## Phase gates

| phase | gate | state |
|---|---|---|
| 0 measurement foundation | hardware, topology and NCCL measured on the allocation; result records; report builds | in progress: record contract, report and a 12-rank IB collectives pilot in; per-node topology, HBM/GEMM ceilings open |
| 1 architecture correctness | operator gradchecks; tiny V4.1 with every mechanism parity-gated against the reference | open: arch id reserved (`deepseek41`), not registered |
| 2 distributed execution | tiny model equal across TP/EP/PP/DP arrangements | open |
| 3 first real-model inference | full checkpoint, coverage 100 %, parity vs reference activations on A100 | open: checkpoint download running |
| 4 efficient training | real-weight LoRA/QLoRA, then full-parameter, learning on held-out data | open |
| 5 performance saturation | measured improvements vs frozen baselines | open |
| 6 advanced workloads | 1M context, multimodal, DSpark, concurrent RL | open |
| 7 direct editing | expert-local edits with preservation measured | open |
| 8 production | multi-day stability, scaling, recovery | open |

## Work packages

IDs are the program's (HW, DS, CK, DIST, MOE, ENG, ATT, CUDA, MEM, TRAIN, PEFT, RL, INF, SPEC, EDIT, QUANT, HPC, VER).

| package | owner crates | ledger | state |
|---|---|---|---|
| HW-01..22 cluster qualification | `gpu-core`, `backend-cuda`, `bench`, `samples/shell/cluster/slurm` | `probe.md`, `distributed-execution.md` | collectives with transport check exist (`brain bench collectives --expect-network IB`); a per-node hardware manifest (topology matrix, NUMA, clocks, ECC, versions) and a hardware digest in every report are open; brain's reports name the version, not the commit (HPC-11) |
| DS-01..40 native architecture | `arch`, `deepseek41` (new), `model`, `kernels` | `deepseek41.md` | spec and gap map done; 14 shared mechanisms missing, 2 to lift (glmdsa indexer, mirage mHC) |
| CK-01..22 checkpoint and loading | `checkpoint`, `modelstore`, `model::paramstore`, `memauth` | `modelstore.md`, `quantized-training.md` | FP4 e2m1 layout exact; E8M0 32x32 FP8 tile detection missing; rank-aware loading open |
| DIST-01..36 distributed execution | `model` (`job`, `collective`, `devcollective`, `grid`, `zero`), `backend_cuda::nccl` | `distributed-execution.md` | DP over NCCL measured on 12 ranks; TP primitives exist; EP, PP, context parallel, unified plan open |
| MOE-01..36 expert execution | `model::moe`, `kernels`, `kernels-cuda` | `kernel-performance.md` | router (sigmoid noaux) exists; sqrtsoftplus, per-token bias, clamped SwiGLU, device-resident dispatch, grouped GEMM open |
| ENG-01..24 Engram | `model` (new shared lookup), `checkpoint` (row gather) | `deepseek41.md` | missing; mirage's engram is a different design |
| ATT-01..36 attention and context | `model` (`flash_ext`, `paged_sparse`, `lsa`), `kernels` | `lsa.md`, `serving-runtime.md` | hd-512 sparse sink attention, compressor, cross-layer KV sharing missing |
| CUDA-01..36 SM80 kernels | `kernels-cuda`, `backend-cuda`, `gpu-core` | `cuda.md`, `kernel-performance.md` | provider seam exists; SM80 coverage matrix open |
| MEM-01..30 memory | `memauth`, `gpu-core`, `model::saved`, `model::kv_offload` | `quantized-training.md` | category reporting and pinned staging open there |
| TRAIN-01..52, PEFT-01..24 | `model`, `trainjob`, `gradcheck` | `training-correctness.md`, `training-efficiency.md`, `peft.md`, `generic-training-capabilities.md` | generic LoRA/QLoRA over capability traits exists; distributed QLoRA measured on Inkling 2 Mini |
| RL-01..28 | `rl`, `trainjob`, `sdk` | `async-policy-gradient.md`, `grpo-corrections.md` | single-node streaming PG exists |
| INF-01..40, SPEC-01..16 | `model::serve`, `model::paged`, `llmserve` | `serving-runtime.md` | single-replica scheduler exists; distributed model groups open; `serve --idle-exit-s` frees idle allocations |
| EDIT-01..26 | `modelopt` | `modelopt.md` | design only on main |
| QUANT-01..26 | `checkpoint`, `modelopt` | `quantized-training.md`, `modelopt.md` | open |
| HPC-01..24 | `samples/shell/cluster/slurm`, `model::job` | `distributed-execution.md` | launcher, authenticated rendezvous, secret modes, IB check verified on Deucalion; resume and expiry checkpoint open |
| VER-01..30 | `gradcheck`, `model::conformance`, `testutil` | `training-correctness.md` | per-operator gates exist; distributed equivalence suite open |

## Measured

- 2026-12-01, Deucalion, 3 nodes x 4 A100-SXM4-80GB, NCCL 2.32.7: all ranks on IB with GPUDirect RDMA, 8/8
  correctness cases exact, bf16 all-reduce 44.5 GB/s bus bandwidth at 256 MiB (pilot, one run). Record:
  `papers/reports/deepseek-v4.1-flash/data/collectives/collectives-ib-3node-12gpu-2285512.json`.

## Open questions

- bf16 reduce-scatter takes about 2x the time of f32 for the same bytes at 16 and 256 MiB on 12 ranks while bf16
  all-reduce matches f32 (same NCCL call, plain sum). Hypothesis: the per-rank chunk (256 MiB / 12) is not 16-byte
  aligned. Matters for sharded-optimizer gradient reduction; test at 8 (aligned) and 6 (unaligned) ranks.
- Bandwidth still rises at 256 MiB: the plateau, and so the gradient-bucket size, is not established.
