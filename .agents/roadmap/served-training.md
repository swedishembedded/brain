<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# served-training

Scope: Training as a job of the serving process (`crates/trainjob`): `brain/train`, its artifact store, scheduling with serving residents, the job event stream.

## Status



## Needs a GPU run or hardware

- At `--max-batch 64` the 27B on one 96 GB card needs `--reserve-gb 16`; at
  the default the graph launch runs out of memory and the model goes
  unservable (knowledge 445).
- The qwen3 reservation on a card: `CUDA_VISIBLE_DEVICES=0,1,2,3
  BRAIN_DEVICE=gpuN BRAIN_BACKEND=cuda make test/one P=brain-qwen3 T=it
  ARGS="--ignored on_a_card --nocapture"` (a 36-layer Qwen3-4B step at 4K and
  16K tokens against its reservation) has not run. The qwen35 and Ripple
  footprints are still the calibrated rate (base bytes by tier, activations at
  1.4 MiB a token at 64 x 5120, a margin).
- Real-weight policy-gradient runs of Qwen3.8-27B-FP8 through the service with
  recorded behaviour log-probabilities (every run so far used `behaviour:
  start_of_run_proxy`).

## Not started (outside this release)

- The adapter bank's decode cost on the 27B at 8/32/64 rows is measured
  (knowledge 444: -50 %, -61 %, -66 % tokens/s with every row on one adapter,
  13/26/47 ms extra per step) and the cause is profiled (the row-wise
  `lora_xa_rows` / `lora_delta_rows_multi` re-read the adapter for every row,
  L2-bound); a row-tiled kernel variant (`KernelVariant::RowTiled`, one-slot
  banks, from 2048 output pairs) landed and moves it to -53 / -55 / -63 %
  (knowledge 449); the launch-bound remainder needs a fused or library-GEMM
  design.
- The run state under `.runs/` is not charged to the artifact store's quota
  (it is about three times the model per running key) and a completed run's
  record stays until the operator removes it.
- Policy gradient on a from-scratch model needs ouro's teacher-forced `score`
  and the served `policy_trace` (behaviour log-probabilities); neither exists
  for ouro yet.
- Multi-card runs: the qwen35 trainer is one card per run (a bf16 27B on 80 GB
  cards is refused with what it needs); the pipelined qwen3 trainer could be
  placed over several cards through `register_multi`.
- The numerics gate on the `brain/train` action (it takes the step guard,
  clip-higher and importance settings, but the gate is a `brain finetune`
  run).
