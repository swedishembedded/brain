<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# served-training

Scope: Training as a job of the serving process (`crates/trainjob`): `brain/train`, its artifact store, scheduling with serving residents, the job event stream.

## Status



## A tiny LoRA job through the served API on one P40 (Qwen3-0.6B, 2026-12-24)

`brain serve --training` on gpu0 (CUDA, release build; gpu0 held 331 MiB for another process, no other work on it), a
`train` job over `POST /v1/jobs`: supervised, rank 8, 8 steps of 4 accumulated micro-batches, 128 records of about 36
tokens, `max_block` 128, a 16-record held-out set scored every 4 steps. Three jobs on one server (a cold model read,
the same with a checkpoint every 2 steps, a warm one); every frame's `work` and the job's `account.phases_secs` read, the
card's utilisation sampled every 200 ms by the client.

- A steady step is 0.53 s: forward 0.128 s, backward 0.255 s, and 0.145-0.16 s the step's remainder
  (`work.optimizer_s`, which is what the objective did not time: zeroing, AdamW and the wait for the device, so it holds
  the device's tail of the backward, not only the update). `prepare_s` is 3e-5 s: tokenization and staging take 0.0 s
  beside the model load. 324 tokens are computed a step for 286 that count (12 % padding), 530 optimizer tokens a second.
- The card is 93-94 % busy over the step window of the jobs without a checkpoint (idle 6-7 %). A step that evaluates
  takes 1.07 s, an evaluation costing as much as a step.
- Around the steps: loading the base 25.0 s the first time (the store is on a spinning disk) and 4.4-4.5 s from the page
  cache; finishing the job 4.3, 5.6 and 4.4 s; so the steps are 12.5 to 30 % of the job (`outside_optimizer_steps_share`
  0.875, 0.776, 0.696) and the card averages 27 %, 50 % and 66 % busy over a whole job.
- A checkpoint every 2 steps costs 3.77 s over 4 saves (0.94 s each, 1.8 steps): the card is 56 % busy over that job's
  step window.
- Peak device memory of a step `device_peak_bytes` 2.96 GB (3365 MiB on the card with the other process's 331).
- Not measured: gradient communication (one card; gpu1 was held by another process), the host-to-device copy apart from
  the forward, a checkpoint read (no resume was run).
- Ranked by what a short job pays: loading the base, finishing the job (the final held-out score and the adapter's
  publication), a checkpoint's synchronous write, padding, and an evaluation; the steps are not idle. Nothing was changed:
  none of these is a cause with a located line yet, and each touches what a run's result is made of.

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
