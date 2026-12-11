<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# qwen35moe - roadmap

Scope: Qwen3.5-35B-A3B hybrid MoE decoder (`crates/qwen35moe`).

## Status

Qwen3.5-35B-A3B: a hybrid decoder mixing Gated DeltaNet (chunked linear-attention) layers with GQA full-attention layers, a 256-expert sparse MoE on every layer, and a natively-multimodal vision tower.

K-quant expert banks (a GGUF's Q4_K / Q5_K routed experts held as stored) run the grouped product (`moe_kq_grouped`,
native `moe_kq4_grouped` / `moe_kq8_grouped`) from `KqKernels::grouped_min_rows` (36 rows where the native candidates
serve it, 128 on the WGSL reference), the gather below (native `moe_kq4_gather` / `moe_kq8_gather` on the grouped form's
tile code, so a slot's output is the same bits on either side); an int8 bank keeps the engine's `moe_grouped_min_rows`
(`gguf_kquant_tiers.rs` `a_prefill_chunk_runs_the_k_quant_banks_grouped_by_expert`). Measured on a P40 (CUDA) over the
synthetic Q4_K_M mix of that test (4 experts of `[256, 256]`, top-2, two layers; `measure_the_k_quant_banks_at_prefill`):
the expert kernels of a 128-row prefill 1.14 -> 0.42 ms, of a 512-row prefill 4.52 -> 1.07 ms (the whole prefill 9.87 ->
6.49 ms). Not yet run with it: the real Q4_K_M checkpoint's tests (`--input qwen35moe-gguf`, the model store's
`unsloth/Qwen3.6-35B-A3B-GGUF`), which need the release's weights.

## Needs a GPU run or hardware

- A working NPU run: export currently reaches "compiles" only, at a fixed
  sequence length, text-only (no vision export, no dynamic sequence length).
- `fast_path_parity_real::the_fast_path_follows_the_portable_reference_on_the_real_checkpoint`
  fails on main as well (prompt 3's prefill hidden rel-L2 5.54e-2 against a
  5e-2 bound; identical before and after the paged pool).

## Not started (outside this release)

- The prefill/training tape's RMSNorm BACKWARD (`rms_inv`/`rmsnorm_dx`) is
  still the per-element kernel; only the forward selects the coalesced
  `rmsnorm_rows` (measured 16.3x on one decode token's norms).
- Multi-GPU INT8/INT4 residency serving (the full `PagedDecoder` engine),
  including layer-range sharding across GPUs for the served path - the full
  model does not fit a single GPU's memory.
- Prefix-cache reuse and speculative decode in the serving engine (batched
  decode and chunked prefill are done; see "Serving on the shared paged
  engine").
- INT4 quantized inference (weight quantization) for this model specifically.
- LoRA adapter folding into the served model, and int8 weights on the serving
  path (currently only reachable via a separate, non-serving entry point).
- Incremental/KV-cache decode-time image splice for multimodal generation -
  only whole-sequence prefill with an image is supported today.
- Video (multi-frame) multimodal input - only single-image input is supported.
- Overlapped (GPipe-style) pipeline execution - the sharded pipeline currently
  runs strictly sequentially, one GPU active at a time.
- An INT4/INT8 frozen base with a trainable (backward-capable) path - needs a
  dequantizing backward matmul kernel that doesn't exist yet.
- Register-tiled (non-naive) GEMM for weight gradients - a performance gap,
  not a correctness one.
- The expert GEMM is still 67 % of a 16K prefill and latency-bound (168
  registers, 18 % occupancy, ~38-44 % of the SM issue rate): staging the
  shared weight rows of the four-tile form in shared memory, or a wgmma form
  over an expert's slots, is the next candidate; `MOE_GROUPED_MIN_ROWS` (the
  gather/grouped split at decode) is still a fixed choice.
- What else a 16K prefill spends (gpu3, step 4): `matmul_i8_dq_wgmma` ~140 ms,
  `moe_swiglu_quant` ~50 ms, the flash prefill ~34 ms, `moe_slot_combine` ~24
  ms, the f32 router GEMM ~14 ms, the GDN kernels ~80 ms together.
- Win the router's decode cost back: `matmul_f32_gemv` reads the `[257, 2048]`
  router at 14.4 us a call against the library's 6 us (17 blocks of 16 weight
  rows); a one-row form with the reference's 64 virtual lanes on 64 threads a
  row keeps its bits and puts the weight in flight at once.
- An exact-decode regime (`--exact-decode`, #457) for batches past a few rows:
  the int8 GEMV's tensor-core block from 5 rows, its tuned row buckets and the
  fp32 skinny GEMM from 33 rows part a sequence's logits by 1.2e-2 to 2.7e-2
  from 7 rows.
- Parking a GGUF instance off the card (the brain-checkpoint resident's
  `ParkableInstance`), replicas over several cards, and the HF-directory
  resident's sizing from the card.
- A device decode window for the hybrid (greedy and keyed), as Qwen3 has: the
  metadata advance (positions, the M-RoPE rows, slots) on the device.
- `model::readout::draw_rows` builds a `RowDrawer` (eight device buffers) each
  step; an engine-held drawer, as Qwen3 keeps, would avoid that.
- Lend the recurrent-state rows from the KV pool as the dense engine's unified
  pool does: the plan reserves 64 rows of 62.8 MiB (3.9 GiB) whether or not 64
  sequences run.
- Prefix-cache reuse on the paged pool: needs a recurrent-state snapshot at
  the prefix boundary (`model::snapshot_prefix`), as the dense engine keeps.
