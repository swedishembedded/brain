<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# edgerock - roadmap

Scope: EdgeRock-4B windowed hybrid decoder with a bounded anchor memory (`crates/qwen35` config variant, `model::anchor_memory`).

## Status

EdgeRock (`rockmatrix-ai/EdgeRock`, HF `EdgeRockForCausalLM`, text only, tied head,
546 tensors / 4.58B parameters) is the Qwen3.5 hybrid decoder (`crates/qwen35`) with
two changes on every full-attention layer: a causal sliding window on the attention
(`swa_window`, 1024), and an **anchor memory** beside it (`anchor_memory`: capacity
1024 records per KV group, commit blocks of `min(256, window)` tokens). The memory
reads the layer's residual input, keeps per KV group the best-scoring written
records of completed commit blocks (score descending, position ascending), reads
them by softmax attention with a zero sink, gates the read per head and projects it
with its own `o_proj`; the result is added to the attention output before the
residual add. It is a row in the arch registry (`edgerock`, package `brain-qwen35`),
not a crate: the memory math is generic (`model::anchor_memory`, four WGSL kernels).

The reference is `tools/goldens/edgerock_dump_reference.py` (an independent torch
implementation on the installed `transformers.models.qwen3_5`; the upstream code is
never run). `python3 tools/goldens/edgerock_dump_reference.py --seed 7` writes the
goldens under `testdata/golden/edgerock/{tiny_text,tiny_ties}/`.

## Needs a GPU run or hardware

- Serving: a GPU run of the real model (`edgerock_real_served`, then the
  sample over HTTP) and the throughput of the batched decode at the published
  shape are unmeasured.
- M5: real weights (BF16 load, reference parity with the CPU torch reference,
  generation sanity, long-context retrieval).
- M6: performance, training included: real-weight training throughput and
  memory (the saved `probs` are `[rows * heads, capacity + 1]` per memory
  layer, held until the backward or recomputed). Inference and training: The
  memory read materialises `[rows * heads, capacity + 1]` logits and
  probabilities and the windowed attention the `[B,H,T,T]` slabs (no windowed
  flash kernel yet); `anchor_commit` ranks by counting, `O((capacity +
  chunk)^2)` per group and block; both want the cooperative/flash treatment
  per `kernels.md` F.
- A real-weight parity run must first confirm `read_scale != 0` on the memory
  layers: a zero read gate silences the memory entirely, and parity would then
  pass without exercising it (the tiny goldens randomise every parameter for
  the same reason).

## Not started (outside this release)

- Serving: the tied embedding table is held in fp32 on the device (2.5 GB at
  the published shape, and the head matmul reads it every decode step); a bf16
  table needs the head and the embedding gather routed through `Ops` like the
  linears (`table_tier` does it for narrow LoRA training only). The memory's
  projections stay fp32 by design; `infer_footprint_bytes` charges both.
- Serving: no adapters (the engine reports none, `adapter_availability`
  refuses), no speculation, no embedding-row prompts, no KV offload (nothing
  to offload: the state is fixed). A prefix entry serves one prompt length
  (the prompt that was filed); there is no mid-prompt checkpoint.
- The memory's projections are plain fp32 matmuls over the parameter store: no
  quantized tier, no adapter site. Quantizing them is only safe for the read
  side (`q/k/v/o`, writer); the scorer stays fp32.
