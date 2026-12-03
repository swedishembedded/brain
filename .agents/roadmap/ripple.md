<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# ripple - roadmap

Scope: Ripple-65B (`RicursiveForCausalLM`, `model_type: ricursive`) inference, serving and training, with latent sparse attention on its global layers.

## Status

Ripple-65B (`RicursiveForCausalLM`) is built on the CPU backend and the
software Vulkan adapter: inference from the published bf16 and NVFP4
checkpoints, latent sparse attention on its global layers, serving like Qwen3
with the DFlash2 drafter, adapter serving, and training through the generic
paths (layer windows, stages, full fine-tune placement at 65B). Every
card-side step, with its command and expected number, is in
`ripple-gpu-validation.md`.

## Needs a GPU run or hardware

- Plan step 8 as a whole (`ripple-gpu-validation.md`): CUDA and Vulkan parity,
  the 80-layer reference comparison, NVFP4 KL/top-1, KV tiers, sparse-budget
  configurations, placement against `nvidia-smi`, tokens/s against the
  roofline, prefill at 32k to 1M, the LSA crossover, D-LSA distillation and
  retention, needle retrieval, training tokens/s, the two-card pipeline bubble
  and the 4-card full fine-tune.
- DFlash2 on the real target: acceptance and speedup, the two conventions the
  published files do not settle (tap of layer `i` or `i + 1`; noise embedding
  with or without `embed_scale`), sampled decoding with the draft against
  plain sampling.
- Adapter serving at 65B: the bank's 3.75 GiB and the per-norm-site passes,
  measured.

## Not started (outside this release)

- DFlash2 plumbing: taps kept on the device instead of a host copy per round;
  the draft pool sized to live sequences; the shared tap contract for Qwen3.8
  and Qwen3.
- Prefix branch points: caching a finished turn's reply, and branches finer
  than block granularity.
- Adapter serving: the grouped correction of linears that read one activation;
  serving an adapter that carries a full linear (refused by name today; fold
  it or serve it alone); `value_res_lambda` in `export_peft`.
- Training: quantizing into NVFP4, a layer window with several stages,
  int8/nf4 resident values (QAT), the vocabulary-wide `emb_bwd` scatter;
  whether an int8-base adapter should train on f32 activations (a shared `Ops`
  decision).
- FP4 activation quantization (W4A4) as an opt-in; a bf16 device embedding
  table; a windowed paged kernel that walks the ring itself; a fused QK-norm +
  RoPE + lerp decode kernel.
- The real-weight inputs under `testdata/ricursive/ripple-65b-partial/` in the
  fetch mirror (the tests skip by name without them).
