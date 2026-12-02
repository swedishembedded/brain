<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# 632. On real weights a fake-quant run is chaotic: gate it against the reference's own sensitivity, not a tolerance

**Lesson:** brain's DeepSeek V4.1 forward over the release's first 4 layers matches the reference to 2.2e-5 of each
tap's maximum with fp32 activations, every router choice equal. With the reference's activation fake-quants on, the same
forward differed in 21 of 100 router rows and moved the logits by 18% of their maximum, and the first difference was 4
of 9,728 window-KV elements one e4m3 code apart, at inputs 8e-5 from a rounding midpoint. That looked like a bug and was
not: the reference with its embedding output moved by up to 32 f32 ulps (noise the size of brain's own fp32 deviation)
differs from itself in the same 21 rows, with the same cosine per tap family (logits 0.984 vs brain's 0.986). At 1 ulp
it flips nothing; with another torch thread count it flipped 1 row, because a thread count barely changes a GEMM's
reduction order, so neither is a noise model of a different engine. On the tiny configuration none of this shows: few
elements, few codes near a midpoint.

**Rule:** gate a quantized run on real weights per tap family against the reference run under input noise calibrated
to the fp32 run's measured deviation (`--perturb-ulps` in `tools/goldens/deepseek41_dump_reference_real.py`), and keep
exact gates on what does not pass through a quantizer. Prove the numerics bit for bit where flips cannot happen (tiny
configuration, op replays) and the wiring and weights on real weights with fp32 activations.
