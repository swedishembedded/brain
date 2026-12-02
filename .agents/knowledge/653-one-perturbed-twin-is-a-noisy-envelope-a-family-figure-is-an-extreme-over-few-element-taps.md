<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# 653. One perturbed twin is a noisy envelope: a family's figure is an extreme over few-element taps

**Lesson:** the DeepSeek V4.1 whole-model quant parity (`deepseek41.md` DS-34, #632) held brain to 4x the deviation
one perturbed reference twin shows from the reference, per tap family. A kernel change (the native MXFP4 GEMV) took
`decode.0/layers.22.hc_attn.post` to 4.40x and `decode.0/layers.39.hc_ffn.comb` to 4.42x and failed the gate; the
portable kernels passed. It looked like a defect in the new kernel and was not. Every product of a stored weight, on
the release's weights and the activations the reference recorded, was the f64 sum of its exact operands within 0.13-0.68
fp32 floors for the native GEMVs (the WGSL kernels 0.19-1.27, so the native ones are the more accurate), and the fp32
run's deviation was the same with either kernel set (median ratio 0.92-1.06 per family). The gate itself was the noise:
four more twins with other seeds varied a family's `1 - cosine` by up to 5.9x (median 1.6x), because a family's figure
is the extreme over up to 240 taps of 4 to 16 elements (`hc_attn.post`, `hc_ffn.comb`). Gated against one other twin
by the same rules, the reference failed itself in 9 of 20 ordered pairs, on `decode.0/layers.39.hc_ffn.comb` at 4.1x and
5.9x among others: the very family brain was failed on.

**Rule:** a chaotic-run envelope is a distribution, not a number. Sample it over several seeds (`--perturb-seed`, K twins
as parallel jobs) and gate against the extreme over the samples, and check the gate against the reference itself
(leave one twin out, gate it against the rest: 0 of 5 fail at 4x) before trusting a failure. Then decide defect or order
with a kernel-level probe on real operands against f64, where no chaos amplifies anything
(`products_real::the_products_of_stored_weights_are_their_f64_sums_on_real_weights`).
