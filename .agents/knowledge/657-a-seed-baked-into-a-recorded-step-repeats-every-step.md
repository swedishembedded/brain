<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# 657. A seed baked into a recorded step repeats its draws every step

**Lesson:** a trainer records its forward and backward once (`Vec<Step>`, submitted every micro-step) and a `Step`
carries its params by value. A kernel that draws random numbers from a seed in its params (the stochastic rounding
and randomized Hadamard signs of `train_qdq_fp8_mxfp4_nvfp4.wgsl` and `hadamard_rows.wgsl`) therefore draws the
same stream at every step of the run: each element is rounded with the same `u` forever. The rounding stays
unbiased for one step but its errors are correlated across steps, which is exactly what stochastic rounding is
there to prevent, and nothing fails: the run trains, a little worse.

**Rule:** a recorded graph that holds a seeded kernel is keyed by the step it serves and recorded again when that
key changes (qwen3 records its passes again in `Model::begin_update` only when a linear's recipe is seeded, so a
deterministic recipe and the f32 path never re-record); or the kernel reads its seed from a device word written per
step. The key is the optimizer update (`lowprec::linear_step_seed(run_seed, update, linear)`), which a resumed run
knows, never a count of forwards since the model was built, which it does not.
