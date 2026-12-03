<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Sten-TTS compression: halving ladder from 1.9B to ~60M

Scope: Weight surgery, calibration, distillation and validation that carve progressively smaller Sten-TTS variants out of the trained checkpoint.

## Status

Progressively smaller Sten-TTS variants carved from the trained checkpoint by
weight surgery, calibration and `speech_sft` distillation (the original Sten
is always the teacher). Rung 1 reached parity on 2026-11-26: Sten-TTS-950M
(952,628,480 parameters), RTF 1.2x faster; rung 2 (476 M) misses parity on
intelligibility, the point of diminishing returns for that recipe.

## Needs a GPU run or hardware

- The code-switching gap of the 950M variant (CER 0.078 against 0.062) and its
  batched serving throughput.
- A rung-2 recipe that reaches parity: a longer or different-objective
  recovery, a 2048-wide Talker with stronger FFN/KV cuts, or a looser rung
  near 600 M.
- The multi-node served job that built on two servers and then made no step
  for 15 minutes (NCCL logs were not captured).

## Not started (outside this release)

- A dense soft-target mode of `HeadCe` fusing the student's KD logits; a
  forward-only teacher build without training scratch (most of the ~19 GB it
  adds).
- Distilling x-vector (cloning) records across widths (needs a rotated speaker
  encoder).
