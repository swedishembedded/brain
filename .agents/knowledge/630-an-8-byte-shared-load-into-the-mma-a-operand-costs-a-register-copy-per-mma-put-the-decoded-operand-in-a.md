<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# 630. An 8-byte shared load into the MMA's A operand costs a register copy per MMA: put the decoded operand in A

**Lesson:** in a warp-level (`mma.sync`) GEMM that permutes K so one operand is read with plain 8-byte shared loads (the
dequantise-in-registers trick of `matmul_i8_dq_stream` and `matmul_fp8_dq_mma`), the operand read that way belongs in B,
and the operand decoded in registers in A. `mma.sync.m16n8k16` reads A from four consecutive registers `(a0, a1, a2, a3)`
and B from a pair `(b0, b1)`. Under the permutation an 8-byte load of one row yields `(a0, a2)` (or `(a1, a3)`) in an
adjacent pair, never the A quad's order, but yields `(b0, b1)` exactly. The first `matmul_fp8_dq_mma` had the weights in B
and the activations loaded into A: Nsight Compute (A100, 4096 x 5120 x 5120) counted 51.5 M `IMAD.MOV` against 52.4 M
`HMMA`, because ptxas rebuilt (and re-copied, per group of MMAs) the A quads; the warp stall was "wait" (fixed-latency
dependency) at 1.6 of 4.4 cycles an issue. Swapping the roles (weights decoded into A, activations loaded as B, the output
fragment transposed at the store) removed the copies and ran 15-25 % faster (161-196 against 141-172 TFLOP/s).

**Rule:** before tuning a warp-MMA kernel's pipeline, count `IMAD.MOV`/`MOV` against `HMMA` in the SASS
(`ncu --page source --print-source sass --csv`); more than a few percent means an operand's load does not land in the
registers the MMA reads, and the fix is the data layout, not the schedule. A value computed by ALU instructions can be
allocated anywhere; a vector load cannot.
