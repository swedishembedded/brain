#!/usr/bin/env bats
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

# The cluster launch sample (samples/shell/cluster/slurm) without a cluster:
# srun, scontrol and nvidia-smi are stubs on PATH, so what is checked is the
# scripts' own handling of what a site gives them. The real run over an
# allocation is tests/e2e/cluster.bats.

setup() {
  REPO="$(cd "$(dirname "$BATS_TEST_FILENAME")/../.." && pwd)"
  SAMPLE="$REPO/samples/shell/cluster/slurm"
  STUBS="$BATS_TEST_TMPDIR/bin"
  mkdir -p "$STUBS"
  PATH="$STUBS:$PATH"
  # srun: the step succeeds without running its tasks; scontrol: a one-node allocation.
  printf '#!/bin/sh\nexit 0\n' >"$STUBS/srun"
  printf '#!/bin/sh\necho nodeA\n' >"$STUBS/scontrol"
  # brain: says what it was asked to run.
  printf '#!/bin/sh\necho "brain $*"\n' >"$STUBS/brain"
  chmod +x "$STUBS"/*
}

@test "rank.sh runs unpinned, and runs brain, when nvidia-smi answers with an error instead of a bus id" {
  # nvidia-smi prints this on stdout in a container that has the driver's devices but not its NVML library.
  printf '#!/bin/sh\necho "NVIDIA-SMI couldn'"'"'t find libnvidia-ml.so library in your system."\nexit 9\n' >"$STUBS/nvidia-smi"
  chmod +x "$STUBS/nvidia-smi"
  work="$BATS_TEST_TMPDIR/rank"
  mkdir -p "$work"
  SLURM_PROCID=0 SLURM_LOCALID=0 run "$SAMPLE/rank.sh" job "$work" "" "$STUBS/brain" -- finetune base
  [ "$status" -eq 0 ]
  [[ "$output" == *"running unpinned"* ]]
  [[ "$output" != *"value too great"* ]]
  [[ "$output" == *"brain --device gpu0 finetune base --job-plan $work/plan.json --job-rank 0 --job-secret $work/job.secret"* ]]
}
