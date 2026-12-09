#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

# forecast-parity-gate.sh - the forecasting correctness gates as one suite
# (pattern: parity-gate.sh). Every optimization on the time-series models is
# defended by a fp32-exact parity check, and the user-facing path is defended
# by an end-to-end one:
#
#   0. kronos vs the UPSTREAM reference, rung by rung: normalization, the
#      tokenizer's integer codes, decode_s1 with and without the calendar, the
#      dependency layer, and the composed argmax rollout end to end. This is the
#      only rung whose answer does not come from brain - every other check here
#      compares one brain path against another, and a defect present on both
#      passes them all. Goldens: testdata/golden/kronos, re-dumped with
#      tools/goldens/kronos_dump_reference.py against the SHIPPED checkpoint.
#   0b. the TRAINING forward vs the same upstream reference, which rung 0 cannot
#      reach: upstream's dependency layer attends with `is_causal=self.training`,
#      and every inference entry point runs that flag off (and with one query
#      row), so the training mask exists in exactly one regime and is gated in
#      exactly one place. Goldens: testdata/golden/kronos/tr_*, dumped by
#      tools/goldens/kronos_train_dump_reference.py. The mask half of it is
#      structural and needs no fixture at all.
#   1. batched training == per-window finite-difference gradcheck  AND
#      a b-batched step == the mean of the b single-window steps (grads allclose)
#   2. kronos KV-cache path == brain's OWN un-cached growing-window rollout
#      (cosine 1.0). "reference" here means the un-cached path, not upstream -
#      which is why 0 exists.
#   3. kronos shared-prefill sampling == N independent rollouts (bit-identical)
#   4. kronos cross-section batch == serial forecast_cached (bit-identical)
#   5. the CSV boundary: a malformed OHLCV file is rejected with a line number
#   6. end-to-end: the committed example CSV -> a validated Panel -> real
#      weights -> a probabilistic forecast that is anchored to its context,
#      widens with lead time, scores better than its own median path, and
#      brackets the held-out truth at a measured rate - and the chart renders
#
# 1 and the weight-free half of 5 are self-contained. 0, 2, 3, 4, 6 need the real
# Kronos checkpoints:
#
#   --kronos-tokenizer DIR --kronos-decoder DIR   the two HF checkpoint dirs (the test binaries' kronos-tokenizer and
#                                                  kronos-decoder inputs)
#
# ...which `brain pull NeoQuasar/Kronos-base NeoQuasar/Kronos-Tokenizer-base`
# fetches, so "I don't have them" is a one-command problem now.
#
# EVERY test is invoked unconditionally, and each decides for itself whether an
# absent checkpoint is a skip (`brain_testutil::skip`) or a failure. That is the
# whole design: this script used to branch on `[ -n "$VAR" ]` and print SKIP,
# which made `BRAIN_REQUIRE_FIXTURES=1` a no-op here - the flag can only turn a
# skip into a failure if the test actually RUNS. A gate that has never once run
# is indistinguishable from a gate that passes, and this one had never run.
#
#   scripts/gates/forecast-parity-gate.sh                       # skips are OK
#   BRAIN_REQUIRE_FIXTURES=1 scripts/gates/forecast-parity-gate.sh   # skips are failures
#
# Usage: scripts/gates/forecast-parity-gate.sh [--kronos-tokenizer DIR --kronos-decoder DIR]
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

inputs=()
while [ "$#" -gt 0 ]; do
  case "$1" in
  --kronos-tokenizer) inputs+=(--input "kronos-tokenizer=$2"); shift 2 ;;
  --kronos-decoder) inputs+=(--input "kronos-decoder=$2"); shift 2 ;;
  *) echo "forecast-parity-gate: unknown argument $1" >&2; exit 2 ;;
  esac
done

fail=0
run() { local desc="$1"; shift; echo "=== $desc ==="; if "$@"; then echo "  PASS: $desc"; else echo "  FAIL: $desc"; fail=1; fi; echo; }

# (0) the upstream anchor. Skips without checkpoints or goldens; FAILS without
# them under BRAIN_REQUIRE_FIXTURES=1.
run "kronos == upstream reference, rung by rung (tokens exact, rollout exact)" \
    cargo test --locked --release -q -p brain-kronos --test parity -- "${inputs[@]}"

# (0b) the upstream anchor for TRAINING: the causal dependency mask (structural,
# always runs) and the training-mode logits/objective against the reference's own
# training forward (golden-gated).
run "kronos TRAINING forward == upstream (causal dependency mask)" \
    cargo test --locked --release -q -p brain-kronos --test train_parity -- "${inputs[@]}"

# (1) batched-training gates - self-contained (KronosConfig::tiny random weights).
run "batched training == gradcheck + == mean-of-singles" \
    cargo test --locked --release -q -p brain-kronos --test train_gradcheck batched -- "${inputs[@]}"

# (2) KV-cache == brain's own un-cached rollout.
run "kronos KV-cache == un-cached rollout (cosine 1.0)" \
    cargo test --locked --release -q -p brain-kronos --test kvcache_parity -- "${inputs[@]}"

# (3,4) shared-prefill + cross-section bit-identity. ONE filter per invocation:
# `cargo test` takes a single positional TESTNAME, so passing both names exits
# with a usage error rather than running anything.
run "kronos shared-prefill == serial (bit-identical)" \
    cargo test --locked --release -q -p brain-kronos --test bench_cpu \
    shared_prefill_parity_and_speed -- --ignored "${inputs[@]}"
run "kronos cross-section == serial (bit-identical)" \
    cargo test --locked --release -q -p brain-kronos --test bench_cpu \
    crosssection_batch_parity_and_speed -- --ignored "${inputs[@]}"

# (5) the CSV boundary on its own, weight-free: every rejection class, and the
# Panel the parser builds. Runs on any machine, with or without checkpoints.
run "OHLCV CSV validated structurally + semantically at entry" \
    cargo test --locked --release -q -p brain-forecast csv::

# (6) the user-facing path end to end. Skips without checkpoints; FAILS without
# them under BRAIN_REQUIRE_FIXTURES=1.
run "CSV -> panel -> kronos -> an anchored, widening, informative band" \
    cargo test --locked --release -q -p brain-kronos --test csv_forecast_e2e -- "${inputs[@]}"

if [ "$fail" -eq 0 ]; then echo "forecast-parity-gate: PASS"; else echo "forecast-parity-gate: FAIL"; fi
exit "$fail"
