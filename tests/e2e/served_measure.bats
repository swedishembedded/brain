#!/usr/bin/env bats
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

# `brain perf served`: the measurement client for a running `brain serve`, driven over a real socket
# against the weight-free mock model (`brain serve --mock`). The mock has no scheduler, so the figures it
# yields are not performance numbers; what is asserted is the contract of the client: the conditions every
# result carries, that a request counts only when it answered, that a figure the server did not report is
# null and never zero, and that a refused or unreachable server is an error, not an empty result.
#
# Run: make test/e2e/served-measure   (or: BRAIN_BIN=./target/debug/brain bats tests/e2e/served_measure.bats)
#
# SAFETY: teardown kills ONLY the recorded `brain serve` PID; never pkill.

setup_file() {
  command -v jq >/dev/null 2>&1 || skip "jq not installed"
  REPO="$(cd "$(dirname "$BATS_TEST_FILENAME")/../.." && pwd)"
  BRAIN="${BRAIN_BIN:-$REPO/target/debug/brain}"
  [ -x "$BRAIN" ] || BRAIN="$REPO/target/release/brain"
  [ -x "$BRAIN" ] || skip "no brain binary (build with: make build/debug, or set BRAIN_BIN)"
  export BRAIN

  export DIR="$(mktemp -d)"
  export PORT="${SERVED_MEASURE_PORT:-8885}"
  mkdir -p "$DIR/models"
  "$BRAIN" serve --mock --device cpu --models-dir "$DIR/models" --openai "$PORT" \
    --api-keys-out "$DIR/keys.json" --ready-file "$DIR/ready" >"$DIR/serve.log" 2>&1 &
  echo "$!" >"$DIR/pid"
  local deadline=$((SECONDS + ${READY_DEADLINE_S:-30}))
  while [ ! -e "$DIR/ready" ]; do
    [ "$SECONDS" -lt "$deadline" ] || { cat "$DIR/serve.log" >&3; skip "the mock server never became ready"; }
    sleep 0.1
  done
}

teardown_file() {
  [ -f "$DIR/pid" ] && kill -9 "$(cat "$DIR/pid")" 2>/dev/null || true
  rm -rf "$DIR"
}

served() {
  "$BRAIN" perf served "$1" --url "http://127.0.0.1:$PORT" --model brain/mock --api-key-file "$DIR/keys.json" "${@:2}"
}

@test "a chat run records its conditions and one entry per concurrency level" {
  run served chat --streams 1,3 --tokens 8 --rounds 2 --ignore-eos false
  [ "$status" -eq 0 ]
  echo "$output" | jq -e '
    .workload == "chat"
    and .conditions.model == "brain/mock"
    and .conditions.url == "http://127.0.0.1:'"$PORT"'"
    and (.conditions.started_at | test("^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:]{8}Z$"))
    and .conditions.server.health.status != null
    and .parameters.max_tokens == 8
    and .parameters.ignore_eos == false
    and (.results | map(.streams) == [1, 3])
    and (.results | all(.requests == .streams * 2 and .failed == 0))'
}

@test "a figure the server did not report is null, never zero" {
  run served chat --streams 1 --tokens 4 --ignore-eos false
  [ "$status" -eq 0 ]
  # The mock reports no per-request resources, so the decode step cost is unmeasured.
  echo "$output" | jq -e '.results[0].decode_ms_per_token == null and .results[0].prefill_ms == null'
}

@test "the embedder run measures sequential, batched and simultaneous forms over the committed passage set" {
  run served embed --count 8 --batch 4,8 --concurrent 4
  [ "$status" -eq 0 ]
  echo "$output" | jq -e '
    .workload == "embed"
    and .parameters.passages == 8
    and (.parameters.passage_set | test("served-sv"))
    and (.results | map(.form) == ["sequential", "batch 4", "batch 8", "simultaneous 4"])
    and (.results | all(.passages_per_s > 0 and .failed == 0))'
}

@test "a tool-call run reports whether each turn called the named tool" {
  run served toolcall --turns 2
  [ "$status" -eq 0 ]
  echo "$output" | jq -e '
    .workload == "toolcall"
    and (.results | map(.tool_choice) == ["auto", "forced"])
    and (.results | all(.turns == 2 and (.called_expected_tool | type) == "number"))'
}

@test "a server that is not there is an error, not an empty result" {
  run "$BRAIN" perf served chat --url "http://127.0.0.1:1" --model brain/mock --tokens 2
  [ "$status" -ne 0 ]
  [[ "$output" == *"perf served"* ]]
}

@test "an unknown model is refused with the server's reason" {
  run "$BRAIN" perf served embed --url "http://127.0.0.1:$PORT" --model no/such --api-key-file "$DIR/keys.json" --count 2
  [ "$status" -ne 0 ]
  [[ "$output" == *"no/such"* ]]
}
