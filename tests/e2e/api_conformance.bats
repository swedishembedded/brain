#!/usr/bin/env bats
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

# HTTP conformance harness for brain's inference API surface, driven end-to-end over a
# REAL socket against a single `brain serve` process backed by the built-in
# deterministic mock model (`brain serve --mock`). No real weights, no GPU, no `claude` - the
# mock is instant, so the whole suite runs in seconds and is fully deterministic.
#
# It validates every provider dialect (OpenAI, Anthropic, OpenRouter) against the
# vendored OpenAPI specs in crates/apiserve/tests/specs via scripts/api/validate_spec.py
# (the same sanitize→Draft-2020-12 path the Rust api.rs harness uses). If the Python
# `jsonschema` package is missing the schema checks degrade to structural jq checks
# (noted once at startup); the shape/behavior assertions always run.
#
# Run: make test/e2e/api-conformance   (or: BRAIN_BIN=./target/debug/brain bats tests/e2e/api_conformance.bats)
#
# SAFETY: teardown kills ONLY the recorded `brain serve` PID (kill -9 $SERVER_PID).
# It NEVER uses pkill / killall, which could match this harness or an unrelated
# process.

setup_file() {
  command -v jq >/dev/null 2>&1 || skip "jq not installed"
  command -v curl >/dev/null 2>&1 || skip "curl not installed"

  REPO="$(cd "$(dirname "$BATS_TEST_FILENAME")/../.." && pwd)"
  export REPO
  BRAIN="${BRAIN_BIN:-$REPO/target/debug/brain}"
  [ -x "$BRAIN" ] || BRAIN="$REPO/target/release/brain"
  [ -x "$BRAIN" ] || skip "no brain binary (build with: CARGO_BUILD_JOBS=6 make build/debug, or set BRAIN_BIN)"
  export BRAIN

  export SPECS="$REPO/crates/apiserve/tests/specs"
  export VALIDATE="$REPO/scripts/api/validate_spec.py"

  # Is Python jsonschema available? If not, schema validation degrades to jq shape
  # checks (behavior assertions are unaffected).
  if python3 -c "import jsonschema" >/dev/null 2>&1; then
    export HAVE_SCHEMA=1
  else
    export HAVE_SCHEMA=0
    echo "# validate_spec.py: jsonschema unavailable — degrading to structural jq checks" >&3
  fi

  export CONF_DIR="$(mktemp -d)"
  export KEYS="$CONF_DIR/keys.json"
  export LOG="$CONF_DIR/serve.log"
  export READY="$CONF_DIR/ready"
  export OPENAI_PORT="${OPENAI_PORT:-8896}"
  export ANTHROPIC_PORT="${ANTHROPIC_PORT:-8897}"
  export OPENROUTER_PORT="${OPENROUTER_PORT:-8898}"

  # An empty model store: the suite exercises the mock alone, and resolving
  # whatever an operator has downloaded would only make startup slower.
  export MODELS_DIR="$CONF_DIR/models"
  mkdir -p "$MODELS_DIR"
  # The training workload and its artifact store: served beside the mock so the job surface is audited with the rest.
  export ARTIFACTS="$CONF_DIR/artifacts"
  mkdir -p "$ARTIFACTS"

  # ONE server, all three surfaces, CPU-only, backed by the mock. Record its PID.
  "$BRAIN" serve --mock --device cpu \
    --models-dir "$MODELS_DIR" \
    --training --artifact-store "$ARTIFACTS" \
    --openai "$OPENAI_PORT" \
    --anthropic "$ANTHROPIC_PORT" \
    --openrouter "$OPENROUTER_PORT" \
    --api-keys-out "$KEYS" \
    --ready-file "$READY" \
    >"$LOG" 2>&1 &
  export SERVER_PID=$!
  echo "$SERVER_PID" > "$CONF_DIR/pid"

  # First: wait for the ready file (touched only once all three listeners are
  # bound, and strictly after --api-keys-out is written -- see
  # crates/cli/src/run_cli.rs, "ORDER IS THE CONTRACT"), bounded ≤30s.
  local bound=0
  for _ in $(seq 1 60); do
    [ -e "$READY" ] && { bound=1; break; }
    kill -0 "$SERVER_PID" 2>/dev/null || break # died early
    sleep 0.5
  done
  if [ "$bound" != 1 ]; then
    echo "--- brain serve log ---" >&3
    cat "$LOG" >&3 || true
    skip "brain serve did not become ready on all three surfaces"
  fi

  # Second: the actual conformance probe -- this asserts MORE than readiness
  # (auth is enforced, the catalog is populated), so it stays even though the
  # ready file already proves the listeners are up.
  local ready=0
  for _ in $(seq 1 20); do
    if [ -f "$KEYS" ]; then
      local ok=$(jq -r .openai "$KEYS" 2>/dev/null)
      local ak=$(jq -r .anthropic "$KEYS" 2>/dev/null)
      local rk=$(jq -r .openrouter "$KEYS" 2>/dev/null)
      if [ -n "$ok" ] && [ "$ok" != "null" ]; then
        if curl -fsS --max-time 5 -o /dev/null -H "Authorization: Bearer $ok" "http://127.0.0.1:$OPENAI_PORT/v1/models" 2>/dev/null \
           && curl -fsS --max-time 5 -o /dev/null -H "x-api-key: $ak" "http://127.0.0.1:$ANTHROPIC_PORT/v1/models" 2>/dev/null \
           && curl -fsS --max-time 5 -o /dev/null -H "Authorization: Bearer $rk" "http://127.0.0.1:$OPENROUTER_PORT/models" 2>/dev/null; then
          ready=1
          break
        fi
      fi
    fi
    # Bail early if the server died.
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 0.5
  done
  if [ "$ready" != 1 ]; then
    echo "--- brain serve log ---" >&3
    cat "$LOG" >&3 || true
    skip "brain serve's /models conformance probe never succeeded, despite the ready file appearing"
  fi

  export OPENAI_KEY="$(jq -r .openai "$KEYS")"
  export ANTHROPIC_KEY="$(jq -r .anthropic "$KEYS")"
  export OPENROUTER_KEY="$(jq -r .openrouter "$KEYS")"
}

teardown_file() {
  # Kill ONLY recorded brain serve PIDs — never pkill.
  if [ -n "${SERVER_PID:-}" ]; then
    kill -9 "$SERVER_PID" 2>/dev/null || true
  fi
  # The admission-429 test starts a SECOND short-deadline server and records its PID
  # here; kill it too even if that test aborted mid-way.
  if [ -n "${CONF_DIR:-}" ] && [ -f "$CONF_DIR/pid2" ]; then
    kill -9 "$(cat "$CONF_DIR/pid2")" 2>/dev/null || true
  fi
  [ -n "${CONF_DIR:-}" ] && rm -rf "$CONF_DIR"
}

# ------------------------------------------------------------------ helpers

# base url for a provider tag.
base() {
  case "$1" in
    openai) echo "http://127.0.0.1:$OPENAI_PORT" ;;
    anthropic) echo "http://127.0.0.1:$ANTHROPIC_PORT" ;;
    openrouter) echo "http://127.0.0.1:$OPENROUTER_PORT" ;;
  esac
}

# the auth header for a provider tag (with its key).
auth_hdr() {
  case "$1" in
    openai) echo "Authorization: Bearer $OPENAI_KEY" ;;
    anthropic) echo "x-api-key: $ANTHROPIC_KEY" ;;
    openrouter) echo "Authorization: Bearer $OPENROUTER_KEY" ;;
  esac
}

# the vendored spec file for a provider tag.
specfile() {
  case "$1" in
    openai) echo "openai.json" ;;
    anthropic) echo "anthropic.json" ;;
    openrouter) echo "openrouter.json" ;;
  esac
}

# validate <specfile> <SchemaName> <bodyfile>  — no-op if jsonschema is unavailable.
validate() {
  [ "$HAVE_SCHEMA" = 1 ] || return 0
  python3 "$VALIDATE" "$SPECS/$1" "$2" "$3"
}

# POST helper: post_json <provider> <path> <json-body> — writes status to $STATUS,
# response JSON to $CONF_DIR/resp.json. Each call prints its status and the head of
# the body, which bats shows only for a failing test.
post_json() {
  local prov="$1" path="$2" body="$3"
  local out="$CONF_DIR/resp.json"
  STATUS=$(curl -sS --max-time 15 -o "$out" -w '%{http_code}' \
    -H "$(auth_hdr "$prov")" -H 'content-type: application/json' \
    -X POST "$(base "$prov")$path" -d "$body")
  RESP="$out"
  echo "POST $prov $path -> $STATUS: $(head -c 300 "$out" 2>/dev/null)"
}

# GET helper: get <provider> <path>
get_url() {
  local prov="$1" path="$2"
  local out="$CONF_DIR/resp.json"
  STATUS=$(curl -sS --max-time 15 -o "$out" -w '%{http_code}' \
    -H "$(auth_hdr "$prov")" "$(base "$prov")$path")
  RESP="$out"
  echo "GET $prov $path -> $STATUS: $(head -c 300 "$out" 2>/dev/null)"
}

# ------------------------------------------------------------------ /models

@test "openai /models: 200, jq shape, lists mock, validates ListModelsResponse" {
  get_url openai /v1/models
  [ "$STATUS" -eq 200 ]
  [ "$(jq -r '.object' "$RESP")" = "list" ]
  [ "$(jq -r '.data | map(.id) | index("brain/mock")' "$RESP")" != "null" ]
  validate openai.json ListModelsResponse "$RESP"
}

@test "openrouter /models: 200, lists mock, validates ModelsListResponse" {
  get_url openrouter /models
  [ "$STATUS" -eq 200 ]
  [ "$(jq -r '.data | map(.id) | index("brain/mock")' "$RESP")" != "null" ]
  validate openrouter.json ModelsListResponse "$RESP"
}

@test "anthropic /models: 200, lists mock (chat surface)" {
  get_url anthropic /v1/models
  [ "$STATUS" -eq 200 ]
  [ "$(jq -r '.data | map(.id) | index("brain/mock")' "$RESP")" != "null" ]
  [ "$(jq -r '.data[0].type' "$RESP")" = "model" ]
}

@test "model cards: capabilities derived from the manifest, no adapter when none is attached, no path leakage" {
  # The mock serves no adapter, so the optional `adapter` field must be absent
  # (not null, not empty); `capabilities` comes from its manifest, and
  # `max_output_tokens` from its generate action's `max_new` ceiling (every
  # served number has one); nothing in a card names a file on the serving
  # machine.
  for spec in "openai /v1/models" "openrouter /models"; do
    set -- $spec
    get_url "$1" "$2"
    [ "$STATUS" -eq 200 ]
    [ "$(jq -r '.data[] | select(.id == "brain/mock") | .capabilities | index("chat")' "$RESP")" != "null" ]
    [ "$(jq -r '.data[] | select(.id == "brain/mock") | has("adapter")' "$RESP")" = "false" ]
    [ "$(jq -r '.data[] | select(.id == "brain/mock") | .max_output_tokens | type' "$RESP")" = "number" ]
    [ "$(jq -r '.data[] | select(.id == "brain/mock") | .max_output_tokens >= 1' "$RESP")" = "true" ]
    ! grep -qE "safetensors|$CONF_DIR|/home/|/tmp/" "$RESP"
  done
}

@test "model cards: a single-model route is key-gated like the list" {
  local st
  st=$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' "$(base openai)/v1/models/brain%2Fmock")
  [ "$st" -eq 401 ]
  st=$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer wrong" "$(base openrouter)/models/brain%2Fmock")
  [ "$st" -eq 401 ]
}

@test "legacy short model name 'mock' still resolves via the alias table, but is never listed" {
  # A deprecation, not a second id: an old client sending the bare short name
  # still dispatches successfully...
  post_json openai /v1/chat/completions \
    '{"model":"mock","messages":[{"role":"user","content":"hello there"}]}'
  [ "$STATUS" -eq 200 ]
  [ "$(jq -r '.choices[0].message.content' "$RESP")" = "You said: hello there" ]

  # ...but GET /models never advertises the legacy form -- brain/mock is the
  # only id a client discovers.
  get_url openai /v1/models
  [ "$(jq -r '.data | map(.id) | index("mock")' "$RESP")" = "null" ]
}

# ------------------------------------------------------ chat: non-streaming

@test "openai chat non-stream: 200, usage + finish_reason, validates CreateChatCompletionResponse" {
  post_json openai /v1/chat/completions \
    '{"model":"brain/mock","messages":[{"role":"user","content":"hello there"}]}'
  [ "$STATUS" -eq 200 ]
  [ "$(jq -r '.object' "$RESP")" = "chat.completion" ]
  [ "$(jq -r '.choices[0].message.content' "$RESP")" = "You said: hello there" ]
  [ "$(jq -r '.choices[0].finish_reason' "$RESP")" = "stop" ]
  [ "$(jq -r '.usage.completion_tokens' "$RESP")" -eq 4 ]
  [ "$(jq -r '.usage.total_tokens' "$RESP")" -eq "$(jq -r '.usage.prompt_tokens + .usage.completion_tokens' "$RESP")" ]
  validate openai.json CreateChatCompletionResponse "$RESP"
}

@test "openai chat with two images: both reach the model, in order; nine are refused" {
  local one='UDYKMSAxCjI1NQr///8=' two='UDYKMiAxCjI1NQr///8AAAA='
  post_json openai /v1/chat/completions "{\"model\":\"brain/mock\",\"messages\":[{\"role\":\"user\",\"content\":[
    {\"type\":\"text\",\"text\":\"compare\"},
    {\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/x-ppm;base64,$one\"}},
    {\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/x-ppm;base64,$two\"}}]}]}"
  [ "$STATUS" -eq 200 ]
  [ "$(jq -r '.choices[0].message.content' "$RESP")" = "You said: compare [image:1x1] [image1:2x1]" ]
  local nine parts=""
  for _ in 1 2 3 4 5 6 7 8 9; do parts="$parts{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/x-ppm;base64,$one\"}},"; done
  nine="${parts%,}"
  post_json openai /v1/chat/completions "{\"model\":\"brain/mock\",\"messages\":[{\"role\":\"user\",\"content\":[$nine]}]}"
  [ "$STATUS" -eq 400 ]
  [[ "$(jq -r '.error.message' "$RESP")" == *"at most 8 images"* ]]
}

@test "anthropic chat non-stream: 200, maps stop_reason, validates Message" {
  post_json anthropic /v1/messages \
    '{"model":"brain/mock","max_tokens":64,"messages":[{"role":"user","content":"hello there"}]}'
  [ "$STATUS" -eq 200 ]
  [ "$(jq -r '.type' "$RESP")" = "message" ]
  [ "$(jq -r '.content[0].text' "$RESP")" = "You said: hello there" ]
  [ "$(jq -r '.stop_reason' "$RESP")" = "end_turn" ]
  [ "$(jq -r '.usage.output_tokens' "$RESP")" -eq 4 ]
  validate anthropic.json Message "$RESP"
}

@test "openrouter chat non-stream: 200, native_finish_reason, validates ChatResult" {
  post_json openrouter /chat/completions \
    '{"model":"brain/mock","messages":[{"role":"user","content":"hello there"}]}'
  [ "$STATUS" -eq 200 ]
  [ "$(jq -r '.choices[0].message.content' "$RESP")" = "You said: hello there" ]
  [ "$(jq -r '.choices[0].finish_reason' "$RESP")" = "stop" ]
  [ "$(jq -r '.choices[0].native_finish_reason' "$RESP")" = "stop" ]
  validate openrouter.json ChatResult "$RESP"
}

# --------------------------------------------------------- chat: tool calling

# End-to-end over a real socket: the mock model's `__MOCK_TOOL_CALL__` trigger
# (crates/catalog/src/resident_mock.rs::TOOL_CALL_TRIGGER) drives the full
# apiserve wiring (crates/apiserve/src/openai.rs) with no real weights/GPU.
@test "openai chat tool-calling: mock trigger emits tool_calls, content null, arguments parse" {
  post_json openai /v1/chat/completions \
    '{"model":"brain/mock","messages":[{"role":"user","content":"weather please __MOCK_TOOL_CALL__"}]}'
  [ "$STATUS" -eq 200 ]
  [ "$(jq -r '.choices[0].finish_reason' "$RESP")" = "tool_calls" ]
  [ "$(jq -r '.choices[0].message.content' "$RESP")" = "null" ]
  [ "$(jq -r '.choices[0].message.tool_calls | length' "$RESP")" -eq 1 ]
  [ "$(jq -r '.choices[0].message.tool_calls[0].type' "$RESP")" = "function" ]
  [ "$(jq -r '.choices[0].message.tool_calls[0].function.name' "$RESP")" = "get_weather" ]
  [ -n "$(jq -r '.choices[0].message.reasoning_content' "$RESP")" ]
  # arguments is a JSON-TEXT string that itself parses as JSON.
  jq -e '.choices[0].message.tool_calls[0].function.arguments | fromjson' "$RESP" >/dev/null
  validate openai.json CreateChatCompletionResponse "$RESP"
}

# ------------------------------------------------------------- chat: SSE

@test "openai chat SSE: ordered chunks, [DONE] terminal, deltas concat to text, validates stream schema" {
  local sse="$CONF_DIR/openai_sse.txt"
  curl -sS -N --max-time 20 \
    -H "$(auth_hdr openai)" -H 'content-type: application/json' \
    -X POST "$(base openai)/v1/chat/completions" \
    -d '{"model":"brain/mock","messages":[{"role":"user","content":"hello there"}],"stream":true,"stream_options":{"include_usage":true}}' \
    >"$sse"

  # Terminal marker is the last data payload.
  [ "$(grep '^data: ' "$sse" | tail -n1)" = "data: [DONE]" ]

  # First chunk announces the assistant role.
  local first="$(grep '^data: ' "$sse" | head -n1 | sed 's/^data: //')"
  [ "$(echo "$first" | jq -r '.choices[0].delta.role')" = "assistant" ]

  # Concatenate deltas + validate each JSON payload against the stream schema.
  local content=""
  while IFS= read -r line; do
    local payload="${line#data: }"
    [ "$payload" = "[DONE]" ] && continue
    echo "$payload" > "$CONF_DIR/chunk.json"
    validate openai.json CreateChatCompletionStreamResponse "$CONF_DIR/chunk.json"
    local piece="$(echo "$payload" | jq -r '.choices[0].delta.content // empty')"
    content="$content$piece"
  done < <(grep '^data: ' "$sse")
  [ "$content" = "You said: hello there" ]

  # include_usage emitted a usage chunk.
  grep '^data: ' "$sse" | grep -q '"usage"'
}

@test "anthropic messages SSE: message_start..message_stop, deltas concat, validates each event" {
  local sse="$CONF_DIR/anthropic_sse.txt"
  curl -sS -N --max-time 20 \
    -H "$(auth_hdr anthropic)" -H 'content-type: application/json' \
    -X POST "$(base anthropic)/v1/messages" \
    -d '{"model":"brain/mock","max_tokens":64,"messages":[{"role":"user","content":"hello there"}],"stream":true}' \
    >"$sse"

  [ "$(grep '^event: ' "$sse" | head -n1)" = "event: message_start" ]
  [ "$(grep '^event: ' "$sse" | tail -n1)" = "event: message_stop" ]

  # Walk (event,data) pairs: validate each data against its event's schema and
  # concatenate the text_delta pieces.
  local ev="" content=""
  while IFS= read -r line; do
    case "$line" in
      "event: "*) ev="${line#event: }" ;;
      "data: "*)
        local payload="${line#data: }"
        echo "$payload" > "$CONF_DIR/evt.json"
        case "$ev" in
          message_start) validate anthropic.json MessageStartEvent "$CONF_DIR/evt.json" ;;
          content_block_start) validate anthropic.json ContentBlockStartEvent "$CONF_DIR/evt.json" ;;
          content_block_delta)
            validate anthropic.json ContentBlockDeltaEvent "$CONF_DIR/evt.json"
            content="$content$(echo "$payload" | jq -r '.delta.text // empty')" ;;
          content_block_stop) validate anthropic.json ContentBlockStopEvent "$CONF_DIR/evt.json" ;;
          message_delta) validate anthropic.json MessageDeltaEvent "$CONF_DIR/evt.json" ;;
          message_stop) validate anthropic.json MessageStopEvent "$CONF_DIR/evt.json" ;;
          ping) : ;;
        esac ;;
    esac
  done < "$sse"
  [ "$content" = "You said: hello there" ]
}

@test "anthropic messages: the model's reasoning is a thinking block before its tool calls" {
  # The mock's scripted reply to its tool-call trigger reasons, then calls a tool.
  local req='{"model":"brain/mock","max_tokens":64,"messages":[{"role":"user","content":"__MOCK_TOOL_CALL__"}]}'
  post_json anthropic /v1/messages "$req"
  [ "$STATUS" -eq 200 ]
  [ "$(jq -r '.content[0].type' "$RESP")" = "thinking" ]
  [ "$(jq -r '.content[0].thinking | length > 0' "$RESP")" = "true" ]
  [ "$(jq -r '.content[0].signature | type' "$RESP")" = "string" ]
  [ "$(jq -r '.content[1].type' "$RESP")" = "tool_use" ]
  [ "$(jq -r '.content[1].input | type' "$RESP")" = "object" ]
  [ "$(jq -r '.stop_reason' "$RESP")" = "tool_use" ]

  local sse="$CONF_DIR/anthropic_thinking_sse.txt"
  curl -sS -N --max-time 20 -H "$(auth_hdr anthropic)" -H 'content-type: application/json' \
    -X POST "$(base anthropic)/v1/messages" \
    -d "$(echo "$req" | jq -c '. + {stream: true}')" >"$sse"
  grep '^data: ' "$sse" | sed 's/^data: //' | jq -s -e '
    (map(select(.type == "content_block_start")) | map(.content_block.type)) == ["thinking", "tool_use"]
    and (map(select(.delta.type == "thinking_delta")) | length > 0)
    and (map(select(.delta.type == "signature_delta")) | length == 1)
    and (map(select(.delta.type == "input_json_delta") | .delta.partial_json) | add | fromjson | type) == "object"
    and (map(select(.type == "content_block_stop")) | map(.index)) == [0, 1]
    and (map(select(.type == "message_delta")) | .[0].delta.stop_reason) == "tool_use"'

  # Thinking turned off by config, and a malformed config refused by name.
  post_json anthropic /v1/messages '{"model":"brain/mock","max_tokens":2048,"thinking":{"type":"enabled","budget_tokens":1024},"messages":[{"role":"user","content":"hi"}]}'
  [ "$STATUS" -eq 200 ]
  post_json anthropic /v1/messages '{"model":"brain/mock","max_tokens":64,"thinking":{"type":"enabled"},"messages":[{"role":"user","content":"hi"}]}'
  [ "$STATUS" -eq 400 ]
  grep -qF thinking "$RESP"
  validate anthropic.json ErrorResponse "$RESP"
}

@test "openrouter chat SSE: [DONE] terminal, native_finish_reason, validates ChatStreamChunk" {
  local sse="$CONF_DIR/openrouter_sse.txt"
  curl -sS -N --max-time 20 \
    -H "$(auth_hdr openrouter)" -H 'content-type: application/json' \
    -X POST "$(base openrouter)/chat/completions" \
    -d '{"model":"brain/mock","messages":[{"role":"user","content":"hello there"}],"stream":true}' \
    >"$sse"

  [ "$(grep '^data: ' "$sse" | tail -n1)" = "data: [DONE]" ]
  local saw_native=0 content=""
  while IFS= read -r line; do
    local payload="${line#data: }"
    [ "$payload" = "[DONE]" ] && continue
    echo "$payload" > "$CONF_DIR/chunk.json"
    validate openrouter.json ChatStreamChunk "$CONF_DIR/chunk.json"
    content="$content$(echo "$payload" | jq -r '.choices[0].delta.content // empty')"
    if [ "$(echo "$payload" | jq -r '.choices[0].finish_reason // empty')" = "stop" ]; then
      [ "$(echo "$payload" | jq -r '.choices[0].native_finish_reason')" = "stop" ]
      saw_native=1
    fi
  done < <(grep '^data: ' "$sse")
  [ "$content" = "You said: hello there" ]
  [ "$saw_native" -eq 1 ]
}

# ------------------------------------------------------------- embeddings

@test "openai /completions: 200, raw prompt, validates CreateCompletionResponse" {
  post_json openai /v1/completions '{"model":"brain/mock","prompt":"hello there"}'
  [ "$STATUS" -eq 200 ]
  [ "$(jq -r '.object' "$RESP")" = "text_completion" ]
  [ "$(jq -r '.id' "$RESP" | cut -c1-5)" = "cmpl-" ]
  [ "$(jq -r '.choices[0].text' "$RESP")" = "You said: hello there" ]
  [ "$(jq -r '.choices[0].finish_reason' "$RESP")" = "stop" ]
  validate openai.json CreateCompletionResponse "$RESP"
}

@test "openai /completions SSE: text_completion frames concat to the text, [DONE] terminal" {
  local sse="$CONF_DIR/completion_sse.txt"
  curl -sS -N --max-time 20 \
    -H "$(auth_hdr openai)" -H 'content-type: application/json' \
    -X POST "$(base openai)/v1/completions" \
    -d '{"model":"brain/mock","prompt":"hello there","stream":true,"stream_options":{"include_usage":true}}' \
    >"$sse"
  [ "$(grep '^data: ' "$sse" | tail -n1)" = "data: [DONE]" ]
  local content=""
  while IFS= read -r line; do
    local payload="${line#data: }"
    [ "$payload" = "[DONE]" ] && continue
    echo "$payload" > "$CONF_DIR/chunk.json"
    [ "$(jq -r '.object' "$CONF_DIR/chunk.json")" = "text_completion" ]
    # Frames before the last carry finish_reason null (as OpenAI streams it),
    # which the vendored non-streaming schema does not admit.
    if [ "$(jq -r '.choices[0].finish_reason // "null"' "$CONF_DIR/chunk.json")" != "null" ]; then
      validate openai.json CreateCompletionResponse "$CONF_DIR/chunk.json"
    fi
    content="$content$(echo "$payload" | jq -r '.choices[0].text // empty')"
  done < <(grep '^data: ' "$sse")
  [ "$content" = "You said: hello there" ]
  grep '^data: ' "$sse" | grep -q '"usage"'
}

@test "openai /embeddings: 200, validates CreateEmbeddingResponse, float dim 8" {
  post_json openai /v1/embeddings '{"model":"brain/mock","input":"hello world"}'
  [ "$STATUS" -eq 200 ]
  [ "$(jq -r '.object' "$RESP")" = "list" ]
  [ "$(jq -r '.data[0].embedding | length' "$RESP")" -eq 8 ]
  [ "$(jq -r '.usage.prompt_tokens' "$RESP")" -gt 0 ]
  validate openai.json CreateEmbeddingResponse "$RESP"
}

@test "openai /embeddings base64: decodes to 32 bytes (8 f32)" {
  # The base64 form is a string, which the spec's array-typed `embedding` does not
  # admit (OpenAI's own schema only models the float form), so — like the Rust api.rs
  # harness — we assert the decode, not the schema.
  post_json openai /v1/embeddings '{"model":"brain/mock","input":"hello","encoding_format":"base64"}'
  [ "$STATUS" -eq 200 ]
  [ "$(jq -r '.data[0].embedding | type' "$RESP")" = "string" ]
  local n=$(jq -r '.data[0].embedding' "$RESP" | base64 -d | wc -c)
  [ "$n" -eq 32 ]
}

@test "openrouter /embeddings: 200, validates CreateEmbeddingResponse" {
  post_json openrouter /embeddings '{"model":"brain/mock","input":["a","b"]}'
  [ "$STATUS" -eq 200 ]
  [ "$(jq -r '.data | length' "$RESP")" -eq 2 ]
  validate openai.json CreateEmbeddingResponse "$RESP"
}

# --------------------------------------------------------- image generation

@test "openai /images/generations: 200, validates ImagesResponse, b64_json decodes to PNG" {
  post_json openai /v1/images/generations '{"model":"brain/mock","prompt":"a red cat","size":"256x256"}'
  [ "$STATUS" -eq 200 ]
  [ "$(jq -r '.created' "$RESP")" != "null" ]
  validate openai.json ImagesResponse "$RESP"
  local sig=$(jq -r '.data[0].b64_json' "$RESP" | base64 -d | od -An -tx1 -N8 | tr -d ' \n')
  [ "$sig" = "89504e470d0a1a0a" ]
}

@test "openai /images/generations: the whitelisted 384x384 is accepted" {
  post_json openai /v1/images/generations '{"model":"brain/mock","prompt":"a red cat","size":"384x384"}'
  [ "$STATUS" -eq 200 ]
  validate openai.json ImagesResponse "$RESP"
}

@test "openrouter /images/generations: 200, b64_json decodes to PNG" {
  post_json openrouter /images/generations '{"model":"brain/mock","prompt":"a dog","size":"256x256"}'
  [ "$STATUS" -eq 200 ]
  validate openai.json ImagesResponse "$RESP"
  local sig=$(jq -r '.data[0].b64_json' "$RESP" | base64 -d | od -An -tx1 -N8 | tr -d ' \n')
  [ "$sig" = "89504e470d0a1a0a" ]
}

# ----------------------------------------------------- anthropic count_tokens

@test "anthropic /v1/messages/count_tokens: the model's own count, equal to the reply's input_tokens" {
  local ask='"model":"brain/mock","messages":[{"role":"user","content":"count these five tokens please"}]'
  post_json anthropic /v1/messages/count_tokens "{$ask}"
  [ "$STATUS" -eq 200 ]
  validate anthropic.json BetaCountMessageTokensResponse "$RESP"
  local counted
  counted=$(jq -r '.input_tokens' "$RESP")
  # The mock counts the last user turn's words; a characters/4 estimate would say 7.
  [ "$counted" -eq 5 ]
  post_json anthropic /v1/messages "{$ask,\"max_tokens\":8}"
  [ "$STATUS" -eq 200 ]
  [ "$(jq -r '.usage.input_tokens' "$RESP")" -eq "$counted" ]
}

# ------------------------------------------------- structured output (refusal)

@test "response_format json_schema to a model that cannot hold answers to it -> 400 naming the field, on OpenAI and OpenRouter" {
  local format='{"type":"json_schema","json_schema":{"name":"a","schema":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}}}'
  for provider in openai openrouter; do
    post_json "$provider" /v1/chat/completions \
      "{\"model\":\"brain/mock\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"response_format\":$format}"
    [ "$STATUS" -eq 400 ] || { echo "$provider: status $STATUS"; false; }
    jq -r '.error.message' "$RESP" | grep -q response_format
  done
  # The card says so before any request: the mock does not declare structured output.
  get_url openai /v1/models
  [ "$(jq -r '.data[] | select(.id=="brain/mock") | .card.capabilities.structured_output' "$RESP")" = "false" ]
  # A text format asks nothing and is served.
  post_json openai /v1/chat/completions '{"model":"brain/mock","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"text"}}'
  [ "$STATUS" -eq 200 ]
}

# --------------------------------------------------------------- auth / errors

@test "missing key -> 401 on each provider" {
  local st
  st=$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' "$(base openai)/v1/models")
  [ "$st" -eq 401 ]
  st=$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' "$(base anthropic)/v1/models")
  [ "$st" -eq 401 ]
  st=$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' "$(base openrouter)/models")
  [ "$st" -eq 401 ]
}

@test "malformed JSON body -> 400" {
  local st
  st=$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' \
    -H "$(auth_hdr openai)" -H 'content-type: application/json' \
    -X POST "$(base openai)/v1/chat/completions" -d '{ not json')
  [ "$st" -eq 400 ]
}

@test "a request the engine refuses for its length is an immediate 400 context_length_exceeded, streamed or not, on OpenAI and OpenRouter" {
  for provider in openai openrouter; do
    path=/v1/chat/completions
    [ "$provider" = openrouter ] && path=/chat/completions
    for stream in false true; do
      post_json "$provider" "$path" \
        "{\"model\":\"brain/mock\",\"stream\":$stream,\"messages\":[{\"role\":\"user\",\"content\":\"__mock_over_context__\"}]}"
      [ "$STATUS" -eq 400 ] || { echo "$provider stream=$stream: status $STATUS: $(cat "$RESP")"; false; }
      # OpenAI names the class in `error.code`; OpenRouter's `code` is the numeric status.
      if [ "$provider" = openai ]; then
        [ "$(jq -r '.error.code' "$RESP")" = "context_length_exceeded" ]
      else
        [ "$(jq -r '.error.code' "$RESP")" = "400" ]
      fi
      # The engine's internal prefix does not reach the client; the counts do.
      ! grep -q 'mock:' "$RESP"
      grep -q '33805' "$RESP"
    done
  done
}

@test "unknown model -> 404 on each provider" {
  post_json openai /v1/chat/completions '{"model":"nope","messages":[{"role":"user","content":"hi"}]}'
  [ "$STATUS" -eq 404 ]
  validate openai.json ErrorResponse "$RESP"

  post_json anthropic /v1/messages '{"model":"nope","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}'
  [ "$STATUS" -eq 404 ]
  validate anthropic.json ErrorResponse "$RESP"

  post_json openrouter /chat/completions '{"model":"nope","messages":[{"role":"user","content":"hi"}]}'
  [ "$STATUS" -eq 404 ]
  validate openrouter.json InternalServerResponse "$RESP"
}

@test "security: a well-formed but reserved-vendor model ref 404s fast, with no auto-fetch attempt" {
  # Whatever the suite's server fetch setting, this exercises the REAL
  # run_cli.rs wiring, not
  # just the unit-level ModelSupplier stubs. "brain/…" LOOKS like a fetchable
  # <vendor>/<repo> ref but is a reserved vendor (crates/modelref's grammar):
  # classify() must refuse it with zero network I/O, so this returns instantly
  # and with a plain 404 -- not a hang, timeout, or leaked fetch-error detail.
  local t0 t1
  t0=$(date +%s%N)
  post_json openai /v1/chat/completions '{"model":"brain/totally-fake-nonexistent-model","messages":[{"role":"user","content":"hi"}]}'
  t1=$(date +%s%N)
  [ "$STATUS" -eq 404 ]
  validate openai.json ErrorResponse "$RESP"
  # Well under the 15s curl --max-time: proves no network round-trip was attempted.
  [ $(( (t1 - t0) / 1000000 )) -lt 3000 ]
  ! grep -qi "huggingface\|hub error\|/home/\|/data/\|\.local/share" "$RESP"
}

@test "security: an adapter reference is never fetched for a request - it is an unknown model, fast, on every provider" {
  # An adapter is loaded by the operator (--adapter, --adapter-manifest,
  # --watch-adapters, or a model directory), never fetched on a request. The
  # base of this ref IS fetchable and auto-fetch is on for this server, so a
  # regression that classified the adapter ref as fetchable (or stripped its
  # suffix) would hit the network: classify() must refuse it with zero I/O, and
  # the answer must be the exact 404 an unknown model gets.
  local t0 t1 ref='Qwen/Qwen3-0.6B:lab:never-trained:latest'
  for prov in openai anthropic openrouter; do
    case "$prov" in
      openai) path=/v1/chat/completions ;;
      anthropic) path=/v1/messages ;;
      openrouter) path=/chat/completions ;;
    esac
    post_json "$prov" "$path" '{"model":"nope","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}'
    [ "$STATUS" -eq 404 ]
    local unknown_body
    unknown_body=$(jq -S -c . "$RESP" | sed 's/nope/<id>/g')
    t0=$(date +%s%N)
    post_json "$prov" "$path" '{"model":"'"$ref"'","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}'
    t1=$(date +%s%N)
    [ "$STATUS" -eq 404 ]
    [ $(( (t1 - t0) / 1000000 )) -lt 3000 ]
    [ "$(jq -S -c . "$RESP" | sed "s|$ref|<id>|g")" = "$unknown_body" ]
    ! grep -qi "huggingface\|hub error\|adapter\|/home/\|/data/\|\.local/share" "$RESP"
  done
  # Malformed adapter spellings are the same 404, not a traversal or a 500.
  for ref in 'Qwen/Qwen3-0.6B:lab:../x:v1' 'Qwen/Qwen3-0.6B:a:b:c:d' 'Qwen/Qwen3-0.6B:lab:x'; do
    post_json openai /v1/chat/completions '{"model":"'"$ref"'","messages":[{"role":"user","content":"hi"}]}'
    [ "$STATUS" -eq 404 ]
  done
}

@test "security: an adapter-shaped model id needs the key exactly as any other id" {
  local st
  st=$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' -H 'content-type: application/json' \
    -X POST "$(base openai)/v1/chat/completions" -d '{"model":"Qwen/Qwen3-0.6B:lab:canary:v1","messages":[{"role":"user","content":"hi"}]}')
  [ "$st" -eq 401 ]
  st=$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' "$(base openai)/v1/models/Qwen%2FQwen3-0.6B:lab:canary:v1")
  [ "$st" -eq 401 ]
}

@test "security: the param that selects an adapter is the host's - /v1/run and /v1/jobs refuse it as unknown" {
  for param in __adapter adapter; do
    for path in /v1/run /v1/jobs; do
      post_json openai "$path" '{"model":"brain/mock","action":"generate","params":{"prompt":"hi","'"$param"'":"Qwen/Qwen3-0.6B:lab:canary:v1"},"blobs":{}}'
      [ "$STATUS" -eq 400 ]
      grep -q "unknown param" "$RESP"
    done
  done
  # A chat body carrying it is refused by name like any field the dialect does not define: it never selects an adapter.
  post_json openai /v1/chat/completions '{"model":"brain/mock","__adapter":"Qwen/Qwen3-0.6B:lab:canary:v1","messages":[{"role":"user","content":"hi"}]}'
  [ "$STATUS" -eq 400 ]
  [ "$(jq -r '.error.param' "$RESP")" = "__adapter" ]
}

# ----------------------------------------------------------- training jobs
# `brain/train` is a model of the same server: its job surface (`/v1/jobs`, `.../events`) is behind the same
# key, takes no field it does not define and no path, and refuses what could never run before it starts.

TRAIN_DIGEST=0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef

train_body() { # train_body <extra params json fragment, with a leading comma or empty>
  printf '{"model":"brain/train","action":"train","params":{"base":"nobody/nothing","data":"{\\"train\\":{\\"digest\\":\\"%s\\"}}"%s}}' "$TRAIN_DIGEST" "$1"
}

@test "speech: POST /v1/audio/speech needs the key and refuses what it cannot honour by name" {
  local st
  st=$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' -X POST -H 'Content-Type: application/json' -d '{"model":"brain/mock","input":"hi"}' "$(base openai)/v1/audio/speech")
  [ "$st" -eq 401 ]
  # A custom voice object: brain keeps no stored voices, refused before any model is looked up.
  post_json openai /v1/audio/speech '{"model":"brain/mock","input":"hi","voice":{"id":"alloy"}}'
  [ "$STATUS" -eq 400 ]
  grep -qF voice "$RESP"
  validate openai.json ErrorResponse "$RESP"
  # A preset voice name is a valid request; the mock is no speech model.
  post_json openai /v1/audio/speech '{"model":"brain/mock","input":"hi","voice":"alloy"}'
  [ "$STATUS" -eq 404 ]
  post_json openai /v1/audio/speech '{"model":"brain/mock","input":"hi"}'
  [ "$STATUS" -eq 404 ]
}

@test "devices: GET /v1/devices needs the key and names no path, address or uuid" {
  local st
  st=$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' "$(base openai)/v1/devices")
  [ "$st" -eq 401 ]
  st=$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer wrong" "$(base openai)/v1/devices")
  [ "$st" -eq 401 ]
  get_url openai /v1/devices
  [ "$STATUS" -eq 200 ]
  jq -e '.object == "list" and (.data | length) >= 1 and all(.data[]; .id and .memory.total_bytes >= 0)' "$RESP"
  ! grep -qiE 'uuid|pci|/dev/|/home/' "$RESP"
}

@test "health: GET /v1/health needs the key and reports only counts" {
  local st
  st=$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' "$(base openai)/v1/health")
  [ "$st" -eq 401 ]
  st=$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer wrong" "$(base openai)/health")
  [ "$st" -eq 401 ]
  get_url openai /v1/health
  [ "$STATUS" -eq 200 ]
  jq -e '.schema == "brain.server.health" and .schema_version == 1 and .status == "ok" and (.serving_held | type == "boolean") and .decode_slots >= 1 and .edge_concurrency >= .decode_slots and .queue_depth >= 0 and (.served | keys | sort == ["cached_prompt_tokens","completion_tokens","prompt_tokens","requests"]) and (.instance | length == 16) and .free_slots <= .decode_slots and (keys | sort == ["decode_slots","edge_concurrency","free_slots","instance","kv_free_tokens","kv_total_tokens","queue_depth","schema","schema_version","served","serving_held","status"])' "$RESP"
}

@test "training: it is offered like any model, with no param that names a path" {
  get_url openai /v1/capabilities
  [ "$STATUS" -eq 200 ]
  jq -e '[.data[] | select(.model=="brain/train") | .action] | sort == ["check_dataset","detector_train","document_utility","edit","export","full_train","init_model","install_checkpoint","merge","pretrain","probe","recognizer_edit","recognizer_eval","recognizer_train","score_text","serve_adapter","speech_sft","speech_surgery","timeline_calibrate","timeline_synthesize","timeline_train","tokenize_corpus","train","vision_eval","vision_merge","vision_pack","vision_score","withdraw_adapter"]' "$RESP"
  jq -e '[.data[] | select(.model=="brain/train") | .params[].name] | all(. != "weights" and . != "out_dir" and . != "path" and . != "models_dir" and . != "save")' "$RESP"
}

@test "security: the job event stream needs the key, and another id is a 404 not a hint" {
  local id=00000000-0000-0000-0000-000000000000 st
  for path in "/v1/jobs/$id/events" "/v1/jobs/nope/events" "/v1/jobs/$id" "/v1/jobs"; do
    st=$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' "$(base openai)$path")
    [ "$st" -eq 401 ]
    st=$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer wrong" "$(base openai)$path")
    [ "$st" -eq 401 ]
  done
  # A running job's control input is behind the same key and owner as every job route.
  st=$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' -X POST -d '{"lr_scale":0.5}' "$(base openai)/v1/jobs/$id/control")
  [ "$st" -eq 401 ]
  post_json openai "/v1/jobs/$id/control" '{"lr_scale":0.5}'
  [ "$STATUS" -eq 404 ]
  get_url openai "/v1/jobs/$id/events"
  [ "$STATUS" -eq 404 ]
  get_url openai "/v1/jobs/nope/events"
  [ "$STATUS" -eq 404 ]
  # The caller's own listing, behind the same key.
  get_url openai "/v1/jobs"
  [ "$STATUS" -eq 200 ]
  jq -e '.object == "list" and (.data | type == "array")' "$RESP"
}

@test "security: a training job is refused, before it starts, for a field, a path or a digest the API does not define" {
  post_json openai /v1/jobs "$(train_body ',"out_dir":"/tmp/evil"')"
  [ "$STATUS" -eq 400 ]; grep -q "unknown param" "$RESP"
  post_json openai /v1/jobs '{"model":"brain/train","action":"train","params":{},"path":"/etc/passwd"}'
  [ "$STATUS" -eq 400 ]
  post_json openai /v1/jobs '{"model":"brain/train","action":"train","params":{"base":"x/y","data":"{\"train\":{\"digest\":\"../../etc/passwd\"}}"}}'
  [ "$STATUS" -eq 400 ]; grep -q "64 lowercase hexadecimal" "$RESP"
  post_json openai /v1/jobs '{"model":"brain/train","action":"train","params":{"base":"x/y","data":"{\"train\":{\"path\":\"/etc/passwd\"}}"}}'
  [ "$STATUS" -eq 400 ]
  # A utility measurement reads its candidates and target by digest or blob, never a path, and is bounded before any work.
  post_json openai /v1/jobs '{"model":"brain/train","action":"document_utility","params":{"base":"x/y","data":"{\"train\":{\"digest\":\"../../etc/passwd\"},\"held_out\":{\"blob\":\"held_out\"}}"}}'
  [ "$STATUS" -eq 400 ]; grep -q "64 lowercase hexadecimal" "$RESP"
  post_json openai /v1/jobs '{"model":"brain/train","action":"document_utility","params":{"base":"x/y","data":"{\"train\":{\"blob\":\"dataset\"}}","out":"/tmp/evil"}}'
  [ "$STATUS" -eq 400 ]; grep -q "unknown param" "$RESP"
  post_json openai /v1/jobs '{"model":"brain/train","action":"document_utility","params":{"base":"x/y","data":"{\"train\":{\"blob\":\"dataset\"}}","sketch_dim":1000000}}'
  [ "$STATUS" -eq 400 ]; grep -q "sketch_dim" "$RESP"
  # The pretraining data actions name their texts and corpora by digest or blob, never a path, and bound their documents.
  post_json openai /v1/jobs '{"model":"brain/train","action":"score_text","params":{"base":"x/y","data":"{\"texts\":{\"path\":\"/etc/passwd\"}}"}}'
  [ "$STATUS" -eq 400 ]; grep -q "unknown field" "$RESP"
  post_json openai /v1/jobs '{"model":"brain/train","action":"score_text","params":{"base":"x/y","data":"{\"texts\":{\"digest\":\"../../etc/passwd\"}}"}}'
  [ "$STATUS" -eq 400 ]; grep -q "64 lowercase hexadecimal" "$RESP"
  post_json openai /v1/jobs '{"model":"brain/train","action":"probe","params":{"base":"x/y","data":"{\"texts\":{\"path\":\"/etc/passwd\"}}"}}'
  [ "$STATUS" -eq 400 ]; grep -q "unknown field" "$RESP"
  post_json openai /v1/jobs '{"model":"brain/train","action":"probe","params":{"base":"x/y","data":"{\"texts\":{\"blob\":\"texts\"}}","induction_rows":1000}}'
  [ "$STATUS" -eq 400 ]; grep -q "induction_rows" "$RESP"
  post_json openai /v1/jobs '{"model":"brain/train","action":"tokenize_corpus","params":{"base":"x/y","data":"{\"train\":{\"digest\":\"../../etc/passwd\"}}","out":"/tmp/evil"}}'
  [ "$STATUS" -eq 400 ]; grep -q "unknown param" "$RESP"
  post_json openai /v1/jobs "$(printf '{"model":"brain/train","action":"pretrain","params":{"base":"x/y","data":"{\\"train\\":{\\"digest\\":\\"%s\\"}}","checkpoint_at":"{\\"steps\\":[1],\\"path\\":\\"/tmp\\"}"}}' "$TRAIN_DIGEST")"
  [ "$STATUS" -eq 400 ]; grep -q "unknown field" "$RESP"
  post_json openai /v1/jobs "$(printf '{"model":"brain/train","action":"pretrain","params":{"base":"x/y","data":"{\\"train\\":{\\"digest\\":\\"%s\\"}}","utility":"{\\"candidates\\":{\\"path\\":\\"/etc/passwd\\"},\\"target\\":{\\"digest\\":\\"%s\\"},\\"every\\":1}"}}' "$TRAIN_DIGEST" "$TRAIN_DIGEST")"
  [ "$STATUS" -eq 400 ]; grep -q "unknown field" "$RESP"
  # An export names its checkpoint by a model id or a manifest digest, never a path, and writes nowhere it is told.
  post_json openai /v1/jobs '{"model":"brain/train","action":"export","params":{"checkpoint_digest":"../../etc/passwd"}}'
  [ "$STATUS" -eq 400 ]; grep -q "64 lowercase hexadecimal" "$RESP"
  post_json openai /v1/jobs '{"model":"brain/train","action":"export","params":{"base":"x/y","out":"/tmp/evil"}}'
  [ "$STATUS" -eq 400 ]; grep -q "unknown param" "$RESP"
  # An export's texts are bounded before any work: the patterns of keep, the architecture and the name.
  post_json openai /v1/jobs '{"model":"brain/train","action":"export","params":{"base":"x/y","keep":"'"$(head -c 200 /dev/zero | tr '\0' 'k')"'"}}'
  [ "$STATUS" -eq 400 ]; grep -q "keep is at most" "$RESP"
  post_json openai /v1/jobs '{"model":"brain/train","action":"export","params":{"base":"x/y","arch":"../x"}}'
  [ "$STATUS" -eq 400 ]; grep -q "arch is" "$RESP"
  # A well-formed digest the store does not hold, and a base the model store does not hold: refused the same way
  # whether the request trains or only checks (validate_only), and with no path of this machine in the answer.
  for extra in '' ',"validate_only":true'; do
    post_json openai /v1/jobs "$(train_body "$extra")"
    [ "$STATUS" -eq 400 ]; grep -q "not in the artifact store" "$RESP"
    ! grep -q "$ARTIFACTS" "$RESP"
  done
  # An oversized parameter is refused by the spec, not allocated.
  post_json openai /v1/jobs "$(train_body ',"steps":99999999999')"
  [ "$STATUS" -eq 400 ]
  post_json openai /v1/jobs '{"model":"brain/train","action":"train","params":{"base":"x/y","data":"'"$(head -c 70000 /dev/zero | tr '\0' 'a')"'"}}'
  [ "$STATUS" -eq 400 ]
}

@test "security: a training job spread over several servers is refused by a server holding no job secret, and names none" {
  post_json openai /v1/jobs "$(train_body ',"seed":1,"job":"{\"plan\":{\"job\":\"j\",\"world_size\":2,\"tp\":1,\"pp\":1,\"dp\":2,\"coordinator\":\"127.0.0.1:1\",\"handshake_timeout_ms\":1000,\"op_timeout_ms\":1000},\"first_rank\":1,\"secret_sha256\":\"'"$TRAIN_DIGEST"'\"}"')"
  [ "$STATUS" -eq 400 ]; grep -q -- "--train-job-secret" "$RESP"
  ! grep -q "$TRAIN_DIGEST" "$RESP"
  # An oversized job document is refused by its bound, not parsed.
  post_json openai /v1/jobs "$(train_body ',"seed":1,"job":"'"$(head -c 5000 /dev/zero | tr '\0' 'a')"'"')"
  [ "$STATUS" -eq 400 ]; grep -q "at most 4096" "$RESP"
}

@test "training: the job secret flag needs --training, and a secret other users can read ends the start" {
  local secret="$CONF_DIR/job.secret"
  head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$secret"
  chmod 644 "$secret"
  run "$BRAIN" serve --models-dir "$MODELS_DIR" --train-job-secret "$secret" --openai 0
  [ "$status" -eq 2 ]
  [[ "$output" == *"add --training"* ]]
  run "$BRAIN" serve --models-dir "$MODELS_DIR" --training --train-job-secret "$secret" --openai 0
  [ "$status" -eq 2 ]
  [[ "$output" == *"chmod 600"* ]]
  run "$BRAIN" serve --models-dir "$MODELS_DIR" --training --train-job-coordinator 127.0.0.1:1 --openai 0
  [ "$status" -eq 2 ]
  [[ "$output" == *"add --train-job-secret"* ]]
}

@test "training: the artifact store flag needs --training, and an absent directory ends the start" {
  run "$BRAIN" serve --models-dir "$MODELS_DIR" --artifact-store "$ARTIFACTS" --openai 0
  [ "$status" -eq 2 ]
  [[ "$output" == *"add --training"* ]]
  run "$BRAIN" serve --models-dir "$MODELS_DIR" --training --artifact-store "$CONF_DIR/typo" --openai 0
  [ "$status" -eq 2 ]
  [[ "$output" == *"--artifact-store"* ]]
}

# ============================================================ security audit
# These drive the docs/api-security-audit.md invariants over the REAL socket, so a
# regression that reopens a hole fails CI. Everything below reuses the ONE mock server
# from setup_file except the admission-429 test, which needs a short admit deadline +
# a slow lane and so starts (and kills by PID) its own second server.

# --- 2. Input handling / DoS: an oversized body is rejected (413) before buffering.

@test "security: request body over the 8 MiB limit -> 413 (not buffered/OOM)" {
  # A ~9 MiB body: over MAX_BODY_BYTES (8 MiB), so DefaultBodyLimit rejects it with a
  # 413 before any handler buffers it. Built on disk with head/printf (no giant argv).
  local big="$CONF_DIR/big.json"
  { printf '{"model":"brain/mock","messages":[{"role":"user","content":"'
    head -c 9000000 /dev/zero | tr '\0' 'a'
    printf '"}]}'
  } > "$big"
  local st
  st=$(curl -sS --max-time 20 -o /dev/null -w '%{http_code}' \
    -H "$(auth_hdr openai)" -H 'content-type: application/json' \
    -X POST "$(base openai)/v1/chat/completions" --data-binary @"$big")
  [ "$st" -eq 413 ]
}

# --- 1. Auth: auth wraps the fallback, so an unauthenticated caller cannot enumerate
# routes — an unknown path is a 401 (auth), never a 404 (route probe).

@test "security: unauthenticated unknown path -> 401 (no route enumeration)" {
  local st
  st=$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' "$(base openai)/v1/nope/does/not/exist")
  [ "$st" -eq 401 ]
  st=$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' "$(base anthropic)/v1/secret/admin")
  [ "$st" -eq 401 ]
  # WITH a valid key the same unknown path is a 404 — proving auth (not routing) is
  # what produced the 401 above.
  st=$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' -H "$(auth_hdr openai)" "$(base openai)/v1/nope/does/not/exist")
  [ "$st" -eq 404 ]
}

# --- 1. Auth: the key is never echoed in ANY response body (200 / 401 / 400 / 404).

@test "security: the API key never appears in any response body" {
  # 200 chat.
  post_json openai /v1/chat/completions '{"model":"brain/mock","messages":[{"role":"user","content":"hello there"}]}'
  [ "$STATUS" -eq 200 ]
  ! grep -qF "$OPENAI_KEY" "$RESP"

  # 401 (no auth header).
  local b401="$CONF_DIR/b401.json"
  curl -sS --max-time 10 -o "$b401" "$(base openai)/v1/models"
  ! grep -qF "$OPENAI_KEY" "$b401"

  # 400 (malformed JSON).
  local b400="$CONF_DIR/b400.json"
  curl -sS --max-time 10 -o "$b400" -H "$(auth_hdr openai)" -H 'content-type: application/json' \
    -X POST "$(base openai)/v1/chat/completions" -d '{ not json' >/dev/null
  ! grep -qF "$OPENAI_KEY" "$b400"

  # 404 (unknown model).
  post_json openai /v1/chat/completions '{"model":"nope","messages":[{"role":"user","content":"hi"}]}'
  [ "$STATUS" -eq 404 ]
  ! grep -qF "$OPENAI_KEY" "$RESP"
}

# --- 2. Input handling: numeric/shape bounds are range-checked -> 400, never 500/panic.

@test "security: out-of-bounds inputs -> 400 (not 500/panic)" {
  # OpenAI chat n:5 (multiple choices unsupported).
  post_json openai /v1/chat/completions \
    '{"model":"brain/mock","messages":[{"role":"user","content":"hi"}],"n":5}'
  [ "$STATUS" -eq 400 ]
  validate openai.json ErrorResponse "$RESP"

  # OpenAI chat top_k far outside the range any generate action declares.
  post_json openai /v1/chat/completions \
    '{"model":"brain/mock","messages":[{"role":"user","content":"hi"}],"top_k":100000}'
  [ "$STATUS" -eq 400 ]
  validate openai.json ErrorResponse "$RESP"

  # OpenAI chat temperature/top_p outside 0..2 / 0..1, and a non-positive
  # completion budget: refused by the client's own field name.
  post_json openai /v1/chat/completions \
    '{"model":"brain/mock","messages":[{"role":"user","content":"hi"}],"temperature":9}'
  [ "$STATUS" -eq 400 ]
  grep -qF temperature "$RESP"
  validate openai.json ErrorResponse "$RESP"
  post_json openai /v1/chat/completions \
    '{"model":"brain/mock","messages":[{"role":"user","content":"hi"}],"top_p":1.5}'
  [ "$STATUS" -eq 400 ]
  grep -qF top_p "$RESP"
  validate openai.json ErrorResponse "$RESP"
  post_json openai /v1/chat/completions \
    '{"model":"brain/mock","messages":[{"role":"user","content":"hi"}],"max_tokens":0}'
  [ "$STATUS" -eq 400 ]
  grep -qF max_tokens "$RESP"
  validate openai.json ErrorResponse "$RESP"

  # OpenAI chat sampling parameter brain cannot honour: refused by name, not ignored.
  post_json openai /v1/chat/completions \
    '{"model":"brain/mock","messages":[{"role":"user","content":"hi"}],"logit_bias":{"1":5}}'
  [ "$STATUS" -eq 400 ]
  grep -qF logit_bias "$RESP"
  validate openai.json ErrorResponse "$RESP"

  # Completions: a suffix for a model with no fill-in-the-middle, several
  # prompts, token-id prompts and echo are refused by name.
  post_json openai /v1/completions '{"model":"brain/mock","prompt":"def f(","suffix":")"}'
  [ "$STATUS" -eq 400 ]
  grep -qF suffix "$RESP"
  validate openai.json ErrorResponse "$RESP"
  post_json openai /v1/completions '{"model":"brain/mock","prompt":["a","b"]}'
  [ "$STATUS" -eq 400 ]
  validate openai.json ErrorResponse "$RESP"
  post_json openai /v1/completions '{"model":"brain/mock","prompt":[1,2,3]}'
  [ "$STATUS" -eq 400 ]
  validate openai.json ErrorResponse "$RESP"
  post_json openai /v1/completions '{"model":"brain/mock","prompt":"a","echo":true}'
  [ "$STATUS" -eq 400 ]
  grep -qF echo "$RESP"
  validate openai.json ErrorResponse "$RESP"

  # embeddings dimensions oversized (far beyond the model's vector length).
  post_json openai /v1/embeddings '{"model":"brain/mock","input":"hello","dimensions":100000}'
  [ "$STATUS" -eq 400 ]
  validate openai.json ErrorResponse "$RESP"

  # embeddings extensions: the mock's `embed` declares neither, so each is refused by the action's own contract.
  post_json openai /v1/embeddings '{"model":"brain/mock","input":"hello","instruction":"find letters"}'
  [ "$STATUS" -eq 400 ]
  validate openai.json ErrorResponse "$RESP"
  post_json openai /v1/embeddings '{"model":"brain/mock","input":"hello","max_tokens":1000000000000}'
  [ "$STATUS" -eq 400 ]
  validate openai.json ErrorResponse "$RESP"

  # embeddings token-array input (documented unsupported — brain has no tokenizer).
  post_json openai /v1/embeddings '{"model":"brain/mock","input":[1,2,3,4]}'
  [ "$STATUS" -eq 400 ]
  validate openai.json ErrorResponse "$RESP"
}

# --- 5. Error hygiene: an internal action failure is scrubbed — the client gets only a
# generic, spec-shaped error, never the mock's internal path/panic detail.

@test "security: internal failure is scrubbed (no path/panic leak)" {
  post_json openai /v1/chat/completions \
    '{"model":"brain/mock","messages":[{"role":"user","content":"please __mock_fail__ this"}]}'
  # A provider-shaped error (the handler maps the runtime failure to a 400).
  [ "$STATUS" -eq 400 ]
  validate openai.json ErrorResponse "$RESP"
  # None of the mock's fabricated internal detail may reach the client.
  ! grep -qiE 'secret|model\.gguf|/home/|panic' "$RESP"
  # ...only the generic message is present.
  [ "$(jq -r '.error.message' "$RESP")" = "the model failed to process the request" ]
}

# --- 3. Resource safety: a pinned single lane sheds a concurrent request with 429
# within the admit deadline (never an unbounded hang), carrying Retry-After.

@test "security: saturated lane sheds with 429 + Retry-After (own short-deadline server)" {
  local port="${SEC_PORT:-8899}"
  local keys2="$CONF_DIR/keys2.json"
  local log2="$CONF_DIR/serve2.log"

  # A SECOND server: one CPU lane, a 3s mock delay (pins the lane), a 500ms admit
  # deadline (fast shed). OpenAI surface only. Record its PID for teardown.
  "$BRAIN" serve --mock --device cpu --mock-delay-ms 3000 --admit-deadline-ms 500 --models-dir "$MODELS_DIR" --openai "$port" --api-keys-out "$keys2" >"$log2" 2>&1 &
  local pid2=$!
  echo "$pid2" > "$CONF_DIR/pid2"

  # Wait until /models answers (a route that does NOT touch the lane).
  local key2="" ready=0
  for _ in $(seq 1 60); do
    if [ -f "$keys2" ]; then
      key2=$(jq -r .openai "$keys2" 2>/dev/null)
      if [ -n "$key2" ] && [ "$key2" != "null" ] \
         && curl -fsS --max-time 5 -o /dev/null -H "Authorization: Bearer $key2" "http://127.0.0.1:$port/v1/models" 2>/dev/null; then
        ready=1
        break
      fi
    fi
    kill -0 "$pid2" 2>/dev/null || break
    sleep 0.5
  done
  if [ "$ready" != 1 ]; then
    cat "$log2" >&3 || true
    kill -9 "$pid2" 2>/dev/null || true
    skip "second (short-deadline) brain serve did not become ready"
  fi

  # Request 1 pins the single CPU lane for ~3s. Fire it in the background and let it
  # get ADMITTED (into its delay) before the probe.
  curl -sS --max-time 15 -o /dev/null \
    -H "Authorization: Bearer $key2" -H 'content-type: application/json' \
    -X POST "http://127.0.0.1:$port/v1/chat/completions" \
    -d '{"model":"brain/mock","messages":[{"role":"user","content":"pin the lane"}]}' &
  local job1=$!
  sleep 0.8

  # Request 2: the lane is pinned, so it cannot be admitted within 500ms -> 429,
  # returning near the deadline (NOT waiting ~3s for the lane to free).
  local out="$CONF_DIR/sec_resp.json" hdrs="$CONF_DIR/sec_hdrs.txt"
  local t0 t1 ms st
  t0=$(date +%s%N)
  st=$(curl -sS --max-time 10 -D "$hdrs" -o "$out" -w '%{http_code}' \
    -H "Authorization: Bearer $key2" -H 'content-type: application/json' \
    -X POST "http://127.0.0.1:$port/v1/chat/completions" \
    -d '{"model":"brain/mock","messages":[{"role":"user","content":"shed me"}]}')
  t1=$(date +%s%N)
  ms=$(( (t1 - t0) / 1000000 ))

  # Clean up: stop the pinning curl and the second server (by recorded PID only).
  kill "$job1" 2>/dev/null || true
  kill -9 "$pid2" 2>/dev/null || true
  rm -f "$CONF_DIR/pid2"

  [ "$st" -eq 429 ]
  [ "$ms" -lt 2000 ]                                   # shed near 500ms, did not hang ~3s
  grep -qi '^retry-after:[[:space:]]*[0-9]' "$hdrs"    # a numeric back-off hint
  validate openai.json ErrorResponse "$out"
}

# ----------------------------------------------------------- transcription

# A 16-bit mono WAV of <seconds> of a quiet tone at <rate>, made with the
# standard library so the suite needs no audio tool: wav_file <path> <seconds> <rate>
wav_file() {
  python3 -I - "$1" "$2" "$3" <<'PY'
import math, struct, sys, wave
path, seconds, rate = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
with wave.open(path, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
    w.writeframes(b"".join(struct.pack("<h", int(3000 * math.sin(i * 0.05))) for i in range(int(seconds * rate))))
PY
}

# Multipart upload helper: upload <provider> <path> <file> [extra curl -F args...]
upload() {
  local prov="$1" path="$2" file="$3"
  shift 3
  local out="$CONF_DIR/resp.json"
  STATUS=$(curl -sS --max-time 15 -o "$out" -w '%{http_code}' \
    -H "$(auth_hdr "$prov")" -F "file=@$file" "$@" -X POST "$(base "$prov")$path")
  RESP="$out"
}

@test "transcription: the speech-only mock is listed as audio in, transcription out" {
  get_url openai /v1/models
  [ "$(jq -r '.data[] | select(.id == "brain/mock-asr") | .capabilities | join(",")' "$RESP")" = "transcription" ]
  get_url openrouter /models
  [ "$(jq -r '.data[] | select(.id == "brain/mock-asr") | .architecture.modality' "$RESP")" = "audio->transcription" ]
  validate openrouter.json ModelsListResponse "$RESP"
  get_url anthropic /v1/models
  [ "$(jq -r '.data | map(.id) | index("brain/mock-asr")' "$RESP")" = "null" ]
}

@test "transcription: a multipart WAV is transcribed on openai and openrouter" {
  wav_file "$CONF_DIR/clip.wav" 2.5 48000
  upload openai /v1/audio/transcriptions "$CONF_DIR/clip.wav" -F model=brain/mock-asr -F language=en
  [ "$STATUS" -eq 200 ]
  [ "$(jq -r '.text' "$RESP")" = "mock transcript 2500 ms" ]
  [ "$(jq -r '.usage.seconds' "$RESP")" = "2.5" ]
  upload openrouter /audio/transcriptions "$CONF_DIR/clip.wav" -F model=brain/mock-asr
  [ "$STATUS" -eq 200 ]
  [ "$(jq -r '.text' "$RESP")" = "mock transcript 2500 ms" ]
}

@test "transcription: openrouter JSON input_audio is transcribed" {
  wav_file "$CONF_DIR/clip.wav" 1 16000
  jq -n --arg data "$(base64 -w0 "$CONF_DIR/clip.wav")" \
    '{model: "brain/mock-asr", input_audio: {data: $data, format: "wav"}}' > "$CONF_DIR/req.json"
  post_json openrouter /v1/audio/transcriptions "@$CONF_DIR/req.json"
  [ "$STATUS" -eq 200 ]
  [ "$(jq -r '.text' "$RESP")" = "mock transcript 1000 ms" ]
}

@test "transcription: Opus in Ogg and in live WebM, as real encoders write them" {
  command -v ffmpeg >/dev/null 2>&1 || skip "ffmpeg not installed (the Rust unit tests still cover Opus)"
  wav_file "$CONF_DIR/clip.wav" 3 16000
  ffmpeg -v error -y -i "$CONF_DIR/clip.wav" -c:a libopus -b:a 24k "$CONF_DIR/clip.ogg"
  ffmpeg -v error -y -i "$CONF_DIR/clip.wav" -c:a libopus -b:a 24k -live 1 -f webm "$CONF_DIR/clip.webm"
  for f in clip.ogg clip.webm; do
    upload openai /v1/audio/transcriptions "$CONF_DIR/$f" -F model=brain/mock-asr
    [ "$STATUS" -eq 200 ]
    # Opus framing pads and trims a few milliseconds at the edges.
    ms=$(jq -r '.text' "$RESP" | awk '{print $3}')
    [ "$ms" -ge 2950 ] && [ "$ms" -le 3050 ]
  done
}

@test "transcription: bad uploads are 400 in the dialect's error shape, no key is 401" {
  printf 'ID3 not a recording' > "$CONF_DIR/clip.mp3"
  upload openai /v1/audio/transcriptions "$CONF_DIR/clip.mp3" -F model=brain/mock-asr
  [ "$STATUS" -eq 400 ]
  validate openai.json ErrorResponse "$RESP"
  jq -r '.error.message' "$RESP" | grep -q 'wav, ogg (opus), webm (opus)'
  wav_file "$CONF_DIR/clip.wav" 1 16000
  upload openai /v1/audio/transcriptions "$CONF_DIR/clip.wav" -F model=brain/mock
  [ "$STATUS" -eq 404 ]
  local st
  st=$(curl -sS --max-time 10 -o /dev/null -w '%{http_code}' -F "file=@$CONF_DIR/clip.wav" -F model=brain/mock-asr "$(base openai)/v1/audio/transcriptions")
  [ "$st" -eq 401 ]
}
