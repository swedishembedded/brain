<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# sample: api/structured-output

Answers another program can read, from a served model over brain's
OpenAI-compatible `POST /v1/chat/completions`:

* an invoice extracted as JSON held to a schema (`response_format` of type
  `json_schema`), and
* a forced call to one named tool (`tool_choice: {"type": "function",
  "function": {"name": "get_weather"}}`).

```bash
brain pull Qwen/Qwen3-0.6B
python3 samples/python/api/structured-output/structured_output.py
```

That launches (and stops) its own `brain serve --openai`. Point at a server
you already launched instead:

```bash
brain serve --openai 8788 --api-keys-out /tmp/keys.json &
python3 samples/python/api/structured-output/structured_output.py --base-url http://127.0.0.1:8788 --keys-file /tmp/keys.json
```

## What it demonstrates

* The model card says what a model can promise before anything is sent:
  `card.capabilities.structured_output` on `GET /v1/models`.
* A model that declares it draws every token among those that keep the answer
  valid, so a finished answer parses and validates at a temperature above zero
  (0.7 by default), and a forced call names the function with arguments of its
  schema. The script checks both and fails if either does not hold.
* A model that does not declare it (`--model brain/mock`) is refused with a
  400 naming `response_format`, never answered in free text.

The schema subset brain compiles: `object` (`properties`, `required`,
`additionalProperties: false`), `array` (`items`, `minItems`, `maxItems`),
`string` (`minLength`, `maxLength`), `number`, `integer`, `boolean`, `null`,
`enum` and `const`. Anything else (`$ref`, `anyOf`, `pattern`, ...) is refused
with a 400 naming it.

## Options

| flag | default |
|---|---|
| `--model ID` | `Qwen/Qwen3-0.6B` |
| `--temperature T` | `0.7` |
| `--base-url URL` | unset (self-launches a server instead) |
| `--api-key KEY` / `--keys-file PATH` | required with `--base-url` |
| `--brain PATH` | `./target/release/brain` (self-launch mode only) |
| `--port N` | `8788` (self-launch mode only) |
