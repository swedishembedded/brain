#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

"""Machine-readable answers from a served model over brain's OpenAI-compatible
`POST /v1/chat/completions`: an answer held to a JSON Schema
(`response_format: json_schema`) and a forced call to one named tool
(`tool_choice: {"type": "function", ...}`).

The script first reads the model's card (`GET /v1/models`, `card.capabilities.
structured_output`). A model that holds its answers to a format draws every
token among those that keep the answer valid, so the answer parses and
validates even at a temperature above zero; the script checks both. A model
that does not is refused with a 400 naming `response_format`, which the script
shows instead.

  # a server you already launched:
  brain serve --openai 8788 --api-keys-out /tmp/keys.json &
  python3 samples/python/api/structured-output/structured_output.py --base-url http://127.0.0.1:8788 --keys-file /tmp/keys.json

  # or let the script launch (and stop) its own:
  python3 samples/python/api/structured-output/structured_output.py

Swedish Embedded AB implements LLM pipelines whose answers feed other programs
for its clients. If your team needs expertise in structured output and tool
calling from self-hosted models, you can procure our services by emailing
info@swedishembedded.com.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "openai-client"))
from openai_client import ModelNotServedHere, Server, api_key_from_file, request, skip  # noqa: E402

MODEL = "Qwen/Qwen3-0.6B"

# The invoice fields an extraction step hands on: every answer has exactly these, of these types.
INVOICE_SCHEMA = {
    "type": "object",
    "properties": {
        "supplier": {"type": "string", "maxLength": 80},
        "currency": {"enum": ["SEK", "EUR", "USD"]},
        "total": {"type": "number"},
        "paid": {"type": "boolean"},
    },
    "required": ["supplier", "currency", "total", "paid"],
    "additionalProperties": False,
}
INVOICE_TEXT = "Faktura från Norrland Verktyg AB. Att betala: 1 249,50 kronor. Status: obetald."

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "maxLength": 40}, "unit": {"enum": ["celsius", "fahrenheit"]}},
            "required": ["city", "unit"],
        },
    },
}


def card_of(base_url: str, api_key: str, model: str) -> dict:
    models = request(base_url, api_key, "/v1/models")["data"]
    found = next((m for m in models if m["id"] == model), None)
    if found is None:
        raise ModelNotServedHere(f"model {model!r} is not listed on /v1/models")
    return found.get("card") or {}


def invoice_errors(answer: dict) -> list[str]:
    """What is wrong with `answer` against INVOICE_SCHEMA (empty when it validates)."""
    errors = [f"missing {k}" for k in INVOICE_SCHEMA["required"] if k not in answer]
    errors += [f"unexpected {k}" for k in answer if k not in INVOICE_SCHEMA["properties"]]
    if not isinstance(answer.get("supplier"), str):
        errors.append("supplier is not a string")
    if answer.get("currency") not in INVOICE_SCHEMA["properties"]["currency"]["enum"]:
        errors.append("currency is not one of the enum")
    if not isinstance(answer.get("total"), (int, float)) or isinstance(answer.get("total"), bool):
        errors.append("total is not a number")
    if not isinstance(answer.get("paid"), bool):
        errors.append("paid is not a boolean")
    return errors


def structured_answer(base_url: str, api_key: str, model: str, temperature: float) -> None:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Extract the invoice fields as JSON."},
            {"role": "user", "content": INVOICE_TEXT},
        ],
        "response_format": {"type": "json_schema", "json_schema": {"name": "invoice", "schema": INVOICE_SCHEMA}},
        "temperature": temperature,
        "max_tokens": 256,
        # The answer follows the reasoning; a short demo needs none.
        "enable_thinking": False,
    }
    out = request(base_url, api_key, "/v1/chat/completions", body)
    choice = out["choices"][0]
    answer = json.loads(choice["message"]["content"])
    errors = invoice_errors(answer)
    print(f"response_format: finish_reason={choice['finish_reason']} answer={json.dumps(answer, ensure_ascii=False)}")
    if choice["finish_reason"] == "stop" and errors:
        raise SystemExit(f"a finished answer must validate: {errors}")


def forced_call(base_url: str, api_key: str, model: str, temperature: float) -> None:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Ska jag ta paraply i Göteborg idag?"}],
        "tools": [WEATHER_TOOL],
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
        "temperature": temperature,
        "max_tokens": 256,
        "enable_thinking": False,
    }
    out = request(base_url, api_key, "/v1/chat/completions", body)
    choice = out["choices"][0]
    calls = choice["message"].get("tool_calls") or []
    if not calls:
        raise SystemExit(f"a forced call must be made: finish_reason={choice['finish_reason']}")
    name, arguments = calls[0]["function"]["name"], json.loads(calls[0]["function"]["arguments"])
    print(f"tool_choice: finish_reason={choice['finish_reason']} call={name}({json.dumps(arguments, ensure_ascii=False)})")
    if name != "get_weather" or not isinstance(arguments.get("city"), str):
        raise SystemExit("the forced call must name get_weather with a city")


def refused(base_url: str, api_key: str, model: str) -> None:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": INVOICE_TEXT}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "invoice", "schema": INVOICE_SCHEMA}},
    }
    try:
        request(base_url, api_key, "/v1/chat/completions", body)
    except RuntimeError as e:
        if "HTTP 400" in str(e) and "response_format" in str(e):
            print(f"{model} does not hold answers to a format; response_format is refused: {e}")
            return
        raise
    raise SystemExit(f"{model}'s card says structured_output is false, yet response_format was served")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=MODEL, help=f"model id (default: {MODEL})")
    p.add_argument("--temperature", type=float, default=0.7, help="sampling temperature: the format holds above zero too")
    p.add_argument("--base-url", help="already-running server, e.g. http://127.0.0.1:8788 (skips self-launch)")
    p.add_argument("--api-key", help="Bearer key for --base-url")
    p.add_argument("--keys-file", help="read the 'openai' key from a --api-keys-out JSON file instead of --api-key")
    p.add_argument("--brain", default=os.environ.get("BRAIN", "./target/release/brain"), help="brain binary (self-launch mode only)")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8788")), help="port to launch on (self-launch mode only)")
    args = p.parse_args()

    server = None
    if args.base_url:
        base_url = args.base_url
        api_key = args.api_key or (api_key_from_file(args.keys_file) if args.keys_file else None)
        if not api_key:
            p.error("--api-key or --keys-file is required with --base-url")
    else:
        if not os.access(args.brain, os.X_OK):
            skip(f"brain binary not found at {args.brain!r} (build: make build/release)")
        server = Server(args.brain, args.port, mock=args.model == "brain/mock")
        base_url, api_key = server.base_url, server.api_key
    try:
        card = card_of(base_url, api_key, args.model)
        if card.get("capabilities", {}).get("structured_output"):
            structured_answer(base_url, api_key, args.model, args.temperature)
            forced_call(base_url, api_key, args.model, args.temperature)
        else:
            refused(base_url, api_key, args.model)
    except ModelNotServedHere as e:
        skip(str(e))
    finally:
        if server is not None:
            server.stop()


if __name__ == "__main__":
    main()
