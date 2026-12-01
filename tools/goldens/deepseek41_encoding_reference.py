#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
"""Goldens for DeepSeek V4.1 Flash's conversation encoding (`deepseek41::encoding`, `deepseek41::reply`).

Reference: the release's own `encoding/encoding.py` and `tokenizer.json`
(`deepseek-ai/DeepSeek-V4.1-Flash-1017` @ 08c8657f02291e11b6f6b63e0e16014f8e748518, MIT), run as-is: the module is
loaded by path (it imports only the standard library) and never edited. Nothing is run from inside the release
directory.

Writes one compact JSON fixture (crates/deepseek41/tests/fixtures/encoding/reference.json):

  source    the repository, revision and the sha256 of every file read (encoding.py, tokenizer.json and each
            test_output_N.txt), so a test can tell which release the numbers belong to;
  token_ids the ids `tokenizers` gives each of the five golden prompts (test_output_{1..5}.txt) and a few probe
            strings, encoded without added special tokens (the prompt spells BOS out itself);
  encode    extra conversations with the prompt and image records encode_messages() returns, or the exception
            class it raises;
  parse     completion texts with what parse_message_from_completion_text() returns, or the exception class.

Usage (the reference's dependencies: `tokenizers`):
  python3 -I tools/goldens/deepseek41_encoding_reference.py RELEASE_DIR OUT.json
"""
import hashlib
import importlib.util
import json
import os
import sys

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "08c8657f02291e11b6f6b63e0e16014f8e748518"


def sha256(path):
    with open(path, "rb") as f:
        return "sha256:" + hashlib.sha256(f.read()).hexdigest()


def load_encoding(release):
    path = os.path.join(release, "encoding", "encoding.py")
    spec = importlib.util.spec_from_file_location("dsv41_encoding", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


TOOL = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Look up a value",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}},
    },
}


def call(name, arguments, cid=None, **extra):
    c = {"type": "function", "function": {"name": name, "arguments": arguments}}
    if cid is not None:
        c["id"] = cid
    c.update(extra)
    return c


def encode_cases():
    """(name, kwargs) pairs exercising what test_encoding.py does not pin byte for byte."""
    q = {"role": "user", "content": "question"}
    return [
        ("context_continues_without_bos", dict(
            messages=[{"role": "assistant", "content": "a2", "reasoning_content": "r2"}],
            context=[{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1", "reasoning_content": "r1"}, {"role": "user", "content": "q2"}],
            thinking_mode="thinking")),
        ("no_bos_when_asked", dict(messages=[q], thinking_mode="chat", add_default_bos_token=False)),
        ("drop_thinking_off_keeps_every_turn", dict(
            messages=[{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1", "reasoning_content": "r1"}, {"role": "user", "content": "q2"}],
            thinking_mode="thinking", drop_thinking=False)),
        ("tools_keep_reasoning", dict(
            messages=[{"role": "system", "content": "s", "tools": [TOOL]}, {"role": "user", "content": "q1"},
                      {"role": "assistant", "content": "a1", "reasoning_content": "r1"}, {"role": "user", "content": "q2"}],
            thinking_mode="thinking", reasoning_effort=33)),
        ("tools_on_a_user_message_only_switch_drop_off", dict(
            messages=[{"role": "user", "content": "q1", "tools": [TOOL]}, {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
                      {"role": "user", "content": "q2"}],
            thinking_mode="thinking")),
        ("tool_results_sorted_by_call_order", dict(
            messages=[q, {"role": "assistant", "content": "", "tool_calls": [call("a", "{}", "c1"), call("b", "{}", "c2"), call("c", "{}", "c3")]},
                      {"role": "tool", "tool_call_id": "c3", "content": "three"}, {"role": "tool", "tool_call_id": "c1", "content": "one"},
                      {"role": "tool", "tool_call_id": "zz", "content": "unknown"}, {"role": "tool", "tool_call_id": "c2", "content": "two"}],
            thinking_mode="chat")),
        ("tool_result_then_user_text_merge", dict(
            messages=[q, {"role": "assistant", "content": "", "tool_calls": [call("a", "{}", "c1")]},
                      {"role": "tool", "tool_call_id": "c1", "content": "one"}, {"role": "user", "content": "and now?"}],
            thinking_mode="thinking")),
        ("consecutive_users_merge_unless_task", dict(
            messages=[{"role": "user", "content": "a"}, {"role": "user", "content": "b"}, {"role": "user", "content": "c", "task": "domain"},
                      {"role": "user", "content": "d"}],
            thinking_mode="chat")),
        ("argument_forms", dict(
            messages=[q, {"role": "assistant", "content": "", "tool_calls": [
                call("f", '{"n": 2.50, "big": 12345678901234567890, "e": 1e5, "neg": -0, "f": -0.0, "arr": [1, "x", null, true], "obj": {"b": 1, "a": 2}, "s": "é\\n\\"q\\""}'),
                call("g", '"{\\"inner\\": 1}"'),
                call("h", '[1, 2]'),
                call("i", '5'),
                call("j", 'not json'),
                call("k", {"dict": {"z": 1}, "s": "v"}),
                call("l", '{"dup": 1, "other": 2, "dup": 3}'),
            ]}],
            thinking_mode="chat")),
        ("wo_eos_and_title_task", dict(
            messages=[q, {"role": "assistant", "content": "answer", "task": "title"}, {"role": "assistant", "content": "Title", "wo_eos": True}],
            thinking_mode="thinking")),
        ("action_task_in_thinking", dict(messages=[{"role": "user", "content": "q", "task": "action"}], thinking_mode="thinking")),
        ("response_format", dict(
            messages=[{"role": "system", "content": "s", "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}}}, q],
            thinking_mode="chat")),
        ("empty_response_format_is_skipped", dict(messages=[{"role": "system", "content": "s", "response_format": {}}, q], thinking_mode="chat")),
        ("latest_reminder_before_assistant", dict(
            messages=[q, {"role": "latest_reminder", "content": "today"}, {"role": "assistant", "content": "a"}], thinking_mode="thinking")),
        ("system_and_assistant_image_content", dict(
            messages=[{"role": "system", "content": [{"type": "text", "text": "see"}, {"type": "image_url", "image_url": "sys.png"}]},
                      {"role": "user", "content": [{"type": "image", "source": {"kind": "base64", "data": "AAAA"}}, {"type": "text", "text": "what"},
                                                   {"type": "video", "url": "v.mp4"}]},
                      {"role": "assistant", "content": [{"type": "text", "text": "this"}, {"type": "image", "url": "out.png"}]}],
            thinking_mode="chat", return_multi_modal_data=True)),
        ("empty_messages", dict(messages=[], thinking_mode="thinking")),
        ("only_system_thinking", dict(messages=[{"role": "system", "content": "s"}], thinking_mode="thinking")),
        ("namespace_description_without_description", dict(
            messages=[{"role": "system", "content": "s", "tools": [
                {"type": "function", "namespace": {"name": "ns", "description": "NS."}, "function": {"name": "f", "parameters": {"type": "object"}}}]}],
            thinking_mode="chat")),
        ("tool_result_unknown_block", dict(
            messages=[{"role": "user", "content_blocks": [{"type": "tool_result", "tool_use_id": "x", "content": [{"type": "text", "text": "t"}, {"type": "audio"}]}]}],
            thinking_mode="chat")),
        ("invalid_effort_in_chat_mode", dict(messages=[q], thinking_mode="chat", reasoning_effort="medium")),
        ("invalid_task", dict(messages=[{"role": "user", "content": "q", "task": "summarize"}], thinking_mode="chat")),
        ("unknown_role", dict(messages=[{"role": "developer", "content": "x"}], thinking_mode="chat")),
        ("image_without_source", dict(messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}], thinking_mode="chat")),
        ("placeholder_in_reasoning", dict(
            messages=[q, {"role": "assistant", "content": "a", "reasoning_content": "<｜deepseek_image｜>"}], thinking_mode="thinking")),
    ]


def parse_cases():
    eos = "<｜end▁of▁sentence｜>"
    good = ('\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="lookup">\n<｜DSML｜ parameter name="query" string="true">value</｜DSML｜ parameter>\n'
            '<｜DSML｜ parameter name="limit" string="false">2</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>')
    two = ('\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="a::f">\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name="g">\n'
           '<｜DSML｜ parameter name="x" string="true">multi\nline "q" é</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>')
    return [
        ("thinking_plain", "reason</think>answer" + eos, "thinking"),
        ("thinking_call", " r </think>s" + good + eos, "thinking"),
        ("chat_call_no_eos", good, "chat"),
        ("chat_two_calls", "x" + two + eos, "chat"),
        ("chat_empty_block", "\n\n<｜DSML｜ calls>\n</｜DSML｜ calls>" + eos, "chat"),
        ("chat_plain", "hello" + eos, "chat"),
        ("chat_missing_eos", "hello", "chat"),
        ("thinking_missing_close", "reason only" + eos, "thinking"),
        ("thinking_call_before_close", "reason" + good + eos, "thinking"),
        ("text_after_calls", good + "tail" + eos, "chat"),
        ("text_after_eos", "hi" + eos + "more", "chat"),
        ("bad_separator", good.replace("calls>\n<", "calls> <", 1) + eos, "chat"),
        ("bad_param_flag", good.replace('string="false"', 'string="no"') + eos, "chat"),
        ("duplicate_param", good.replace('name="limit"', 'name="query"') + eos, "chat"),
        ("bad_invoke_head", good.replace('invoke name="lookup">', 'invoke nam="lookup">') + eos, "chat"),
        ("value_with_close_tag", good.replace(">value<", "></｜DSML｜ calls> inside<") + eos, "chat"),
        ("unspaced_v4", good.replace("｜DSML｜ calls", "｜DSML｜tool_calls").replace("｜DSML｜ invoke", "｜DSML｜invoke").replace("｜DSML｜ parameter", "｜DSML｜parameter") + eos, "chat"),
        ("nested_namespace", good.replace('name="lookup"', 'name="a::b::c"') + eos, "chat"),
        ("non_json_value", good.replace(">2<", ">two<") + eos, "chat"),
        ("think_token_in_content", "a</think>b" + eos, "chat"),
        ("dsml_in_content", "use ｜DSML｜ here" + eos, "chat"),
        ("truncated_after_param", good.split("</｜DSML｜ invoke>")[0], "chat"),
        ("truncated_mid_value", good.split("value")[0] + "val", "chat"),
        ("head_with_leading_space_and_quote", good.replace('invoke name="lookup">', 'invoke   name="lo"ok">') + eos, "chat"),
        ("empty_text_thinking", "", "thinking"),
    ]


def main():
    release, out = sys.argv[1], sys.argv[2]
    enc, enc_path = load_encoding(release)
    from tokenizers import Tokenizer  # the reference's own tokenizer library

    tok_path = os.path.join(release, "tokenizer.json")
    tok = Tokenizer.from_file(tok_path)
    tests = os.path.join(release, "encoding", "tests")

    files = {"encoding/encoding.py": sha256(enc_path), "tokenizer.json": sha256(tok_path)}
    token_ids = {}
    for n in range(1, 6):
        name = f"test_output_{n}.txt"
        path = os.path.join(tests, name)
        files[f"encoding/tests/{name}"] = sha256(path)
        with open(path, encoding="utf-8") as f:
            token_ids[name] = tok.encode(f.read(), add_special_tokens=False).ids
    probes = {
        "probe_digits": "1234567 and 3.14159, 2026-12-01",
        "probe_cjk": "小柴胡冲剂和布洛芬能一起吃吗？ひらがなカタカナ",
        "probe_dsml_spaced": '<｜DSML｜ invoke name="f">\n<｜DSML｜ parameter name="k" string="true">v</｜DSML｜ parameter>',
        "probe_specials_adjacent": "<｜User｜><｜Assistant｜><think></think><｜end▁of▁sentence｜><｜deepseek_image｜><｜latest_reminder｜><｜action｜>",
        "probe_whitespace": "a  b\t\tc\n\n\n d \r\n e   ",
    }
    for name, text in probes.items():
        token_ids[name] = {"text": text, "ids": tok.encode(text, add_special_tokens=False).ids}

    encode = []
    for name, kwargs in encode_cases():
        record = {"name": name, "args": {k: v for k, v in kwargs.items() if k != "return_multi_modal_data"}}
        try:
            prompt, media = enc.encode_messages(**dict(kwargs, return_multi_modal_data=True))
            record["prompt"] = prompt
            record["images"] = media["images"]
        except Exception as e:  # the class is the contract; messages are not compared
            record["error"] = type(e).__name__
        encode.append(record)

    parse = []
    for name, text, mode in parse_cases():
        record = {"name": name, "text": text, "thinking_mode": mode}
        try:
            record["parsed"] = enc.parse_message_from_completion_text(text, thinking_mode=mode)
        except Exception as e:
            record["error"] = type(e).__name__
        parse.append(record)

    doc = {
        "source": {"repo": REPO, "revision": REVISION, "files": files, "generator": "tools/goldens/deepseek41_encoding_reference.py"},
        "token_ids": token_ids,
        "encode": encode,
        "parse": parse,
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
