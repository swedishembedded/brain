#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for validating a ported model on the real released weights without
# downloading the whole release for its clients. If your team needs expertise in checkpoint slicing and reference
# parity for very large sparse models then you can procure our services by sending an email to
# info@swedishembedded.com.

"""Fetch a real-weight slice of Qwen/Qwen4-35B-A3B and name the prompts the real-weight goldens run.

The slice is the first `LAYERS` decoder layers (three Gated DeltaNet layers and the first QSA layer; the PLE layer
sits on layer index 1), the embedding table, the model-level gated residual and `lm_head`, every tensor in the
encoding the release stores (BF16, plus the integer PLE buffers), fetched with HTTP range requests from the pinned
revision and written as a truncated release (`config.json` with `num_hidden_layers` 4 and the first four
`layer_types`, a weight index, two safetensors files) that `qwen4exp::import::open_dir` and the reference loader both
read.

The PLE n-gram table is 128 shards totalling about 41 GB and is never downloaded. Its hashed row ids for the dump's
prompts are computed by the reference's own hash code (`Qwen4MoeTextNGramEmbedding` with the real configuration, the
derived multipliers and head primes) and only those rows are fetched into a second safetensors file that has the
release's full table header and a sparse body: every other byte of the 41 GB is a hole that costs no disk. The file is
row-addressable exactly like the release's shards, so the importer's `ple_rows` and the reference stand-in read it
the same way; `ple-rows.json` lists the rows that hold data, and the reference stand-in refuses any other row.

Run in the golden venv, offline except for the range requests:

    python -I tools/goldens/qwen4exp_dump_real_slice.py --ref <qwen4exp resources dir> [--out <slice dir>]

`--out` defaults to `<ref>/slice4`. The script refuses to write unless the volume keeps `MIN_FREE_GIB` free after the
slice, and verifies every fetched range's length and every tensor's offsets against the pinned manifest.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import struct
import sys
import time
import urllib.error
import urllib.request
from unittest import mock

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
LAYERS = 4
PLE_LAYER = 1
MIN_FREE_GIB = 60
CHUNK = 32 << 20
WORKERS = 16
EOS = 248044

DENSE_FILE = "model-00001-of-00002.safetensors"
TABLE_FILE = "model-00002-of-00002.safetensors"

# Prompt A is exactly 24 tokens (six complete QSA groups, no open group). Prompt B is 70 tokens, past the 64-row GDN
# chunk and across many group boundaries, with an end-of-text token inside so the PLE segment reset is exercised on
# the real table.
TEXT_A = "The old lighthouse keeper climbed the spiral stairs every evening to light the great lamp above the sea, and the ships that passed in the dark steered by it."
TEXT_B_HEAD = "<|im_start|>user\nExplain, in a few sentences, why the sky turns red at sunset and why the moon looks larger near the horizon.<|im_end|>\n"
TEXT_B_TAIL = "<|im_start|>assistant\nThe sky reddens because sunlight crosses more air at dusk, scattering blue light away and leaving the long red wavelengths to reach the eye, while the moon only seems larger near the horizon because the brain compares it with distant trees, hills and buildings and so judges it to be farther away and therefore bigger than the same moon high overhead."
PROMPT_LENGTHS = {"p24": 24, "p70": 70}
EOS_AT = 30


def tokenizer(ref_dir):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(os.path.join(ref_dir, "hf-qwen4", "tokenizer-compat", "tokenizer.json"))


def prompts(ref_dir):
    """The dump's prompts as token id lists, from the release's tokenizer vocabulary (the BPE of its tokenizer-compat
    copy, which carries the same vocabulary and special tokens as the tiktoken original)."""
    tok = tokenizer(ref_dir)
    a = tok.encode(TEXT_A, add_special_tokens=False).ids[: PROMPT_LENGTHS["p24"]]
    head = tok.encode(TEXT_B_HEAD, add_special_tokens=False).ids
    tail = tok.encode(TEXT_B_TAIL, add_special_tokens=False).ids
    b = (head + tail)[:EOS_AT] + [EOS] + (head + tail)[EOS_AT:]
    b = b[: PROMPT_LENGTHS["p70"]]
    assert len(a) == PROMPT_LENGTHS["p24"] and len(b) == PROMPT_LENGTHS["p70"], (len(a), len(b))
    assert max(a + b) < 248320 and b[EOS_AT] == EOS
    return {"p24": a, "p70": b}


def real_config(ref_dir):
    return json.load(open(os.path.join(ref_dir, "hf-qwen4", "config.json")))


def slice_config(ref_dir):
    """The release's `config.json` truncated to `LAYERS` decoder layers."""
    cfg = real_config(ref_dir)
    text = cfg["text_config"]
    text["num_hidden_layers"] = LAYERS
    text["layer_types"] = text["layer_types"][:LAYERS]
    assert text["layer_types"] == ["linear_attention"] * 3 + ["full_attention"]
    return cfg


def hashed_ids(ref_dir, token_lists):
    """Per prompt, the fused-table row ids `[tokens, heads]` of the PLE layer, computed by the reference's own
    `Qwen4MoeTextNGramEmbedding` (hash, segment reset, multipliers, head primes) with the real configuration. The
    table itself is replaced by a recorder, so nothing of the 41 GB is allocated."""
    import torch
    from transformers.models.qwen4_moe import modeling_qwen4_moe as ref
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    class Recorder(torch.nn.Module):
        def __init__(self, rows, dim):
            super().__init__()
            self.rows, self.dim, self.ids = rows, dim, None
            self.weight = torch.zeros(1, dim)

        def forward(self, ids):
            self.ids = ids
            return torch.zeros(*ids.shape, self.dim)

    cfg = Qwen4MoeTextConfig(**{k: v for k, v in slice_config(ref_dir)["text_config"].items() if k != "model_type"})
    with mock.patch.object(torch.nn, "Embedding", Recorder):
        module = ref.Qwen4MoeTextNGramEmbedding(cfg, cfg.ple_embed_dim, PLE_LAYER, cfg.ple_layer_ids.index(PLE_LAYER + 1))
    out = {}
    for name, tokens in token_lists.items():
        module.ngram_embedding.ids = None
        module(torch.tensor([tokens]), None)
        out[name] = module.ngram_embedding.ids[0].tolist()
    buffers = {
        "layer_multipliers": module.layer_multipliers.tolist(),
        "ngram_heads_offsets": module.ngram_heads_offsets.tolist(),
        "ngram_heads_vocab_sizes": module.ngram_heads_vocab_sizes.tolist(),
    }
    return out, buffers, module.ngram_embedding.rows


# ----------------------------------------------------------------------------
# range requests
# ----------------------------------------------------------------------------


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Hub:
    """Range reads of one pinned revision's files. The redirect of `resolve` is followed once per file and the signed
    target reused (and re-resolved when it expires or fails)."""

    def __init__(self):
        self.urls = {}
        self.opener = urllib.request.build_opener(_NoRedirect)

    def resolve(self, file, refresh=False):
        if refresh or file not in self.urls:
            url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{file}"
            request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
            try:
                self.opener.open(request).close()
                self.urls[file] = url
            except urllib.error.HTTPError as e:
                if e.code not in (301, 302, 303, 307, 308):
                    raise
                self.urls[file] = e.headers["Location"]
        return self.urls[file]

    def read(self, file, start, length):
        last = None
        for attempt in range(6):
            try:
                request = urllib.request.Request(self.resolve(file, refresh=attempt > 0), headers={"Range": f"bytes={start}-{start + length - 1}"})
                with urllib.request.urlopen(request, timeout=120) as r:
                    data = r.read()
                if len(data) != length:
                    raise IOError(f"{file}: asked {length} bytes at {start}, got {len(data)}")
                return data
            except (urllib.error.URLError, IOError, TimeoutError) as e:
                last = e
                time.sleep(2**attempt)
        raise RuntimeError(f"{file}: range {start}+{length} failed: {last}")

    def header(self, file):
        """The file's data start and its parsed safetensors header."""
        (n,) = struct.unpack("<Q", self.read(file, 0, 8))
        return 8 + n, json.loads(self.read(file, 8, n))


def free_gib(path):
    return shutil.disk_usage(path).free / (1 << 30)


def require_free(path, planned_bytes):
    left = free_gib(path) - planned_bytes / (1 << 30)
    if left < MIN_FREE_GIB:
        sys.exit(f"abort: {free_gib(path):.1f} GiB free, {planned_bytes / (1 << 30):.1f} GiB planned, would leave {left:.1f} GiB (< {MIN_FREE_GIB})")


def header_bytes(entries):
    """A safetensors header (8-byte length, JSON padded to 8) for `entries` `[(name, dtype, shape, nbytes)]` laid out
    back to back; returns (header, total data bytes)."""
    header, offset = {}, 0
    for name, dtype, shape, nbytes in entries:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    return struct.pack("<Q", len(blob)) + blob, offset


def wanted(name):
    if name.startswith("model.visual.") or name.startswith("mtp."):
        return False
    prefix = "model.language_model.layers."
    if name.startswith(prefix):
        return int(name[len(prefix):].split(".", 1)[0]) < LAYERS
    return True


def fetch_slice(ref_dir, out_dir):
    manifest = json.load(open(os.path.join(ref_dir, "manifest", "safetensors-tensors.json")))
    assert manifest["sha"] == REVISION, manifest["sha"]
    tensors = [t for t in manifest["tensors"] if wanted(t["name"])]
    table = sorted((t for t in tensors if ".ngram_embedding.shard_" in t["name"]), key=lambda t: int(t["name"].split("shard_")[1].split(".")[0]))
    dense = sorted((t for t in tensors if ".ngram_embedding.shard_" not in t["name"]), key=lambda t: t["name"])
    assert len(table) == 128 and all(t["shape"] == [1250028, 128] and t["dtype"] == "BF16" for t in table)
    nbytes = lambda t: t["data_offsets"][1] - t["data_offsets"][0]

    prompt_ids = prompts(ref_dir)
    ids, buffers, padded_rows = hashed_ids(ref_dir, prompt_ids)
    assert padded_rows == 128 * 1250028, padded_rows
    rows = sorted({r for per_prompt in ids.values() for token in per_prompt for r in token})
    assert rows[-1] < padded_rows

    os.makedirs(out_dir, exist_ok=True)
    dense_bytes = sum(nbytes(t) for t in dense)
    require_free(out_dir, dense_bytes + len(rows) * 256)
    hub = Hub()

    # The release's own headers must agree with the pinned manifest, tensor by tensor.
    files = sorted({t["shard"] for t in dense} | {t["shard"] for t in table})
    headers = {f: hub.header(f) for f in files}
    starts = {f: headers[f][0] for f in files}
    for t in dense + table:
        e = headers[t["shard"]][1][t["name"]]
        assert (e["dtype"], e["shape"], e["data_offsets"]) == (t["dtype"], t["shape"], t["data_offsets"]), t["name"]

    dense_header, dense_total = header_bytes([(t["name"], t["dtype"], t["shape"], nbytes(t)) for t in dense])
    dense_path = os.path.join(out_dir, DENSE_FILE)
    if os.path.exists(dense_path) and os.path.getsize(dense_path) == len(dense_header) + dense_total:
        print(f"{DENSE_FILE}: present, kept")
    else:
        jobs, base, cursor = [], len(dense_header), 0
        for t in dense:
            for off in range(0, nbytes(t), CHUNK):
                n = min(CHUNK, nbytes(t) - off)
                jobs.append((t["shard"], starts[t["shard"]] + t["data_offsets"][0] + off, n, base + cursor + off))
            cursor += nbytes(t)
        fd = os.open(dense_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        os.pwrite(fd, dense_header, 0)
        os.ftruncate(fd, len(dense_header) + dense_total)
        done = 0
        with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
            for (n, at), data in zip([(j[2], j[3]) for j in jobs], pool.map(lambda j: hub.read(j[0], j[1], j[2]), jobs)):
                os.pwrite(fd, data, at)
                done += n
                if free_gib(out_dir) < MIN_FREE_GIB:
                    sys.exit("abort: free disk fell below the budget")
        os.close(fd)
        print(f"{DENSE_FILE}: {done / 1e9:.2f} GB fetched, {free_gib(out_dir):.1f} GiB free")

    # The PLE table: the full header, a sparse body, the needed rows.
    table_header, table_total = header_bytes([(t["name"], t["dtype"], t["shape"], nbytes(t)) for t in table])
    shard_rows, row_bytes = 1250028, 256
    jobs = []
    for r in rows:
        k, row = divmod(r, shard_rows)
        t = table[k]
        jobs.append((t["shard"], starts[t["shard"]] + t["data_offsets"][0] + row * row_bytes, row_bytes, len(table_header) + k * nbytes(t) + row * row_bytes))
    table_path = os.path.join(out_dir, TABLE_FILE)
    fd = os.open(table_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.pwrite(fd, table_header, 0)
    os.ftruncate(fd, len(table_header) + table_total)
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
        for job, data in zip(jobs, pool.map(lambda j: hub.read(j[0], j[1], j[2]), jobs)):
            os.pwrite(fd, data, job[3])
    os.close(fd)
    print(f"{TABLE_FILE}: {len(rows)} rows of {padded_rows} fetched")

    # The integer buffers stored in the release are the ones the reference derives.
    stored = read_i64_buffers(dense_path)
    for key, derived in buffers.items():
        name = f"model.language_model.layers.{PLE_LAYER}.ple.ple_embedding.{key}"
        assert stored[name] == derived, (name, stored[name], derived)

    weight_map = {t["name"]: DENSE_FILE for t in dense} | {t["name"]: TABLE_FILE for t in table}
    json.dump({"metadata": {"total_size": dense_total + table_total}, "weight_map": weight_map}, open(os.path.join(out_dir, "model.safetensors.index.json"), "w"), indent=1)
    json.dump(slice_config(ref_dir), open(os.path.join(out_dir, "config.json"), "w"), indent=2)
    json.dump({"layer": PLE_LAYER, "rows": rows, "shard_rows": shard_rows, "row_bytes": row_bytes}, open(os.path.join(out_dir, "ple-rows.json"), "w"))
    json.dump(
        {
            "repo": REPO,
            "revision": REVISION,
            "layers": LAYERS,
            "dense_file": DENSE_FILE,
            "dense_sha256": sha256_file(dense_path),
            "dense_bytes": dense_total,
            "ple_rows_fetched": len(rows),
            "prompts": prompt_ids,
        },
        open(os.path.join(out_dir, "slice.json"), "w"),
        indent=1,
    )


def read_i64_buffers(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        out = {}
        for name, e in header.items():
            if e.get("dtype") == "I64":
                f.seek(8 + n + e["data_offsets"][0])
                out[name] = list(struct.unpack(f"<{e['shape'][0]}q", f.read(e["data_offsets"][1] - e["data_offsets"][0])))
        return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ref", required=True, help="qwen4exp resources dir (manifest/, hf-qwen4/)")
    ap.add_argument("--out", help="slice directory (default <ref>/slice4)")
    args = ap.parse_args()
    fetch_slice(args.ref, args.out or os.path.join(args.ref, "slice4"))


if __name__ == "__main__":
    main()
