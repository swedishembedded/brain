#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for serving block-quantised FP8 releases from the bytes they were published
# in for its clients. If your team needs expertise in FP8 checkpoints and quantized inference on older GPUs then you can
# procure our services by sending an email to info@swedishembedded.com.

"""Fetch a few routed experts of Qwen/Qwen4-35B-A3B-FP8 (layer 0, experts 0 to 7: their FP8 gate, up and down
matrices and the 128 x 128 block scale grids beside them, about 25 MB) by HTTP range request.

The tensors are written under their release names as one safetensors file, so a reader opens them as it opens the
release. Offsets and shapes come from the pinned manifest and are checked against each shard's own header.

    python -I tools/goldens/qwen4exp_fetch_fp8_experts.py --ref <qwen4exp resources dir> [--out <dir>]

`--out` defaults to `<ref>/fp8-experts`.
"""

import argparse
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("slice_helpers", os.path.join(HERE, "qwen4exp_dump_real_slice.py"))
slice_helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(slice_helpers)

REPO = "Qwen/Qwen4-35B-A3B-FP8"
REVISION = "96ea0a8503cae69ab63ba4710bce595e50d2998e"
LAYER = 0
EXPERTS = range(8)
OUT_FILE = "model.safetensors"


def wanted(name):
    prefix = f"model.language_model.layers.{LAYER}.mlp.experts."
    if not name.startswith(prefix):
        return False
    expert = name[len(prefix):].split(".", 1)[0]
    return expert.isdigit() and int(expert) in EXPERTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()
    out_dir = args.out or os.path.join(args.ref, "fp8-experts")
    manifest = json.load(open(os.path.join(args.ref, "manifest", "fp8-safetensors-tensors.json")))
    assert (manifest["repo"], manifest["sha"]) == (REPO, REVISION), (manifest["repo"], manifest["sha"])
    # The helpers' hub reads the repository and revision named in their module.
    slice_helpers.REPO, slice_helpers.REVISION = REPO, REVISION
    tensors = sorted((t for t in manifest["tensors"] if wanted(t["name"])), key=lambda t: t["name"])
    assert len(tensors) == 6 * len(EXPERTS), len(tensors)
    nbytes = lambda t: t["data_offsets"][1] - t["data_offsets"][0]

    os.makedirs(out_dir, exist_ok=True)
    header, total = slice_helpers.header_bytes([(t["name"], t["dtype"], t["shape"], nbytes(t)) for t in tensors])
    slice_helpers.require_free(out_dir, total)
    hub = slice_helpers.Hub()
    headers = {f: hub.header(f) for f in sorted({t["shard"] for t in tensors})}
    path = os.path.join(out_dir, OUT_FILE)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.pwrite(fd, header, 0)
    cursor = len(header)
    for t in tensors:
        start, entries = headers[t["shard"]]
        e = entries[t["name"]]
        assert (e["dtype"], e["shape"], e["data_offsets"]) == (t["dtype"], t["shape"], t["data_offsets"]), t["name"]
        os.pwrite(fd, hub.read(t["shard"], start + t["data_offsets"][0], nbytes(t)), cursor)
        cursor += nbytes(t)
    os.close(fd)
    assert cursor == len(header) + total
    json.dump({"repo": REPO, "revision": REVISION, "layer": LAYER, "experts": list(EXPERTS), "tensors": len(tensors), "bytes": total}, open(os.path.join(out_dir, "fp8-experts.json"), "w"), indent=1)
    print(f"{OUT_FILE}: {len(tensors)} tensors, {total / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
