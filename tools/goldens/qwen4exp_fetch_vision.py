#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for validating the vision tower of a huge multimodal release on its real
# weights without downloading the whole checkpoint for its clients. If your team needs expertise in checkpoint slicing
# and reference parity for vision-language models then you can procure our services by sending an email to
# info@swedishembedded.com.

"""Fetch the `model.visual.*` tensors of Qwen/Qwen4-35B-A3B (about 0.9 GB BF16) by HTTP range request.

The tensors are written as a one-file safetensors release next to the release's `config.json`, the processors'
settings and the vocabulary, so the importer and the reference loader read them like any directory. Offsets and
shapes come from the pinned manifest and are checked against each shard's own header.

    python -I tools/goldens/qwen4exp_fetch_vision.py --ref <qwen4exp resources dir> [--out <dir>]

`--out` defaults to `<ref>/vision`. The script refuses to write unless the volume keeps `MIN_FREE_GIB` free.
"""

import argparse
import concurrent.futures
import importlib.util
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("slice_helpers", os.path.join(HERE, "qwen4exp_dump_real_slice.py"))
if spec is None or spec.loader is None:
    sys.exit("cannot load qwen4exp_dump_real_slice.py beside this script")
slice_helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(slice_helpers)

VISION_FILE = "model.safetensors"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()
    out_dir = args.out or os.path.join(args.ref, "vision")
    manifest = json.load(open(os.path.join(args.ref, "manifest", "safetensors-tensors.json")))
    assert manifest["sha"] == slice_helpers.REVISION, manifest["sha"]
    tensors = sorted((t for t in manifest["tensors"] if t["name"].startswith("model.visual.")), key=lambda t: t["name"])
    nbytes = lambda t: t["data_offsets"][1] - t["data_offsets"][0]
    assert len(tensors) == 333, len(tensors)

    os.makedirs(out_dir, exist_ok=True)
    header, total = slice_helpers.header_bytes([(t["name"], t["dtype"], t["shape"], nbytes(t)) for t in tensors])
    slice_helpers.require_free(out_dir, total)
    hub = slice_helpers.Hub()
    files = sorted({t["shard"] for t in tensors})
    headers = {f: hub.header(f) for f in files}
    for t in tensors:
        e = headers[t["shard"]][1][t["name"]]
        assert (e["dtype"], e["shape"], e["data_offsets"]) == (t["dtype"], t["shape"], t["data_offsets"]), t["name"]

    path = os.path.join(out_dir, VISION_FILE)
    if os.path.exists(path) and os.path.getsize(path) == len(header) + total:
        print(f"{VISION_FILE}: present, kept")
    else:
        jobs, cursor = [], len(header)
        for t in tensors:
            jobs.append((t["shard"], headers[t["shard"]][0] + t["data_offsets"][0], nbytes(t), cursor))
            cursor += nbytes(t)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        os.pwrite(fd, header, 0)
        os.ftruncate(fd, len(header) + total)
        done = 0
        with concurrent.futures.ThreadPoolExecutor(slice_helpers.WORKERS) as pool:
            for job, data in zip(jobs, pool.map(lambda j: hub.read(j[0], j[1], j[2]), jobs)):
                os.pwrite(fd, data, job[3])
                done += job[2]
        os.close(fd)
        assert done == total
    # What the vision front end reads beside the weights: the processors' settings and the vocabulary that tokenizes
    # the video timestamp markers.
    for name in ("preprocessor_config.json", "video_preprocessor_config.json"):
        shutil.copy(os.path.join(args.ref, "hf-qwen4", name), os.path.join(out_dir, name))
    shutil.copytree(os.path.join(args.ref, "hf-qwen4", "tokenizer-compat"), os.path.join(out_dir, "tokenizer-compat"), dirs_exist_ok=True)
    config = json.load(open(os.path.join(args.ref, "hf-qwen4", "config.json")))
    json.dump(config, open(os.path.join(out_dir, "config.json"), "w"), indent=2)
    json.dump(
        {"metadata": {"total_size": total}, "weight_map": {t["name"]: VISION_FILE for t in tensors}},
        open(os.path.join(out_dir, "model.safetensors.index.json"), "w"),
        indent=1,
    )
    json.dump({"repo": slice_helpers.REPO, "revision": slice_helpers.REVISION, "tensors": len(tensors), "bytes": total}, open(os.path.join(out_dir, "vision.json"), "w"), indent=1)
    print(f"{VISION_FILE}: {len(tensors)} tensors, {total / 1e6:.0f} MB, {slice_helpers.free_gib(out_dir):.1f} GiB free")


if __name__ == "__main__":
    sys.exit(main())
