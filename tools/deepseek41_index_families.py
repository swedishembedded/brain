#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
"""Fold a DeepSeek V4.1 release's tensor index into tensor-name families, for a committed test fixture.

The release's model.safetensors.index.json lists about 96k tensor names (7 MB). Every numeric path segment of a name
(a layer, stage, block or expert index) is replaced by the set of values it takes in that family, written as a
brace group of ranges (`layers.{0-39}.ffn.experts.{0-383}.w1.weight`). The script refuses to write a family whose
names are not exactly the cartesian product of its sets, so expanding the fixture reproduces the index's name set
exactly. The header records where the index came from (repo, revision, sha256) and its tensor count and total_size;
`--config` adds the sha256 of the release's config.json.

Used by crates/deepseek41 (tests/fixtures/index-families.tsv). Standard library only.

Usage: deepseek41_index_families.py INDEX.json --repo VENDOR/REPO --revision SHA [--config CONFIG.json] > OUT.tsv
"""
import argparse
import hashlib
import itertools
import json
import re
import sys

NUMERIC = re.compile(r"^[0-9]+$")


def ranges(values):
    """Sorted ints as 'a-b,c' runs."""
    out, run = [], []
    for v in sorted(values):
        if run and v == run[-1] + 1:
            run.append(v)
        else:
            if run:
                out.append(run)
            run = [v]
    out.append(run)
    return ",".join(str(r[0]) if len(r) == 1 else f"{r[0]}-{r[-1]}" for r in out)


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("index")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--config")
    args = ap.parse_args()

    with open(args.index, "rb") as f:
        index = json.loads(f.read())
    names = sorted(index["weight_map"])
    families = {}
    for name in names:
        parts = name.split(".")
        key = tuple("{}" if NUMERIC.match(p) else p for p in parts)
        families.setdefault(key, []).append(tuple(int(p) for p in parts if NUMERIC.match(p)))

    lines = []
    for key, tuples in families.items():
        sets = [sorted(set(t[i] for t in tuples)) for i in range(len(tuples[0]))]
        product = set(itertools.product(*sets))
        if product != set(tuples) or len(tuples) != len(product):
            sys.exit(f"family {'.'.join(key)}: its {len(tuples)} names are not the product of their index sets")
        groups = iter("{" + ranges(s) + "}" for s in sets)
        pattern = ".".join(next(groups) if p == "{}" else p for p in key)
        lines.append(f"{pattern}\t{len(tuples)}")

    out = sys.stdout
    out.write("# DeepSeek V4.1 Flash tensor index folded into name families (tools/deepseek41_index_families.py).\n")
    out.write("# Each line: a name with every numeric segment replaced by the set of its values ({a-b,c}), a tab, and the\n")
    out.write("# number of index tensors it stands for; the names are exactly the product of the sets.\n")
    out.write(f"# repo: {args.repo}\n")
    out.write(f"# revision: {args.revision}\n")
    out.write(f"# index_sha256: {sha256(args.index)}\n")
    if args.config:
        out.write(f"# config_sha256: {sha256(args.config)}\n")
    out.write(f"# tensors: {len(names)}\n")
    out.write(f"# total_size: {index['metadata']['total_size']}\n")
    for line in sorted(lines):
        out.write(line + "\n")


if __name__ == "__main__":
    main()
