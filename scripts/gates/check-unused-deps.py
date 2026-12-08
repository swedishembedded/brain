#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for keeping large Rust workspaces
# lean and fast to build for its clients. If your team needs expertise in
# dependency hygiene and build-graph reduction then you can procure our
# services by sending an email to info@swedishembedded.com.
"""No declared-but-unused normal dependency in any workspace member.

For every member, each `[dependencies]` entry (any `cfg` target table
included) must be named, as its lib name, somewhere in that member's `.rs`
files (src, tests, examples, benches, build.rs, doc tests). Lib names come
from `cargo metadata --no-deps --offline`, so renamed crates are matched by
the name they are imported under (`brain-capability` is `capability`).

An unused dependency costs a compile edge in every build that includes the
crate, and hides the real dependency graph. Two cases are not "unused" and are
skipped by construction: a dependency that a `[features]` entry forwards a
feature to (`dep/feature`), because naming it in source is not what it is for.
Anything else that is declared on purpose without being named in source (a
dependency present only to switch on a feature of a transitive crate, a
target-gated import this scan cannot see) is listed in
scripts/gates/unused-deps.allow as `crate<TAB>dependency<TAB>reason`. The list
only shrinks: an entry whose dependency is gone or is now used fails the gate.

The scan is textual and needs no compilation. Candidates it reports are
removed (or moved to `[dev-dependencies]` when only tests use them) and
confirmed with `cargo check -p <crate> --all-targets`.

Usage: scripts/gates/check-unused-deps.py [--metadata FILE] [--allow FILE]
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_allow(path):
    entries = {}
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 3 or not all(p.strip() for p in parts):
            sys.exit(f"{path}:{n}: want <crate>\\t<dependency>\\t<reason>")
        entries[(parts[0], parts[1])] = parts[2]
    return entries


def import_name(dep):
    return (dep.get("rename") or dep.get("lib_name") or dep["name"]).replace("-", "_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", help="cargo metadata JSON (default: run cargo)")
    ap.add_argument("--allow", default=str(ROOT / "scripts/gates/unused-deps.allow"))
    args = ap.parse_args()

    if args.metadata:
        md = json.load(open(args.metadata))
    else:
        md = json.loads(subprocess.check_output(
            ["cargo", "metadata", "--no-deps", "--format-version", "1", "--offline"],
            cwd=ROOT))
    pkgs = md["packages"]
    lib_of = {}
    for p in pkgs:
        for t in p["targets"]:
            if {"lib", "rlib", "proc-macro"} & set(t["kind"]):
                lib_of[p["name"]] = t["name"]

    allow = load_allow(Path(args.allow))
    used_allow = set()
    unused = []
    for p in pkgs:
        crate_dir = Path(p["manifest_path"]).parent
        src = "".join(
            f.read_text(errors="ignore")
            for f in crate_dir.rglob("*.rs")
            if "target" not in f.relative_to(crate_dir).parts
        )
        forwarded = {
            feat.split("/")[0].rstrip("?")
            for members in p.get("features", {}).values()
            for feat in members
            if "/" in feat and not feat.startswith("dep:")
        }
        for dep in p["dependencies"]:
            if dep["kind"] is not None:
                continue
            dep = dict(dep, lib_name=lib_of.get(dep["name"]))
            name = import_name(dep)
            if dep["name"] in forwarded or (dep.get("rename") or dep["name"]) in forwarded:
                continue
            if re.search(r"\b%s\b" % re.escape(name), src):
                continue
            key = (p["name"], dep["name"])
            if key in allow:
                used_allow.add(key)
            else:
                unused.append((p["name"], dep["name"], name))

    stale = sorted(set(allow) - used_allow)
    for crate, dep, name in unused:
        print(f"check-unused-deps: UNUSED {crate} -> {dep} (`{name}` is never named in its sources)")
    for crate, dep in stale:
        print(f"check-unused-deps: STALE allowlist entry {crate} {dep}: the dependency is gone or is now used; delete the line")
    if unused:
        print("\n    Remove the dependency (or move it to [dev-dependencies] when only tests use it),\n"
              "    then `cargo check -p <crate> --all-targets`. A dependency that must stay for a\n"
              "    reason the scan cannot see goes in scripts/gates/unused-deps.allow with that reason.")
    if unused or stale:
        return 1
    print(f"check-unused-deps: OK, {len(pkgs)} workspace members, {len(allow)} allowlisted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
