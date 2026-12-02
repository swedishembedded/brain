#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements validation matrices that show which parts of a
# large codebase actually run on a given accelerator, for its clients. If your
# team needs expertise in bringing a model catalogue to a new GPU backend then
# you can procure our services by sending an email to info@swedishembedded.com.

"""Run every workspace crate's tests on the CUDA backend and record the result.

Each crate is run on its own, its harness test binaries (`harness = false`, see `brain_testutil::harness`) with
`--device gpu --backend cuda` after `--`, so a crate that cannot build, hangs, or fails is reported by name rather than
hiding the rest. A crate with no harness binary has no test that takes a device and is reported `no-harness-binary`
(convert one with `scripts/test/convert-harness.py`); its unit tests run on the CPU and are not part of this matrix. The
output is one JSON document: per crate a status (`ok`, `failed`, `timeout`,
`build-failed`), the count of passed, failed and ignored tests, and the names of
the failing tests with the first panic message of each. A crate whose tests do not touch the GPU is still run: that
is what lets "this model has no CUDA-dependent test" be told apart from "this
model passes on CUDA".

    scripts/test/cuda-matrix.py                     # every crate, to cuda-matrix.json
    scripts/test/cuda-matrix.py -o out.json qwen3 gpt2
    scripts/test/cuda-matrix.py --timeout 1800
    scripts/test/cuda-matrix.py --device gpu1 qwen3

It needs a CUDA device and a toolkit lane on the environment (see
`make cuda/install`); without them every GPU test skips and the matrix says so
by reporting zero failures on tests that never ran.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RESULT = re.compile(r"test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored")
FAILED = re.compile(r"^test (\S+) \.\.\. FAILED", re.M)
# `---- name stdout ----` opens a failed test's captured output; its panic
# message is the line after the `panicked at` line.
FAILURE_BLOCK = re.compile(r"^---- (\S+) stdout ----\n(.*?)(?=^---- |^failures:|\Z)", re.M | re.S)
PANIC = re.compile(r"panicked at [^\n]*\n([^\n]*)")


def failure_notes(out: str) -> dict:
    """The first panic message of each failed test, so the JSON says why."""
    notes = {}
    for name, body in FAILURE_BLOCK.findall(out):
        m = PANIC.search(body)
        if m:
            notes[name] = m.group(1).strip()[:300]
    return notes


def harness_targets(manifest: Path) -> list[str]:
    """The `[[test]]` targets of a package that are their own harness: the ones that take `--device`."""
    tests = tomllib.loads(manifest.read_text()).get("test", [])
    return [t["name"] for t in tests if t.get("harness") is False]


def workspace_crates() -> dict[str, Path]:
    """Package name and manifest of every workspace member that has tests or a lib."""
    meta = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1", "--offline"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    packages = json.loads(meta.stdout)["packages"]
    return {p["name"]: Path(p["manifest_path"]) for p in sorted(packages, key=lambda p: p["name"]) if any(t["kind"][0] in ("lib", "test", "bin") for t in p["targets"])}


def run_crate(package: str, manifest: Path, timeout: int, device: str, backend: str) -> dict:
    targets = harness_targets(manifest)
    if not targets:
        return {"status": "no-harness-binary"}
    started = time.monotonic()
    try:
        proc = subprocess.run(
            ["cargo", "test", "--release", "--offline", "--no-fail-fast", "-p", package]
            + [a for t in targets for a in ("--test", t)]
            + ["--", "--device", device, "--backend", backend],
            cwd=ROOT, env=os.environ, capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired as e:
        return {"status": "timeout", "seconds": timeout, "tail": (e.stdout or b"")[-400:].decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")[-400:]}
    out = proc.stdout + proc.stderr
    results = RESULT.findall(out)
    passed = sum(int(r[1]) for r in results)
    failed = sum(int(r[2]) for r in results)
    ignored = sum(int(r[3]) for r in results)
    if not results and proc.returncode != 0:
        status = "build-failed"
    elif failed or proc.returncode != 0:
        status = "failed"
    else:
        status = "ok"
    return {
        "status": status,
        "seconds": round(time.monotonic() - started),
        "passed": passed,
        "failed": failed,
        "ignored": ignored,
        "failed_tests": sorted(set(FAILED.findall(out))),
        "failure_notes": failure_notes(out),
        "build_error": out[-600:] if status == "build-failed" else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("crates", nargs="*", help="package names; default every workspace package")
    ap.add_argument("-o", "--output", default="cuda-matrix.json")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per crate")
    ap.add_argument("--device", default="gpu", help="the card the tests run on (default: the first)")
    ap.add_argument("--backend", default="cuda")
    args = ap.parse_args()

    available = workspace_crates()
    unknown = [c for c in args.crates if c not in available]
    if unknown:
        ap.error(f"not workspace packages: {unknown}")
    crates = args.crates or list(available)
    report = {}
    for name in crates:
        print(f"[{len(report) + 1}/{len(crates)}] {name} ...", flush=True)
        report[name] = run_crate(name, available[name], args.timeout, args.device, args.backend)
        r = report[name]
        print(f"    {r['status']}: {r.get('passed', 0)} passed, {r.get('failed', 0)} failed", flush=True)
        Path(args.output).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    bad = {k: v for k, v in report.items() if v["status"] not in ("ok", "no-harness-binary")}
    unconverted = sorted(k for k, v in report.items() if v["status"] == "no-harness-binary")
    print(f"\n{len(report) - len(bad) - len(unconverted)} of {len(report)} crates pass on {args.backend}; {len(unconverted)} have no harness binary")
    for k, v in sorted(bad.items()):
        print(f"  {k}: {v['status']} {v.get('failed_tests', [])[:4]}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
