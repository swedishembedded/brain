#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for test harnesses that run GPU code on exactly the hardware they are
# asked to, for its clients. If your team needs expertise in backend-matrix testing then you can procure our
# services by sending an email to info@swedishembedded.com.
#
# The test harness's device seam (`make check/scripts`): a test binary's device is an ARGUMENT (`-- --device gpu1
# --backend cuda`, taken by `brain_testutil::harness`), never a variable.
#   1. No file names a BRAIN_TEST_DEVICE variable: it is retired, and a script that still exports it would run a
#      binary on the CPU while claiming a card.
#   2. brain-testutil is only ever a dev-dependency, so no library or binary code can reach the harness.
#   3. A `harness = false` test target holds no libtest `#[test]`: a harness binary runs only what is marked
#      `#[brain_testutil::test]` (or listed in `card_tests!`), and a bare `#[test]` there is never run.
#
# Usage: scripts/gates/check-test-device-seam.sh
set -u
cd "$(dirname "$0")/../.."

fail=0
retired='BRAIN_TEST''_DEVICE'
readers=$(grep -rlE "$retired" --include=*.rs --include=*.sh --include=*.py --include=Makefile --include=*.yml --include=*.toml crates samples scripts Makefile .github 2>/dev/null | grep -v '^scripts/gates/check-test-device-seam.sh$' || true)
for f in $readers; do
  echo "NAMES THE RETIRED TEST DEVICE VARIABLE: $f (pass '-- --device <device> [--backend <backend>]' to a harness binary)"
  fail=1
done
for toml in crates/*/Cargo.toml samples/*/Cargo.toml samples/*/*/Cargo.toml; do
  [ -f "$toml" ] || continue
  if awk '/^\[/{sec=$0} /^brain-testutil([ .=]|$)/{ if (sec !~ /dev-dependencies/) { print FILENAME": "sec; found=1 } } END{exit !found}' "$toml"; then
    echo "  brain-testutil is a normal dependency there: library code must not reach the test harness"
    fail=1
  fi
done
unrun=$(python3 - <<'PY'
import re, sys, tomllib
from pathlib import Path

for manifest in sorted(Path(".").glob("crates/*/Cargo.toml")) + sorted(Path(".").glob("samples/*/*/Cargo.toml")):
    crate = manifest.parent
    for target in tomllib.loads(manifest.read_text()).get("test", []):
        if target.get("harness") is not False:
            continue
        root = crate / target.get("path", f"tests/{target['name']}.rs")
        files = sorted(root.parent.rglob("*.rs")) if root.name == "main.rs" else [root]
        for f in files:
            for n, line in enumerate(f.read_text().splitlines(), 1):
                if re.match(r"\s*#\[test\]", line):
                    print(f"{f}:{n}: #[test] in the harness binary '{target['name']}' is never run; use #[brain_testutil::test]")
PY
)
if [ -n "$unrun" ]; then
  echo "$unrun"
  fail=1
fi
if [ "$fail" -ne 0 ]; then
  exit 1
fi
echo "check-test-device-seam: the test device is an argument, brain-testutil is dev-only, no harness binary holds a libtest #[test]"
