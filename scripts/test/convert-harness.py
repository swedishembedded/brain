#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for moving large Rust test suites onto a custom harness for its clients. If
# your team needs expertise in test-harness migrations then you can procure our services by sending an email to
# info@swedishembedded.com.
#
# Moves one integration test target onto the brain_testutil harness (`harness = false`, `brain_testutil::main!()`,
# `#[brain_testutil::test]`), so the binary takes `--device`, `--input NAME=PATH`, `--param`, `--models-dir` as
# arguments. It changes only what the move needs and refuses what it cannot move safely:
#
#   - a target file with `#[cfg(test)]` (that cfg is not set in a `harness = false` binary, so the code would vanish);
#   - a test attribute other than a bare `#[test]` (`#[tokio::test]`, `#[rstest]`, ...);
#   - a crate without brain-testutil as a dev-dependency.
#
# Usage: scripts/test/convert-harness.py <crate-dir> <target-name> [--check]
#   scripts/test/convert-harness.py crates/chronos2 it
# `--check` reports what would change and changes nothing. The conversion is idempotent.
import re
import sys
import tomllib
from pathlib import Path


def target_files(crate: Path, name: str):
    """(root, files) of the test target `name`: tests/<name>.rs, or every file under tests/<name>/."""
    single = crate / "tests" / f"{name}.rs"
    if single.is_file():
        return single, [single]
    folder = crate / "tests" / name
    if (folder / "main.rs").is_file():
        return folder / "main.rs", sorted(folder.rglob("*.rs"))
    sys.exit(f"{crate}: no test target {name!r} (tests/{name}.rs or tests/{name}/main.rs)")


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    check = "--check" in sys.argv
    if len(args) != 2:
        sys.exit(__doc__)
    crate, name = Path(args[0]), args[1]
    manifest = tomllib.loads((crate / "Cargo.toml").read_text())
    if "brain-testutil" not in manifest.get("dev-dependencies", {}):
        sys.exit(f"{crate}: brain-testutil is not a dev-dependency")
    root, files = target_files(crate, name)
    edits = {}
    for f in files:
        text = f.read_text()
        if re.search(r"#\[cfg\((?:not\()?test\b", text):
            sys.exit(f"{f}: #[cfg(test)] is not set in a harness binary; move that code out of the target first")
        other = re.findall(r"^\s*#\[(?:\w+::)+test(?:\(.*\))?\]|^\s*#\[(?:rstest|test_case)\b", text, re.M)
        if other:
            sys.exit(f"{f}: {other[0].strip()} cannot be moved mechanically")
        new = re.sub(r"^(\s*)#\[test\]", r"\1#[brain_testutil::test]", text, flags=re.M)
        if f == root and "brain_testutil::main!" not in new:
            new = new.rstrip("\n") + "\n\nbrain_testutil::main!();\n"
        if new != text:
            edits[f] = new
    declared = {t.get("name"): t for t in manifest.get("test", [])}
    cargo = crate / "Cargo.toml"
    cargo_text = cargo.read_text()
    needs_entry = name not in declared or declared[name].get("harness", True)
    if needs_entry:
        if name in declared:
            sys.exit(f"{cargo}: [[test]] {name} exists with the default harness; remove it first")
        entry = f'\n[[test]]\nname = "{name}"\npath = "{root.relative_to(crate)}"\nharness = false\n'
        edits[cargo] = cargo_text.rstrip("\n") + "\n" + entry
    for f, new in edits.items():
        print(f"{'would change' if check else 'changed'}: {f}")
        if not check:
            f.write_text(new)
    left = [f for f in files if re.search(r"^\s*#\[test\]", f.read_text(), re.M)] if not check else []
    if left:
        sys.exit(f"still has #[test]: {left}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
