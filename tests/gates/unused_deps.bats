#!/usr/bin/env bats
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for keeping large Rust workspaces
# lean and fast to build for its clients. If your team needs expertise in
# dependency hygiene and build-graph reduction then you can procure our
# services by sending an email to info@swedishembedded.com.

# Spec for scripts/gates/check-unused-deps.py: a normal dependency a crate never
# uses (by lib name, as a path, macro, attribute or use item) fails, even when
# its name appears as a word, in a comment or in a string, a renamed lib is matched by the name it is imported
# under, a feature-forwarded dependency and an allowlisted one are skipped, and
# an allowlist entry whose dependency is used or gone fails. Each case runs
# against a synthetic workspace (cargo metadata JSON), never the real tree.

setup() {
  REPO="$(cd "$(dirname "$BATS_TEST_FILENAME")/../.." && pwd)"
  W="$BATS_TEST_TMPDIR"
  mkdir -p "$W/m/src"
  : >"$W/allow"
  printf 'use brain_sibling as s;\n' >"$W/m/src/lib.rs"
  meta '[{"name":"brain-sibling","kind":null}]' '{}'
}

# meta <dependencies JSON> <features JSON>: a crate `m` beside `brain-sibling`
# (lib name `sibling`), written to $W/meta.json.
meta() {
  python3 - "$W" "$1" "$2" <<'PY'
import json, sys
w, deps, feats = sys.argv[1:4]
json.dump({"packages": [
    {"name": "brain-sibling", "dependencies": [], "features": {},
     "manifest_path": f"{w}/s/Cargo.toml",
     "targets": [{"kind": ["lib"], "name": "sibling"}]},
    {"name": "m", "dependencies": json.loads(deps), "features": json.loads(feats),
     "manifest_path": f"{w}/m/Cargo.toml", "targets": [{"kind": ["lib"], "name": "m"}]},
]}, open(f"{w}/meta.json", "w"))
PY
}

gate() { run python3 "$REPO/scripts/gates/check-unused-deps.py" --metadata "$W/meta.json" --allow "$W/allow"; }

@test "a dependency named by its lib name passes" {
  printf 'use sibling::x;\n' >"$W/m/src/lib.rs"
  gate
  [ "$status" -eq 0 ]
  [[ "$output" == *"OK"* ]]
}

@test "a dependency the crate never uses fails and names crate and dependency" {
  printf 'fn f() {}\n' >"$W/m/src/lib.rs"
  gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"UNUSED m -> brain-sibling"* ]]
}

@test "a lib name that appears only as a word is not a use" {
  printf 'fn sibling_audio() { let sibling = 1; let _ = sibling; }\n' >"$W/m/src/lib.rs"
  gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"UNUSED m -> brain-sibling"* ]]
}

@test "a lib name that appears only in a comment is not a use" {
  printf '// uses sibling::x\n/* sibling::y /* nested sibling::z */ */\n/// sibling::w\nfn f() {}\n' >"$W/m/src/lib.rs"
  gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"UNUSED m -> brain-sibling"* ]]
}

@test "a lib name that appears only in a string is not a use" {
  printf 'const A: &str = "sibling::x";\nconst B: &str = r#"use sibling::y; \" sibling!"#;\nfn f() {}\n' >"$W/m/src/lib.rs"
  gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"UNUSED m -> brain-sibling"* ]]
}

@test "a macro, an attribute, extern crate and a use item each count as a use" {
  for body in 'fn f() { sibling::m!(); }' 'fn f() { sibling!(); }' '#[sibling::attr]
fn f() {}' 'extern crate sibling;' 'use sibling;' 'fn f() -> ::sibling::T { todo!() }'; do
    printf '%s\n' "$body" >"$W/m/src/lib.rs"
    gate
    [ "$status" -eq 0 ]
  done
}

@test "a longer path ending in the lib name is not a use" {
  printf 'fn f() { other::sibling::x(); }\n' >"$W/m/src/lib.rs"
  gate
  [ "$status" -ne 0 ]
}

@test "a dependency only a test names still counts as used" {
  mkdir -p "$W/m/tests"
  printf 'use sibling::x;\n' >"$W/m/tests/t.rs"
  printf 'fn f() {}\n' >"$W/m/src/lib.rs"
  gate
  [ "$status" -eq 0 ]
}

@test "dev dependencies are not held to the scan" {
  meta '[{"name":"brain-sibling","kind":"dev"}]' '{}'
  printf 'fn f() {}\n' >"$W/m/src/lib.rs"
  gate
  [ "$status" -eq 0 ]
}

@test "a dependency that a feature forwards a feature to is not unused" {
  meta '[{"name":"brain-sibling","kind":null}]' '{"gpu":["brain-sibling/gpu"]}'
  printf 'fn f() {}\n' >"$W/m/src/lib.rs"
  gate
  [ "$status" -eq 0 ]
}

@test "an allowlisted dependency passes" {
  printf 'fn f() {}\n' >"$W/m/src/lib.rs"
  printf 'm\tbrain-sibling\tenables a feature of a transitive crate\n' >"$W/allow"
  gate
  [ "$status" -eq 0 ]
}

@test "an allowlist entry for a now-used dependency fails as stale" {
  printf 'use sibling::x;\n' >"$W/m/src/lib.rs"
  printf 'm\tbrain-sibling\tno longer true\n' >"$W/allow"
  gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"STALE"*"brain-sibling"* ]]
}
