#!/usr/bin/env bats
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for keeping large Rust inference and
# training stacks layered and buildable for its clients. If your team needs
# expertise in architectural dependency enforcement then you can procure our
# services by sending an email to info@swedishembedded.com.

# Spec for scripts/gates/crate-layers.py, the full layer-map gate: every
# package has a layer, a normal dependency on a higher-numbered layer fails
# unless allowlisted with a reason, a stale allowlist entry fails, and the
# crate table in the architecture rules must match the map. One level down,
# the top-level modules of a crate form no cycle unless the allowlist names it
# by exactly its modules, and a crate with module tiers uses only its own tier
# or a lower one. Each case runs against a synthetic workspace (cargo metadata
# JSON and a crate written under the test directory), never the real tree.

setup() {
  REPO="$(cd "$(dirname "$BATS_TEST_FILENAME")/../.." && pwd)"
  W="$BATS_TEST_TMPDIR"
  printf 'brain-low\t1\nbrain-mid\t3\nbrain-top\t4\n' >"$W/map"
  : >"$W/allow"
  : >"$W/modules"
  src lib.rs ''
  printf 'x\n<!-- crate-layers:begin -->\n<!-- crate-layers:end -->\n' >"$W/arch.md"
  meta '' '"brain-low"' '"brain-mid"'
  python3 "$REPO/scripts/gates/crate-layers.py" --metadata "$W/meta.json" --map "$W/map" --allow "$W/allow" --modules "$W/modules" --arch-doc "$W/arch.md" --write-doc >/dev/null
}

# src <path under low/src> <text>: write one source file of brain-low's library.
src() {
  mkdir -p "$(dirname "$W/low/src/$1")"
  printf '%b' "$2" >"$W/low/src/$1"
}

# edges: print brain-low's module graph as `a -> b` lines (and its errors).
edges() {
  run python3 - "$REPO/scripts/gates" "$W" <<'PY'
import os, sys
sys.path.insert(0, sys.argv[1])
import module_graph
os.chdir(sys.argv[2])
def read(p):
    try:
        return open(p).read()
    except FileNotFoundError:
        return None
g = module_graph.graph("low/src/lib.rs", read)
for a, targets in sorted(g["edges"].items()):
    for b, where in sorted(targets.items()):
        print(f"{a} -> {b} {where}")
for e in g["errors"]:
    print("ERROR", e)
print("modules", " ".join(g["modules"]))
PY
}

# meta <deps of low> <deps of mid> <deps of top>: write the synthetic workspace.
meta() {
  python3 - "$W/meta.json" "$1" "$2" "$3" <<'PY'
import json, os, sys
out, low, mid, top = sys.argv[1:5]
root = os.path.dirname(out)
def deps(spec, kind=None):
    return [{"name": n.strip().strip('"'), "kind": kind} for n in spec.split(",") if n.strip()]
pk = [
    {"name": "brain-low", "dependencies": deps(low),
     "targets": [{"name": "brain_low", "kind": ["lib"], "src_path": os.path.join(root, "low/src/lib.rs")}]},
    {"name": "brain-mid", "dependencies": deps(mid)},
    {"name": "brain-top", "dependencies": deps(top)},
]
json.dump({"packages": pk, "workspace_root": root}, open(out, "w"))
PY
}

gate() {
  run python3 "$REPO/scripts/gates/crate-layers.py" --metadata "$W/meta.json" --map "$W/map" --allow "$W/allow" --modules "$W/modules" --arch-doc "$W/arch.md"
}

# cyclic: brain-low with modules a <-> b, c -> a.
cyclic() {
  src lib.rs 'mod a;\nmod b;\nmod c;\n'
  src a.rs 'pub struct Ay;\npub fn f() { crate::b::g(); }\n'
  src b.rs 'pub fn g() {}\nfn h() -> crate::a::Ay { todo!() }\n'
  src c.rs 'use crate::a::Ay;\n'
}

@test "a workspace that only depends downward passes" {
  gate
  [ "$status" -eq 0 ]
  [[ "$output" == *"OK"* ]]
}

@test "a lower layer depending on a higher one fails and names both" {
  meta '"brain-top"' '' ''
  gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"UPWARD DEPENDENCY"*"brain-low"*"brain-top"* ]]
}

@test "the same upward edge passes when allowlisted with a reason" {
  meta '"brain-top"' '' ''
  printf 'brain-low\tbrain-top\ta reason\n' >"$W/allow"
  gate
  [ "$status" -eq 0 ]
}

@test "an allowlist entry whose edge is gone fails (the list only shrinks)" {
  printf 'brain-low\tbrain-top\ta reason\n' >"$W/allow"
  gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"STALE ALLOWLIST ENTRY"* ]]
}

@test "a package missing from the map fails" {
  printf 'brain-low\t1\nbrain-mid\t3\n' >"$W/map"
  gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"UNASSIGNED"*"brain-top"* ]]
}

@test "a map line naming no package fails" {
  printf 'brain-ghost\t2\n' >>"$W/map"
  gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"STALE MAP LINE"*"brain-ghost"* ]]
}

@test "a dev-dependency does not count as a dependency" {
  python3 - "$W/meta.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
m["packages"][0]["dependencies"] = [{"name": "brain-top", "kind": "dev"}]
json.dump(m, open(sys.argv[1], "w"))
PY
  gate
  [ "$status" -eq 0 ]
}

@test "a crate table that disagrees with the map fails and --write-doc repairs it" {
  printf 'brain-low\t2\nbrain-mid\t3\nbrain-top\t4\n' >"$W/map"
  gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"DOC DRIFT"* ]]
  run python3 "$REPO/scripts/gates/crate-layers.py" --metadata "$W/meta.json" --map "$W/map" --allow "$W/allow" --modules "$W/modules" --arch-doc "$W/arch.md" --write-doc
  [ "$status" -eq 0 ]
  gate
  [ "$status" -eq 0 ]
}

@test "module graph: crate paths, use groups and root re-exports are edges; comments and strings are not" {
  src lib.rs 'mod a;\nmod b;\nmod c;\npub use c::Thing;\n'
  src a.rs 'use crate::{b::{self, Bee}, Thing};\n// crate::nothing in a comment\nconst S: &str = "crate::nope";\n'
  src b.rs 'pub struct Bee;\n'
  src c.rs 'pub struct Thing;\n'
  edges
  [ "$status" -eq 0 ]
  [ "$output" = "$(printf 'a -> b low/src/a.rs:1\na -> c low/src/a.rs:1\nmodules a b c')" ]
}

@test "module graph: super and self resolve against the module they are written in" {
  src lib.rs 'mod a;\nmod b;\n'
  src a.rs 'mod inner;\npub struct Ay;\n'
  src a/inner.rs 'use super::Ay;\nuse super::super::b::Bee;\n'
  src b/mod.rs 'mod deep;\npub struct Bee;\n'
  src b/deep.rs 'pub fn f() -> super::super::a::Ay { todo!() }\n'
  edges
  [ "$output" = "$(printf 'a -> b low/src/a/inner.rs:2\nb -> a low/src/b/deep.rs:1\nmodules a b')" ]
}

@test "module graph: test-only code is not an edge" {
  src lib.rs 'mod a;\nmod b;\n#[cfg(test)]\nmod tests;\n'
  src a.rs 'pub fn f() {}\n'
  src b.rs '#[cfg(test)]\nuse crate::a::f;\n#[cfg(test)]\nmod tests {\n    use crate::a;\n    fn g() { let _ = '"'"'{'"'"'; }\n}\n#[test]\nfn t() { crate::a::f(); }\npub fn kept() {}\n'
  edges
  [ "$output" = "modules a b" ]
}

@test "an unresolvable crate path fails the gate instead of being dropped" {
  src lib.rs 'mod a;\nmod b;\n'
  src a.rs 'fn f() { crate::ghost::g(); }\n'
  src b.rs ''
  gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"UNREADABLE MODULE GRAPH: brain-low: low/src/a.rs:1: cannot resolve crate::ghost::g"* ]]
}

@test "a glob import of the crate root fails the gate" {
  src lib.rs 'mod a;\nmod b;\n'
  src a.rs 'fn f() { use crate::*; }\n'
  src b.rs ''
  gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"glob import of the crate root"* ]]
}

@test "a module cycle fails with its path, and passes when listed by exactly its modules" {
  cyclic
  gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"MODULE CYCLE: brain-low {a, b}: a -> b (low/src/a.rs:2) -> a (low/src/b.rs:2)"* ]]
  printf 'brain-low\t{a, b}\ta reason\n' >"$W/allow"
  gate
  [ "$status" -eq 0 ]
}

@test "a listed module cycle needs a reason" {
  cyclic
  printf 'brain-low\t{a, b}\t\n' >"$W/allow"
  gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"expected 3 tab-separated fields"* ]]
}

@test "a module cycle entry that is gone, shrank or split fails (the list only shrinks)" {
  src lib.rs 'mod a;\nmod b;\nmod c;\n'
  src a.rs 'use crate::b::X;\n'
  src b.rs 'pub struct X;\n'
  src c.rs ''
  printf 'brain-low\t{a, b, c}\ta reason\n' >"$W/allow"
  gate
  [[ "$output" == *"STALE ALLOWLIST ENTRY"*"no longer exists"* ]]
  cyclic
  gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"shrank to {a, b}; tighten the entry"* ]]
  src lib.rs 'mod a;\nmod b;\nmod c;\nmod d;\n'
  src c.rs 'pub struct C;\nfn f() { crate::d::g(); }\n'
  src d.rs 'pub fn g() -> crate::c::C { todo!() }\n'
  printf 'brain-low\t{a, b, c, d}\ta reason\n' >"$W/allow"
  gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"split into {a, b} and {c, d}; list each"* ]]
}

@test "a module cycle that grows past its listing fails" {
  cyclic
  printf 'brain-low\t{a, b}\ta reason\n' >"$W/allow"
  src a.rs 'pub struct Ay;\npub fn f() { crate::b::g(); crate::c::k(); }\n'
  src c.rs 'pub fn k() {}\nuse crate::a::Ay;\n'
  gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"MODULE CYCLE GREW: brain-low {a, b, c} grew past its listed {a, b}"* ]]
}

@test "module tiers point down: a module may use only its own tier or a lower one" {
  src lib.rs 'mod a;\nmod b;\nmod c;\n'
  src a.rs 'use crate::b::X;\n'
  src b.rs 'pub struct X;\n'
  src c.rs 'use crate::a::*;\n'
  printf 'brain-low\ta\t1\nbrain-low\tb\t1\nbrain-low\tc\t2\n' >"$W/modules"
  gate
  [ "$status" -eq 0 ]
  printf 'brain-low\ta\t1\nbrain-low\tb\t2\nbrain-low\tc\t2\n' >"$W/modules"
  gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"UPWARD MODULE DEPENDENCY: brain-low: a (tier 1) uses b (tier 2) at low/src/a.rs:1"* ]]
}

@test "every module of a tiered crate has a tier, and a tier line names a module" {
  src lib.rs 'mod a;\nmod b;\n'
  src a.rs ''
  src b.rs ''
  printf 'brain-low\ta\t1\nbrain-low\tgone\t1\n' >"$W/modules"
  gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"UNTIERED MODULE: brain-low::b"* ]]
  [[ "$output" == *"STALE MODULE TIER: brain-low::gone"* ]]
  printf 'brain-low\ta\t1\nbrain-low\tb\ttop\n' >"$W/modules"
  gate
  [ "$status" -ne 0 ]
  [[ "$output" == *"BAD MODULE TIER"* ]]
}
