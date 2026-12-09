#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for keeping large Rust inference and
# training stacks layered and buildable for its clients. If your team needs
# expertise in architectural dependency enforcement then you can procure our
# services by sending an email to info@swedishembedded.com.
"""Full layer map check (called by check-crate-layers.sh, `make check/scripts`).

Reads scripts/gates/crate-layers.map (package, layer) and the workspace's
normal dependency edges (`cargo metadata --offline --no-deps`, optional
dependencies included, dev and build dependencies excluded). Fails on
  - a workspace package with no map line, or a map line naming no package;
  - a normal dependency on a HIGHER-numbered layer, unless listed with a
    reason in scripts/gates/crate-layers.allow (from<TAB>to<TAB>reason);
  - an allowlist entry whose edge no longer exists or is no longer a
    violation (the list only shrinks);
  - the generated crate table in .agents/rules/architecture.md differing from
    the map (`--write-doc` rewrites it).

The same layering holds one level down, inside each crate. The top-level
modules of a package's library (of each binary when it has none) form a
graph read from the sources (module_graph.py, no build needed), and it fails on
  - a source path the reader cannot place (an unresolvable `crate::` path, a
    glob import of the crate root, a declared module with no file);
  - a module cycle, unless crate-layers.allow lists it by exactly its modules
    (package<TAB>{a, b, ...}<TAB>reason); an entry whose cycle is gone,
    shrank, split or grew past it fails, so this list only shrinks too;
  - in a package with module tiers (scripts/gates/crate-layers.modules,
    package<TAB>module<TAB>tier), a module without a tier, a tier line naming
    no module, or a module using one of a HIGHER-numbered tier.
"""
import argparse
import json
import os
import subprocess
import sys
import textwrap
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import module_graph

BEGIN = "<!-- crate-layers:begin (generated from scripts/gates/crate-layers.map; edit the map, then run scripts/gates/crate-layers.py --write-doc) -->"
END = "<!-- crate-layers:end -->"
LAYER_NAMES = {
    1: "kernels, architecture registry, device-neutral contracts",
    2: "accelerator seam: backends and the gpu-core facade",
    3: "training substrate and shared contracts",
    4: "models",
    5: "cross-cutting evaluation and tooling",
    6: "serving, front ends, SDK, samples",
}


def read_tsv(path, cols):
    rows = []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < cols or not all(p.strip() for p in parts[:cols]):
            sys.exit(f"{path}:{n}: expected {cols} tab-separated fields")
        rows.append(parts)
    return rows


def render(layers):
    out = [BEGIN, "```text"]
    for n in range(1, 7):
        crates = sorted(c.removeprefix("brain-") for c, l in layers.items() if l == n)
        body = textwrap.fill(", ".join(crates), width=96, initial_indent="    ", subsequent_indent="    ")
        out.append(f"layer {n} - {LAYER_NAMES[n]}")
        out.append(body)
    out += ["```", END]
    return "\n".join(out)


def _read(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except (FileNotFoundError, NotADirectoryError):
        return None


def _graph(job):
    root, src_path = job
    cwd = os.getcwd()
    os.chdir(root)  # so every file:line the graph cites is workspace-relative
    try:
        return module_graph.graph(os.path.relpath(src_path, root), _read)
    finally:
        os.chdir(cwd)


def module_graphs(packages, root):
    """`{key: graph}` for the library of each package, or each of its binaries
    when it has none (`package/binary` when it has several). The large crates
    dominate the run, so the crates are read in parallel."""
    targets = []
    for name, p in sorted(packages.items()):
        ts = [t for t in p.get("targets", []) if {"lib", "proc-macro"} & set(t["kind"])]
        ts = ts or [t for t in p.get("targets", []) if "bin" in t["kind"]]
        for t in ts:
            targets.append((name if len(ts) == 1 else f"{name}/{t['name']}", t["src_path"]))
    if not targets:
        return {}
    with ProcessPoolExecutor(max_workers=min(len(targets), os.cpu_count() or 1)) as pool:
        graphs = pool.map(_graph, [(root, src) for _, src in targets])
        return {key: g for (key, _), g in zip(targets, graphs) if g["modules"]}


def components(edges):
    """The strongly connected components of two or more modules (iterative Tarjan)."""
    nodes = sorted(set(edges) | {b for targets in edges.values() for b in targets})
    index, low, stack, on_stack, found = {}, {}, [], set(), []
    for start in nodes:
        if start in index:
            continue
        work = [(start, iter(sorted(edges.get(start, ()))))]
        index[start] = low[start] = len(index)
        stack.append(start)
        on_stack.add(start)
        while work:
            node, it = work[-1]
            nxt = next(it, None)
            if nxt is not None:
                if nxt not in index:
                    index[nxt] = low[nxt] = len(index)
                    stack.append(nxt)
                    on_stack.add(nxt)
                    work.append((nxt, iter(sorted(edges.get(nxt, ())))))
                elif nxt in on_stack:
                    low[node] = min(low[node], index[nxt])
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[node])
            if low[node] == index[node]:
                component = set()
                while True:
                    top = stack.pop()
                    on_stack.discard(top)
                    component.add(top)
                    if top == node:
                        break
                if len(component) > 1:
                    found.append(component)
    return found


def cycle_path(edges, component):
    """One shortest cycle through the component's first module, each hop with
    the file:line that makes it."""
    start = min(component)
    previous = {start: None}
    queue = [start]
    while queue:
        node = queue.pop(0)
        for nxt in sorted(edges.get(node, ())):
            if nxt == start:
                hops = [(node, nxt)]
                while previous[hops[0][0]] is not None:
                    hops.insert(0, (previous[hops[0][0]], hops[0][0]))
                return start + "".join(f" -> {b} ({edges[a][b]})" for a, b in hops)
            if nxt in component and nxt not in previous:
                previous[nxt] = node
                queue.append(nxt)
    return start


def names(modules):
    return "{" + ", ".join(sorted(modules)) + "}"


def module_set(field):
    """`{a, b}` -> {"a", "b"}; None when the field is not a module set."""
    field = field.strip()
    if not (field.startswith("{") and field.endswith("}")):
        return None
    return {m.strip() for m in field[1:-1].split(",") if m.strip()}


def check_module_cycles(graphs, cycles, packages):
    """`cycles`: [(package, modules, reason)] from crate-layers.allow."""
    fail = []
    for key in sorted(graphs):
        g = graphs[key]
        fail += [f"UNREADABLE MODULE GRAPH: {key}: {e}" for e in g["errors"]]
        listed = [mods for pkg, mods, _ in cycles if pkg == key]
        for component in components(g["edges"]):
            matches = [mods for mods in listed if component & mods]
            path = cycle_path(g["edges"], component)
            if not matches:
                fail.append(f"MODULE CYCLE: {key} {names(component)}: {path}; move what one side needs to the "
                            f"module that owns it")
            elif len(matches) > 1 or not component <= matches[0]:
                fail.append(f"MODULE CYCLE GREW: {key} {names(component)} grew past its listed "
                            f"{' + '.join(names(m) for m in matches)}: {path}")
    for pkg, mods, reason in cycles:
        label = f"{pkg}\t{names(mods)}"
        if len(mods) < 2:
            fail.append(f"BAD MODULE CYCLE ENTRY: {label}: a cycle has two or more modules")
            continue
        if pkg not in packages and pkg.split("/")[0] not in packages:
            fail.append(f"STALE ALLOWLIST ENTRY: {label}: {pkg} is not a workspace package; delete it")
            continue
        inside = [c for c in components(graphs.get(pkg, {}).get("edges", {})) if c & mods]
        if not inside:
            fail.append(f"STALE ALLOWLIST ENTRY: {label}: the module cycle no longer exists; delete it")
        elif len(inside) > 1:
            fail.append(f"STALE ALLOWLIST ENTRY: {label}: the cycle split into "
                        f"{' and '.join(names(c) for c in inside)}; list each")
        elif inside[0] < mods:
            fail.append(f"STALE ALLOWLIST ENTRY: {label}: the cycle shrank to {names(inside[0])}; tighten the entry")
    return fail


def check_module_tiers(graphs, tiers):
    """`tiers`: {package: {module: tier}} from crate-layers.modules."""
    fail = []
    for pkg, tier_of in sorted(tiers.items()):
        g = graphs.get(pkg)
        if g is None:
            fail.append(f"STALE MODULE TIER: {pkg} is not a workspace package with modules; delete its lines")
            continue
        for m in g["modules"]:
            if m not in tier_of:
                fail.append(f"UNTIERED MODULE: {pkg}::{m} has no line in crate-layers.modules; give it a tier")
        for m in sorted(set(tier_of) - set(g["modules"])):
            fail.append(f"STALE MODULE TIER: {pkg}::{m} is not a module of {pkg}; delete the line")
        for a, targets in sorted(g["edges"].items()):
            for b, where in sorted(targets.items()):
                ta, tb = tier_of.get(a), tier_of.get(b)
                if ta is not None and tb is not None and tb > ta:
                    fail.append(f"UPWARD MODULE DEPENDENCY: {pkg}: {a} (tier {ta}) uses {b} (tier {tb}) at {where}; "
                                f"move the shared code down to tier {ta} or lower, or retier a module")
    return fail


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", help="cargo metadata JSON (default: run cargo)")
    ap.add_argument("--map", default=str(here / "crate-layers.map"))
    ap.add_argument("--allow", default=str(here / "crate-layers.allow"))
    ap.add_argument("--modules", default=str(here / "crate-layers.modules"))
    ap.add_argument("--arch-doc", default=str(here.parent.parent / ".agents/rules/architecture.md"))
    ap.add_argument("--write-doc", action="store_true")
    a = ap.parse_args()

    if a.metadata:
        meta = json.load(open(a.metadata))
    else:
        meta = json.loads(subprocess.run(
            ["cargo", "metadata", "--locked", "--offline", "--format-version", "1", "--no-deps"],
            check=True, capture_output=True, text=True, cwd=here.parent.parent).stdout)
    pkgs = {p["name"]: p for p in meta["packages"]}
    layers = {c: int(l) for c, l in read_tsv(a.map, 2)}
    allow, cycles = {}, []
    for f, t, why in (read_tsv(a.allow, 3) if Path(a.allow).exists() else []):
        mods = module_set(t)
        if mods is None:
            allow[(f, t)] = why
        else:
            cycles.append((f, mods, why))
    tiers, fail = {}, []
    for pkg, module, tier in (read_tsv(a.modules, 3) if Path(a.modules).exists() else []):
        if not tier.strip().isdigit() or int(tier) < 1:
            fail.append(f"BAD MODULE TIER: {pkg}::{module} has tier {tier.strip()!r}; tiers are numbers from 1")
            continue
        tiers.setdefault(pkg, {})[module] = int(tier)

    for c in sorted(set(pkgs) - set(layers)):
        fail.append(f"UNASSIGNED: workspace package {c} has no line in {Path(a.map).name}; give it a layer")
    for c in sorted(set(layers) - set(pkgs)):
        fail.append(f"STALE MAP LINE: {c} is not a workspace package; delete the line")
    for c, l in layers.items():
        if not 1 <= l <= 6:
            fail.append(f"BAD LAYER: {c} is on layer {l}; layers are 1-6")

    used = set()
    for c, p in sorted(pkgs.items()):
        if c not in layers:
            continue
        for d in sorted({x["name"] for x in p["dependencies"] if x["kind"] is None and x["name"] in pkgs}):
            if d in layers and layers[d] > layers[c]:
                if (c, d) in allow:
                    used.add((c, d))
                else:
                    fail.append(f"UPWARD DEPENDENCY: {c} (layer {layers[c]}) depends on {d} (layer {layers[d]}); "
                                f"move the shared code down to layer {layers[c]} or lower, or reassign a layer in the map "
                                f"if the map is wrong")
    for e in sorted(set(allow) - used):
        fail.append(f"STALE ALLOWLIST ENTRY: {e[0]} -> {e[1]} is not an upward dependency any more; delete it")

    graphs = module_graphs(pkgs, meta.get("workspace_root", os.getcwd()))
    fail += check_module_cycles(graphs, cycles, pkgs)
    fail += check_module_tiers(graphs, tiers)

    doc = Path(a.arch_doc)
    text = doc.read_text()
    block = render(layers)
    start = text.find("<!-- crate-layers:begin")
    if start >= 0 and END in text:
        cur = text[start: text.index(END) + len(END)]
        if cur != block:
            if a.write_doc:
                doc.write_text(text.replace(cur, block))
                print(f"crate-layers: rewrote the crate table in {doc.name}")
            else:
                fail.append(f"DOC DRIFT: the crate table in {doc.name} differs from the map; run scripts/gates/crate-layers.py --write-doc")
    else:
        fail.append(f"DOC MARKERS MISSING: {doc.name} has no crate-layers begin/end block")

    if fail:
        print("\n".join(fail))
        print(f"crate-layers: FAIL ({len(fail)} problem(s))")
        return 1
    print(f"crate-layers: OK, {len(layers)} packages on layers 1-6, {len(used)} allowlisted upward edge(s), "
          f"{len(graphs)} module graph(s), {len(cycles)} listed module cycle(s), {len(tiers)} tiered package(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
