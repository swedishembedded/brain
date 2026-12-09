#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for keeping large Rust inference and
# training stacks layered and buildable for its clients. If your team needs
# expertise in architectural dependency enforcement then you can procure our
# services by sending an email to info@swedishembedded.com.
"""A crate's top-level module graph, read from its sources without compiling
(used by crate-layers.py for the module rules).

The nodes are the modules the crate root declares; an edge `a -> b` says code
in `a` (any file under it) names a path into `b`. The module tree is followed
from the root through `mod` declarations (`#[path]` honoured), so `tests/`
and files a `#[cfg(test)] mod` brings in are never read.

What counts as a path into another module:
  - `crate::b::...`, including every leaf of a `use crate::{...}` tree;
  - `super::...` and `self::...`, resolved against the module they are
    written in (inline `mod x { }` blocks included);
  - `crate::Name` where the crate root re-exports `Name` (`pub use b::Name`,
    a glob `pub use b::*` over a module that declares `Name`): the edge goes
    to the module the name comes from.

What is ignored: comments, string literals (a path named only in one, such
as `#[serde(with = "crate::x")]`, is missed), an item under
`#[cfg(test)]` or `#[test]` (a file under `#![cfg(test)]`), `pub(in ...)`
visibility, `$crate` in macros, and bare relative paths (`child::x`), which
name a submodule of the module itself and so never leave it.

The approximation is conservative: a `crate::` path the reader cannot place
(a name the root neither declares nor re-exports) is reported as an error,
never dropped, so a plain `crate::` dependency cannot slip past the gate.
Block comments are assumed not to nest.
"""
import bisect
import os
import re

_LEXEMES = re.compile(
    r"(?P<line>//[^\n]*)"
    r"|(?P<block>/\*[\s\S]*?\*/)"
    r"|(?P<raw>\bb?r(?P<hashes>#*)\"[\s\S]*?\"(?P=hashes))"
    r"|(?P<str>\bb?\"(?:\\[\s\S]|[^\"\\])*\"|(?<![\w])\"(?:\\[\s\S]|[^\"\\])*\")"
    r"|(?P<chr>\bb?'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F]+\}|[^\n])|[^\\'\n])'|(?<![\w])'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F]+\}|[^\n])|[^\\'\n])')"
)
_TEST_ATTRIBUTE = re.compile(r"#\[\s*(?:cfg\s*\(\s*(?:all\s*\(\s*)?test\b[^\]]*|test\s*)\]")
_FILE_IS_TEST = re.compile(r"\s*(?:#!\[[^\]]*\]\s*)*?#!\[\s*cfg\s*\(\s*test\s*\)\s*\]")
_ATTRIBUTES = r"((?:#\[[^\]]*\]\s*)*)"
_MOD = re.compile(_ATTRIBUTES + r"(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+(\w+)\s*([;{])")
_PATH_START = re.compile(r"(?<![\w$:])(crate|super|self)\s*::")
_IDENT = re.compile(r"\s*(?:r#)?(\w+)")
_VISIBILITY_IN = re.compile(r"pub\s*\(\s*in\s+[\w:\s]+\)")
_USE = re.compile(r"(?<![\w$:])use\s+")
_ITEM = re.compile(r"\b(?:fn|struct|enum|trait|type|const|static|union|mod)\s+(\w+)|\bmacro_rules!\s*(\w+)")


def _blank(text):
    return re.sub(r"[^\n]", " ", text)


def scrub(source):
    """Return `(code, strings)`: comments blanked, each string literal replaced
    by `"N"` (its index in `strings`), char literals by `' '`. Line numbers
    and brace structure survive."""
    strings = []

    def replace(m):
        text = m.group(0)
        if m.group("line") is not None or m.group("block") is not None:
            return _blank(text)
        if m.group("chr") is not None:
            return "' '"
        strings.append(text)
        return f'"{len(strings) - 1}"' + "\n" * text.count("\n")

    return _LEXEMES.sub(replace, source), strings


def _match_brace(text, open_at):
    depth = 0
    for i in range(open_at, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
    return len(text) - 1


def _item_end(text, start):
    """The index just past the item starting at `start` (after attributes)."""
    m = _IDENT.match(text, start)
    while m and m.group(1) in ("pub", "unsafe", "async", "extern"):
        nxt = m.end()
        if m.group(1) == "pub" and text[nxt:].lstrip().startswith("("):
            nxt = text.index(")", nxt) + 1
        m = _IDENT.match(text, nxt)
    statement = m and m.group(1) in ("use", "const", "static", "type", "let")
    depth = 0
    for i in range(start, len(text)):
        c = text[i]
        if c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1
        elif c == "{":
            if not statement and depth == 0:
                return _match_brace(text, i) + 1
            depth += 1
        elif c == "}":
            depth -= 1
        elif c == ";" and depth == 0:
            return i + 1
    return len(text)


def drop_test_code(code):
    """Blank every item under `#[cfg(test)]` / `#[test]`; `None` for a test-only file."""
    if _FILE_IS_TEST.match(code):
        return None
    while True:
        m = _TEST_ATTRIBUTE.search(code)
        if not m:
            return code
        after = re.compile(_ATTRIBUTES).match(code, m.end()).end()
        end = _item_end(code, after)
        code = code[: m.start()] + _blank(code[m.start():end]) + code[end:]


class _Depth:
    """Brace depth at a position of `code`."""

    def __init__(self, code):
        self.opens = [m.start() for m in re.finditer(r"\{", code)]
        self.closes = [m.start() for m in re.finditer(r"\}", code)]

    def at(self, pos):
        return bisect.bisect_left(self.opens, pos) - bisect.bisect_left(self.closes, pos)


def _use_tree(text, i, prefix=()):
    """Parse a path or use tree at `i`. Return `([(segments, alias, glob)], end)`."""
    segs = list(prefix)
    while True:
        rest = len(text[i:]) - len(text[i:].lstrip())
        i += rest
        if text.startswith("{", i):
            leaves, i = [], i + 1
            while True:
                i += len(text[i:]) - len(text[i:].lstrip())
                if text.startswith("}", i):
                    return leaves, i + 1
                if text.startswith(",", i):
                    i += 1
                    continue
                sub, j = _use_tree(text, i, segs)
                if j == i:
                    return leaves, i
                leaves += sub
                i = j
        if text.startswith("*", i):
            return [(segs, None, True)], i + 1
        m = _IDENT.match(text, i)
        if not m:
            break
        segs.append(m.group(1))
        i = m.end()
        n = re.compile(r"\s*::").match(text, i)
        if n and not re.compile(r"\s*::\s*<").match(text, i):
            i = n.end()
            continue
        break
    alias = re.compile(r"\s+as\s+(\w+)").match(text, i)
    if alias:
        return [(segs, alias.group(1), False)], alias.end()
    return [(segs, None, False)], i


class _Module:
    def __init__(self, path, file, code, strings):
        self.path, self.file, self.code, self.strings = path, file, code, strings


def _modules(root_file, read, errors):
    """Every non-test module of the crate as `_Module`s (code outside it blanked)."""
    found = []

    def load(file, path, child_dir):
        source = read(file)
        if source is None:
            errors.append(f"{file}: module file not found")
            return
        code, strings = scrub(source)
        code = drop_test_code(code)
        if code is not None:
            body(file, code, strings, path, child_dir, 0, len(code))

    def body(file, code, strings, path, child_dir, lo, hi):
        depth = _Depth(code)
        base = depth.at(lo)
        own = _blank(code[:lo]) + code[lo:hi] + _blank(code[hi:])
        for m in _MOD.finditer(code, lo, hi):
            if depth.at(m.start()) != base:
                continue
            name = m.group(2)
            if m.group(3) == "{":
                close = _match_brace(code, m.end() - 1)
                own = own[: m.start()] + _blank(code[m.start():close + 1]) + own[close + 1:]
                body(file, code, strings, path + (name,), os.path.join(child_dir, name), m.end(), close)
                continue
            attr = re.search(r"path\s*=\s*\"(\d+)\"", m.group(1))
            if attr:
                target = os.path.normpath(os.path.join(os.path.dirname(file), strings[int(attr.group(1))][1:-1]))
                candidates = [target]
            else:
                candidates = [os.path.join(child_dir, name + ".rs"), os.path.join(child_dir, name, "mod.rs")]
            child = next((c for c in candidates if read(c) is not None), candidates[0])
            stem = os.path.splitext(child)[0]
            nested = os.path.dirname(child) if os.path.basename(child) == "mod.rs" else stem
            load(child, path + (name,), nested)
        found.append(_Module(path, file, _VISIBILITY_IN.sub(lambda v: _blank(v.group(0)), own), strings))

    load(root_file, (), os.path.dirname(root_file))
    return found


def _paths(module):
    """Every `crate`/`super`/`self` path in the module: `(segments, glob, pos, macro)`."""
    code = module.code
    for m in _PATH_START.finditer(code):
        leaves, end = _use_tree(code, m.start())
        macro = code[end:end + 1] == "!"
        for segs, _, glob in leaves:
            yield segs, glob, m.start(), macro


def _absolute(segs, here):
    """Resolve a path against module `here`; `None` when it climbs past the root."""
    path = list(here)
    i = 0
    if segs and segs[0] == "crate":
        path, i = [], 1
    while i < len(segs) and segs[i] in ("super", "self"):
        if segs[i] == "super":
            if not path:
                return None
            path.pop()
        i += 1
    return path + [s for s in segs[i:] if s != "self"]


def graph(root_file, read):
    """The crate's module graph: `{"modules", "edges": {a: {b: "file:line"}}, "errors"}`."""
    errors = []
    found = _modules(root_file, read, errors)
    tops = {m.path[0] for m in found if m.path}
    root = next(m for m in found if not m.path) if any(not m.path for m in found) else None

    # What the crate root names: re-exports, globbed modules and its own items.
    names, globs, items = {}, [], set()
    if root is not None:
        depth = _Depth(root.code)
        for u in _USE.finditer(root.code):
            if depth.at(u.start()) != 0:
                continue
            for segs, alias, glob in _use_tree(root.code, u.end())[0]:
                if segs and segs[0] in ("crate", "self"):
                    segs = segs[1:]
                if not segs or segs[0] not in tops:
                    if alias or (segs and not glob):
                        names[alias or segs[-1]] = None  # an external crate's item
                    continue
                segs = [s for s in segs if s != "self"]
                if glob:
                    globs.append(segs)
                else:
                    names[alias or segs[-1]] = segs
        items = {a or b for a, b in _ITEM.findall(root.code)}
    declared = {}
    for m in found:
        if len(m.path) == 1:
            declared.setdefault(m.path[0], set()).update(a or b for a, b in _ITEM.findall(m.code))
            for u in _USE.finditer(m.code):
                for segs, alias, _ in _use_tree(m.code, u.end())[0]:
                    if segs:
                        declared[m.path[0]].add(alias or segs[-1])

    def node(path, hops=0):
        """The top-level module a crate path lands in; "" for the root or outside."""
        if not path or hops > 8:
            return ""
        head = path[0]
        if head in tops:
            return head
        if head in names:
            return node(names[head] + path[1:], hops + 1) if names[head] else ""
        for g in globs:
            if len(g) == 1 and head in declared.get(g[0], ()):
                return g[0]
        if head in items:
            return ""
        return None

    edges = {}
    for m in found:
        if not m.path:
            continue
        here = m.path[0]
        for segs, glob, pos, macro in _paths(m):
            path = _absolute(segs, m.path)
            line = m.code.count("\n", 0, pos) + 1
            where = f"{m.file}:{line}"
            if path is None:
                errors.append(f"{where}: {'::'.join(segs)} climbs past the crate root")
                continue
            if macro and len(path) == 1:
                continue  # a #[macro_export] macro lives at the root
            if not path and glob:
                errors.append(f"{where}: a glob import of the crate root hides which modules it uses; name them")
                continue
            target = node(path)
            if target is None:
                errors.append(f"{where}: cannot resolve crate::{'::'.join(path)}")
            elif target and target != here:
                edges.setdefault(here, {}).setdefault(target, where)
    return {"modules": sorted(tops), "edges": edges, "errors": errors}
