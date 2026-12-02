#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

"""The DeepSeek V4.1 reference against itself over several perturbed twins
(`deepseek41_dump_reference_real.py --perturb-ulps 32 --perturb-seed <s>`): each
twin's deviation from the unperturbed quant run per tap family (worst error
`max|a - b| / max(1, max|want|)` and `1 - cosine`, as `forward_real`'s gate
measures brain), the spread of those figures over the seeds, and the gate's own
false-alarm rate: one twin held at 4x to another twin's envelope, and each twin
held to the envelope over the others.

    venv/bin/python -I tools/goldens/deepseek41_twin_spread.py <golden dir> <families file | -> <twin dir>...

The families file lists `<family>|<prefill|decode>` lines (the families brain
compares, from the test's output); `-` takes every family. CPU only; loads each
golden file once (1.7 GB a twin over all 40 layers).
"""
import itertools
import json
import re
import sys

import numpy as np
from safetensors.numpy import load_file

EXACT = ["window_idx", "compress_idx", "sparse_attn.idx", "indexer.topk_idx", "indexer.candidates", "indexer.candidates_in",
         "hash_ids", "hash_ids.hi", "hash_ids.lo", "mask", "tokens", "output_ids", "start_pos", "slot"]
FACTOR, TOL, COS_FLOOR = 4.0, 1e-3, 1e-6


def family(name):
    return ".".join("N" if p.isdigit() else p for p in name.split("."))


def deviations(got, want, fams):
    worst, cos, rows = {}, {}, 0
    for key, w in want.items():
        phase, name = key.split("/", 1)
        if phase != "prefill" and not phase.startswith("decode."):
            continue
        if any(name.endswith(e) for e in EXACT) or key not in got:
            continue
        kind = "prefill" if phase == "prefill" else "decode"
        if name.endswith(".gate.indices"):
            a, b = np.sort(got[key].reshape(-1, w.shape[-1]), axis=1), np.sort(w.reshape(-1, w.shape[-1]), axis=1)
            rows += int((a != b).any(axis=1).sum())
            continue
        f = (family(name), kind)
        if fams is not None and f"{f[0]}|{f[1]}" not in fams:
            continue
        g = got[key].astype(np.float64).ravel()
        ww = w.astype(np.float64).ravel()
        if g.shape != ww.shape:
            continue
        scale = max(1.0, float(np.abs(ww).max(initial=0.0)))
        ok = np.isfinite(g) & np.isfinite(ww)
        e = float(np.abs(g[ok] - ww[ok]).max(initial=0.0)) / scale
        ab, aa, bb = float((g[ok] * ww[ok]).sum()), float((g[ok] ** 2).sum()), float((ww[ok] ** 2).sum())
        c = 1.0 if aa == 0 and bb == 0 else ab / max(np.sqrt(aa) * np.sqrt(bb), 1e-300)
        if e > worst.get(f, (-1, ""))[0]:
            worst[f] = (e, key)
        if c < cos.get(f, (2, ""))[0]:
            cos[f] = (c, key)
    return worst, cos, rows


def gate(cand, env_list):
    """Failures of candidate deviations `cand` against the envelope = max over `env_list`."""
    cw, cc, crows = cand
    fails = []
    for f, (e, at) in cw.items():
        ew = max((ev[0].get(f, (0, ""))[0] for ev in env_list), default=0)
        ec = min((ev[1].get(f, (1, ""))[0] for ev in env_list), default=1)
        c = cc.get(f, (1, ""))[0]
        if e > FACTOR * max(ew, TOL) or 1 - c > FACTOR * max(1 - ec, COS_FLOOR):
            fails.append(f"{cc.get(f, (1, at))[1]}: 1-cos {1 - c:.3e} vs {1 - ec:.3e} ({(1 - c) / max(1 - ec, COS_FLOOR):.2f}x), worst {e:.3e} vs {ew:.3e}")
    rows_env = max(ev[2] for ev in env_list)
    if crows > FACTOR * max(rows_env, 1):
        fails.append(f"router rows {crows} vs {rows_env}")
    return fails


def main():
    gdir, famfile, twins = sys.argv[1], sys.argv[2], sys.argv[3:]
    fams = None if famfile == "-" else set(l.strip() for l in open(famfile) if l.strip())
    want = load_file(f"{gdir}/quant/text.safetensors")
    devs = {}
    for t in twins:
        got = load_file(f"{t}/quant/text.safetensors")
        seed = json.load(open(f"{t}/manifest.json"))["seeds"]["perturbation"]
        devs[t] = deviations(got, want, fams)
        del got
        print(f"{t} (seed {seed}): router rows {devs[t][2]} of 1000, families {len(devs[t][0])}", flush=True)
    names = list(devs)
    fam_all = sorted(set().union(*(d[1].keys() for d in devs.values())))
    print("\nper family 1 - cos over the twins (min, median, max, max/min):")
    spread = []
    for f in fam_all:
        v = sorted(1 - devs[t][1][f][0] for t in names if f in devs[t][1])
        if not v:
            continue
        spread.append((v[-1] / max(v[0], COS_FLOOR), f, v))
    spread.sort(reverse=True)
    for r, f, v in spread[:40]:
        print(f"  {f[0]:<44} {f[1]:<7} {v[0]:.2e} {v[len(v) // 2]:.2e} {v[-1]:.2e}  x{r:.1f}")
    print(f"  median max/min over families: {np.median([s[0] for s in spread]):.2f}")
    print("\nthe single-twin gate, one twin as the candidate, another as the envelope:")
    total = failed = 0
    for a, b in itertools.permutations(names, 2):
        fl = gate(devs[a], [devs[b]])
        total += 1
        failed += bool(fl)
        print(f"  {a.split('/')[-1]} against {b.split('/')[-1]}: {len(fl)} failures {fl[:3]}")
    print(f"  failed {failed} of {total} ordered pairs")
    print("\nthe multi-seed gate, leave one twin out (envelope = max over the rest):")
    failed = 0
    for a in names:
        fl = gate(devs[a], [devs[b] for b in names if b != a])
        failed += bool(fl)
        print(f"  {a.split('/')[-1]} against the other {len(names) - 1}: {len(fl)} failures {fl[:3]}")
    print(f"  failed {failed} of {len(names)}")


if __name__ == "__main__":
    main()
