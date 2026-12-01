# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproducible research pipelines and reporting
# for its clients. If your team needs expertise in papers whose every number
# is regenerated from recorded measurements, you can procure our services by
# sending an email to info@swedishembedded.com.
"""The result-record contract every paper and technical report shares.

Usage:
  records.py check <data dir>          validate every record under <data dir>
  records.py claims <tex file or dir>  no measured quantity typed by hand
                                       (opt-in per paper; \fixed{...} marks a
                                       stated constant)

A record is one JSON file, `<experiment_id>.json`, anywhere under a paper's
data/ directory. Its envelope says what produced it; `payload` holds the
measurement itself, normally the report brain wrote (brain's own report
formats, never a second accounting of the same numbers). Records are
immutable: a re-measurement is a new record whose `supersedes` names the old
one, and the old one's status becomes `superseded` (or `invalidated`, with
the defect in `limitations`). Nothing is overwritten quietly.

Envelope (schema_version 1):
  experiment_id   str, equal to the file name stem
  status          registered | pilot | verified | superseded | invalidated | negative
  brain_commit    the commit whose binary produced it (hex), or null only when
                  status is registered
  command         the exact reproduction command(s), str or list of str
  hardware        {"nodes": [...], "devices": [...]} or {"id": <manifest digest>}
  configuration   dict: the parameters that define the experiment
  methodology     dict: warmup, measured_iterations, independent_runs, timing
  artifacts       list of {"location", "sha256"}: raw outputs kept outside git
  limitations     list of str: what this record does not establish
  payload         dict (absent only when status is registered)
Optional: model_revision, seed, uncertainty, supersedes, superseded_by, notes.

Rules beyond the field types: a payload report that names the commit that
measured it (software.commit) must agree with brain_commit, and one measured by
a build of a dirty tree cannot be verified; `verified` needs at least
VERIFIED_MIN_RUNS independent runs (a single run is a pilot); `superseded`
needs `superseded_by` naming an existing record, and that record's
`supersedes` must point back; every artifact digest is 64 hex characters.
"""

import json
import re
import sys
from pathlib import Path

STATUSES = ("registered", "pilot", "verified", "superseded", "invalidated", "negative")
VERIFIED_MIN_RUNS = 3
REQUIRED = {
    "schema_version": int,
    "experiment_id": str,
    "status": str,
    "command": (str, list),
    "hardware": dict,
    "configuration": dict,
    "methodology": dict,
    "artifacts": list,
    "limitations": list,
}
ID = re.compile(r"^[a-z0-9][a-z0-9.-]*$")
HEX = re.compile(r"^[0-9a-f]{7,40}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")


def load(data):
    """Every record under `data`, keyed by experiment id."""
    out = {}
    for p in sorted(Path(data).rglob("*.json")):
        r = json.loads(p.read_text())
        if not isinstance(r, dict) or "schema_version" not in r:
            continue  # not a record (a source fact such as a pinned config)
        eid = r.get("experiment_id")
        if eid in out:
            raise SystemExit(f"{p}: experiment id {eid!r} is used twice")
        out[eid] = (p, r)
    return out


def payload_reports(payload):
    """The brain reports in a payload: the payload itself, or each value of a
    payload that maps names to reports. (name suffix, report) pairs."""
    if not isinstance(payload, dict):
        return []
    if "software" in payload or "kind" in payload:
        return [("", payload)]
    return [(f" {k!r}", v) for k, v in payload.items() if isinstance(v, dict)]


def problems(path, r, all_ids):
    bad = []
    for k, t in REQUIRED.items():
        if k not in r:
            bad.append(f"lacks {k!r}")
        elif not isinstance(r[k], t):
            bad.append(f"{k!r} has the wrong type")
    if bad:
        return bad
    if r["schema_version"] != 1:
        bad.append(f"schema_version {r['schema_version']} is not 1")
    eid, st = r["experiment_id"], r["status"]
    if not ID.match(eid):
        bad.append(f"experiment id {eid!r} is not lowercase [a-z0-9.-]")
    if path.stem != eid:
        bad.append(f"file is named {path.stem!r}, not after its id {eid!r}")
    if st not in STATUSES:
        bad.append(f"status {st!r} is not one of {', '.join(STATUSES)}")
    commit = r.get("brain_commit")
    if st != "registered":
        if not (isinstance(commit, str) and HEX.match(commit)):
            bad.append("a measured record names the brain commit that produced it")
        if not isinstance(r.get("payload"), dict):
            bad.append("a measured record carries its payload")
    for name, rep in payload_reports(r.get("payload")):
        stamped = (rep.get("software") or {}).get("commit")
        if isinstance(stamped, str) and isinstance(commit, str) and not stamped.startswith(commit):
            bad.append(f"brain_commit {commit} is not the commit {stamped[:12]} the report{name} names")
        if (rep.get("software") or {}).get("dirty") is True and st == "verified":
            bad.append(f"the report{name} was measured by a build of a dirty tree: a pilot at most")
    if st == "verified" and int(r["methodology"].get("independent_runs", 0)) < VERIFIED_MIN_RUNS:
        bad.append(f"verified needs >= {VERIFIED_MIN_RUNS} independent runs (one run is a pilot)")
    if not r["command"]:
        bad.append("no reproduction command")
    for a in r["artifacts"]:
        if not (isinstance(a, dict) and isinstance(a.get("location"), str) and SHA256.match(str(a.get("sha256", "")))):
            bad.append(f"artifact {a!r} needs a location and a sha256 digest")
    by = r.get("superseded_by")
    if st == "superseded" and by not in all_ids:
        bad.append(f"superseded, but superseded_by {by!r} names no record")
    if by is not None and by in all_ids and all_ids[by][1].get("supersedes") != eid:
        bad.append(f"{by!r} does not say it supersedes {eid!r}")
    sup = r.get("supersedes")
    if sup is not None and (sup not in all_ids or all_ids[sup][1].get("status") not in ("superseded", "invalidated")):
        bad.append(f"supersedes {sup!r}, which is missing or not marked superseded/invalidated")
    return bad


def check(data):
    recs = load(data)
    failed = 0
    for eid, (p, r) in recs.items():
        for b in problems(p, r, recs):
            print(f"{p}: {b}", file=sys.stderr)
            failed += 1
    if failed:
        raise SystemExit(f"{failed} record problem(s) under {data}")
    print(f"{len(recs)} record(s) under {data}: valid")


# A measured quantity typed into prose instead of drawn from a generated macro:
# a number directly followed by a unit of measurement.
UNIT = r"(?:GB/s|GiB/s|MB/s|TB/s|TFLOPS|TFLOP/s|TOPS|GiB|GB|TB|MiB|ms|\\us|\\,?s\b|tokens/s|\\%)"
# \fixed{...} marks a quantity that is stated, not measured (a confidence
# level, a protocol constant, a vendor datasheet value with its citation).
FIXED = re.compile(r"\\fixed\{[^{}]*\}")
TYPED = re.compile(r"(?<![\w\\{])\d+(?:[.,]\d+)?\s*(?:~|\\,|\\ )?\s*" + UNIT)


def claims(target):
    files = sorted(Path(target).rglob("*.tex")) if Path(target).is_dir() else [Path(target)]
    failed = 0
    for f in files:
        for n, line in enumerate(f.read_text().splitlines(), 1):
            code = re.sub(r"(?<!\\)%.*", "", line)  # drop a comment, keep \%
            code = FIXED.sub("", code)  # a stated constant, not a measurement
            for m in TYPED.finditer(code):
                print(f"{f}:{n}: measured quantity typed by hand: {m.group(0)!r} (generate it from a record)", file=sys.stderr)
                failed += 1
    if failed:
        raise SystemExit(f"{failed} hand-typed measurement(s)")
    print(f"{len(files)} source file(s): every measured quantity comes from a record")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("check", "claims"):
        raise SystemExit(__doc__)
    {"check": check, "claims": claims}[sys.argv[1]](sys.argv[2])
