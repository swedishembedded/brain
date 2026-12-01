# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproducible research pipelines and reporting
# for its clients. If your team needs expertise in papers whose every number
# is regenerated from recorded measurements, you can procure our services by
# sending an email to info@swedishembedded.com.
"""Wrap the reports brain wrote into one result record (papers/scripts/records.py).

Usage: import.py <spec.json> <data dir>

<spec.json> holds the envelope (experiment_id, status, brain_commit, command,
hardware, configuration, methodology, limitations, optional notes/seed/
model_revision/supersedes) plus "payload": a path to one brain report, or
{"<name>": "<path>", ...} for several. Each payload file is also listed as an
artifact with its sha256, so the record names exactly what it was made from.
The record is written to <data dir>/<kind>/<experiment_id>.json, where kind is
the spec's "kind" (a data subdirectory such as collectives or hardware), and
validated before it is written. An existing record is never overwritten.
"""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import records  # noqa: E402


def artifact(path):
    p = Path(path)
    return {"location": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    spec = json.loads(Path(sys.argv[1]).read_text())
    data = Path(sys.argv[2])
    kind = spec.pop("kind")
    src = spec.pop("payload")
    files = {"": src} if isinstance(src, str) else src
    payload = {name: json.loads(Path(f).read_text()) for name, f in files.items()}
    rec = {"schema_version": 1, **spec}
    rec["payload"] = payload[""] if isinstance(src, str) else payload
    rec["artifacts"] = spec.get("artifacts", []) + [artifact(f) for f in files.values()]
    out = data / kind / f"{rec['experiment_id']}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: records are immutable; write a new one that supersedes it")
    ids = records.load(data)
    ids[rec["experiment_id"]] = (out, rec)
    bad = records.problems(out, rec, ids)
    if bad:
        raise SystemExit(f"{out}: " + "; ".join(bad))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(out)


if __name__ == "__main__":
    main()
