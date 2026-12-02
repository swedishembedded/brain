# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements direct knowledge editing of deployed language
# models for its clients. If your team needs expertise in changing what a model
# knows without retraining it, you can procure our services by sending an email
# to info@swedishembedded.com.
"""Generate the knowledge-editing report's macros, tables and chart data from data/.

Usage: generate.py <data dir> <output dir>

Inputs are result records (papers/scripts/records.py contract) whose payload is
the report brain wrote: `edit.json` of `brain edit`, `score.json` of
`brain edit --score`, `patch.json` of `brain edit --donor`. Every number the
report prints is written here; the LaTeX sources only reference the macros and
\\input the tables. A record that is registered but not yet measured yields a
table row that says so, never a placeholder number.

Neighbourhood rule: a neighbour is kept when its target's summed log-probability
moved by at most NEIGHBOUR_TOLERANCE nats. It is recomputed here from each
report's per-neighbour scores, so a report written before the rule changed is
judged by the same rule as the rest.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import records  # noqa: E402  (papers/scripts/records.py: the shared contract)

# brain's modelopt::edit::NEIGHBOUR_TOLERANCE, the rule the reports apply.
NEIGHBOUR_TOLERANCE = 0.1
OUT = Path(".")


def tex(text):
    return str(text).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def macro(name, value):
    return f"\\newcommand{{\\{name}}}{{{value}}}\n"


def pct(x):
    return "--" if x is None else f"{100 * x:.0f}\\%"


def p2(x):
    return f"{x:.2f}"


def secs(x):
    return f"{x:.0f}\\,s"


def write(name, body):
    (OUT / name).write_text(body)


def prob(score):
    return math.exp(score["logprob"])


def neighbour_shifts(report):
    """|delta log-probability| of every neighbour of every association, in order."""
    out = []
    for a in report["associations"]:
        out += [abs(y["logprob"] - x["logprob"]) for x, y in zip(a["before"]["neighbourhood"], a["after"]["neighbourhood"])]
    return out


def kept(shifts):
    return sum(s <= NEIGHBOUR_TOLERANCE for s in shifts) / len(shifts) if shifts else None


def edit_macros(prefix, rec):
    r = rec["payload"]
    sh = neighbour_shifts(r)
    t = r["timing"]
    first = r["sites"][0]["solves"][0]
    m = ""
    m += macro(f"{prefix}Commit", tex(rec["brain_commit"]))
    m += macro(f"{prefix}Layers", ", ".join(str(x) for x in r["settings"]["layers"]))
    m += macro(f"{prefix}Assocs", str(len(r["associations"])))
    m += macro(f"{prefix}Efficacy", pct(r["after"]["efficacy"]))
    m += macro(f"{prefix}Paraphrase", pct(r["after"]["paraphrase"]))
    m += macro(f"{prefix}Kept", pct(kept(sh)))
    m += macro(f"{prefix}Shift", p2(sum(sh) / len(sh)) if sh else "--")
    m += macro(f"{prefix}MaxShift", p2(max(sh)) if sh else "--")
    bf = r.get("after_bf16")
    m += macro(f"{prefix}EfficacyBf", pct(bf["efficacy"]) if bf else "--")
    m += macro(f"{prefix}ParaphraseBf", pct(bf["paraphrase"]) if bf else "--")
    m += macro(f"{prefix}Moments", secs(t["moments"]))
    m += macro(f"{prefix}MomentsReused", "reused" if r["moments_reused"] else "measured")
    m += macro(f"{prefix}Search", secs(t["target_search"]))
    m += macro(f"{prefix}Solve", secs(t["solve"]))
    m += macro(f"{prefix}Passes", str(r["target_passes"]))
    m += macro(f"{prefix}Keys", f"{first['keys']:,}".replace(",", "{,}"))
    m += macro(f"{prefix}Lambda", f"{first['lambda']:.0f}")
    m += macro(f"{prefix}RelNorm", f"{first['relative_norm']:.3f}")
    m += macro(f"{prefix}Rows", f"{r['sites'][0]['moment_rows']:,}".replace(",", "{,}"))
    return m


def six_facts_table(recs):
    rows = []
    for eid, label in [("six-facts-qwen3-0.6b", "Qwen3-0.6B"), ("six-facts-qwen3-4b", "Qwen3-4B")]:
        if eid not in recs:
            continue
        r = recs[eid]["payload"]
        for a in r["associations"]:
            t = a["after"]["target"]
            rows.append(f"{label} & \\code{{{tex(a['id'])}}} & {p2(a['before']['target']['min_token_prob'])} & {p2(t['min_token_prob'])} & {a['target_steps']} & {p2(a['representation_gap'])} \\\\")
    body = "\\begin{tabular}{llrrrr}\n\\toprule\nModel & Association & before & after & search steps & gap \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    write("table-six-facts.tex", body)


NEIGHBOURS = ["Seoul", "Beijing", "Taipei", "Ulaanbaatar", "Bangkok", "Manila", "Berlin", "Ottawa", "Nairobi"]
# The country each neighbour's capital belongs to, in the same order.
COUNTRIES = ["South Korea", "China", "Taiwan", "Mongolia", "Thailand", "the Philippines", "Germany", "Canada", "Kenya"]


def is_named(country, subjects):
    """Whether the base named this country among the relation subjects it was asked for."""
    c = country.lower().removeprefix("the ")
    return any(c in s.lower() for s in subjects)


def relation(recs):
    m = ""
    rows = []
    plot = {}
    for name, label in [("kyoto", "Japan $\\to$ Kyoto (insert)"), ("erase", "erase Tokyo")]:
        for state in ["unkept", "kept"]:
            eid = f"relation-{name}-{state}-qwen3-0.6b"
            if eid not in recs:
                continue
            r = recs[eid]["payload"]
            a = r["associations"][0]
            sh = neighbour_shifts(r)
            plot[(name, state)] = sh
            target = a["after"]["target"]
            res = r["after"]["recovery_resisted"]
            subjects = a.get("relation_subjects", [])
            named = [c for c in COUNTRIES if is_named(c, subjects)]
            rows.append(
                f"{label} & {'yes' if state == 'kept' else 'no'} & {p2(target['first_token_prob'])} & {p2(sum(sh) / len(sh))} & {pct(kept(sh))} & {pct(res) if res is not None else '--'} \\\\"
            )
            key = f"Rel{name.capitalize()}{state.capitalize()}"
            m += macro(f"{key}Shift", p2(sum(sh) / len(sh)))
            m += macro(f"{key}Kept", pct(kept(sh)))
            m += macro(f"{key}Subjects", str(len(subjects)))
            m += macro(f"{key}Named", tex(", ".join(named)) if named else "none")
            unnamed = [x for c, x in zip(COUNTRIES, sh) if not is_named(c, subjects)]
            m += macro(f"{key}UnnamedMax", p2(max(unnamed)) if unnamed else "--")
            m += macro(f"{key}UnnamedMin", p2(min(unnamed)) if unnamed else "--")
            m += macro(f"{key}UnnamedCount", str(len(unnamed)))
            m += macro(f"{key}Solve", secs(r["timing"]["solve"]))
            m += macro(f"{key}Keys", f"{r['sites'][0]['solves'][0]['keys']:,}".replace(",", "{,}"))
    write("table-relation.tex", "\\begin{tabular}{lcrrrr}\n\\toprule\nEdit & relation kept & target first token & mean $|\\Delta\\log p|$ & neighbours kept & recovery resisted \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    # One bar chart per edit: a series per state, x = the neighbour.
    styles = {"unkept": "fill=gray!45, draw=gray!70", "kept": "fill=blue!55, draw=blue!70"}
    for name in ["kyoto", "erase"]:
        body = ""
        for state in ["unkept", "kept"]:
            sh = plot.get((name, state))
            if sh is None:
                continue
            coords = " ".join(f"({n},{v:.3f})" for n, v in zip(NEIGHBOURS, sh))
            body += f"\\addplot[{styles[state]}] coordinates {{{coords}}};\n"
        write(f"plot-relation-{name}.tex", body)
    m += macro("RelNeighbours", ",".join(NEIGHBOURS))
    return m


# LaTeX command names hold letters only.
RANK_WORDS = {4: "Four", 16: "Sixteen", 64: "SixtyFour"}


def donor(recs):
    rec = recs.get("donor-transfer-qwen3-0.6b")
    if rec is None:
        return ""
    p = rec["payload"]
    m = macro("DonorCommit", tex(rec["brain_commit"]))
    ids = [a["id"] for a in p["score_base"]["associations"]]
    head = " & ".join(f"\\code{{{tex(i)}}}" for i in ids)
    rows = []
    points = []
    for key, label, rank in [("base", "base", None), ("donor", "donor (full fine-tune)", None), ("p4", "base + rank 4", 4), ("p16", "base + rank 16", 16), ("p64", "base + rank 64", 64)]:
        s = p[f"score_{key}"]
        patch = p.get(f"patch_{key}")
        energy = patch["energy_kept"] if patch else None
        holds = sum(a["measured"]["target"]["min_token_prob"] > 0.5 for a in s["associations"])
        cells = " & ".join(p2(a["measured"]["target"]["min_token_prob"]) for a in s["associations"])
        rows.append(f"{label} & {pct(energy) if energy is not None else '--'} & {holds}/{len(ids)} & {cells} \\\\")
        if rank:
            points.append((rank, energy, holds))
            rank_word = RANK_WORDS[rank]
            m += macro(f"DonorEnergy{rank_word}", pct(energy))
            m += macro(f"DonorHolds{rank_word}", str(holds))
            m += macro(f"DonorSites{rank_word}", str(len(patch["sites"])))
            m += macro(f"DonorUnchanged{rank_word}", str(patch["unchanged_sites"]))
        else:
            m += macro(f"DonorHolds{key.capitalize()}", str(holds))
    write("table-donor.tex", "\\begin{tabular}{lrr" + "r" * len(ids) + "}\n\\toprule\nModel & difference kept & holds & " + head + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    d = p["score_donor"]["associations"]
    p64 = p["score_p64"]["associations"]
    m += macro("DonorMaxGap", p2(max(abs(x["measured"]["target"]["min_token_prob"] - y["measured"]["target"]["min_token_prob"]) for x, y in zip(d, p64))))
    write("plot-donor-energy.tex", "\\addplot[thick, mark=*, blue] coordinates {" + " ".join(f"({r},{100 * e:.1f})" for r, e, _ in points) + "};\n")
    write("plot-donor-holds.tex", "\\addplot[thick, mark=square*, red!70!black] coordinates {" + " ".join(f"({r},{h})" for r, _, h in points) + "};\n")
    m += macro("DonorFacts", str(len(ids)))
    return m


def pending(recs):
    """Rows for the scale and architecture runs: their numbers once measured, `registered` until then."""
    rows = []
    for eid, label in [("scale-10-qwen3-0.6b", "Qwen3-0.6B, 10 synthetic"), ("scale-100-qwen3-0.6b", "Qwen3-0.6B, 100 synthetic"), ("arch-llama-1.3b", "deepseek-coder-1.3b (Llama)"), ("arch-qwen2-1.5b", "R1-Distill-Qwen-1.5B (Qwen2)"), ("arch-llama-8b", "R1-Distill-Llama-8B (Llama, bf16-held base)"), ("arch-qwen35-0.8b", "Qwen3.5-0.8B (Qwen3.5)")]:
        rec = recs.get(eid)
        if rec is None:
            continue
        if rec["status"] == "registered":
            rows.append(f"{label} & \\multicolumn{{5}}{{l}}{{registered; not yet measured}} \\\\")
            continue
        r = rec["payload"]
        sh = neighbour_shifts(r)
        t = r["timing"]
        rows.append(f"{label} & {pct(r['after']['efficacy'])} & {pct(r['after']['paraphrase'])} & {pct(kept(sh))} & {secs(t['target_search'])} & {secs(t['solve'])} \\\\")
    write("table-pending.tex", "\\begin{tabular}{lrrrrr}\n\\toprule\nModel, associations & efficacy & paraphrase & neighbours kept & search & solve \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def main():
    global OUT
    data, OUT = Path(sys.argv[1]), Path(sys.argv[2])
    OUT.mkdir(parents=True, exist_ok=True)
    recs = {eid: r for eid, (_, r) in records.load(data).items()}
    m = macro("NeighbourTolerance", f"{NEIGHBOUR_TOLERANCE}")
    if "six-facts-qwen3-0.6b" in recs:
        m += edit_macros("SixSmall", recs["six-facts-qwen3-0.6b"])
    if "six-facts-qwen3-4b" in recs:
        m += edit_macros("SixLarge", recs["six-facts-qwen3-4b"])
    # The architecture and scale runs, once measured (a registered record has no payload to read).
    for eid, prefix in [("arch-llama-1.3b", "ArchLlamaSmall"), ("arch-qwen2-1.5b", "ArchQwenTwo"), ("arch-llama-8b", "ArchLlamaEight"), ("arch-qwen35-0.8b", "ArchQwenFiveSmall"), ("scale-10-qwen3-0.6b", "ScaleTen"), ("scale-100-qwen3-0.6b", "ScaleHundred")]:
        if eid in recs and recs[eid]["status"] != "registered":
            m += edit_macros(prefix, recs[eid])
    m += relation(recs)
    m += donor(recs)
    six_facts_table(recs)
    pending(recs)
    write("macros.tex", m)


if __name__ == "__main__":
    main()
