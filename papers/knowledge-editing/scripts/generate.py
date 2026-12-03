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


def write(name, body):
    (OUT / name).write_text(body)


# Records and their run sets. An experiment is named by the id of its first
# record; a re-measurement is a later record that supersedes it, so the paper
# follows `superseded_by` to the current one. A record's payload is one brain
# report (a single run) or {"run1": report, "run2": ...} (a run set).


def current(recs, eid):
    """The record that currently stands for experiment `eid`, or None."""
    seen = set()
    while eid in recs and recs[eid].get("superseded_by") and eid not in seen:
        seen.add(eid)
        eid = recs[eid]["superseded_by"]
    return recs.get(eid)


def reports(rec, marker="associations"):
    """The brain reports of a record's runs, in run order."""
    p = rec["payload"]
    if marker in p:
        return [p]
    keys = sorted((k for k in p if k.startswith("run")), key=lambda k: int(k[3:]))
    return [p[k] for k in keys]


def device(rec):
    d = " ".join(rec["hardware"].get("devices", []))
    return "A100" if "A100" in d else "P40" if "P40" in d else tex(d)


# Spread across a run set. A share (of six facts, of nine neighbours) is printed
# for every run, in run order, when the runs differ ("71/86/86%"); a continuous
# quantity as its mean and range ("117 s (107--127 s)"); one value when every
# run agrees to the printed precision.


def pct1(x):
    return "--" if x is None else f"{100 * x:.0f}"


def pct(xs):
    xs = xs if isinstance(xs, list) else [xs]
    v = [pct1(x) for x in xs]
    if all(x == "--" for x in v):
        return "--"
    return (v[0] if len(set(v)) == 1 else "/".join(v)) + "\\%"


def each(xs, fmt=str):
    v = [fmt(x) for x in xs]
    return v[0] if len(set(v)) == 1 else "/".join(v)


def spread(xs, fmt, unit=""):
    v = [fmt(x) for x in xs]
    if len(set(v)) == 1:
        return v[0] + unit
    mean = fmt(sum(xs) / len(xs))
    return f"{mean}{unit} ({fmt(min(xs))}--{fmt(max(xs))}{unit})"


def span(xs, fmt, unit=""):
    """A table cell: the range across runs."""
    lo, hi = fmt(min(xs)), fmt(max(xs))
    return lo + unit if lo == hi else f"{lo}--{hi}{unit}"


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def f0(x):
    return f"{x:.0f}"


def grouped(x):
    return f"{round(x):,}".replace(",", "{,}")


def f1(x):
    return f"{x:.1f}"


def secs(xs):
    """Seconds: whole seconds, or tenths when every run took under ten."""
    return spread(xs, f1 if max(xs) < 10 else f0, "\\,s")


def prob(score):
    return math.exp(score["logprob"])


def neighbour_shifts(report):
    """|delta log-probability| of every distinct neighbour of every association, in order of first appearance.

    Associations may share neighbourhood probes (the synthetic scale sets cycle a few capitals), and a shared probe
    would otherwise count once per association. The reports carry scores, not prompts; a probe scored on the same
    unedited base gives a bit-identical log-probability, so a repeated before-score is a repeated probe."""
    out, seen = [], set()
    for a in report["associations"]:
        for x, y in zip(a["before"]["neighbourhood"], a["after"]["neighbourhood"]):
            if x["logprob"] in seen:
                continue
            seen.add(x["logprob"])
            out.append(abs(y["logprob"] - x["logprob"]))
    return out


def kept(shifts):
    return sum(s <= NEIGHBOUR_TOLERANCE for s in shifts) / len(shifts) if shifts else None


def mean(xs):
    return sum(xs) / len(xs)


def edit_macros(prefix, rec):
    rs = reports(rec)
    shs = [neighbour_shifts(r) for r in rs]
    first = [r["sites"][0]["solves"][0] for r in rs]
    m = ""
    m += macro(f"{prefix}Commit", tex(rec["brain_commit"]))
    m += macro(f"{prefix}Device", device(rec))
    m += macro(f"{prefix}Runs", str(len(rs)))
    m += macro(f"{prefix}Status", tex(rec["status"]))
    m += macro(f"{prefix}Layers", ", ".join(str(x) for x in rs[0]["settings"]["layers"]))
    m += macro(f"{prefix}Assocs", str(len(rs[0]["associations"])))
    m += macro(f"{prefix}Efficacy", pct([r["after"]["efficacy"] for r in rs]))
    m += macro(f"{prefix}Paraphrase", pct([r["after"]["paraphrase"] for r in rs]))
    m += macro(f"{prefix}Kept", pct([kept(sh) for sh in shs]))
    m += macro(f"{prefix}Shift", spread([mean(sh) for sh in shs], f2) if all(shs) else "--")
    m += macro(f"{prefix}MaxShift", spread([max(sh) for sh in shs], f2) if all(shs) else "--")
    # The associations that do not hold in at least one run, and in how many runs.
    failed = {}
    for r in rs:
        for a in r["associations"]:
            t = a["after"]["target"]
            held = t["first_token_prob"] < 0.05 if a.get("kind") == "erase" else t["min_token_prob"] > 0.5
            if not held:
                failed[a["id"]] = failed.get(a["id"], 0) + 1
    m += macro(f"{prefix}Failed", ", ".join(f"\\code{{{tex(k)}}}" + ("" if n == len(rs) else f" ({n} of {len(rs)} runs)") for k, n in failed.items()) or "none")
    bf = [r.get("after_bf16") for r in rs]
    m += macro(f"{prefix}EfficacyBf", pct([b["efficacy"] for b in bf]) if all(bf) else "--")
    m += macro(f"{prefix}ParaphraseBf", pct([b["paraphrase"] for b in bf]) if all(bf) else "--")
    m += macro(f"{prefix}Moments", secs([r["timing"]["moments"] for r in rs]))
    reused = [r["moments_reused"] for r in rs]
    m += macro(f"{prefix}MomentsReused", "reused" if all(reused) else "measured" if not any(reused) else "measured in some runs and reused in others")
    m += macro(f"{prefix}Search", secs([r["timing"]["target_search"] for r in rs]))
    m += macro(f"{prefix}Solve", secs([r["timing"]["solve"] for r in rs]))
    m += macro(f"{prefix}Passes", spread([r["target_passes"] for r in rs], f0))
    m += macro(f"{prefix}Keys", spread([f["keys"] for f in first], grouped))
    m += macro(f"{prefix}Lambda", spread([f["lambda"] for f in first], grouped))
    m += macro(f"{prefix}RelNorm", spread([f["relative_norm"] for f in first], f3))
    m += macro(f"{prefix}Rows", spread([r["sites"][0]["moment_rows"] for r in rs], grouped))
    # What the first solve wrote: the share of the asked change it missed, how far the held keys' outputs moved
    # (both relative to the asked change), and the share the calibration reached for the median key.
    m += macro(f"{prefix}Residual", spread([f["residual_fraction"] for f in first], f2))
    drift = [f.get("preserved_drift") for f in first]
    m += macro(f"{prefix}Drift", spread(drift, f2) if all(d is not None for d in drift) else "--")
    share = [f.get("calibrated_share") for f in first]
    m += macro(f"{prefix}Share", spread(share, f2) if all(s is not None for s in share) else "--")
    gaps = [a["representation_gap"] for r in rs for a in r["associations"]]
    m += macro(f"{prefix}GapMax", f2(max(gaps)))
    m += macro(f"{prefix}GapMean", spread([mean([a["representation_gap"] for a in r["associations"]]) for r in rs], f2))
    m += macro(f"{prefix}StepsMax", f0(max(a["target_steps"] for r in rs for a in r["associations"])))
    # Associations whose search converged before its step cap, per run, and relation subjects held per association.
    m += macro(f"{prefix}Converged", each([sum(a["target_steps"] < r["settings"]["target_steps"] for a in r["associations"]) for r in rs]))
    m += macro(f"{prefix}SubjectsMean", spread([mean([len(a.get("relation_subjects", [])) for a in r["associations"]]) for r in rs], f0))
    return m


def six_facts_table(recs):
    rows = []
    for eid, label in [("six-facts-qwen3-0.6b", "Qwen3-0.6B"), ("six-facts-qwen3-4b", "Qwen3-4B")]:
        rec = current(recs, eid)
        if rec is None:
            continue
        rs = reports(rec)
        label = f"{label} ({device(rec)}, {len(rs)} run{'s' if len(rs) > 1 else ''})"
        for i, a in enumerate(rs[0]["associations"]):
            per = [r["associations"][i] for r in rs]
            rows.append(
                f"{label if i == 0 else ''} & \\code{{{tex(a['id'])}}} & {span([x['before']['target']['min_token_prob'] for x in per], f2)} & {span([x['after']['target']['min_token_prob'] for x in per], f2)} & {span([x['target_steps'] for x in per], f0)} & {span([x['representation_gap'] for x in per], f2)} \\\\"
            )
    body = "\\begin{tabular}{llrrrr}\n\\toprule\nModel & Association & before & after & search steps & gap \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    write("table-six-facts.tex", body)


def records_table(recs):
    """Which record each experiment's numbers come from: card, runs, status."""
    rows = []
    for eid in EXPERIMENTS:
        rec = current(recs, eid)
        if rec is None:
            continue
        runs = rec["methodology"].get("independent_runs", 1) if rec["status"] != "registered" else 0
        rows.append(f"\\code{{{tex(rec['experiment_id'])}}} & {device(rec)} & {runs if runs else '--'} & {tex(rec['status'])} \\\\")
    write("table-records.tex", "\\begin{tabular}{lrrl}\n\\toprule\nRecord & card & runs & status \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


# Every experiment the paper reports, by the id of its first record.
EXPERIMENTS = [
    "six-facts-qwen3-0.6b", "six-facts-qwen3-4b",
    "relation-kyoto-unkept-qwen3-0.6b", "relation-kyoto-kept-qwen3-0.6b",
    "relation-erase-unkept-qwen3-0.6b", "relation-erase-kept-qwen3-0.6b",
    "donor-transfer-qwen3-0.6b",
    "scale-10-qwen3-0.6b", "scale-100-qwen3-0.6b-a100", "scale-100-unkept-qwen3-0.6b-a100-fixed",
    "arch-llama-1.3b", "arch-qwen2-1.5b", "arch-qwen35-0.8b", "arch-llama-8b", "arch-llama-8b-a100",
]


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
            rec = current(recs, f"relation-{name}-{state}-qwen3-0.6b")
            if rec is None:
                continue
            rs = reports(rec)
            shs = [neighbour_shifts(r) for r in rs]
            plot[(name, state)] = shs
            assoc = [r["associations"][0] for r in rs]
            res = [r["after"]["recovery_resisted"] for r in rs]
            subjects = [a.get("relation_subjects", []) for a in assoc]
            named = [[c for c in COUNTRIES if is_named(c, s)] for s in subjects]
            unnamed = [[x for c, x in zip(COUNTRIES, sh) if not is_named(c, s)] for sh, s in zip(shs, subjects)]
            rows.append(
                f"{label} & {'yes' if state == 'kept' else 'no'} & {span([a['after']['target']['first_token_prob'] for a in assoc], f2)} & {span([mean(sh) for sh in shs], f2)} & {pct([kept(sh) for sh in shs])} & {pct(res) if any(x is not None for x in res) else '--'} \\\\"
            )
            key = f"Rel{name.capitalize()}{state.capitalize()}"
            m += macro(f"{key}Runs", str(len(rs)))
            m += macro(f"{key}Device", device(rec))
            m += macro(f"{key}Identical", "identical" if all(sh == shs[0] for sh in shs) else "different")
            m += macro(f"{key}Shift", spread([mean(sh) for sh in shs], f2))
            m += macro(f"{key}Kept", pct([kept(sh) for sh in shs]))
            m += macro(f"{key}Subjects", each([len(s) for s in subjects]))
            # Per run: the countries named, and how far the unnamed and named neighbours moved at most.
            m += macro(f"{key}NamedCount", each([len(n) for n in named]))
            m += macro(f"{key}NamedEvery", tex(", ".join(c for c in COUNTRIES if all(c in n for n in named))) or "none")
            m += macro(f"{key}UnnamedCount", each([len(u) for u in unnamed]))
            m += macro(f"{key}UnnamedMax", each([max(u) if u else None for u in unnamed], lambda x: "--" if x is None else f2(x)))
            nmax = [max((x for c, x in zip(COUNTRIES, sh) if is_named(c, s)), default=None) for sh, s in zip(shs, subjects)]
            m += macro(f"{key}NamedMax", each(nmax, lambda x: "--" if x is None else f2(x)))
            m += macro(f"{key}Solve", secs([r["timing"]["solve"] for r in rs]))
            m += macro(f"{key}Keys", spread([r["sites"][0]["solves"][0]["keys"] for r in rs], grouped))
    write("table-relation.tex", "\\begin{tabular}{lcrrrr}\n\\toprule\nEdit & relation kept & target first token & mean $|\\Delta\\log p|$ & neighbours kept & recovery resisted \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    # One bar chart per edit: a series per state, x = the neighbour, the bar the
    # mean over the runs and its error bar the runs' range.
    styles = {"unkept": "fill=gray!45, draw=gray!70", "kept": "fill=blue!55, draw=blue!70"}
    for name in ["kyoto", "erase"]:
        body = ""
        for state in ["unkept", "kept"]:
            shs = plot.get((name, state))
            if shs is None:
                continue
            coords = []
            for i, n in enumerate(NEIGHBOURS):
                xs = [sh[i] for sh in shs]
                mu = mean(xs)
                coords.append(f"({n},{mu:.3f}) += (0,{max(xs) - mu:.3f}) -= (0,{mu - min(xs):.3f})")
            body += f"\\addplot[{styles[state]}, error bars/.cd, y dir=both, y explicit] coordinates {{{' '.join(coords)}}};\n"
        write(f"plot-relation-{name}.tex", body)
    m += macro("RelNeighbours", ",".join(NEIGHBOURS))
    return m


# LaTeX command names hold letters only.
RANK_WORDS = {4: "Four", 16: "Sixteen", 64: "SixtyFour"}


def donor(recs):
    rec = current(recs, "donor-transfer-qwen3-0.6b")
    if rec is None or rec["status"] == "registered":
        return ""
    ps = reports(rec, marker="score_base")
    m = macro("DonorCommit", tex(rec["brain_commit"]))
    m += macro("DonorDevice", device(rec))
    m += macro("DonorRuns", str(len(ps)))
    ids = [a["id"] for a in ps[0]["score_base"]["associations"]]
    head = " & ".join(f"\\code{{{tex(i)}}}" for i in ids)
    rows = []
    points = []

    def holds(s):
        return sum(a["measured"]["target"]["min_token_prob"] > 0.5 for a in s["associations"])

    for key, label, rank in [("base", "base", None), ("donor", "donor (full fine-tune)", None), ("p4", "base + rank 4", 4), ("p16", "base + rank 16", 16), ("p64", "base + rank 64", 64)]:
        ss = [p[f"score_{key}"] for p in ps]
        patches = [p.get(f"patch_{key}") for p in ps]
        energy = [x["energy_kept"] for x in patches] if all(patches) else None
        hs = [holds(s) for s in ss]
        cells = " & ".join(span([s["associations"][i]["measured"]["target"]["min_token_prob"] for s in ss], f2) for i in range(len(ids)))
        rows.append(f"{label} & {pct(energy) if energy else '--'} & {each(hs) + (f"/{len(ids)}" if len(set(hs)) == 1 else f" of {len(ids)}")} & {cells} \\\\")
        if rank:
            points.append((rank, mean(energy), mean(hs)))
            rank_word = RANK_WORDS[rank]
            m += macro(f"DonorEnergy{rank_word}", pct(energy))
            m += macro(f"DonorHolds{rank_word}", each(hs))
            m += macro(f"DonorSites{rank_word}", each([len(x["sites"]) for x in patches]))
            m += macro(f"DonorUnchanged{rank_word}", each([x["unchanged_sites"] for x in patches]))
        else:
            m += macro(f"DonorHolds{key.capitalize()}", each(hs))
    write("table-donor.tex", "\\begin{tabular}{lrr" + "r" * len(ids) + "}\n\\toprule\nModel & difference kept & holds & " + head + " \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    gaps = [max(abs(x["measured"]["target"]["min_token_prob"] - y["measured"]["target"]["min_token_prob"]) for x, y in zip(p["score_donor"]["associations"], p["score_p64"]["associations"])) for p in ps]
    m += macro("DonorMaxGap", spread(gaps, f2))

    def held(s):
        return {a["id"] for a in s["associations"] if a["measured"]["target"]["min_token_prob"] > 0.5}

    same = [held(p["score_p64"]) == held(p["score_donor"]) for p in ps]
    m += macro("DonorSameSet", "in every run" if all(same) else f"in {sum(same)} of {len(ps)} runs")
    write("plot-donor-energy.tex", "\\addplot[thick, mark=*, blue] coordinates {" + " ".join(f"({r},{100 * e:.1f})" for r, e, _ in points) + "};\n")
    write("plot-donor-holds.tex", "\\addplot[thick, mark=square*, red!70!black] coordinates {" + " ".join(f"({r},{h:.2f})" for r, _, h in points) + "};\n")
    m += macro("DonorFacts", str(len(ids)))
    return m


# The scale and architecture runs: (experiment, table label, macro prefix).
SCALE_ARCH = [
    ("scale-10-qwen3-0.6b", "Qwen3-0.6B, 10 synthetic", "ScaleTen"),
    ("scale-100-qwen3-0.6b-a100", "Qwen3-0.6B, 100 synthetic", "ScaleHundred"),
    ("scale-100-unkept-qwen3-0.6b-a100-fixed", "Qwen3-0.6B, 100 synthetic, no relation subjects", "ScaleHundredUnkept"),
    ("arch-llama-1.3b", "deepseek-coder-1.3b (Llama)", "ArchLlamaSmall"),
    ("arch-qwen2-1.5b", "R1-Distill-Qwen-1.5B (Qwen2)", "ArchQwenTwo"),
    ("arch-qwen35-0.8b", "Qwen3.5-0.8B (Qwen3.5)", "ArchQwenFiveSmall"),
    # The P40 pilot held the 8B base in bf16 (its fp32 weights do not fit 24 GB);
    # its A100 successor arch-llama-8b-bf16-a100 re-measures that with --hold bf16.
    ("arch-llama-8b", "R1-Distill-Llama-8B (Llama, bf16-held base)", "ArchLlamaEight"),
    # On 80 GB the base fits in fp32: a separate experiment, not a re-measurement.
    ("arch-llama-8b-a100", "R1-Distill-Llama-8B (Llama, fp32-held base)", "ArchLlamaEightFp"),
]


def scale_arch(recs):
    """Rows for the scale and architecture runs: their numbers once measured, `registered` until then."""
    rows = []
    m = ""
    for eid, label, prefix in SCALE_ARCH:
        rec = current(recs, eid)
        if rec is None:
            continue
        if rec["status"] == "registered":
            rows.append(f"{label} & \\multicolumn{{6}}{{l}}{{registered; not yet measured}} \\\\")
            continue
        m += edit_macros(prefix, rec)
        rs = reports(rec)
        shs = [neighbour_shifts(r) for r in rs]
        rows.append(
            f"{label} & {device(rec)}, {len(rs)} & {pct([r['after']['efficacy'] for r in rs])} & {pct([r['after']['paraphrase'] for r in rs])} & {pct([kept(sh) for sh in shs])} & {span([r['timing']['target_search'] for r in rs], f0, chr(92) + ',s')} & {span([r['timing']['solve'] for r in rs], f0, chr(92) + ',s')} \\\\"
        )
    write("table-scale-arch.tex", "\\begin{tabular}{lcrrrrr}\n\\toprule\nModel, associations & card, runs & efficacy & paraphrase & neighbours kept & search & solve \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    return m


def variant(recs):
    """What the variant of `sec:eval-variant` measured (the search without per-association rescaling, the weight
    calibrated on the edited keys alone): its hundred associations, and the first solves' residuals of its run sets as
    the held rows grow. Its records are the invalidated ones, read by id and not through `current`."""
    rec = recs.get("scale-100-qwen3-0.6b-a100")
    if rec is None:
        return ""
    rs = reports(rec)
    m = macro("VariantCommit", tex(rec["brain_commit"]))
    m += macro("VariantEfficacy", pct([r["after"]["efficacy"] for r in rs]))
    m += macro("VariantSteps", f0(min(a["target_steps"] for r in rs for a in r["associations"])))
    m += macro("VariantLoss", spread([mean([a["target_loss"] for a in r["associations"]]) for r in rs], f1))
    m += macro("VariantKeys", spread([r["sites"][0]["solves"][0]["keys"] for r in rs], grouped))
    m += macro("VariantResidual", spread([r["sites"][0]["solves"][0]["residual_fraction"] for r in rs], f2))
    m += macro("VariantSolve", secs([r["timing"]["solve"] for r in rs]))
    # The same quantity on the variant's smaller edits: residual of the first solve against its key count.
    rows = []
    for eid in ["relation-kyoto-unkept-qwen3-0.6b-a100", "relation-kyoto-kept-qwen3-0.6b-a100", "six-facts-qwen3-0.6b-a100", "scale-10-qwen3-0.6b-a100", "scale-100-qwen3-0.6b-a100"]:
        r = recs.get(eid)
        if r is None:
            continue
        first = [x["sites"][0]["solves"][0] for x in reports(r)]
        rows.append((mean([f["keys"] for f in first]), mean([f["residual_fraction"] for f in first])))
    m += macro("VariantResidualByKeys", ", ".join(f"{f2(res)} at {grouped(k)}" for k, res in rows))
    return m


def main():
    global OUT
    data, OUT = Path(sys.argv[1]), Path(sys.argv[2])
    OUT.mkdir(parents=True, exist_ok=True)
    recs = {eid: r for eid, (_, r) in records.load(data).items()}
    m = macro("NeighbourTolerance", f"{NEIGHBOUR_TOLERANCE}")
    for eid, prefix in [("six-facts-qwen3-0.6b", "SixSmall"), ("six-facts-qwen3-4b", "SixLarge")]:
        rec = current(recs, eid)
        if rec is not None:
            m += edit_macros(prefix, rec)
    m += scale_arch(recs)
    m += relation(recs)
    m += donor(recs)
    m += variant(recs)
    six_facts_table(recs)
    records_table(recs)
    write("macros.tex", m)


if __name__ == "__main__":
    main()
