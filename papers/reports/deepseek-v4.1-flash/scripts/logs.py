# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproducible research pipelines and reporting
# for its clients. If your team needs expertise in papers whose every number
# is regenerated from recorded measurements, you can procure our services by
# sending an email to info@swedishembedded.com.
"""Read the reports brain's test harnesses print into a job log.

Each parser takes the lines of one log and returns what brain printed, as
numbers, plus the verbatim lines it read them from. Nothing is derived here:
a value is either a number brain printed or absent. scripts/import_logs.py
wraps the result in a record (papers/scripts/records.py).
"""

import json
import re

HEAD = re.compile(r"^([0-9a-f]{9,40}) (.*)$")
STATUS = re.compile(r"^ ?[MADRU?]{1,2} \S")
F = r"([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)"


def software(lines, limit=60):
    """The commit a job built (its `git log --oneline -1`) and the working tree's
    changes when the job printed `git status --short` beside it."""
    for i, line in enumerate(lines[:limit]):
        m = HEAD.match(line)
        if m:
            changed = []
            for nxt in lines[i + 1 : i + 40]:
                if STATUS.match(nxt):
                    changed.append(nxt.strip())
                elif changed or not nxt.strip():
                    break
                else:
                    break
            return {"commit": m.group(1), "subject": m.group(2), "dirty": True if changed else None, "changed": changed}
    return None


def num(s):
    return float(s)


# --- the whole-model forward (deepseek41 tests/it/forward_real.rs) -----------

TIMING = re.compile(r"timing, (\S+) \((.*)\): greedy tokens (\d+) of (\d+) as the reference")
PHASE = re.compile(r"^\s+(\S+) (prefill|decode\.\d+|greedy\.\d+): " + F + r" s \(" + F + r" s/token\)(.*)$")
MEAN = re.compile(r"^\s+(\S+): decode mean " + F + r" s/token over (\d+) steps(.*)$")
PEAKS = re.compile(r"^\s+(\S+): host peak RSS " + F + r" GiB .*device peak live " + F + r" GiB")


def _kv(rest):
    out = {}
    for key, pat in (
        ("decoded_gb", r"checkpoint " + F + r" GB/token decoded"),
        ("asked_gb", r"asked " + F + r" GB/token"),
        ("storage_gb", r"storage " + F + r" GB/token"),
        ("rchar_gb", r"rchar " + F + r" GB/token"),
        ("layers_kept_gib", r"layer weights kept " + F + r" GiB"),
        ("host_peak_gib", r"host peak RSS " + F + r" GiB"),
        ("device_peak_gib", r"device peak(?: live)? " + F + r" GiB"),
    ):
        m = re.search(pat, rest)
        if m:
            out[key] = num(m.group(1))
    m = re.search(r"experts (\d+) hit (\d+) read", rest)
    if m:
        out["experts_hit"], out["experts_read"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"expert cache (\d+) experts " + F + r" GiB", rest)
    if m:
        out["cache_experts"], out["cache_gib"] = int(m.group(1)), num(m.group(2))
    m = re.search(r"token (\d+) \(reference (\S+)\)", rest)
    if m:
        out["token"], out["reference_token"] = int(m.group(1)), m.group(2)
    return out


def timing(lines):
    """Every `timing, <run>` block: its configuration, per-phase seconds and bytes,
    and the decode mean brain printed for it."""
    runs, used = {}, []
    for line in lines:
        m = TIMING.search(line)
        if m:
            runs[m.group(1)] = {"setup": m.group(2), "greedy_equal": int(m.group(3)), "greedy_of": int(m.group(4)), "phases": {}}
            used.append(line)
            continue
        m = PHASE.match(line)
        if m and m.group(1) in runs:
            runs[m.group(1)]["phases"][m.group(2)] = {"s": num(m.group(3)), "s_per_token": num(m.group(4)), **_kv(m.group(5))}
            continue
        m = MEAN.match(line)
        if m and m.group(1) in runs:
            runs[m.group(1)]["decode_mean_s_per_token"] = num(m.group(2))
            runs[m.group(1)]["decode_steps"] = int(m.group(3))
            runs[m.group(1)].update(_kv(m.group(4)))
            used.append(line)
            continue
        m = PEAKS.match(line)
        if m and m.group(1) in runs:
            runs[m.group(1)]["host_peak_gib"] = num(m.group(2))
            runs[m.group(1)]["device_peak_gib"] = num(m.group(3))
            used.append(line)
    for r in runs.values():  # a log that prints no decode mean: the decode phases' mean
        dec = [p["s_per_token"] for k, p in r["phases"].items() if k.startswith("decode.")]
        if "decode_mean_s_per_token" not in r and dec:
            r["decode_phase_s_per_token"] = dec
    return runs, used


FAMILY = re.compile(
    r"^\s+(fp32|quant) (decode|prefill)\s+(\S+)\s+worst " + F + r" cos " + F + r" at (\S+) \| reference perturbed: " + F + r"(?:, cos " + F + r")?(.*)$"
)
TAPS = re.compile(r"^(fp32|quant): (\d+) layers, (\d+) taps compared over (\d+) phases")
ROUTER = re.compile(r"^\s+(fp32|quant): router rows with another expert set: (\d+) of (\d+) \(the reference against itself perturbed: (.*)\)$")
GREEDY_FLIP = re.compile(r"^\s+(fp32|quant): (\S+): greedy token (\d+), the reference (\d+) \(its top-2 margin " + F + r", max \|dlogit\| " + F + r"\)")
MARGIN = re.compile(r"^\s+(fp32|quant): smallest router margin " + F + r" at (\S+) row (\d+)")
TWINS = re.compile(r"\| twins 1-cos \[([^\]]*)\], brain past (\d+) of (\d+)")


def parity(lines):
    """The parity report against the reference goldens, per numerics."""
    out, used = {}, []
    for line in lines:
        m = TAPS.match(line)
        if m:
            out.setdefault(m.group(1), {"families": []}).update(layers=int(m.group(2)), taps=int(m.group(3)), phases=int(m.group(4)))
            used.append(line)
            continue
        m = ROUTER.match(line)
        if m:
            ref = [{"rows": int(n), "twin": t or "perturbed"} for n, t in re.findall(r"(\d+)(?: \(([^)]*)\))?", m.group(4))]
            out.setdefault(m.group(1), {"families": []}).update(router_rows_differ=int(m.group(2)), router_rows=int(m.group(3)), reference_router_rows_differ=ref)
            used.append(line)
            continue
        m = MARGIN.match(line)
        if m:
            out.setdefault(m.group(1), {"families": []}).update(smallest_router_margin=num(m.group(2)), smallest_margin_at=f"{m.group(3)} row {m.group(4)}")
            used.append(line)
            continue
        m = GREEDY_FLIP.match(line)
        if m:
            out.setdefault(m.group(1), {"families": []}).setdefault("greedy_flips", []).append(
                {"phase": m.group(2), "token": int(m.group(3)), "reference": int(m.group(4)), "reference_top2_margin": num(m.group(5)), "max_dlogit": num(m.group(6))}
            )
            used.append(line)
            continue
        m = FAMILY.match(line)
        if m:
            fam = {
                "phase": m.group(2),
                "family": m.group(3),
                "worst": num(m.group(4)),
                "cos": num(m.group(5)),
                "at": m.group(6),
                "reference_worst": num(m.group(7)),
                "reference_cos": num(m.group(8)) if m.group(8) else None,
            }
            t = TWINS.search(m.group(9))
            if t:
                fam["twins_one_minus_cos"] = [num(x) for x in t.group(1).split()]
                fam["brain_past_twins"] = int(t.group(2))
            out.setdefault(m.group(1), {"families": []})["families"].append(fam)
    for line in lines:
        if "failures, first:" in line or re.match(r"^(fp32|quant): \d+ failures", line):
            out.setdefault("gate_failures", []).append(line.strip())
            used.append(line)
    return out, used


# --- expert parallel (forward_ep.rs) and the MoE layer benches (nccl_job.rs) --


def json_after(lines, prefix):
    """The JSON document brain printed after `prefix` (the first one)."""
    for line in lines:
        i = line.find(prefix)
        if i >= 0 and line[i + len(prefix) :].lstrip().startswith("{"):
            return json.loads(line[i + len(prefix) :].strip()), line
    return None, None


EP_PLAN = re.compile(r"^plan \((\w+)\): (.*)$")


def ep_plans(lines):
    out = {}
    for line in lines:
        m = EP_PLAN.match(line)
        if m:
            p = m.group(2)
            d = {"text": p}
            mm = re.search(r"link " + F + r" GB/s, " + F + r" us", p)
            if mm:
                d["link_gb_s"], d["link_us"] = num(mm.group(1)), num(mm.group(2))
            mm = re.search(r"experts " + F + r" GiB in all \((\d+) of " + F + r" MB\), dense \+ head " + F + r" GiB a replica", p)
            if mm:
                d["experts_gib"], d["experts"], d["expert_mb"], d["dense_head_gib"] = num(mm.group(1)), int(mm.group(2)), num(mm.group(3)), num(mm.group(4))
            mm = re.search(r"rank bytes " + F + r" GiB, fits (\w+)", p)
            if mm:
                d["plan_rank_gib"], d["plan_fits"] = num(mm.group(1)), mm.group(2) == "true"
            mm = re.search(r"experts held \[([^\]]*)\]", p)
            if mm:
                d["experts_held"] = [int(x) for x in mm.group(1).split(",")]
            mm = re.search(r"per rank available \[([^\]]*)\] GiB", p)
            if mm:
                d["available_gib"] = [num(x) for x in mm.group(1).split(",")]
            out.setdefault(m.group(1), d)
    return out


BATCHED = re.compile(
    r"(one device|streamed|\d+ ranks) batch (\d+): prefill (\d+) tokens in " + F + r" s \(" + F + r" tokens/s, experts (\d+) hit (\d+) read\); decode (\d+) steps " + F + r" s/step \(" + F + r" tokens/s; steps \[([^\]]*)\] s; experts (\d+) hit (\d+) read\)"
)


def batched(lines):
    """The batched-throughput harness lines, in the order printed."""
    out, used = [], []
    for line in lines:
        m = BATCHED.search(line)
        if m and not line.lstrip().startswith("batched: {"):
            out.append(
                {
                    "where": m.group(1),
                    "batch": int(m.group(2)),
                    "prefill_tokens": int(m.group(3)),
                    "prefill_s": num(m.group(4)),
                    "prefill_tokens_per_s": num(m.group(5)),
                    "prefill_experts_hit": int(m.group(6)),
                    "prefill_experts_read": int(m.group(7)),
                    "decode_steps": int(m.group(8)),
                    "decode_s_per_step": num(m.group(9)),
                    "decode_tokens_per_s": num(m.group(10)),
                    "decode_step_s": [num(x) for x in m.group(11).split(",") if x.strip()],
                    "decode_experts_hit": int(m.group(12)),
                    "decode_experts_read": int(m.group(13)),
                }
            )
            used.append(line)
    return out, used


# --- kernel timing harnesses (gpu-core tests grouped_tc_native, grouped_dq_native)

TC = re.compile(r"^(?:.*\.\.\. )?(forward gate / up|forward down|input gradient through down|input gradient through gate / up|weight gradient of down|weight gradient of gate / up)\s+k=(\d+)\s+n=(\d+)\s+(\S+)\s+" + F + r" us \(min\s+" + F + r"\)\s+" + F + r" TFLOP/s")
DQ = re.compile(
    r"^(?:.*\.\.\. )?(Mxfp4|Fp8Tile32) rows/expert (\d+)\s+(fwd w1/w3|fwd w2|dX through w2|dX through w1/w3)\s+k=(\d+)\s+n=(\d+)\s+(\S+)\s+" + F + r" us \(min\s+" + F + r"\)\s+" + F + r" TFLOP/s \(\s*" + F + r" % bf16\)\s+bank\s+" + F + r" GB/s \(\s*" + F + r" % HBM\)"
)
GEMV = re.compile(r"^(?:.*\.\.\. )?mxfp4 gemv m=(\d+) k=(\d+)\s+n=(\d+)\s+(\S+)\s+" + F + r" us \(min\s+" + F + r"\)\s+" + F + r" GB/s \(\s*" + F + r" % HBM\)")


def kernels(lines):
    tc, dq, gemv, used = [], [], [], []
    for line in lines:
        m = TC.match(line)
        if m:
            tc.append({"product": m.group(1), "k": int(m.group(2)), "n": int(m.group(3)), "kernel": m.group(4), "us": num(m.group(5)), "min_us": num(m.group(6)), "tflops": num(m.group(7))})
            used.append(line)
            continue
        m = DQ.match(line)
        if m:
            dq.append(
                {
                    "format": m.group(1),
                    "rows_per_expert": int(m.group(2)),
                    "product": m.group(3),
                    "k": int(m.group(4)),
                    "n": int(m.group(5)),
                    "kernel": m.group(6),
                    "us": num(m.group(7)),
                    "min_us": num(m.group(8)),
                    "tflops": num(m.group(9)),
                    "pct_bf16": num(m.group(10)),
                    "bank_gb_s": num(m.group(11)),
                    "pct_hbm": num(m.group(12)),
                }
            )
            used.append(line)
            continue
        m = GEMV.match(line)
        if m:
            gemv.append({"rows": int(m.group(1)), "k": int(m.group(2)), "n": int(m.group(3)), "kernel": m.group(4), "us": num(m.group(5)), "min_us": num(m.group(6)), "gb_s": num(m.group(7)), "pct_hbm": num(m.group(8))})
            used.append(line)
    return {"grouped_tensor_core": tc, "grouped_stored": dq, "mxfp4_gemv": gemv}, used


# --- the backend's kernel timers (a profiled step) ----------------------------

KTOTAL = re.compile(r"^(.*?)device time " + F + r" ms per step over " + F + r" launches per step")
KROW = re.compile(r"^(.*?)\s{2,}(\S+)\s+" + F + r" ms\s+(\d+) launches")
KWALL = re.compile(r"device kernel time " + F + r" s of " + F + r" s wall \((\d+) % busy\)")


def kernel_timers(lines, prefix):
    """The `<prefix> device time ... per step` table the backend's timers print."""
    out, used, on = None, [], False
    for line in lines:
        if not line.startswith(prefix):
            on = on and False
            continue
        m = KWALL.search(line)
        if m:
            out = out or {"kernels": []}
            out.update(kernel_s=num(m.group(1)), wall_s=num(m.group(2)), busy_pct=int(m.group(3)))
            used.append(line)
            continue
        m = KTOTAL.match(line)
        if m:
            out = out or {"kernels": []}
            out.update(device_ms_per_step=num(m.group(2)), launches_per_step=num(m.group(3)))
            used.append(line)
            on = True
            continue
        m = KROW.match(line)
        if m and out is not None and on:
            out["kernels"].append({"kernel": m.group(2), "ms": num(m.group(3)), "launches": int(m.group(4))})
            used.append(line)
    return out, used


# --- training (train_real.rs, train.rs) ---------------------------------------

STEP = re.compile(r"^step (\d+) \(epoch (\d+), sequence (\d+)\): loss " + F + r", " + F + r" s \(" + F + r" tokens/s; forward " + F + r", head " + F + r", backward " + F + r", optimizer " + F + r" s\)(.*)$")
HELD = re.compile(r"^held-out loss (before|after epoch \d+|after): " + F)
SUMMARY = re.compile(r"^summary: training loss " + F + r" -> " + F + r" \(first pass -> last\), held-out " + F + r" -> " + F + r"; " + F + r" s/step, " + F + r" tokens/s over the cached passes; host peak RSS " + F + r" GiB")
PROF = re.compile(r"^profiled step: loss " + F + r", wall " + F + r" s \(forward " + F + r", head " + F + r", backward " + F + r", optimizer " + F + r"\), checkpoint bytes asked " + F + r" GB")
PLAN = re.compile(r"^plan: (device|host) available " + F + r" GiB(.*)$")
ADAPT = re.compile(r"^adapters: rank (\d+), alpha (\d+), (\d+) tensors, " + F + r" M parameters")


def training(lines):
    """One train_real test's report: steps, held-out losses, summary, profiled step."""
    out, used = {"steps": [], "held_out": {}, "plan": {}}, []
    for line in lines:
        m = STEP.match(line)
        if m:
            g = m.groups()
            s = {"step": int(g[0]), "epoch": int(g[1]), "loss": num(g[3]), "s": num(g[4]), "tokens_per_s": num(g[5]), "forward_s": num(g[6]), "backward_s": num(g[8]), "optimizer_s": num(g[9])}
            rest = g[10]
            for key, pat in (
                ("experts_selected", r"experts (\d+) selected"),
                ("experts_hit", r"(\d+) hit"),
                ("experts_from_host", r"(\d+) from host memory"),
                ("experts_read", r"(\d+) read"),
            ):
                mm = re.search(pat, rest)
                if mm:
                    s[key] = int(mm.group(1))
            for key, pat in (("storage_gb", r"storage \(" + F + r" GB\)"), ("device_peak_gib", r"device peak " + F + r" GiB"), ("host_peak_gib", r"host peak RSS " + F + r" GiB")):
                mm = re.search(pat, rest)
                if mm:
                    s[key] = num(mm.group(1))
            out["steps"].append(s)
            used.append(line)
            continue
        m = HELD.match(line)
        if m:
            out["held_out"][m.group(1)] = num(m.group(2))
            used.append(line)
            continue
        m = SUMMARY.match(line)
        if m:
            k = ("train_first", "train_last", "held_before", "held_after", "s_per_step", "tokens_per_s", "host_peak_gib")
            out["summary"] = dict(zip(k, (num(x) for x in m.groups())))
            used.append(line)
            continue
        m = PROF.match(line)
        if m:
            k = ("loss", "wall_s", "forward_s", "head_s", "backward_s", "optimizer_s", "asked_gb")
            out["profiled"] = dict(zip(k, (num(x) for x in m.groups())))
            used.append(line)
            continue
        m = PLAN.match(line)
        if m:
            d = {"available_gib": num(m.group(2)), "text": m.group(3)}
            mm = re.search(r"expert (?:host tier|cache) " + F + r" GiB \((\d+) experts\)", m.group(3))
            if mm:
                d["cache_gib"], d["cache_experts"] = num(mm.group(1)), int(mm.group(2))
            out["plan"][m.group(1)] = d
            used.append(line)
            continue
        m = ADAPT.match(line)
        if m:
            out["adapters"] = {"rank": int(m.group(1)), "alpha": int(m.group(2)), "tensors": int(m.group(3)), "m_params": num(m.group(4))}
            used.append(line)
        if line.startswith("test result:") or re.match(r"^test \S+ \.\.\. (ok|FAILED)", line):
            used.append(line)
    timers, tl = kernel_timers(lines, "profiled step:")
    if timers:
        out["profiled_kernels"] = timers
        used += tl
    return out, used


def split_tests(lines, marker="test train_real::"):
    """A log that ran several harnesses, cut after each one's `test ... ok|FAILED` line."""
    parts, cur = [], []
    for line in lines:
        cur.append(line)
        if line.startswith(marker) and re.search(r"\.\.\. (ok|FAILED)$", line):
            parts.append(cur)
            cur = []
    if any(x.strip() for x in cur):
        parts.append(cur)
    return parts


FD_DIR = re.compile(r"^\s+(\S+lora_[ab])\s+analytic " + F + r" numeric " + F + r" rel " + F)
FD_EL = re.compile(r"^\s+(\S+): (\d+) elements, (\d+) off")


def tiny_training(lines):
    out, used = {"directional": [], "elementwise": []}, []
    for line in lines:
        m = FD_DIR.match(line)
        if m:
            out["directional"].append({"tensor": m.group(1), "analytic": num(m.group(2)), "numeric": num(m.group(3)), "rel": num(m.group(4))})
            continue
        m = FD_EL.match(line)
        if m:
            out["elementwise"].append({"tensor": m.group(1), "elements": int(m.group(2)), "off": int(m.group(3))})
            used.append(line)
            continue
        m = re.match(r"^(exact|stored|quant): losses \[([^\]]*)\]", line)
        if m:
            out[m.group(1) + "_losses"] = [num(x) for x in m.group(2).split(",")]
            used.append(line)
            continue
        m = re.match(r"^seed (\d+): loss fp32 " + F + r", quant " + F + r"; gradient cosine " + F + r" over every adapter, worst tensor " + F, line)
        if m:
            out["straight_through"] = {"seed": m.group(1), "loss_fp32": num(m.group(2)), "loss_quant": num(m.group(3)), "cosine": num(m.group(4)), "worst_tensor_cosine": num(m.group(5))}
            used.append(line)
            continue
        m = re.match(r"^prompt of (\d+) tokens: training forward loss " + F + r", reference " + F, line)
        if m:
            out["reference_loss"] = {"tokens": int(m.group(1)), "brain": num(m.group(2)), "reference": num(m.group(3))}
            used.append(line)
            continue
        m = re.match(r"^sequence of (\d+) tokens, (\d+) adapter tensors", line)
        if m:
            out["fd_tokens"], out["fd_tensors"] = int(m.group(1)), int(m.group(2))
            used.append(line)
            continue
        if line.startswith("test train::") or line.startswith("test result:"):
            used.append(line)
    return out, used


# --- editing (edit_real.rs) ---------------------------------------------------

ASSOC = re.compile(r"^(\S+): target first-token p " + F + r" -> " + F + r", min-token p " + F + r" -> " + F + r"; paraphrase min p \[([^\]]*)\] -> \[([^\]]*)\]; neighbour logprob \[([^\]]*)\] -> \[([^\]]*)\]")
RATES = re.compile(r"^rates (before|after|after, edited projections rounded to bf16) (?:Some\()?Rates \{ efficacy: Some\(" + F + r"\), paraphrase: Some\(" + F + r"\), neighbourhood_kept: Some\(" + F + r"\), neighbourhood_logprob_shift: Some\(" + F + r"\)")
UNREL = re.compile(r"^unrelated \"([^\"]*)\": KL\(before \|\| after\) " + F + r" nats, top-1 (\d+) -> (\d+)")
EDIT = re.compile(r"^edit: " + F + r" s wall \(" + F + r" s per association\): moments " + F + r", target search " + F + r" \((\d+) passes\), solve " + F + r", measure " + F + r"; layer passes (\d+), checkpoint bytes asked " + F + r" GB .*experts (\d+) hit (\d+) read, device peak " + F + r" GiB(?:, host peak RSS " + F + r" GiB)?")
SERVED = re.compile(r"^served greedy (\S+): \"([^\"]*)\" -> \"(.*)\" \(wanted \"([^\"]*)\"\)$")


def editing(lines):
    out, used = {"associations": {}, "rates": {}, "unrelated": [], "served": {}}, []
    for line in lines:
        m = ASSOC.match(line)
        if m:
            fl = lambda s: [num(x) for x in s.split(",") if x.strip()]  # noqa: E731
            out["associations"][m.group(1)] = {
                "first_p_before": num(m.group(2)),
                "first_p_after": num(m.group(3)),
                "min_p_before": num(m.group(4)),
                "min_p_after": num(m.group(5)),
                "paraphrase_min_p_before": fl(m.group(6)),
                "paraphrase_min_p_after": fl(m.group(7)),
                "neighbour_logprob_before": fl(m.group(8)),
                "neighbour_logprob_after": fl(m.group(9)),
            }
            used.append(line)
            continue
        m = RATES.match(line)
        if m:
            out["rates"][m.group(1)] = {"efficacy": num(m.group(2)), "paraphrase": num(m.group(3)), "neighbourhood_kept": num(m.group(4)), "neighbourhood_logprob_shift": num(m.group(5))}
            used.append(line)
            continue
        m = UNREL.match(line)
        if m:
            out["unrelated"].append({"prompt": m.group(1), "kl_nats": num(m.group(2)), "top1_before": int(m.group(3)), "top1_after": int(m.group(4))})
            used.append(line)
            continue
        m = EDIT.match(line)
        if m:
            k = ("wall_s", "s_per_association", "moments_s", "search_s", "search_passes", "solve_s", "measure_s", "layer_passes", "asked_gb", "experts_hit", "experts_read", "device_peak_gib", "host_peak_gib")
            out["cost"] = {a: (num(b) if b is not None else None) for a, b in zip(k, m.groups())}
            used.append(line)
            continue
        m = SERVED.match(line)
        if m:
            out["served"][m.group(1)] = {"completion": m.group(3), "wanted": m.group(4)}
            used.append(line)
            continue
        m = re.match(r"^profiled search step: wall " + F + r" s, device kernel time " + F + r" s \(" + F + r" % busy\), checkpoint bytes asked " + F + r" GB", line)
        if m:
            out["profiled_step"] = {"wall_s": num(m.group(1)), "kernel_s": num(m.group(2)), "busy_pct": num(m.group(3)), "asked_gb": num(m.group(4))}
            used.append(line)
            continue
        m = re.match(r"^plan: device available " + F + r" GiB: layer weights " + F + r" GiB, expert cache " + F + r" GiB \((\d+) experts\)", line)
        if m:
            out["plan"] = {"available_gib": num(m.group(1)), "layers_gib": num(m.group(2)), "cache_gib": num(m.group(3)), "cache_experts": int(m.group(4))}
            used.append(line)
            continue
        if line.startswith("test edit_real::") or line.startswith("test result:"):
            used.append(line)
    timers, tl = kernel_timers(lines, "profiled search step:")
    if timers:
        out["profiled_kernels"] = timers
        used += tl
    return out, used
