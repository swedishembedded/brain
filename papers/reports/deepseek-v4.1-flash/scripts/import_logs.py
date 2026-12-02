# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproducible research pipelines and reporting
# for its clients. If your team needs expertise in papers whose every number
# is regenerated from recorded measurements, you can procure our services by
# sending an email to info@swedishembedded.com.
"""Turn the job logs of the DeepSeek V4.1 campaign (deepseek41.md DS-34..DS-43)
into result records (papers/scripts/records.py).

Usage: import_logs.py <jobs dir> <data dir> [experiment id ...]

Each entry of RECORDS names the logs one measurement printed, the parser that
reads them (scripts/logs.py) and the envelope. The payload is what brain
printed, read from the logs (the parsed values and the verbatim lines they
came from); the commit is the one the job printed (`git log --oneline -1`),
and every log is an artifact with its sha256. An existing record is never
overwritten (records are immutable): a re-measurement is a new entry.
"""

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import logs  # noqa: E402
import records  # noqa: E402

JOBS = Path(".")
A100 = "NVIDIA A100-SXM4-80GB"
HEAD_ONLY = (
    "The job log prints the commit at HEAD (`git log --oneline -1`); where it does not also list the working tree's "
    "changes, uncommitted changes in the build cannot be excluded."
)


def one_gpu(job):
    return {"nodes": [f"one A100 node of the cluster (Slurm job {job}, a 32-core share)"], "devices": [A100], "gpus": 1}


def four_gpu(job):
    return {"nodes": [f"one node, its 4 A100s fully connected by NVLink (Slurm job {job})"], "devices": [A100] * 4, "gpus": 4}


def read(path):
    return (JOBS / path).read_text(errors="replace").splitlines()


def sha(path):
    return hashlib.sha256((JOBS / path).read_bytes()).hexdigest()


def prints_status(path):
    """Whether the job's container script prints `git status --short` after the commit."""
    inner = (JOBS / path).parent / "inner.sh"
    return inner.exists() and "git status" in inner.read_text()


def soft(path):
    s = logs.software(read(path))
    if s is None:
        raise SystemExit(f"{path}: no commit line")
    dirty = s["dirty"] if s["dirty"] or not prints_status(path) else False
    return {"commit": s["commit"], "subject": s["subject"], "dirty": dirty, "changed": s["changed"], "status_printed": prints_status(path)}


# --- payload builders ----------------------------------------------------------


def p_forward(report, commit_log):
    lines = read(report)
    t, tl = logs.timing(lines)
    par, pl = logs.parity(lines)
    return {"kind": "deepseek41-forward-1gpu", "software": soft(commit_log), "timing": t, "parity": par, "lines": tl + pl}


def p_parity_products(report, commit_log, probe):
    p = p_forward(report, commit_log)
    p["kind"] = "deepseek41-parity-1gpu"
    lines = read(probe)
    worst, prods, used = [], [], []
    for line in lines:
        m = re.match(r"^\s+(decode\.\d+|prefill) (fp8|mxfp4) (\S+)\s+([\d.]+) at (\S+)$", line)
        if m:
            worst.append({"phase": m.group(1), "tier": m.group(2), "candidate": m.group(3), "floors": float(m.group(4)), "at": m.group(5)})
            used.append(line)
            continue
        m = re.match(r"^\s+(decode\.\d+|prefill)\s+(\S+)\s+(fp8|mxfp4)\s+(\[[^\]]*\] x \[[^\]]*\]\^T): (.*)$", line)
        if m:
            cands = [{"candidate": c, "floors": float(f)} for c, f in re.findall(r"(\S+) ([\d.]+) floors", m.group(5))]
            prods.append({"phase": m.group(1), "weight": m.group(2), "tier": m.group(3), "shape": m.group(4), "candidates": cands})
    p["products"] = {"worst": worst, "products": prods}
    p["lines"] += used
    return p


def p_profile_nsys(base_csv, after_csv, base_nvtx, after_nvtx, commit_log):
    def kern(path):
        with open(JOBS / path) as f:
            return [{"kernel": r["Name"], "total_ns": int(r["Total Time (ns)"]), "instances": int(r["Instances"])} for r in csv.DictReader(f)]

    def steps(path):
        with open(JOBS / path) as f:
            for r in csv.DictReader(f):
                if r["Range"] == "ds41.decode":
                    return {"steps": int(r["Range Instances"]), "total_range_ns": int(r["Total Range Time (ns)"])}
        return None

    return {
        "kind": "nsys-kernel-summary",
        "software": soft(commit_log),
        "before": {"kernels": kern(base_csv), "decode": steps(base_nvtx)},
        "after": {"kernels": kern(after_csv), "decode": steps(after_nvtx)},
    }


def p_pinned(log):
    lines = read(log)
    runs, cur, used = {}, None, []
    for line in lines:
        if line.startswith("== "):
            cur = line[3:].strip()
            runs[cur] = [[]]
            used.append(line)
            continue
        m = re.match(r"^profile: (warm|profiled) step (\d+): ([\d.]+) s, asked ([\d.]+) GB, experts (\d+) hit (\d+) read", line)
        if m and cur:
            if m.group(1) == "warm" and m.group(2) == "0" and runs[cur][-1]:
                runs[cur].append([])
            runs[cur][-1].append({"phase": m.group(1), "step": int(m.group(2)), "s": float(m.group(3)), "asked_gb": float(m.group(4)), "hit": int(m.group(5)), "read": int(m.group(6))})
            used.append(line)
    return {"kind": "deepseek41-staging-ab", "software": soft(log), "variants": runs, "lines": used}


def p_ep(report, commit_log):
    lines = read(report)
    out = {"kind": "deepseek41-forward-ep", "software": soft(commit_log), "plans": logs.ep_plans(lines)}
    for key in ("batch1", "batchN"):
        doc, line = logs.json_after(lines, key + ": ")
        out[key] = doc
    par, pl = logs.parity(lines)
    out["parity_rank0"] = par
    out["lines"] = pl
    timers = {}
    for r in range(4):
        t, _ = logs.kernel_timers(read(commit_log), f"rank {r} kernels:")
        if t:
            timers[str(r)] = t
    if timers:
        out["kernel_timers"] = timers
    return out


def p_batched(paths, commit_log, json_key=None):
    out = {"kind": "deepseek41-batched", "software": soft(commit_log), "runs": {}, "lines": []}
    for name, path in paths.items():
        b, used = logs.batched(read(path))
        out["runs"][name] = b
        out["lines"] += used
        if json_key:
            doc, _ = logs.json_after(read(path), json_key)
            if doc:
                out["harness_json"] = doc
    return out


def p_batch_equality(log):
    lines = read(log)
    eq, used = {}, []
    for line in lines:
        m = re.match(r"^(fp32|quant): (\d+) batched calls of up to (\d+) sequences, worst logits deviation from the single runs ([-\d.e]+)", line)
        if m:
            eq[m.group(1)] = {"calls": int(m.group(2)), "max_sequences": int(m.group(3)), "worst_logits_deviation": float(m.group(4))}
            used.append(line)
    par, pl = logs.parity(lines)
    return {"kind": "deepseek41-batch-equality", "software": soft(log), "batched_vs_single": eq, "first_layers_parity": par, "lines": used + pl}


def p_kernels(log):
    k, used = logs.kernels(read(log))
    return {"kind": "kernel-timing", "software": soft(log), **k, "lines": used}


def p_moe_ep(log, prefixes):
    lines = read(log)
    out = {"kind": "moe-ep-layer", "software": soft(log)}
    for name, prefix in prefixes.items():
        doc, _ = logs.json_after(lines, prefix)
        out[name] = doc
    return out


def p_training(log, commit_log, part=None):
    lines = read(log)
    if part is not None:
        lines = logs.split_tests(lines)[part]
    tr, used = logs.training(lines)
    return {"kind": "deepseek41-qlora-1gpu", "software": soft(commit_log), **tr, "lines": used}


def p_tiny(paths, commit_log):
    runs = {}
    for name, path in paths.items():
        t, used = logs.tiny_training(read(path))
        t["lines"] = used
        runs[name] = t
    return {"kind": "deepseek41-train-tiny", "software": soft(commit_log), "runs": runs}


def p_edit(report, commit_log):
    e, used = logs.editing(read(report))
    return {"kind": "deepseek41-edit-1gpu", "software": soft(commit_log), **e, "lines": used}


def p_spread(log, twin_logs, commit_log):
    lines = read(log)
    out = {"kind": "goldens-twin-spread", "software": soft(commit_log), "twins": [], "families": [], "single_twin": [], "leave_one_out": [], "lines": []}
    for line in lines:
        m = re.match(r"^\S+/(perturbed\S*) \(seed (\d+)\): router rows (\d+) of (\d+), families (\d+)", line)
        if m:
            out["twins"].append({"twin": m.group(1), "seed": m.group(2), "router_rows_differ": int(m.group(3)), "router_rows": int(m.group(4)), "families": int(m.group(5))})
            out["lines"].append(line)
            continue
        m = re.match(r"^\s+(\S+)\s+(decode|prefill)\s+([\d.e-]+) ([\d.e-]+) ([\d.e-]+)\s+x([\d.]+)$", line)
        if m:
            out["families"].append({"family": m.group(1), "phase": m.group(2), "min": float(m.group(3)), "median": float(m.group(4)), "max": float(m.group(5)), "max_over_min": float(m.group(6))})
            continue
        m = re.match(r"^\s+median max/min over families: ([\d.]+)", line)
        if m:
            out["median_max_over_min"] = float(m.group(1))
            out["lines"].append(line)
            continue
        m = re.match(r"^\s+(perturbed\S*) against (perturbed\S*): (\d+) failures (.*)$", line)
        if m:
            out["single_twin"].append({"candidate": m.group(1), "envelope": m.group(2), "failures": int(m.group(3)), "detail": m.group(4)})
            out["lines"].append(line)
            continue
        m = re.match(r"^\s+(perturbed\S*) against the other (\d+): (\d+) failures", line)
        if m:
            out["leave_one_out"].append({"candidate": m.group(1), "others": int(m.group(2)), "failures": int(m.group(3))})
            out["lines"].append(line)
            continue
        if re.match(r"^\s+failed \d+ of \d+", line):
            out["lines"].append(line)
    for path in twin_logs:
        for line in read(path):
            m = re.match(r"^wrote (\d+) golden tensors, (\d+) self-checks passed, ([\d.]+) GB read, peak RSS ([\d.]+) GiB, (\d+) s -> \S+/(perturbed\S*)$", line)
            if m:
                out.setdefault("twin_costs", []).append({"twin": m.group(6), "tensors": int(m.group(1)), "self_checks": int(m.group(2)), "read_gb": float(m.group(3)), "peak_rss_gib": float(m.group(4)), "s": int(m.group(5))})
                out["lines"].append(line)
    return out


# --- the records ----------------------------------------------------------------

FWD_CMD = "cargo test --offline --release -p brain-deepseek41 --test it the_whole_release -- --test-threads=1 --nocapture"
FWD_METHOD = {
    "warmup": "none: a prefill of the scenario's 19 tokens starts each timed run (cold expert cache)",
    "measured_iterations": "6 reference decode steps, or 30 (6 + 24 greedy) where the run prints a decode mean over 30",
    "independent_runs": 1,
    "timing": "host wall clock per forward call (tests/it/forward_real.rs); bytes from the checkpoint reader's counters and /proc/self/io",
}
PARITY_METHOD = {
    "reference": "the checkpoint's inference/ code, dumped tap by tap (goldens) for a 19-token prompt and 6 decode steps, fp32 and fake-quant",
    "gate": "fp32: every tap within its tolerance; quant: per tap family within 4x the deviation of a perturbed reference twin (32-ulp embedding noise)",
}
ONE_RUN = ["One run in one allocation: a pilot."]

RECORDS = [
    # ---- DS-34: the whole model on one A100, weights streamed through the memory map
    dict(
        experiment_id="ds34-forward-1gpu-mapped-2286793",
        kind="forward",
        status="pilot",
        sources=["ds41f/ds41f-full-2286793.log", "ds41f/cmd-full.sh", "ds41f/full.sbatch"],
        build=lambda: p_forward("ds41f/ds41f-full-2286793.log", "ds41f/ds41f-full-2286793.log"),
        command=[FWD_CMD + "   # Slurm job 2286793"],
        hardware=one_gpu(2286793),
        configuration={"model": "deepseek-ai/DeepSeek-V4.1-Flash-1017, all 40 layers and the head", "numerics": "fp32 and quant (fake-quant as the reference); timing runs quant, no taps", "weights": "memory-mapped shards; streamed per layer, or 26 GiB of layers kept on the device"},
        methodology={**FWD_METHOD, **PARITY_METHOD},
        limitations=ONE_RUN + [HEAD_ONLY, "Storage bytes are /proc/self/io read_bytes, which a memory map's readahead inflates (knowledge 651)."],
    ),
    # ---- DS-35: exact-range direct reads, read-ahead layers, a device expert cache
    dict(
        experiment_id="ds35-forward-1gpu-direct-2286815",
        kind="forward",
        status="superseded",
        superseded_by="ds35-forward-1gpu-direct-2286821",
        sources=["ds41io/ds41io-full-2286815.log", "ds41io/cmd-full.sh"],
        build=lambda: p_forward("ds41io/ds41io-full-2286815.log", "ds41io/ds41io-full-2286815.log"),
        command=[FWD_CMD + "   # Slurm job 2286815"],
        hardware=one_gpu(2286815),
        configuration={"model": "the whole release", "reads": "Direct (O_DIRECT exact ranges) and Buffered (pread, FADV_RANDOM)", "expert cache": "planned from the device's free memory, LRU / LFU"},
        methodology={**FWD_METHOD, **PARITY_METHOD},
        limitations=ONE_RUN + [HEAD_ONLY, "Built at a roadmap commit before the code it measures was committed; re-measured on the commit that holds it (ds35-forward-1gpu-direct-2286821)."],
    ),
    dict(
        experiment_id="ds35-forward-1gpu-direct-2286821",
        kind="forward",
        status="pilot",
        supersedes="ds35-forward-1gpu-direct-2286815",
        sources=["ds41io/full-2286821.out", "ds41io/ds41io-full-2286821.log", "ds41io/cmd-full.sh"],
        build=lambda: p_forward("ds41io/full-2286821.out", "ds41io/ds41io-full-2286821.log"),
        command=[FWD_CMD + "   # Slurm job 2286821"],
        hardware=one_gpu(2286821),
        configuration={"model": "the whole release", "reads": "Direct (O_DIRECT exact ranges) and Buffered (pread, FADV_RANDOM)", "expert cache": "planned from the device's free memory, LRU / LFU"},
        methodology={**FWD_METHOD, **PARITY_METHOD},
        limitations=ONE_RUN + [HEAD_ONLY, "Direct reads bypass the page cache, so read_bytes stays 0 for them; rchar is the bytes asked (knowledge 652)."],
    ),
    # ---- DS-36: stored-format GEMVs and cooperative twins
    dict(
        experiment_id="ds36-forward-1gpu-gemv-2286893",
        kind="forward",
        status="pilot",
        sources=["ds41step/full-hold.out", "ds41step/ds41step-2286893.log", "ds41step/full.sh"],
        build=lambda: p_forward("ds41step/full-hold.out", "ds41step/ds41step-2286893.log"),
        command=[FWD_CMD + "   # Slurm job 2286893 (ds41step/full.sh, TAG=hold)"],
        hardware=one_gpu(2286893),
        configuration={"model": "the whole release", "products": "stored-format GEMVs (fp8, MXFP4) at one row; cooperative sparse attention and mHC twins; freed device blocks held"},
        methodology={**FWD_METHOD, **PARITY_METHOD},
        limitations=ONE_RUN + [HEAD_ONLY, "Built at a roadmap commit (9b5579bdc) before the measured code was committed (it landed with ba75129a6)."],
    ),
    dict(
        experiment_id="ds36-profile-1gpu-decode-step",
        kind="profile",
        status="pilot",
        sources=[
            "ds41step/stats-base_cuda_gpu_kern_sum.csv",
            "ds41step/stats-hold_cuda_gpu_kern_sum.csv",
            "ds41step/stats-base_nvtx_gpu_proj_sum.csv",
            "ds41step/stats-hold_nvtx_gpu_proj_sum.csv",
            "ds41step/prof-base.nsys-rep",
            "ds41step/prof-hold.nsys-rep",
            "ds41step/prof.sh",
            "ds41step/ds41step-2286832.log",
        ],
        build=lambda: p_profile_nsys(
            "ds41step/stats-base_cuda_gpu_kern_sum.csv",
            "ds41step/stats-hold_cuda_gpu_kern_sum.csv",
            "ds41step/stats-base_nvtx_gpu_proj_sum.csv",
            "ds41step/stats-hold_nvtx_gpu_proj_sum.csv",
            "ds41step/ds41step-2286832.log",
        ),
        command=[
            "nsys profile -t cuda,nvtx,osrt --capture-range=nvtx --nvtx-capture=ds41.profile <it binary> --ignored --exact forward_real::the_cached_decode_step_under_a_profiler",
            "nsys stats -f csv --report cuda_gpu_kern_sum,nvtx_gpu_proj_sum   # ds41step/prof.sh, TAG=base (job 2286832) and TAG=hold (job 2286893)",
        ],
        hardware=one_gpu("2286832 and 2286893"),
        configuration={"harness": "forward_real::the_cached_decode_step_under_a_profiler: prefill streamed, 8 warm greedy steps, 3 steps profiled", "before": "decoded-f32 products (DS-35 code)", "after": "stored-format GEMVs, cooperative twins, held blocks (DS-36 code)"},
        methodology={"warmup": "8 decode steps", "measured_iterations": 3, "independent_runs": 1, "timing": "Nsight Systems CUDA trace; kernel totals over the 3 profiled steps (nsys stats)"},
        limitations=ONE_RUN
        + [
            HEAD_ONLY,
            "Both builds are uncommitted trees at the roadmap commit 9b5579bdc (before: the DS-35 code; after: the DS-36 code that landed with ba75129a6).",
            "The harness's cache warms from a streamed prefill and still misses 75-95 of 240 experts a step, more than the timing run.",
        ],
    ),
    # ---- DS-38: measured product routes, experts over their own rows, host-memory Engram
    dict(
        experiment_id="ds38-forward-1gpu-routes-2287267",
        kind="forward",
        status="pilot",
        sources=["ds41perf1/real-2287267.out", "ds41perf1/ds41perf1g1-2287267.log", "ds41perf1/run-1g.sh"],
        build=lambda: p_forward("ds41perf1/real-2287267.out", "ds41perf1/ds41perf1g1-2287267.log"),
        command=["cargo test --offline --release -p brain-deepseek41 --test it forward_real::the_whole -- --test-threads=1 --nocapture   # Slurm job 2287267"],
        hardware=one_gpu(2287267),
        configuration={"model": "the whole release", "products": "stored GEMV up to a device-measured crossover; many-row quant products through the op facade", "engram": "one table held in host memory within the job's cgroup budget (LRU run)"},
        methodology={**FWD_METHOD, **PARITY_METHOD},
        limitations=ONE_RUN + [HEAD_ONLY],
    ),
    dict(
        experiment_id="ds39-forward-1gpu-2287567",
        kind="forward",
        status="pilot",
        sources=["ds41shared/real-2287567.out", "ds41shared/ds41sh1-2287567.log", "ds41shared/inner.sh"],
        build=lambda: p_forward("ds41shared/real-2287567.out", "ds41shared/ds41sh1-2287567.log"),
        command=["cargo test --offline --release -p brain-deepseek41 --test it forward_real::the_whole -- --test-threads=1 --nocapture   # Slurm job 2287567"],
        hardware=one_gpu(2287567),
        configuration={"model": "the whole release", "change": "DS-39: the batched forward (Model::forward_batch) on the serving path, one sequence here", "gate": "quant: 4x one perturbed twin per family"},
        methodology={**FWD_METHOD, **PARITY_METHOD},
        limitations=ONE_RUN,
    ),
    dict(
        experiment_id="ds39-forward-1gpu-2288010",
        kind="forward",
        status="pilot",
        sources=["ds41shared/mbv-real-2288010.out", "ds41shared/ds41mb1-2288010.log", "ds41shared/run-mb-v2.sh", "ds41shared/inner.sh"],
        build=lambda: p_forward("ds41shared/mbv-real-2288010.out", "ds41shared/ds41mb1-2288010.log"),
        command=["cargo test --offline --release -p brain-deepseek41 --test it -- forward_real::the_whole --test-threads=1 --nocapture   # Slurm job 2288010"],
        hardware=one_gpu(2288010),
        configuration={"model": "the whole release", "change": "expert-parallel ranks run their experts as stored banks; the quant gate over five twins", "gate": "quant: per family 4x the extreme over 5 perturbed twins"},
        methodology={**FWD_METHOD, **PARITY_METHOD},
        limitations=ONE_RUN,
    ),
    dict(
        experiment_id="ds38-pinned-staging-2287256",
        kind="forward",
        status="negative",
        sources=["ds41perf1/ds41perf1g1-2287256.log", "ds41perf1/run-ab.sh"],
        build=lambda: p_pinned("ds41perf1/ds41perf1g1-2287256.log"),
        command=["cargo test --offline --release -p brain-deepseek41 --test it forward_real::the_cached_decode_step_under_a_profiler -- --ignored --exact --nocapture --test-threads=1   # twice per variant, Slurm job 2287256 (ds41perf1/run-ab.sh)"],
        hardware=one_gpu(2287256),
        configuration={"hypothesis": "a pinned staging ring for missed experts (Gpu::upload_handle) makes the cached decode step faster than the pageable write", "variants": "pinned upload handle; pageable on the model handle"},
        methodology={"warmup": "prefill and 8 warm steps", "measured_iterations": 3, "independent_runs": 2, "timing": "host wall clock per decode step (profiled steps 8-10 of the harness, no profiler attached)"},
        limitations=["Two runs per variant in one job.", "The kernel-timer line of this build prints 0.12 ms per step: its timers were not valid and are not used.", "Built from a tree with uncommitted changes (the log lists them)."],
    ),
    # ---- DS-40: the quant envelope over seeds
    dict(
        experiment_id="ds40-parity-single-twin-2287645",
        kind="parity",
        status="superseded",
        superseded_by="ds40-parity-multitwin-native-2287919",
        sources=["ds41shared/real-2287645.out", "ds41shared/ds41sh1-2287645.log"],
        build=lambda: p_forward("ds41shared/real-2287645.out", "ds41shared/ds41sh1-2287645.log"),
        command=["cargo test --offline --release -p brain-deepseek41 --test it forward_real::the_whole -- --test-threads=1 --nocapture   # Slurm job 2287645"],
        hardware=one_gpu(2287645),
        configuration={"kernels": "native (the tuned MXFP4 / fp8 GEMVs)", "gate": "quant: 4x one perturbed twin per family"},
        methodology={"independent_runs": 1, **PARITY_METHOD},
        limitations=ONE_RUN + [HEAD_ONLY, "The quant gate failed on two families; the gate itself was later shown to fail the reference against itself (ds40-twin-spread-2287908), and the products were their f64 sums (ds40-parity-multitwin-native-2287919): not a kernel defect."],
    ),
    dict(
        experiment_id="ds40-parity-multitwin-native-2287919",
        kind="parity",
        status="pilot",
        supersedes="ds40-parity-single-twin-2287645",
        sources=["ds41env/real-2287919.out", "ds41env/probe-2287919.out", "ds41env/ds41env1-2287919.log", "ds41env/run-whole.sh", "ds41env/run-probe.sh"],
        build=lambda: p_parity_products("ds41env/real-2287919.out", "ds41env/ds41env1-2287919.log", "ds41env/probe-2287919.out"),
        command=[
            "cargo test --offline --release -p brain-deepseek41 --test it products_real -- --ignored --nocapture   # Slurm job 2287919",
            "cargo test --offline --release -p brain-deepseek41 --test it forward_real::the_whole -- --test-threads=1 --nocapture",
        ],
        hardware=one_gpu(2287919),
        configuration={"kernels": "native", "gate": "quant: per family 4x the extreme over 5 perturbed twins (seeds 20261202-06)", "probe": "every stored-weight product of layers 22 and 39 on the goldens' activations against its f64 sum"},
        methodology={"independent_runs": 1, **PARITY_METHOD},
        limitations=ONE_RUN + [HEAD_ONLY],
    ),
    dict(
        experiment_id="ds40-parity-multitwin-portable-2287920",
        kind="parity",
        status="pilot",
        sources=["ds41env/real-nonative-2287920.out", "ds41env/ds41env1-2287920.log", "ds41env/run-whole-nonative.sh"],
        build=lambda: p_forward("ds41env/real-nonative-2287920.out", "ds41env/ds41env1-2287920.log"),
        command=["cargo test --offline --release -p brain-deepseek41 --test it forward_real::the_whole -- --test-threads=1 --nocapture --no-native-kernels   # Slurm job 2287920"],
        hardware=one_gpu(2287920),
        configuration={"kernels": "portable (WGSL) only", "gate": "quant: per family 4x the extreme over 5 perturbed twins"},
        methodology={"independent_runs": 1, **PARITY_METHOD},
        limitations=ONE_RUN + [HEAD_ONLY],
    ),
    dict(
        experiment_id="ds40-twin-spread-2287908",
        kind="parity",
        status="negative",
        sources=[
            "ds41env/ds41env-spread-2287908.log",
            "ds41env/twin_spread.py",
            "ds41env/ds41env-twin-2287865.log",
            "ds41env/ds41env-twin-2287866.log",
            "ds41env/ds41env-twin-2287867.log",
            "ds41env/ds41env-twin-2287868.log",
        ],
        build=lambda: p_spread(
            "ds41env/ds41env-spread-2287908.log",
            ["ds41env/ds41env-twin-2287865.log", "ds41env/ds41env-twin-2287866.log", "ds41env/ds41env-twin-2287867.log", "ds41env/ds41env-twin-2287868.log"],
            "ds41env/ds41env-twin-2287865.log",
        ),
        command=[
            "the reference dumper with --perturb-ulps 32 --perturb-seed <seed>, seeds 20261203-06, one 1-GPU job each (Slurm jobs 2287865-68)",
            "python3 twin_spread.py <goldens>   # Slurm job 2287908; committed later as tools/goldens/deepseek41_twin_spread.py",
        ],
        hardware={"nodes": ["four 1-GPU jobs side by side (2287865-68), 16 threads each; the spread on one node (2287908)"], "devices": [A100]},
        configuration={"hypothesis": "one perturbed reference twin is a stable envelope for the quant gate (4x its deviation per family)", "twins": "perturbed (seed 20261202) and perturbed-s20261203..06"},
        methodology={"independent_runs": 5, "timing": "none: a comparison of recorded goldens", "test": "every ordered pair of twins gated as candidate against envelope at 4x; and each twin against the max over the other four"},
        limitations=["The commit is the one the twin jobs printed (the dumper's build); the spread script ran from the job directory (its digest is an artifact).", "Five twins: the extreme over five is itself a sample."],
    ),
    # ---- DS-37/38/39: expert parallel on the 4 A100s of one node
    dict(
        experiment_id="ds37-forward-ep4-2286971",
        kind="ep",
        status="pilot",
        sources=["ds41ep4/ep-2286971.out", "ds41ep4/ds41ep4-2286971.log", "ds41ep4/run.sh"],
        build=lambda: p_ep("ds41ep4/ep-2286971.out", "ds41ep4/ds41ep4-2286971.log"),
        command=["BRAIN_TEST_DEVICE=gpu0,gpu1,gpu2,gpu3:cuda cargo test --offline --release -p brain-deepseek41 --test it forward_ep::the_whole -- --test-threads=1 --nocapture   # Slurm job 2286971"],
        hardware=four_gpu(2286971),
        configuration={"placement": "routed experts in contiguous ranges proportional to each rank's free device bytes", "batch1": "one sequence on rank 0", "batchN": "one sequence per rank"},
        methodology={"warmup": "expert preload; prefill of 19 tokens", "measured_iterations": 30, "independent_runs": 1, "timing": "host wall clock per decode step on each rank; exchange share = host time inside the collectives (an upper bound)", **PARITY_METHOD},
        limitations=ONE_RUN + [HEAD_ONLY, "Built at a roadmap commit (ba75129a6) before the measured code was committed (878f75bb9)."],
    ),
    dict(
        experiment_id="ds38-forward-ep4-2287512",
        kind="ep",
        status="pilot",
        sources=["ds41perf1/ep-2287512.out", "ds41perf1/ds41perf1all-2287512.log", "ds41perf1/run-all.sh"],
        build=lambda: p_ep("ds41perf1/ep-2287512.out", "ds41perf1/ds41perf1all-2287512.log"),
        command=["BRAIN_TEST_DEVICE=gpu0,gpu1,gpu2,gpu3:cuda cargo test --offline --release -p brain-deepseek41 --test it forward_ep::the_whole -- --test-threads=1 --nocapture   # Slurm job 2287512"],
        hardware=four_gpu(2287512),
        configuration={"change": "DS-38: measured product routes, budgets from the driver's free bytes, every expert resident"},
        methodology={"warmup": "expert preload; prefill", "measured_iterations": 30, "independent_runs": 1, "timing": "host wall clock per decode step; kernel time from the backend's timers in the profiling harness"},
        limitations=ONE_RUN + [HEAD_ONLY],
    ),
    dict(
        experiment_id="ds39-batched-1gpu-2287547",
        kind="ep",
        status="superseded",
        superseded_by="ds39-batched-1gpu-2288011",
        sources=["ds41shared/b1g-2287547.out", "ds41shared/ds41sh1-2287547.log", "ds41shared/run-1g-measure.sh"],
        build=lambda: p_batched({"native": "ds41shared/b1g-2287547.out"}, "ds41shared/ds41sh1-2287547.log"),
        command=["cargo test --offline --release -p brain-deepseek41 --test it forward_real::the_batched -- --ignored --test-threads=1 --nocapture   # Slurm job 2287547"],
        hardware=one_gpu(2287547),
        configuration={"harness": "forward_real::the_batched_decode_throughput_on_one_device: random prompts of 19 tokens, batch 1/8/32/128, 4 decode steps each"},
        methodology={"warmup": "a streamed batch-128 prefill first (nothing cached)", "measured_iterations": 4, "independent_runs": 1, "timing": "host wall clock per batched call"},
        limitations=ONE_RUN + ["Built from a tree with uncommitted changes (the log lists them); re-measured on a clean commit (ds39-batched-1gpu-2288011)."],
    ),
    dict(
        experiment_id="ds39-batched-1gpu-2288011",
        kind="ep",
        status="pilot",
        supersedes="ds39-batched-1gpu-2287547",
        sources=["ds41shared/mbv-b1g-2288011.out", "ds41shared/mbv-b1g--no-native-kernels-2288011.out", "ds41shared/ds41mb1-2288011.log", "ds41shared/run-mb-v3.sh"],
        build=lambda: p_batched({"native": "ds41shared/mbv-b1g-2288011.out", "portable": "ds41shared/mbv-b1g--no-native-kernels-2288011.out"}, "ds41shared/ds41mb1-2288011.log"),
        command=["cargo test --offline --release -p brain-deepseek41 --test it -- forward_real::the_batched --ignored --test-threads=1 --nocapture [--no-native-kernels]   # Slurm job 2288011"],
        hardware=one_gpu(2288011),
        configuration={"harness": "as ds39-batched-1gpu-2287547; once with the native kernels, once portable only"},
        methodology={"warmup": "a streamed batch-128 prefill first (nothing cached)", "measured_iterations": 4, "independent_runs": 1, "timing": "host wall clock per batched call"},
        limitations=ONE_RUN + [HEAD_ONLY, "Four decode steps per batch size: the per-step times vary by up to 2x within a run."],
    ),
    dict(
        experiment_id="ds39-batched-ep4-2287548",
        kind="ep",
        status="pilot",
        sources=["ds41shared/b4g-2287548.out", "ds41shared/ds41sh4-2287548.log", "ds41shared/run-4g.sh"],
        build=lambda: p_batched({"ep4": "ds41shared/b4g-2287548.out"}, "ds41shared/ds41sh4-2287548.log", json_key="batched: "),
        command=["cargo test --offline --release -p brain-deepseek41 --test it forward_ep::the_batched -- --ignored --test-threads=1 --nocapture   # 4 A100s, Slurm job 2287548"],
        hardware=four_gpu(2287548),
        configuration={"harness": "forward_ep::the_batched_decode_throughput_expert_parallel: batch 1/8/32/128 on rank 0, every expert resident"},
        methodology={"warmup": "expert preload", "measured_iterations": 4, "independent_runs": 1, "timing": "host wall clock per batched call on the driving rank"},
        limitations=ONE_RUN + ["Built from a tree with uncommitted changes (the log lists them).", "The checkpoint was in the node's page cache."],
    ),
    dict(
        experiment_id="ds39-batch-equality-2288009",
        kind="ep",
        status="pilot",
        sources=["ds41shared/ds41mb1-2288009.log", "ds41shared/mbv-tiny-2288009.out", "ds41shared/run-mb-v1.sh"],
        build=lambda: p_batch_equality("ds41shared/ds41mb1-2288009.log"),
        command=["cargo test --offline --release -p brain-deepseek41 --test it -- forward::the_tiny forward::a_batch serve:: forward_real::the_first_layers --test-threads=1 --nocapture   # Slurm job 2288009"],
        hardware=one_gpu(2288009),
        configuration={"test": "three sequences batched (one joining later) against their single runs, tiny configuration; first 4 layers of the release against the reference"},
        methodology={"independent_runs": 1, "timing": "none (equality)"},
        limitations=ONE_RUN + [HEAD_ONLY],
    ),
    # ---- kernels
    dict(
        experiment_id="kernels-grouped-tc-2287014",
        kind="kernels",
        status="pilot",
        sources=["moe-tc/moe-tc-2287014.log"],
        build=lambda: p_kernels("moe-tc/moe-tc-2287014.log"),
        command=["cargo test --offline --release -p brain-gpu-core --test it grouped_tc_native::time_the_grouped_gemms_at_the_v41_expert_parallel_shape -- --ignored --nocapture   # Slurm job 2287014"],
        hardware=one_gpu(2287014),
        configuration={"shape": "96 experts of 5120 x 2304 (the V4.1 expert at one rank's share), about 256 rows an expert", "operands": "bf16 rounded from fp32 buffers, fp32 accumulation"},
        methodology={"independent_runs": 1, "timing": "device time per launch, mean and minimum over the harness's repetitions; TFLOP/s from the GEMM's 2mnk"},
        limitations=ONE_RUN + [HEAD_ONLY],
    ),
    dict(
        experiment_id="kernels-grouped-stored-2287217",
        kind="kernels",
        status="pilot",
        sources=["moe-dq/moe-dq-2287217.log"],
        build=lambda: p_kernels("moe-dq/moe-dq-2287217.log"),
        command=[
            "cargo test --offline --release -p brain-gpu-core --test it grouped_dq_native::time_the_stored_bank_gemms_at_the_v41_shape -- --ignored --nocapture   # Slurm job 2287217",
            "cargo test --offline --release -p brain-gpu-core --test it grouped_dq_native::time_the_mxfp4_gemv_at_the_v41_shapes -- --ignored --nocapture",
        ],
        hardware=one_gpu(2287217),
        configuration={"banks": "96 experts as stored: MXFP4 (E2M1 codes, E8M0 scales) or FP8 with 32 x 32 tiles", "rows an expert": "1, 8, 32, 256"},
        methodology={"independent_runs": 1, "timing": "device time per launch, mean and minimum; fractions of the 283 TFLOP/s bf16 and 1768 GB/s HBM roofs as the harness states them"},
        limitations=ONE_RUN + [HEAD_ONLY, "The roofs the harness divides by are the 8-GPU roofline record's values, not re-measured in this job."],
    ),
    # ---- the expert-parallel MoE layer (model::moe::ep) on 4 A100s
    dict(
        experiment_id="moe-ep-fwd-wgsl-2286564",
        kind="moe-ep",
        status="pilot",
        sources=["moe-ep4-2286564.log", "moe-ep4.sbatch"],
        build=lambda: p_moe_ep("moe-ep4-2286564.log", {"forward": "measure_moe_ep ... "}),
        command=["cargo test --offline --release -p brain-model --test it nccl_job::measure_moe_ep -- --ignored --nocapture   # 4 A100s, Slurm job 2286564"],
        hardware=four_gpu(2286564),
        configuration={"shape": "hidden 5120, expert width 2304, 384 experts top-6 from random logits, clamped SwiGLU, fp32 weights, 96 experts a rank, 4096 tokens a rank", "gemm": "WGSL reference grouped GEMMs"},
        methodology={"warmup": 1, "measured_iterations": "5 untimed-phase runs (median layer time), 3 phase-timed runs (median per phase)", "independent_runs": 1, "timing": "host wall clock around each layer, device synchronised"},
        limitations=ONE_RUN + [HEAD_ONLY, "Random router logits: balanced routing; a skewed router moves the bound to the busiest rank."],
    ),
    dict(
        experiment_id="moe-ep-bwd-wgsl-2286799",
        kind="moe-ep",
        status="pilot",
        sources=["moe-bwd4-2286799.log", "moe-bwd4.sbatch"],
        build=lambda: p_moe_ep("moe-bwd4-2286799.log", {"backward": "measure_moe_ep_bwd ... "}),
        command=["cargo test --offline --release -p brain-model --test it nccl_job::measure_moe_ep_bwd -- --ignored --nocapture   # 4 A100s, Slurm job 2286799"],
        hardware=four_gpu(2286799),
        configuration={"shape": "as moe-ep-fwd-wgsl-2286564", "variants": "frozen experts (input and routing gradients); trainable (plus gate/up/down weight gradients)"},
        methodology={"warmup": 1, "measured_iterations": 3, "independent_runs": 1, "timing": "host wall clock, median of 3; phases median of 3 timed runs"},
        limitations=ONE_RUN + [HEAD_ONLY],
    ),
    dict(
        experiment_id="moe-ep-tensor-core-2287022",
        kind="moe-ep",
        status="pilot",
        sources=["moe-tc/moe-tc4-2287022.log"],
        build=lambda: p_moe_ep("moe-tc/moe-tc4-2287022.log", {"forward": "measure_moe_ep ... ", "backward": "measure_moe_ep_bwd ... "}),
        command=["cargo test --offline --release -p brain-model --test it nccl_job::measure_moe_ep -- --ignored --nocapture; ... nccl_job::measure_moe_ep_bwd   # 4 A100s, Slurm job 2287022"],
        hardware=four_gpu(2287022),
        configuration={"shape": "as moe-ep-fwd-wgsl-2286564", "arithmetics": "reference (WGSL fp32 grouped GEMMs) and tensor_core (GroupedGemm::TensorCore) timed in one run"},
        methodology={"warmup": 1, "measured_iterations": "forward 5, backward 3 (medians)", "independent_runs": 1, "timing": "host wall clock, device synchronised"},
        limitations=ONE_RUN + [HEAD_ONLY],
    ),
    dict(
        experiment_id="moe-ep-stored-2287534",
        kind="moe-ep",
        status="pilot",
        sources=["moe-dq/moe-dq4-2287534.log"],
        build=lambda: p_moe_ep("moe-dq/moe-dq4-2287534.log", {"stored": "measure_moe_ep_stored ... "}),
        command=["cargo test --offline --release -p brain-model --test it nccl_job::measure_moe_ep_stored -- --ignored --nocapture   # 4 A100s, Slurm job 2287534"],
        hardware=four_gpu(2287534),
        configuration={"shape": "as moe-ep-fwd-wgsl-2286564", "banks": "96 experts a rank as stored MXFP4 (GroupedBank::Stored)"},
        methodology={"warmup": 1, "measured_iterations": "forward 5, backward 3 (medians)", "independent_runs": 1, "timing": "host wall clock, device synchronised"},
        limitations=ONE_RUN + [HEAD_ONLY],
    ),
    # ---- DS-41/43: QLoRA on the whole release on one A100
    dict(
        experiment_id="ds41-qlora-1gpu-lr2e-3-2288636",
        kind="training",
        status="negative",
        sources=["ds41train/real-2288636.out", "ds41train/ds41trR-2288636.log"],
        build=lambda: p_training("ds41train/real-2288636.out", "ds41train/ds41trR-2288636.log"),
        command=["cargo test --offline --release -p brain-deepseek41 --test it train_real:: -- --ignored --test-threads=1 --nocapture   # learning rate 2e-3, 6 passes, Slurm job 2288636"],
        hardware=one_gpu(2288636),
        configuration={"adapters": "rank 16, alpha 32 on wq_a, wq_b, wkv, wo_b of all 40 layers", "data": "two 64-token sequences trained as a fixed batch, two held out", "lr": "2e-3", "passes": 6, "numerics": "f32 activations"},
        methodology={"warmup": "a streamed held-out pass", "measured_iterations": 12, "independent_runs": 1, "timing": "host wall clock per step; kernels from the backend's timers in one profiled step"},
        limitations=ONE_RUN + ["Built from a tree with uncommitted changes (the log lists them).", "The held-out loss rose (overfitting of two sequences); the harness's check failed, as it should."],
    ),
    dict(
        experiment_id="ds41-qlora-1gpu-2288700",
        kind="training",
        status="pilot",
        sources=["ds41train/real-2288700.out", "ds41train/ds41trR-2288700.log"],
        build=lambda: p_training("ds41train/real-2288700.out", "ds41train/ds41trR-2288700.log"),
        command=["cargo test --offline --release -p brain-deepseek41 --test it train_real:: -- --ignored --test-threads=1 --nocapture   # learning rate 5e-4, 4 passes, Slurm job 2288700"],
        hardware=one_gpu(2288700),
        configuration={"adapters": "rank 16, alpha 32 on wq_a, wq_b, wkv, wo_b of all 40 layers (320 tensors)", "data": "two 64-token sequences trained as a fixed batch, two held out", "lr": "5e-4", "passes": 4, "numerics": "f32 activations", "expert cache": "LRU"},
        methodology={"warmup": "a streamed held-out pass", "measured_iterations": 8, "independent_runs": 1, "timing": "host wall clock per step; kernels from the backend's timers in one profiled step"},
        limitations=ONE_RUN + ["Built from a tree with uncommitted changes (the log lists them).", "Two training sequences: learning, not generalisation, is what the run shows."],
    ),
    dict(
        experiment_id="ds43-qlora-1gpu-served-2289041",
        kind="training",
        status="invalidated",
        superseded_by="ds43-qlora-1gpu-served-2289154",
        sources=["ds41trfast/real-2289041.out", "ds41trfast/ds41tf-2289041.log"],
        build=lambda: p_training("ds41trfast/real-2289041.out", "ds41trfast/ds41tf-2289041.log", part=0),
        command=["cargo test --offline --release -p brain-deepseek41 --test it train_real::qlora_learns_on_the_release_on_one_device -- --ignored --test-threads=1 --nocapture   # Slurm job 2289041"],
        hardware=one_gpu(2289041),
        configuration={"numerics": "served arithmetic (quant activations, straight-through)", "eviction": "planned (Belady over the step's selections)", "host tier": "yes"},
        methodology={"warmup": "a streamed held-out pass", "measured_iterations": 8, "independent_runs": 1, "timing": "host wall clock per step"},
        limitations=["Invalidated: the backward read the shared expert's saved gate pre-activation, which the forward had overwritten with its fake-quantised value, so the run did not learn (training 3.67 -> 3.31, held-out up). Fixed by recomputing the gate projection; re-measured as ds43-qlora-1gpu-served-2289154.", "Built from a tree with uncommitted changes (the log lists them)."],
    ),
    dict(
        experiment_id="ds43-qlora-1gpu-f32-planned-2289041",
        kind="training",
        status="pilot",
        sources=["ds41trfast/real-2289041.out", "ds41trfast/ds41tf-2289041.log"],
        build=lambda: p_training("ds41trfast/real-2289041.out", "ds41trfast/ds41tf-2289041.log", part=1),
        command=["cargo test --offline --release -p brain-deepseek41 --test it train_real::qlora_learns_on_the_release_on_one_device_in_f32_activations -- --ignored --test-threads=1 --nocapture   # Slurm job 2289041"],
        hardware=one_gpu(2289041),
        configuration={"numerics": "f32 activations", "eviction": "planned", "host tier": "none: the job's host memory was still held by the run before it in the same process (plan: 0 experts)"},
        methodology={"warmup": "a streamed held-out pass", "measured_iterations": 8, "independent_runs": 1, "timing": "host wall clock per step"},
        limitations=ONE_RUN + ["Built from a tree with uncommitted changes (the log lists them)."],
    ),
    dict(
        experiment_id="ds43-qlora-1gpu-served-2289154",
        kind="training",
        status="superseded",
        supersedes="ds43-qlora-1gpu-served-2289041",
        superseded_by="ds43-qlora-1gpu-served-2289230",
        sources=["ds41trfast/real-2289154.out", "ds41trfast/ds41tf-2289154.log"],
        build=lambda: p_training("ds41trfast/real-2289154.out", "ds41trfast/ds41tf-2289154.log"),
        command=["cargo test --offline --release -p brain-deepseek41 --test it train_real::qlora_learns_on_the_release_on_one_device -- --ignored --test-threads=1 --nocapture   # Slurm job 2289154"],
        hardware=one_gpu(2289154),
        configuration={"numerics": "served arithmetic", "eviction": "planned", "host tier": "yes"},
        methodology={"warmup": "a streamed held-out pass", "measured_iterations": 8, "independent_runs": 1, "timing": "host wall clock per step"},
        limitations=ONE_RUN + ["Built from a tree with uncommitted changes (the log lists them); re-measured as ds43-qlora-1gpu-served-2289230 with the cooperative query half of the attention backward."],
    ),
    dict(
        experiment_id="ds43-qlora-1gpu-served-2289230",
        kind="training",
        status="pilot",
        supersedes="ds43-qlora-1gpu-served-2289154",
        sources=["ds41trfast/real-2289230.out", "ds41trfast/ds41tf-2289230.log"],
        build=lambda: p_training("ds41trfast/real-2289230.out", "ds41trfast/ds41tf-2289230.log"),
        command=["cargo test --offline --release -p brain-deepseek41 --test it train_real::qlora_learns_on_the_release_on_one_device -- --ignored --test-threads=1 --nocapture   # Slurm job 2289230"],
        hardware=one_gpu(2289230),
        configuration={"numerics": "served arithmetic (quant activations, frozen products on tensor cores, straight-through gradients)", "eviction": "planned (Belady over the step's selections)", "host tier": "planned from the job's measured host memory"},
        methodology={"warmup": "a streamed held-out pass", "measured_iterations": 8, "independent_runs": 1, "timing": "host wall clock per step; kernels from the backend's timers in one profiled step"},
        limitations=ONE_RUN + ["Built from a tree with uncommitted changes (the log lists them).", "Two training sequences: learning, not generalisation, is what the run shows."],
    ),
    dict(
        experiment_id="ds43-train-tiny-2289230",
        kind="training",
        status="pilot",
        sources=["ds41trfast/fin-2289230-1.out", "ds41trfast/fin-2289230-2.out", "ds41trfast/fin-2289230-3.out", "ds41trfast/ds41tf-2289230.log"],
        build=lambda: p_tiny({"1": "ds41trfast/fin-2289230-1.out", "2": "ds41trfast/fin-2289230-2.out", "3": "ds41trfast/fin-2289230-3.out"}, "ds41trfast/ds41tf-2289230.log"),
        command=["cargo test --offline --release -p brain-deepseek41 --test it train:: -- --test-threads=1 --nocapture   # three times in Slurm job 2289230"],
        hardware=one_gpu(2289230),
        configuration={"model": "the tiny configuration (every mechanism, random weights)", "checks": "training forward loss against the reference; adapter gradients against central finite differences (directional for all 72 tensors, element-wise for four); eight AdamW steps exact against stored arithmetic; served arithmetic against f32"},
        methodology={"independent_runs": 3, "timing": "none (correctness)", "tolerances": "finite differences within 2 % or 2e-3 (directional), element-wise as the test states"},
        limitations=["Three runs in one job of a build from a tree with uncommitted changes (the log lists them): a pilot by the contract, though the runs are bit-identical."],
    ),
    # ---- DS-42: direct edits of the release on one A100
    dict(
        experiment_id="ds42-edit-1gpu-2289217",
        kind="editing",
        status="pilot",
        sources=["ds41edit/real-2289217.out", "ds41edit/ds41edR-2289217.log"],
        build=lambda: p_edit("ds41edit/real-2289217.out", "ds41edit/ds41edR-2289217.log"),
        command=["cargo test --offline --release -p brain-deepseek41 --test it edit_real::associations_are_edited_into_the_release_on_one_device -- --ignored --test-threads=1 --nocapture   # Slurm job 2289217"],
        hardware=one_gpu(2289217),
        configuration={"associations": "ax42-watchdog, kelmar-ceo, fjord-lang (invented), eiffel-rome (counterfactual)", "sites": "ffn.shared_experts.w2 of layers 6-10, rank 8", "preserved": "32 rows of 32 tokens of the repository's prose", "search": "in the subspace an output change can write (h + g (x) dy)"},
        methodology={"independent_runs": 1, "timing": "host wall clock per phase; one search step under the backend's kernel timers"},
        limitations=ONE_RUN + ["Built from a tree with uncommitted changes (the log lists them).", "Four associations, one paraphrase pair each, four unrelated prompts."],
    ),
    dict(
        experiment_id="ds42-edit-1gpu-free-copies-2289212",
        kind="editing",
        status="negative",
        sources=["ds41edit/real-2289212.out", "ds41edit/ds41edR-2289212.log"],
        build=lambda: p_edit("ds41edit/real-2289212.out", "ds41edit/ds41edR-2289212.log"),
        command=["cargo test --offline --release -p brain-deepseek41 --test it edit_real::associations_are_edited_into_the_release_on_one_device -- --ignored --test-threads=1 --nocapture   # Slurm job 2289212"],
        hardware=one_gpu(2289212),
        configuration={"hypothesis": "searching the target over all four hyper-connected copies freely lets the solves write it", "search": "all four copies free"},
        methodology={"independent_runs": 1, "timing": "host wall clock per phase"},
        limitations=ONE_RUN + ["Built from a tree with uncommitted changes (the log lists them).", "The method this tests was replaced by the subspace search of ds42-edit-1gpu-2289217."],
    ),
]


def main():
    global JOBS
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    JOBS, data = Path(sys.argv[1]), Path(sys.argv[2])
    only = set(sys.argv[3:])
    specs = [dict(s) for s in RECORDS if not only or s["experiment_id"] in only]
    built = {}
    for spec in specs:
        out = data / spec["kind"] / f"{spec['experiment_id']}.json"
        if out.exists():
            print(f"{out} exists: records are immutable, skipped")
            continue
        payload = spec.pop("build")()
        sources = spec.pop("sources")
        kind = spec.pop("kind")
        rec = {"schema_version": 1, "experiment_id": spec.pop("experiment_id"), "status": spec.pop("status")}
        rec["brain_commit"] = payload["software"]["commit"]
        rec.update(spec)
        rec["artifacts"] = [{"location": str((JOBS / s).resolve()), "sha256": sha(s)} for s in sources]
        rec["payload"] = payload
        built[rec["experiment_id"]] = (data / kind / f"{rec['experiment_id']}.json", rec)
    ids = records.load(data)
    ids.update(built)
    bad = [f"{eid}: {b}" for eid, (p, r) in built.items() for b in records.problems(p, r, ids)]
    if bad:
        raise SystemExit("\n".join(bad))
    for p, r in built.values():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(r, indent=1, ensure_ascii=False) + "\n")
        print(p)


if __name__ == "__main__":
    main()
