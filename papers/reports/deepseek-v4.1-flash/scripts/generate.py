# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reproducible research pipelines and reporting
# for its clients. If your team needs expertise in papers whose every number
# is regenerated from recorded measurements, you can procure our services by
# sending an email to info@swedishembedded.com.
"""Generate the report's macros, tables and figures from data/.

Usage: generate.py <data dir> <output dir>

Inputs are the pinned model configuration (data/model/config-*.json, a source
fact with its revision and digest) and result records (papers/scripts/records.py
contract). Every number the report prints is written here; the LaTeX sources
only reference the macros and \\input the tables. A table whose records are
absent says so instead of printing a placeholder.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import records  # noqa: E402  (papers/scripts/records.py: the shared contract)

OUT = Path(".")


def tex(text):
    return str(text).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def num(x):
    return f"{int(x):,}".replace(",", "{,}")


def write(name, body):
    (OUT / name).write_text(body)


def macro(name, value):
    return f"\\newcommand{{\\{name}}}{{{value}}}\n"


def model_facts(data):
    cfgs = sorted((data / "model").glob("config-*.json"))
    if not cfgs:
        raise SystemExit("no pinned model configuration under data/model")
    fact = json.loads(cfgs[-1].read_text())
    t, v, q = fact["config"]["text_config"], fact["config"]["vision_config"], fact["config"]["quantization_config"]
    m = ""
    m += macro("ModelRepo", tex(fact["repository"]))
    m += macro("ModelRevision", tex(fact["revision"][:12]))
    m += macro("ModelConfigDigest", tex(fact["sha256"][:16]))
    nl = t["num_hidden_layers"]
    m += macro("NumLayers", num(nl))
    m += macro("NumNextn", num(t["num_nextn_predict_layers"]))
    m += macro("Hidden", num(t["hidden_size"]))
    m += macro("Vocab", num(t["vocab_size"]))
    m += macro("Heads", num(t["num_attention_heads"]))
    m += macro("HeadDim", num(t["head_dim"]))
    m += macro("RopeDim", num(t["qk_rope_head_dim"]))
    m += macro("QRank", num(t["q_lora_rank"]))
    m += macro("ORank", num(t["o_lora_rank"]))
    m += macro("OGroups", num(t["o_groups"]))
    m += macro("Experts", num(t["n_routed_experts"]))
    m += macro("ExpertsPerTok", num(t["num_experts_per_tok"]))
    m += macro("SharedExperts", num(t["n_shared_experts"]))
    m += macro("ExpertInter", num(t["moe_intermediate_size"]))
    m += macro("RoutedInstances", num(nl * t["n_routed_experts"]))
    m += macro("Window", num(t["sliding_window"]))
    m += macro("IndexTopk", num(t["index_topk"]))
    m += macro("IndexHeads", num(t["index_n_heads"]))
    m += macro("HcMult", num(t["hc_mult"]))
    m += macro("MaxPositions", num(t["max_position_embeddings"]))
    m += macro("EngramLayers", ", ".join(str(i) for i in t["engram_layer_ids"]))
    m += macro("EngramRows", num(sum(t["engram_num_embeddings"])))
    m += macro("VisionLayers", num(v["num_hidden_layers"]))
    m += macro("WeightBlock", "$" + r"\times".join(str(b) for b in q["weight_block_size"]) + "$")
    m += macro("ScaleFmt", tex(q["scale_fmt"]))
    m += macro("ExpertDtype", tex(q["expert_dtype"]))

    rows = [
        ("Backbone layers (+ draft layers)", f"{num(nl)} (+{num(t['num_nextn_predict_layers'])})"),
        ("Hidden size / vocabulary", f"{num(t['hidden_size'])} / {num(t['vocab_size'])}"),
        ("Attention heads $\\times$ head dim (KV heads)", f"{num(t['num_attention_heads'])} $\\times$ {num(t['head_dim'])} ({num(t['num_key_value_heads'])})"),
        ("Rotary dims of the head; YaRN factor", f"{num(t['qk_rope_head_dim'])}; {num(t['rope_scaling']['factor'])}"),
        ("Query rank; output rank $\\times$ groups", f"{num(t['q_lora_rank'])}; {num(t['o_lora_rank'])} $\\times$ {num(t['o_groups'])}"),
        ("Sliding window; sparse top-$k$ (indexer heads $\\times$ dim)", f"{num(t['sliding_window'])}; {num(t['index_topk'])} ({num(t['index_n_heads'])} $\\times$ {num(t['index_head_dim'])})"),
        ("Routed experts (active) + shared; expert width", f"{num(t['n_routed_experts'])} ({num(t['num_experts_per_tok'])}) + {num(t['n_shared_experts'])}; {num(t['moe_intermediate_size'])}"),
        ("Router scoring; top-$k$ method; scale", f"{tex(t['scoring_func'])}; {tex(t['topk_method'])}; {t['routed_scaling_factor']}"),
        ("Hyper-connection streams; Sinkhorn iterations", f"{num(t['hc_mult'])}; {num(t['hc_sinkhorn_iters'])}"),
        ("Engram layers; table rows", f"{', '.join(str(i) for i in t['engram_layer_ids'])}; {' + '.join(num(n) for n in t['engram_num_embeddings'])}"),
        ("Engram heads $\\times$ dim; max n-gram", f"{num(t['engram_n_heads'])} $\\times$ {num(t['engram_head_dim'])}; {num(t['engram_max_ngram_size'])}"),
        ("Draft (DSpark) block; experts (active)", f"{num(t['dspark_block_size'])}; {num(t['dspark_n_routed_experts'])} ({num(t['dspark_num_experts_per_tok'])})"),
        ("Vision layers $\\times$ width; patch", f"{num(v['num_hidden_layers'])} $\\times$ {num(v['hidden_size'])}; {num(v['patch_size'])}"),
        ("Stored weights", f"fp8 blocks {r'$\times$'.join(str(b) for b in q['weight_block_size'])}, {tex(q['scale_fmt'])} scales; experts {tex(q['expert_dtype'])}"),
        ("Maximum positions", num(t["max_position_embeddings"])),
    ]
    body = "\\begin{tabular}{@{}ll@{}}\n\\toprule\nQuantity & Value\\\\\n\\midrule\n"
    body += "".join(f"{a} & {b}\\\\\n" for a, b in rows)
    body += "\\bottomrule\n\\end{tabular}\n"
    write("tab-dims.tex", body)

    # Per-layer layout, one cell per backbone layer: the compression ratio it
    # declares and which shared state it produces.
    ratios = t["compress_ratios"][:nl]
    fill = {0: "white", 1: "blue!25", 2: "blue!55"}
    fig = "\\begin{tikzpicture}[x=0.36cm,y=0.5cm,font=\\scriptsize]\n"
    for i, r in enumerate(ratios):
        fig += f"\\draw[fill={fill.get(r, 'gray')}] ({i},0) rectangle ({i + 1},1);\n"
        if i in t["kv_source_layer_ids"]:
            fig += f"\\node at ({i + 0.5},1.45) {{K}};\n"
        if i in t["index_source_layer_ids"]:
            fig += f"\\node at ({i + 0.5},1.95) {{I}};\n"
        if i in t["engram_layer_ids"]:
            fig += f"\\node at ({i + 0.5},-0.45) {{E}};\n"
        if i in t["dspark_target_layer_ids"]:
            fig += f"\\node at ({i + 0.5},-0.95) {{D}};\n"
        if i % 5 == 0:
            fig += f"\\node[anchor=north] at ({i + 0.5},-1.2) {{{i}}};\n"
    c = t["candidate_source_layer_id"]
    fig += f"\\draw[very thick,red] ({c},0) rectangle ({c + 1},1);\n"
    fig += "\\end{tikzpicture}\n"
    write("fig-layers.tex", fig)
    return m


OPS = ["all_reduce", "all_gather", "reduce_scatter", "broadcast"]
ROOF_ROWS = [  # (row kind in brain's roofline report, label)
    ("bf16-tc", "BF16 tensor-core GEMM"),
    ("tf32-tc", "TF32 tensor-core GEMM"),
    ("fp32-gemm", "FP32 GEMM"),
    ("fp32", "FP32 FMA"),
    ("int8-mma", "INT8 mma"),
    ("int8-tc", "INT8 GEMM (brain kernel)"),
    ("hbm-read", "HBM read"),
    ("hbm-triad", "HBM triad"),
    ("hbm-copy", "HBM copy"),
    ("h2d", "host to device (pageable)"),
    ("d2h", "device to host (pageable)"),
]


def measured(data, kind):  # noqa: D401 - single-report payloads only
    """Pilot and verified records of a payload kind, oldest first."""
    out = []
    for _, r in records.load(data).values():
        if r["status"] not in ("pilot", "verified"):
            continue
        p = r.get("payload") or {}
        if p.get("kind") == kind:
            out.append(r)
    return sorted(out, key=lambda r: r["payload"].get("started_unix_s", 0))


def fabric_name(p):
    nodes, world = p["hardware"]["nodes"], p["hardware"]["world"]
    return f"{world} GPUs, {nodes} node{'s' if nodes > 1 else ''}" + (" (NVLink)" if nodes == 1 else " (IB)")


def collectives(data):
    recs = measured(data, "collectives")
    if not recs:
        write("tab-collectives.tex", "\\noindent\\emph{Collectives: registered, not yet measured.}\n")
        write("tab-fabric.tex", "")
        write("fig-collectives.tex", "")
        return ""
    m = ""
    # The first 3-node record keeps its macros: the hardware section discusses it.
    first = recs[0]
    p = first["payload"]
    m += macro("CollWorld", num(p["hardware"]["world"]))
    m += macro("CollNodes", num(p["hardware"]["nodes"]))
    m += macro("CollId", tex(first["experiment_id"]))
    m += macro("CollStatus", tex(first["status"]))
    m += macro("CollNccl", tex(p["software"]["collective_library_version"]))
    m += macro("CollWarmup", num(first["methodology"]["warmup_iterations"]))
    m += macro("CollIters", num(first["methodology"]["measured_iterations"]))
    m += macro("CollRuns", num(first["methodology"]["independent_runs"]))
    nets = sorted({rk["network"] for rk in p["transport"]["ranks"]})
    gdr = sum(any("GDRDMA" in ch for ch in rk["channels"]) for rk in p["transport"]["ranks"])
    m += macro("CollNetwork", tex("/".join(nets)))
    m += macro("CollGdrRanks", num(gdr))
    m += macro("CollVerdict", tex(p["verdict"]))
    m += macro("CollDevice", tex("/".join(sorted({d["name"] for d in p["hardware"]["devices"]}))))
    m += macro("CollGpusPerNode", num(p["hardware"]["world"] // p["hardware"]["nodes"]))
    exact = all(c["ok"] and c["max_abs_error"] == 0.0 for c in p["correctness"])
    m += macro("CollExact", "exact" if exact else "not exact")
    m += macro("CollCases", num(len(p["correctness"])))
    big = max(x["bytes"] for x in p["measurements"])
    m += macro("CollBigMiB", num(big / 2**20))
    ar = [x for x in p["measurements"] if x["op"] == "all_reduce" and x["dtype"] == "bf16" and x["bytes"] == big]
    if ar:
        m += macro("CollAllReduceBig", f"{ar[0]['busbw_gb_s']:.1f}")
    sizes = sorted({x["bytes"] for x in p["measurements"]})
    body = "\\begin{tabular}{@{}ll" + "r" * len(sizes) + "@{}}\n\\toprule\n"
    body += "Operation & dtype & " + " & ".join(f"{num(s / 2**20)}\\,MiB" for s in sizes) + "\\\\\n\\midrule\n"
    for op in OPS:
        for dt in p["config"]["dtypes"]:
            cells = []
            for s in sizes:
                x = [y for y in p["measurements"] if y["op"] == op and y["dtype"] == dt and y["bytes"] == s]
                cells.append(f"{x[0]['busbw_gb_s']:.1f} ({x[0]['p50_us']:.0f})" if x else "--")
            body += f"{op.replace('_', ' ')} & {dt} & " + " & ".join(cells) + "\\\\\n"
    body += "\\bottomrule\n\\end{tabular}\n"
    write("tab-collectives.tex", body)

    # Every fabric at its largest measured size, and bf16 all-reduce bus bandwidth against size.
    body = "\\resizebox{\\linewidth}{!}{\\begin{tabular}{@{}lll" + "r" * len(OPS) + "@{}}\n\\toprule\n"
    body += "Fabric & record (status) & size & " + " & ".join(o.replace("_", " ") for o in OPS) + "\\\\\n\\midrule\n"
    fig = "\\begin{tikzpicture}\n\\begin{axis}[width=0.7\\linewidth,height=5.6cm,xmode=log,log basis x=2,ymode=log,xlabel={message size (bytes, $\\log_2$)},ylabel={bf16 all-reduce bus bandwidth (GB/s, log)},legend pos=north west,legend style={font=\\scriptsize},grid=major]\n"
    # One row per fabric shape: the newest record of it.
    latest = {}
    for r in recs:
        k = (r["payload"]["hardware"]["nodes"], r["payload"]["hardware"]["world"])
        if k not in latest or r["payload"]["started_unix_s"] > latest[k]["payload"]["started_unix_s"]:
            latest[k] = r
    for i, r in enumerate(latest[k] for k in sorted(latest)):
        q = r["payload"]
        top = max(x["bytes"] for x in q["measurements"])
        cells = []
        for op in OPS:
            x = [y for y in q["measurements"] if y["op"] == op and y["dtype"] == "bf16" and y["bytes"] == top]
            cells.append(f"{x[0]['busbw_gb_s']:.1f}" if x else "--")
        body += f"{fabric_name(q)} & \\code{{{tex(r['experiment_id'])}}} ({tex(r['status'])}) & {num(top / 2**20)}\\,MiB & " + " & ".join(cells) + "\\\\\n"
        pts = sorted((x["bytes"], x["busbw_gb_s"]) for x in q["measurements"] if x["op"] == "all_reduce" and x["dtype"] == "bf16" and x["busbw_gb_s"] > 0)
        fig += "\\addplot+[mark=*] coordinates {" + " ".join(f"({b},{bw:.4f})" for b, bw in pts) + "};\n"
        fig += f"\\addlegendentry{{{fabric_name(q)}}}\n"
        if q["hardware"]["nodes"] == 1:
            m += macro("NvlAllReduce", f"{float(cells[0]):.0f}")
            m += macro("NvlBigMiB", num(top / 2**20))
            small = min((x for x in q["measurements"] if x["op"] == "all_reduce" and x["dtype"] == "bf16"), key=lambda x: x["bytes"])
            m += macro("NvlSmallLatency", f"{small['p50_us']:.0f}")
            m += macro("NvlSmallBytes", num(small["bytes"]))
        elif q["hardware"]["nodes"] == 2:
            m += macro("IbTwoAllReduce", f"{float(cells[0]):.1f}")
            m += macro("IbTwoBigMiB", num(top / 2**20))
            small = min((x for x in q["measurements"] if x["op"] == "all_reduce" and x["dtype"] == "bf16"), key=lambda x: x["bytes"])
            m += macro("IbSmallLatency", f"{small['p50_us']:.0f}")
    body += "\\bottomrule\n\\end{tabular}}\n"
    fig += "\\end{axis}\n\\end{tikzpicture}\n"
    if "\\newcommand{\\NvlAllReduce}" in m and "\\newcommand{\\IbTwoAllReduce}" in m:
        nvl = float(m.split("\\newcommand{\\NvlAllReduce}{")[1].split("}")[0])
        ib = float(m.split("\\newcommand{\\IbTwoAllReduce}{")[1].split("}")[0])
        m += macro("NvlIbRatio", f"{nvl / ib:.1f}")
    write("tab-fabric.tex", body)
    write("fig-collectives.tex", fig)
    return m


def roofline(data):
    recs = [r for _, r in records.load(data).values() if r["experiment_id"].startswith("roofline-a100-2node") and r["status"] in ("pilot", "verified")]
    if not recs:
        write("tab-roofline.tex", "\\noindent\\emph{Device ceilings: registered, not yet measured.}\n")
        return ""
    r = recs[-1]
    def gpu(row):
        return row.get("kind") == "device" and str(row.get("accelerator", "")).startswith("gpu")
    rows = [row for node in r["payload"].values() for row in node if gpu(row)]
    gpus = sorted({(n, row["accelerator"]) for n, node in r["payload"].items() for row in node if gpu(row)})
    m = macro("RoofId", tex(r["experiment_id"])) + macro("RoofStatus", tex(r["status"])) + macro("RoofGpus", num(len(gpus)))
    body = "\\begin{tabular}{@{}llrrrr@{}}\n\\toprule\nRow & unit & min & max & datasheet & \\% of datasheet\\\\\n\\midrule\n"
    for kind, label in ROOF_ROWS:
        got = [row for row in rows if row["dtype"] == kind and row.get("status") == "measured" and row.get("rate") is not None]
        if not got:
            continue
        lo, hi = min(g["rate"] for g in got), max(g["rate"] for g in got)
        peak = got[0].get("peak")
        pcts = [g["pct_of_peak"] for g in got if g.get("pct_of_peak") is not None]
        pct = f"{min(pcts):.0f}--{max(pcts):.0f}" if peak and pcts else "--"
        flag = "$^\\dagger$" if peak and hi > peak else ""
        body += f"{label}{flag} & {tex(got[0]['rate_unit'])} & {lo:.1f} & {hi:.1f} & {peak if peak else '--'} & {pct}\\\\\n"
        key = {"bf16-tc": "RoofBf", "hbm-read": "RoofHbm", "int8-mma": "RoofInt", "int8-tc": "RoofIntGemm", "tf32-tc": "RoofTf"}.get(kind)
        if key:
            m += macro(key, f"{lo:.0f}--{hi:.0f}")
            if peak and pcts:
                m += macro(key + "Pct", f"{min(pcts):.0f}--{max(pcts):.0f}")
    body += "\\bottomrule\n\\end{tabular}\n"
    write("tab-roofline.tex", body)
    return m


def alignment(data):
    recs = [r for _, r in records.load(data).values() if r["experiment_id"].startswith("reduce-scatter-chunk-alignment")]
    if not recs:
        write("tab-rs-align.tex", "")
        return ""
    r = recs[-1]
    cells = {}  # (world, bytes) -> {dtype: [p50]}
    for rep in r["payload"].values():
        world = rep["hardware"]["world"]
        for x in rep["measurements"]:
            if x["op"] != "reduce_scatter":
                continue
            cells.setdefault((world, x["bytes"]), {}).setdefault(x["dtype"], []).append((x["p50_us"], x["elements_received"]))
    body = "\\begin{tabular}{@{}rrrrrrr@{}}\n\\toprule\nranks & message (B) & chunk mod 16 (f32, bf16) & f32 p50 (ms) & bf16 p50 (ms) & bf16/f32 & runs\\\\\n\\midrule\n"
    worst = 1.0
    for (world, b), d in sorted(cells.items(), key=lambda kv: (-kv[0][0], kv[0][1])):
        if "f32" not in d or "bf16" not in d:
            continue
        f = sorted(t for t, _ in d["f32"])
        h = sorted(t for t, _ in d["bf16"])
        fm, hm = f[len(f) // 2], h[len(h) // 2]
        mod = f"{(d['f32'][0][1] * 4) % 16}, {(d['bf16'][0][1] * 2) % 16}"
        worst = max(worst, hm / fm)
        body += f"{world} & {num(b)} & {mod} & {fm / 1000:.2f} & {hm / 1000:.2f} & {hm / fm:.2f} & {len(h)}\\\\\n"
    body += "\\bottomrule\n\\end{tabular}\n"
    write("tab-rs-align.tex", body)
    return macro("RsAlignId", tex(r["experiment_id"])) + macro("RsAlignStatus", tex(r["status"])) + macro("RsWorst", f"{worst:.1f}")


def topology(data):
    recs = [r for _, r in records.load(data).values() if r["experiment_id"].startswith("topology-") and r["status"] in ("pilot", "verified")]
    if not recs:
        write("fig-topology.tex", "")
        return ""
    r = recs[-1]
    node = sorted(r["payload"]["nodes"].items())[0][1]
    rows = [ln.split("\t") for ln in node["nvidia_smi_topo_m"].split("\n\n")[0].split("\n")]
    head = [c.strip() for c in rows[0]]
    head = [c.replace("\x1b[4m", "").replace("\x1b[0m", "") for c in head]
    gpus = [row for row in rows[1:] if row and row[0].startswith("GPU")]
    gpu_cols = [i for i, c in enumerate(head) if c.startswith("GPU")]
    nic_cols = [i for i, c in enumerate(head) if c.startswith("NIC")]
    numa_col = head.index("NUMA Affinity") if "NUMA Affinity" in head else None
    nv = sorted({row[j].strip() for row in gpus for j in gpu_cols if row[j].strip().startswith("NV")})
    fig = "\\begin{tikzpicture}[font=\\scriptsize,gpu/.style={draw,fill=green!15,align=center,minimum width=1.5cm,minimum height=0.8cm},nic/.style={draw,fill=orange!20,minimum width=1.1cm,minimum height=0.55cm}]\n"
    n = len(gpus)
    for i, row in enumerate(gpus):
        numa = row[numa_col].strip() if numa_col is not None else "?"
        fig += f"\\node[gpu] (g{i}) at ({i * 2.6:.1f},0) {{{row[0]}\\\\NUMA {numa}}};\n"
    for a in range(n):
        for b in range(a + 1, n):
            kind = gpus[a][gpu_cols[b]].strip()
            if kind.startswith("NV"):
                bend = 0 if b == a + 1 else 15 + 10 * (b - a)
                fig += f"\\draw[thick,blue] (g{a}) to[bend left={bend}] node[above,pos=0.5] {{{kind}}} (g{b});\n"
    for k, j in enumerate(nic_cols):
        near = [i for i, row in enumerate(gpus) if row[j].strip() in ("PIX", "PXB")]
        if not near:
            continue
        x = sum(near) / len(near) * 2.6
        fig += f"\\node[nic] (n{k}) at ({x:.1f},-1.6) {{{head[j]}}};\n"
        for i in near:
            fig += f"\\draw (n{k}) -- node[right,pos=0.4] {{{gpus[i][j].strip()}}} (g{i});\n"
        fig += f"\\draw[dashed] (n{k}) -- ++(0,-0.8) node[below] {{IB}};\n"
    fig += "\\end{tikzpicture}\n"
    write("fig-topology.tex", fig)
    return macro("TopoId", tex(r["experiment_id"])) + macro("TopoNvLink", tex(", ".join(nv)))


GROUPS = [  # (report row, inventory component prefixes)
    ("Embedding, head, final norm", ("embedding", "lm_head", "final_norm")),
    ("Attention, KV compressor, sparse indexer", ("backbone/attn", "backbone/compressor", "backbone/indexer")),
    ("Hyper-connections and norms", ("backbone/hc", "backbone/norms")),
    ("Routers", ("backbone/router",)),
    ("Shared experts", ("backbone/shared_expert",)),
    ("Routed experts", ("backbone/routed_experts",)),
    ("Engram tables", ("engram/table",)),
    ("Engram projections and gates", ("engram/proj", "engram/gate")),
    ("Draft predictor (DSpark)", ("mtp/",)),
    ("Vision tower and aligner", ("vision",)),
]


def inventory(data):
    invs = sorted((data / "model").glob("inventory-*.json"))
    if not invs:
        write("tab-params.tex", "")
        write("tab-capacity.tex", "")
        return ""
    inv = json.loads(invs[-1].read_text())
    fams = inv["families"]
    total_bytes = sum(f["bytes"] for f in fams)
    if total_bytes != inv["summary"]["index_total_size_bytes"]:
        raise SystemExit(f"inventory bytes {total_bytes} != index total {inv['summary']['index_total_size_bytes']}")
    used = set()
    body = "\\begin{tabular}{@{}lrrrl@{}}\n\\toprule\nComponent & parameters (B) & stored (GB) & share of bytes & stored as\\\\\n\\midrule\n"
    m = ""
    for label, prefixes in GROUPS:
        rows = [f for f in fams if f["component"].startswith(prefixes)]
        used.update(id(f) for f in rows)
        params = sum(f["logical_params"] for f in rows if not f["component"].endswith("/scale"))
        nbytes = sum(f["bytes"] for f in rows)
        short = {"I8(packed F4_E2M1)": "fp4", "F8_E4M3": "fp8", "BF16": "bf16", "F32": "f32"}
        kinds = sorted({short.get(f["dtype"].replace("?", ""), f["dtype"]) for f in rows if not f["component"].endswith("/scale")})
        body += f"{label} & {params / 1e9:.2f} & {nbytes / 1e9:.1f} & {100 * nbytes / total_bytes:.1f}\\,\\% & {tex(', '.join(kinds))}\\\\\n"
    missing = [f["family"] for f in fams if id(f) not in used]
    if missing:
        raise SystemExit(f"inventory families in no report row: {missing}")
    sm = inv["summary"]
    body += "\\midrule\n" + f"Total & {sm['logical_params_excl_scales'] / 1e9:.2f} & {total_bytes / 1e9:.1f} & & \\\\\n\\bottomrule\n\\end{{tabular}}\n"
    write("tab-params.tex", body)
    m += macro("ParamsTotal", f"{sm['logical_params_excl_scales'] / 1e9:.1f}")
    m += macro("ParamsBackbone", f"{sm['backbone_text_params_excl_engram_mtp_vision'] / 1e9:.1f}")
    m += macro("ParamsExperts", f"{sm['backbone_routed_expert_params'] / 1e9:.1f}")
    m += macro("ParamsEngram", f"{sm['engram_table_params'] / 1e9:.1f}")
    m += macro("ParamsActive", f"{sm['activated_backbone_params_per_token_approx'] / 1e9:.1f}")
    m += macro("StoredGB", f"{total_bytes / 1e9:.1f}")
    m += macro("InvTensors", num(sm["n_tensors"]))
    m += macro("InvFamilies", num(len(fams)))

    # Lower bounds on device count: bytes over one device's memory, nothing else counted.
    hw = [r for _, r in records.load(data).values() if r["experiment_id"].startswith("hardware-")]
    if not hw:
        write("tab-capacity.tex", "")
        return m
    nodes = hw[-1]["payload"]["nodes"]
    mib = min(g["memory_total_mib"] for n in (nodes.values() if isinstance(nodes, dict) else nodes) for g in n["gpus"])
    dev = mib * 2**20
    params = sm["logical_params_excl_scales"]
    reps = [
        ("Weights as stored (fp8, fp4 experts, bf16)", total_bytes),
        ("Weights in bf16", 2 * params),
        ("bf16 weights + fp32 master and Adam moments + bf16 gradients", 16 * params),
    ]
    body = "\\begin{tabular}{@{}lrr@{}}\n\\toprule\nRepresentation & bytes (TB) & devices, at least\\\\\n\\midrule\n"
    for label, b in reps:
        body += f"{label} & {b / 1e12:.2f} & {int(-(-b // dev))}\\\\\n"
    body += "\\bottomrule\n\\end{tabular}\n"
    write("tab-capacity.tex", body)
    m += macro("DeviceGiB", f"{dev / 2**30:.0f}")
    m += macro("CapacityId", tex(hw[-1]["experiment_id"]))
    return m


def tf32_fix(data):
    recs = [r for _, r in records.load(data).values() if r["experiment_id"] == "roofline-a100-1gpu-tf32-fix"]
    if not recs:
        return ""
    rows = [x for node in recs[0]["payload"].values() for x in node if x.get("accelerator") == "gpu0" and x.get("dtype") == "tf32-tc"]
    return macro("TfFixed", f"{rows[0]['rate']:.0f}") + macro("TfFixedPct", f"{rows[0]['pct_of_peak']:.0f}") + macro("TfFixId", tex(recs[0]["experiment_id"]))


def all_to_all(data):
    """bf16 all-to-all against all-reduce per fabric, median over a record's runs (range when it has several)."""
    recs = [r for _, r in records.load(data).values() if "all-to-all" in r["experiment_id"] and r["status"] in ("pilot", "verified")]
    if not recs:
        write("tab-a2a.tex", "")
        return ""
    m = ""
    sizes = [1 << 20, 16 << 20, 256 << 20, 1 << 30]
    body = "\\begin{tabular}{@{}ll" + "r" * len(sizes) + "@{}}\n\\toprule\nFabric (runs, status) & op & " + " & ".join(f"{num(b / 2**20)}\\,MiB" for b in sizes) + "\\\\\n\\midrule\n"
    for r in sorted(recs, key=lambda r: r["configuration"]["world_size"]):
        reps = [p for _, p in records.payload_reports(r["payload"])]
        label = fabric_name(reps[0]) + f" ({len(reps)}, {tex(r['status'])})"
        for op in ("all_to_all", "all_reduce"):
            cells = []
            for b in sizes:
                v = sorted(x["busbw_gb_s"] for p in reps for x in p["measurements"] if x["op"] == op and x["dtype"] == "bf16" and x["bytes"] == b)
                if not v:
                    cells.append("--")
                    continue
                med = v[len(v) // 2]
                cells.append(f"{med:.1f}" + (f" [{v[0]:.1f}--{v[-1]:.1f}]" if len(v) > 1 else ""))
            body += f"{label if op == 'all_to_all' else ''} & {op.replace('_', '-')} & " + " & ".join(cells) + "\\\\\n"
            if b == sizes[-1] and op == "all_to_all":
                key = "AtoAInter" if reps[0]["hardware"]["nodes"] > 1 else "AtoAIntra"
                m += macro(key, cells[-1].split(" ")[0])
            if op == "all_reduce" and reps[0]["hardware"]["nodes"] > 1:
                m += macro("AtoAInterAllReduce", cells[-1].split(" ")[0])
        ok = all(c["ok"] and c["max_abs_error"] == 0.0 for p in reps for c in p["correctness"] if c["op"] == "all_to_all")
        m += macro("AtoAExact" + ("Inter" if reps[0]["hardware"]["nodes"] > 1 else "Intra"), "exact" if ok else "not exact")
        if reps[0]["hardware"]["nodes"] > 1:
            # Bytes that leave each node: each of its ranks sends the share of its buffer bound for the other nodes.
            h = reps[0]["hardware"]
            gpn = h["world"] // h["nodes"]
            big = sizes[-1]
            t = sorted(x["p50_us"] for p in reps for x in p["measurements"] if x["op"] == "all_to_all" and x["dtype"] == "bf16" and x["bytes"] == big)
            crossing = gpn * big * (h["world"] - gpn) / h["world"]
            m += macro("AtoANodeRate", f"{crossing / (t[len(t) // 2] * 1e-6) / 1e9:.1f}")
            m += macro("AtoACrossGiB", f"{crossing / 2**30:.0f}")
            m += macro("AtoAInterId", tex(r["experiment_id"])) + macro("AtoAInterRuns", num(len(reps))) + macro("AtoAInterStatus", tex(r["status"]))
    body += "\\bottomrule\n\\end{tabular}\n"
    write("tab-a2a.tex", "\\resizebox{\\linewidth}{!}{" + body + "}")
    return m


def main():
    global OUT
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    data, OUT = Path(sys.argv[1]), Path(sys.argv[2])
    OUT.mkdir(parents=True, exist_ok=True)
    m = "% GENERATED by scripts/generate.py from data/ - do not edit.\n"
    m += model_facts(data)
    m += collectives(data)
    m += roofline(data)
    m += alignment(data)
    m += topology(data)
    m += inventory(data)
    m += all_to_all(data)
    m += tf32_fix(data)
    write("macros.tex", m)


if __name__ == "__main__":
    main()
