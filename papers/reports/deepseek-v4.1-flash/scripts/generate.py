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


GB = 1e9


def collectives(data):
    recs = [r for _, r in records.load(data).values() if r["payload"] and r["payload"].get("kind") == "collectives" and r["status"] in ("pilot", "verified")] if (data / "collectives").exists() else []
    if not recs:
        write("tab-collectives.tex", "\\noindent\\emph{Collectives: registered, not yet measured.}\n")
        write("fig-collectives.tex", "")
        return ""
    r = sorted(recs, key=lambda r: r["payload"]["started_unix_s"])[-1]
    p = r["payload"]
    m = macro("CollWorld", num(p["hardware"]["world"]))
    m += macro("CollNodes", num(p["hardware"]["nodes"]))
    m += macro("CollId", tex(r["experiment_id"]))
    m += macro("CollStatus", tex(r["status"]))
    m += macro("CollNccl", tex(p["software"]["collective_library_version"]))
    m += macro("CollWarmup", num(r["methodology"]["warmup_iterations"]))
    m += macro("CollIters", num(r["methodology"]["measured_iterations"]))
    m += macro("CollRuns", num(r["methodology"]["independent_runs"]))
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
    ops = ["all_reduce", "all_gather", "reduce_scatter", "broadcast"]
    sizes = sorted({x["bytes"] for x in p["measurements"]})
    body = "\\begin{tabular}{@{}ll" + "r" * len(sizes) + "@{}}\n\\toprule\n"
    body += "Operation & dtype & " + " & ".join(f"{num(s / 2**20)}\\,MiB" for s in sizes) + "\\\\\n\\midrule\n"
    for op in ops:
        for dt in p["config"]["dtypes"]:
            cells = []
            for s in sizes:
                x = [y for y in p["measurements"] if y["op"] == op and y["dtype"] == dt and y["bytes"] == s]
                cells.append(f"{x[0]['busbw_gb_s']:.1f} ({x[0]['p50_us']:.0f})" if x else "--")
            body += f"{tex(op).replace(chr(92) + '_', ' ')} & {dt} & " + " & ".join(cells) + "\\\\\n"
    body += "\\bottomrule\n\\end{tabular}\n"
    write("tab-collectives.tex", body)

    fig = "\\begin{tikzpicture}\n\\begin{axis}[width=0.62\\linewidth,height=5.2cm,xmode=log,log basis x=2,xlabel={message size (bytes, $\\log_2$)},ylabel={bus bandwidth (GB/s)},legend pos=north west,legend style={font=\\scriptsize},grid=major,ymin=0]\n"
    for op in ops:
        pts = sorted((x["bytes"], x["busbw_gb_s"]) for x in p["measurements"] if x["op"] == op and x["dtype"] == "bf16")
        fig += "\\addplot+[mark=*] coordinates {" + " ".join(f"({b},{bw:.3f})" for b, bw in pts) + "};\n"
        fig += f"\\addlegendentry{{{op.replace('_', ' ')}}}\n"
    fig += "\\end{axis}\n\\end{tikzpicture}\n"
    write("fig-collectives.tex", fig)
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
    write("macros.tex", m)


if __name__ == "__main__":
    main()
