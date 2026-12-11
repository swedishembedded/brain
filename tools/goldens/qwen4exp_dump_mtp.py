#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reference-parity gates for multi-token-prediction
# heads that draft for speculative decoding for its clients. If your team needs
# expertise in proving a draft head matches the graph its runtime executes then you
# can procure our services by sending an email to info@swedishembedded.com.

"""Dump Qwen4-35B-A3B (`qwen4exp`) multi-token-prediction (MTP) goldens on the tiny model.

The Transformers reference has no MTP: `Qwen4MoeForCausalLM` drops every `mtp.*`
tensor on load. The authority on the head's math is llama.cpp's `qwen4exp` MTP graph
(`graph_mtp` in `src/models/qwen4exp.cpp`) and its draft driver
(`common_speculative_impl_draft_mtp` in `common/speculative.cpp`). This oracle is
COMPOSED from the reference's own modules in the order that graph runs them; no
module of the reference implements the composition itself:

    e      = pre_fc_norm_embedding(embed_tokens(x))         Qwen4MoeTextRMSNorm(H), gain 1 + w
    n      = pre_fc_norm_hidden(h)                          Qwen4MoeTextRMSNorm(hc * H), ONE RMS over all
                                                            four streams (llama.cpp `hnorm`), gain 1 + w
    s_k    = fc_embedding(e) + fc_hidden(n_k)               per stream k: llama.cpp's `eh_proj` over
                                                            [e ; n_k], `eh_proj = [fc_embedding | fc_hidden]`
    s      = Qwen4MoeTextDecoderLayer(s)                    a `full_attention` (QSA) layer with its own
                                                            indexer, MoE and two gated residuals, no PLE
    y      = Qwen4MoeTextGatedResidual(use_combine=False)(s)   the head's own final mixer (`hc_head_*`)
    logits = lm_head(y)                                     the main model's head (dedicated embeddings off)

`h` is the main model's four-stream residual after its last layer, BEFORE its final
mixer (llama.cpp `t_h_nextn`), and `s` (the block's output streams, before the head
mixer) is the `h` of the next chained draft step. The block keeps its own QSA cache.
Positions (llama.cpp's draft driver): the pair (h_{p-1}, x_p) runs at MTP position p,
and the first position of a sequence pairs with an all-zero `h`; the target's own
prefill and every verified batch are run through the head too (its "catch-up"), so
the head's cache holds every position the target holds. Rotary tables are the main
model's: llama.cpp builds the block with the model's frequency base, which the
release's `mtp.rope_theta` equals.

Not settled by any reference: whether `pre_fc_norm_*` are zero-centred. llama.cpp's
converter stores them applied (`enorm`/`hnorm` hold `1 + w` of the BF16 checkpoint,
measured on the release), so `1 + w` is used here, as for every other norm.

Inputs: the existing tiny goldens of `qwen4exp_dump_reference.py` (`--golden`, its
`checkpoint/`, `checkpoint-r4/`, `manifest.json` tokens and tap files); MTP weights
are drawn with that dumper's rules from their own seed (`--seed`).

Written under `--out` (default `testdata/golden/qwen4exp/tiny-mtp/`):

  checkpoint/, checkpoint-r4/   config.json (the golden's, with a one-layer hybrid
                                `full_attention` MTP block) and model.safetensors (the
                                golden's tensors plus the 31 `mtp.*` tensors in the
                                release's names and layout, F32)
  qwen4exp_mtp_r2.safetensors, qwen4exp_mtp_r4.safetensors   the taps
  manifest.json

Taps, `<phase>/<name>`, phases `prefill` (the head's catch-up over the 66 prompt
tokens), `decode.0`, `decode.1` (one token each, h from the target's cached decode
steps), `draft` (one chained step: token = argmax of decode.1's MTP logits, h = the
head's own decode.1 output streams), `full` (all 69 rows in one uncached call; only
its logits and output streams are kept):

  mtp.tokens [1, S], mtp.hidden [1, S, 4H] (h fed in), mtp.pre_fc_norm_embedding.out,
  mtp.pre_fc_norm_hidden.out, mtp.fc.out [1, S, 4H] (the fused streams),
  mtp.layers.0.* (as the reference dumper names a layer's taps),
  mtp.hyper_connection_mixer.{in, hc_norm.out, read}, mtp.logits [1, S, V]

Self-checks (fail loudly): the installed reference is the pinned file; the target's
hidden streams and logits equal the existing goldens bit for bit; the MTP state dict
carries exactly the release's 31 `mtp.*` names (with the layer index generalised);
`eh_proj = [fc_embedding | fc_hidden]` over `[e ; n_k]` recomposes the fused streams
in float64; the cached phases equal the uncached run; QSA selection is active in the
head's cache.

Run by hand in the pinned venv of `qwen4exp_dump_reference.py`:

    python -I tools/goldens/qwen4exp_dump_mtp.py --ref <qwen4exp resources dir> --seed <seed>
"""

import argparse
import copy
import json
import os
import re
import sys
from typing import Any, cast

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen4exp_dump_reference as base  # noqa: E402
from golden_source import sha256_of, source_block  # noqa: E402

import numpy as np  # noqa: E402
import safetensors  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from torch import nn  # noqa: E402

ref = base.ref
REC = base.REC
PREFILL = base.PREFILL
MTP_CONFIG = {"hybrid": True, "layer_types": ["full_attention"], "num_hidden_layers": 1, "rope_theta": cast(Any, base.TEXT)["rope_parameters"]["rope_theta"]}


class MtpHead(nn.Module):
    """The MTP head's parameters under the release's `mtp.*` names (`mtp.layers.0` is the block)."""

    def __init__(self, cfg):
        super().__init__()
        H, hc = cfg.hidden_size, cfg.hc_count
        self.pre_fc_norm_embedding = ref.Qwen4MoeTextRMSNorm(H, eps=cfg.rms_norm_eps)
        self.pre_fc_norm_hidden = ref.Qwen4MoeTextRMSNorm(hc * H, eps=cfg.rms_norm_eps)
        self.fc_embedding = nn.Linear(H, H, bias=False)
        self.fc_hidden = nn.Linear(H, H, bias=False)
        self.layers = nn.ModuleList([ref.Qwen4MoeTextDecoderLayer(cfg, 0)])
        self.hyper_connection_mixer = ref.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
        self.rotary_emb = ref.Qwen4MoeTextRotaryEmbedding(config=cfg)


def mtp_config(cfg):
    """The block's configuration: the target's, one `full_attention` layer, no PLE."""
    m = copy.deepcopy(cfg)
    m.num_hidden_layers = 1
    m.layer_types = ["indexed_attention"]
    m.ple_layer_ids = []
    return m


def mtp_forward(head, mcfg, target, tokens, hidden, cache):
    """llama.cpp's `graph_mtp` for `tokens [1, S]` paired with `hidden [1, S, hc * H]`, through `cache`."""
    H, hc = mcfg.hidden_size, mcfg.hc_count
    S = tokens.shape[1]
    REC.put("mtp.tokens", tokens)
    REC.put("mtp.hidden", hidden)
    e = head.pre_fc_norm_embedding(target.model.embed_tokens(tokens))
    n = head.pre_fc_norm_hidden(hidden)
    REC.put("mtp.pre_fc_norm_embedding.out", e)
    REC.put("mtp.pre_fc_norm_hidden.out", n)
    fused = (head.fc_embedding(e).unsqueeze(-2) + head.fc_hidden(n.unflatten(-1, (hc, H)))).flatten(-2)
    REC.put("mtp.fc.out", fused)

    # Qwen4MoeTextModel.forward's position, mask and rotary handling, around the one layer.
    past = cache.get_seq_length()
    position_ids = (torch.arange(S) + past).view(1, 1, -1).expand(3, 1, -1)
    mask = ref.create_compression_mask(config=mcfg, inputs_embeds=e, attention_mask=None, cache=cache)
    rope = head.rotary_emb(e, position_ids)
    out = head.layers[0](fused, position_embeddings=rope, attention_mask=mask, conv_mask=None, cache=cache, ple_input_ids=None)
    read = head.hyper_connection_mixer(out)
    logits = target.lm_head(read)
    REC.put("mtp.logits", logits)
    return out, logits, (e, n, fused)


def target_hidden(model, tokens):
    """The target's streams entering its final mixer, and its logits, for the prefill and both cached decode steps."""
    seen = []
    hook = model.model.hyper_connection_mixer.register_forward_pre_hook(lambda m, inp: seen.append(inp[0].detach().clone()))
    ids = tokens[None]
    with torch.no_grad():
        out = model(input_ids=ids[:, :PREFILL], use_cache=True)
        cache, logits = out.past_key_values, [out.logits]
        for k in range(2):
            logits.append(model(input_ids=ids[:, PREFILL + k : PREFILL + k + 1], cache=cache, use_cache=True).logits)
    hook.remove()
    return seen, logits


def release_mtp_names(ref_dir):
    with open(os.path.join(ref_dir, "hf-qwen4", "model.safetensors.index.json")) as f:
        return {n for n in json.load(f)["weight_map"] if n.startswith("mtp.")}


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--ref", required=True, help="qwen4exp resources dir (REVISIONS.md, reference/, hf-qwen4/)")
    ap.add_argument("--golden", default=os.path.join("testdata", "golden", "qwen4exp", "tiny"))
    ap.add_argument("--out", default=os.path.join("testdata", "golden", "qwen4exp", "tiny-mtp"))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float32)

    pinned = os.path.join(args.ref, "reference", "transformers-v5.26.0", "modeling_qwen4_moe.py")
    assert sha256_of(pinned) == sha256_of(ref.__file__), "installed modeling_qwen4_moe.py is not the pinned reference"
    base.install_function_taps()
    # The target runs untapped (no phase); its function taps still look up the module they are in.
    REC.current.update(gdn="target", indexer="target")
    with open(os.path.join(args.golden, "manifest.json")) as f:
        golden = json.load(f)
    tokens = torch.tensor(golden["run"]["tokens"])
    release_names = release_mtp_names(args.ref)

    manifest: dict[str, Any] = {"cases": {}}
    mtp_state = None
    for case in base.CASES:
        sub = "checkpoint" if case == "r2" else f"checkpoint-{case}"
        src = os.path.join(args.golden, sub)
        cfg = base.load_text_config(src)
        model = ref.Qwen4MoeForCausalLM.from_pretrained(src, config=cfg, attn_implementation="eager").eval()

        # The target, against its own goldens.
        hidden, logits = target_hidden(model, tokens)
        taps = load_file(os.path.join(args.golden, f"qwen4exp_tiny_{case}.safetensors"))
        for phase, h, lg in zip(("prefill", "decode.0", "decode.1"), hidden, logits):
            assert torch.equal(h, taps[f"{phase}/hyper_connection_mixer.in"]), f"{case} {phase}: target streams differ from the golden"
            assert torch.equal(lg, taps[f"{phase}/logits"]), f"{case} {phase}: target logits differ from the golden"

        mcfg = mtp_config(cfg)
        head = MtpHead(mcfg).eval()
        base.draw_weights(head, args.seed)
        state = {f"mtp.{k}": v.contiguous() for k, v in head.state_dict().items() if not k.startswith("rotary_emb.")}
        if mtp_state is None:
            mtp_state = state
        else:
            assert all(torch.equal(mtp_state[k], state[k]) for k in mtp_state), "cases must share the MTP weights"
        family = lambda names: {re.sub(r"\.layers\.\d+\.", ".layers.{i}.", n) for n in names}  # noqa: E731
        assert family(state) == family(release_names), f"MTP names differ: missing {sorted(family(release_names) - family(state))}, extra {sorted(family(state) - family(release_names))}"

        root = nn.Module()
        root.mtp = head
        base.install_hooks(root)

        H, hc = cfg.hidden_size, cfg.hc_count
        zero = torch.zeros(1, 1, hc * H)
        prefill_h = torch.cat([zero, hidden[0][:, : PREFILL - 1]], dim=1)
        steps = [
            ("prefill", tokens[None, :PREFILL], prefill_h),
            ("decode.0", tokens[None, PREFILL : PREFILL + 1], hidden[0][:, PREFILL - 1 :]),
            ("decode.1", tokens[None, PREFILL + 1 : PREFILL + 2], hidden[1]),
        ]
        cache = transformers.DynamicCache(config=mcfg)
        outs, rows_logits, fused_parts = [], [], {}
        with torch.no_grad():
            for phase, x, h in steps:
                REC.phase = phase
                out, lg, parts = mtp_forward(head, mcfg, model, x, h, cache)
                outs.append(out)
                rows_logits.append(lg)
                fused_parts[phase] = (h, parts)
            draft_token = rows_logits[-1][0, -1].argmax().view(1, 1)
            REC.phase = "draft"
            out, lg, parts = mtp_forward(head, mcfg, model, draft_token, outs[-1], cache)
            outs.append(out)
            rows_logits.append(lg)
            fused_parts["draft"] = (outs[-2], parts)

            REC.phase = "full"
            all_x = torch.cat([s[1] for s in steps] + [draft_token], dim=1)
            all_h = torch.cat([s[2] for s in steps] + [outs[2]], dim=1)
            full_out, full_logits, _ = mtp_forward(head, mcfg, model, all_x, all_h, transformers.DynamicCache(config=mcfg))
            REC.put("mtp.out", full_out)
            REC.phase = None

        meta = {"config": base.CASES[case], "draft_token": int(draft_token)}
        checks = {
            "cached_vs_uncached_logits": base.max_rel(torch.cat(rows_logits, dim=1), full_logits),
            "cached_vs_uncached_streams": base.max_rel(torch.cat(outs, dim=1), full_out),
        }
        # eh_proj over [e ; n_k] with eh_proj = [fc_embedding | fc_hidden] (llama.cpp's form) is the fused streams.
        eh = torch.cat([head.fc_embedding.weight, head.fc_hidden.weight], dim=1).detach().double()
        worst = 0.0
        for _, (e, n, fused) in fused_parts.values():
            joined = torch.cat([e.unsqueeze(-2).expand(*n.shape[:-1], hc, H), n.unflatten(-1, (hc, H))], dim=-1).double()
            worst = max(worst, base.max_rel(joined @ eh.T, fused.unflatten(-1, (hc, H)).double()))
        checks["eh_proj_recompose"] = worst
        for name, v in checks.items():
            assert v < 1e-5, f"{case} {name}: rel {v:.3e}"
        meta["checks"] = checks
        ratio, budget = cfg.indexer_compress_ratio, cfg.indexer_budget
        meta["complete_groups_at_last_row"] = (PREFILL + 3) // ratio
        assert (PREFILL + 3) // ratio > budget // ratio, f"{case}: QSA selection never active in the head"

        taps = {k: v for k, v in REC.taps.items() if not k.startswith("full/") or k in ("full/mtp.logits", "full/mtp.out", "full/mtp.tokens", "full/mtp.hidden")}
        REC.taps = {}
        out_ckpt = os.path.join(args.out, sub)
        os.makedirs(out_ckpt, exist_ok=True)
        with open(os.path.join(src, "config.json")) as f:
            release = json.load(f)
        release["text_config"]["mtp"] = MTP_CONFIG
        release["text_config"]["mtp_num_hidden_layers"] = 1
        with open(os.path.join(out_ckpt, "config.json"), "w") as f:
            json.dump(release, f, indent=2)
        weights = load_file(os.path.join(src, "model.safetensors"))
        weights.update(mtp_state)
        base.save(os.path.join(out_ckpt, "model.safetensors"), weights, manifest, f"{sub}/model.safetensors")
        base.save(
            os.path.join(args.out, f"qwen4exp_mtp_{case}.safetensors"),
            {k: base.to_f32(k, v) for k, v in taps.items()},
            manifest,
            f"qwen4exp_mtp_{case}.safetensors",
        )
        manifest["cases"][case] = meta
        print(f"{case}: {meta}")

    manifest["run"] = {
        "seed": args.seed,
        "threads": args.threads,
        "golden_seed": golden["run"]["seed"],
        "tokens": tokens.tolist(),
        "prefill": PREFILL,
        "mtp": MTP_CONFIG,
        "attn_implementation": "eager",
    }
    manifest["versions"] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "safetensors": safetensors.__version__,
        "numpy": np.__version__,
    }
    manifest["revisions"] = base.read_revisions(args.ref)
    manifest["reference_sha256"] = sha256_of(pinned)
    manifest["source"] = source_block(
        checkpoint=f"{base.CHECKPOINT}@{manifest['revisions'].get('Qwen/Qwen4-35B-A3B', '?')} (tiny random config with MTP)",
        files=[os.path.join(args.out, "checkpoint", "model.safetensors")],
        identity={**golden["source"]["identity"], "mtp_num_hidden_layers": 1},
    )
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote manifest.json -> {args.out}")


if __name__ == "__main__":
    main()
