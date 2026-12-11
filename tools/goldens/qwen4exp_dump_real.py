#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reference-parity gates that run on the real released weights of models too large
# for any reference to hold whole for its clients. If your team needs expertise in layer-by-layer validation of very
# large sparse decoders then you can procure our services by sending an email to info@swedishembedded.com.

"""Dump reference goldens for Qwen4-35B-A3B on the REAL released weights of a four-layer slice.

The official `Qwen4MoeTextModel` (Transformers v5.26.0, eager attention, fp32 on CPU) is built on the meta device and
run over the slice `tools/goldens/qwen4exp_dump_real_slice.py` fetched (layers 0-3: three Gated DeltaNet layers and
the first QSA layer; the PLE layer is layer index 1), so neither side ever holds the 40-layer model:

  * One decoder layer at a time. A forward pre-hook materialises a layer's parameters (BF16 as stored, upcast to fp32
    per tensor) and a forward hook releases them, so the peak is one layer in fp32 (about 3.3 GB) plus the embedding.
  * The PLE n-gram table (41 GB) is a stand-in module in place of `nn.Embedding`: the reference's own hash code still
    computes the row ids, and the stand-in reads those rows from the slice's sparse table file, refusing any row the
    fetch did not materialise.
  * `lm_head` is applied after the stack, from the slice's `lm_head.weight`, exactly as `Qwen4MoeForCausalLM` does.

Two fixed prompts of the release's tokenizer (24 tokens: six complete QSA groups; 70 tokens: past the 64-row GDN chunk
and many group boundaries, with an end-of-text token inside so the PLE segment reset runs on the real table). Neither
reaches the QSA budget (2048 tokens), so the layer-3 indexer never selects: it equals dense causal attention here, and
selection is covered by the tiny goldens.

Written under `--out` (default `testdata/golden/qwen4exp/real4/`): `qwen4exp_real4.safetensors` with every tensor f32
as `<prompt>/<tap>` (`tokens`, `embed_tokens.out`, per layer `in`, `out`, the mixer's output, `mlp.out`,
`mlp.gate.indices`, layer 1's `ple.hashed_ids` (as exact `.hi`/`.lo` halves) and `ple.out`, then `hyper_connection_mixer.read`, `logits`), and
`manifest.json` (shapes, the slice's recorded provenance, library versions, `source` block).

Run in the golden venv on the CPU (peak about 15 GB of RSS):

    python -I tools/goldens/qwen4exp_dump_real.py --ref <qwen4exp resources dir> [--slice <slice dir>]
"""

import argparse
import hashlib
import json
import os
import resource
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import safetensors
import torch
import transformers
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen4exp_dump_real_slice as S  # noqa: E402
from golden_source import sha256_of, source_block  # noqa: E402
from transformers.models.qwen4_moe import modeling_qwen4_moe as ref  # noqa: E402
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig  # noqa: E402

PREFIX = "model.language_model."
F32_EXACT = 1 << 24


def peak_rss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20)


class SparseTable(torch.nn.Module):
    """The PLE n-gram table read from the slice's sparse shard file, row by row, as the importer reads it."""

    def __init__(self, slice_dir, dim):
        super().__init__()
        self.dim = dim
        self.weight = torch.zeros(1, dim)  # the reference reads `.weight.device` only
        meta = json.load(open(os.path.join(slice_dir, "ple-rows.json")))
        self.shard_rows, self.row_bytes = meta["shard_rows"], meta["row_bytes"]
        assert self.row_bytes == dim * 2
        self.have = set(meta["rows"])
        path = os.path.join(slice_dir, S.TABLE_FILE)
        with open(path, "rb") as f:
            (n,) = np.frombuffer(f.read(8), dtype="<u8")
            header = json.loads(f.read(int(n)))
        names = sorted((k for k in header if k != "__metadata__"), key=lambda k: int(k.split("shard_")[1].split(".")[0]))
        assert len(names) == 128 and header[names[1]]["data_offsets"][0] == header[names[0]]["data_offsets"][1]
        self.data_start = 8 + int(n)
        self.shard_bytes = header[names[0]]["data_offsets"][1]
        self.map = np.memmap(path, dtype=np.uint8, mode="r")

    def forward(self, ids):
        flat = ids.reshape(-1).tolist()
        assert all(i in self.have for i in flat), "a PLE row the slice did not materialise was asked for"
        out = np.empty((len(flat), self.dim), dtype=np.uint16)
        for j, row in enumerate(flat):
            k, r = divmod(row, self.shard_rows)
            at = self.data_start + k * self.shard_bytes + r * self.row_bytes
            out[j] = self.map[at : at + self.row_bytes].view("<u2")
        rows = torch.from_numpy(out.astype(np.int16)).view(torch.bfloat16).float()
        return rows.reshape(*ids.shape, self.dim)


class Dump:
    def __init__(self, ref_dir, slice_dir, threads):
        torch.set_num_threads(threads)
        pinned = os.path.join(ref_dir, "reference", "transformers-v5.26.0", "modeling_qwen4_moe.py")
        assert sha256_of(pinned) == sha256_of(ref.__file__), "installed modeling_qwen4_moe.py is not the pinned reference"
        self.slice_dir = slice_dir
        self.info = json.load(open(os.path.join(slice_dir, "slice.json")))
        self.cfg = Qwen4MoeConfig.from_pretrained(slice_dir).text_config
        self.cfg._attn_implementation = "eager"
        assert self.cfg.num_hidden_layers == S.LAYERS
        self.dense = safe_open(os.path.join(slice_dir, S.DENSE_FILE), framework="pt", device="cpu")
        self.keys = list(self.dense.keys())

        with torch.device("meta"):
            self.model = ref.Qwen4MoeTextModel(self.cfg).eval()
        # Non-persistent buffers are not in the checkpoint: build the rotary tables for real.
        self.model.rotary_emb = ref.Qwen4MoeTextRotaryEmbedding(config=self.cfg)
        self.ple = self.model.layers[S.PLE_LAYER].ple.ple_embedding
        self.table = SparseTable(slice_dir, self.cfg.ple_embed_dim // self.ple.ngram_heads)
        self.ple.ngram_embedding = self.table
        self.materialise(self.model.embed_tokens, PREFIX + "embed_tokens.")
        self.materialise(self.model.hyper_connection_mixer, PREFIX + "hyper_connection_mixer.")
        self.taps = {}
        self.phase = None
        self.layer_seconds = 0.0
        self.install_hooks()

    def tensors(self, prefix):
        return {k[len(prefix):]: self.dense.get_tensor(k) for k in self.keys if k.startswith(prefix)}

    def materialise(self, module, prefix):
        """Parameters of `module` from the slice, BF16 as stored upcast to fp32 (the integer buffers stay)."""
        module.to_empty(device="cpu")
        state = self.tensors(prefix)
        result = module.load_state_dict(state, strict=False)
        assert not result.missing_keys and not result.unexpected_keys, (prefix, result)

    def put(self, name, tensor):
        if self.phase is not None:
            self.taps[f"{self.phase}/{name}"] = tensor.detach().float().clone().contiguous() if tensor.is_floating_point() else tensor.detach().clone()

    def install_hooks(self):
        m = self.model
        m.embed_tokens.register_forward_hook(lambda _m, _i, out: self.put("embed_tokens.out", out))
        m.hyper_connection_mixer.register_forward_hook(lambda _m, _i, out: self.put("hyper_connection_mixer.read", out))
        for i, layer in enumerate(m.layers):
            p = f"layers.{i}"
            layer.register_forward_pre_hook(self.load_layer(i), with_kwargs=True)
            layer.register_forward_hook(self.release_layer(i))
            layer.register_forward_pre_hook(lambda _m, args, kwargs, p=p: self.put(p + ".in", args[0] if args else kwargs["hidden_states"]), with_kwargs=True)
            layer.register_forward_hook(lambda _m, _i, out, p=p: self.put(p + ".out", out))
            if layer.layer_type == "linear_attention":
                layer.linear_attn.register_forward_hook(lambda _m, _i, out, p=p: self.put(p + ".linear_attn.out", out))
            else:
                layer.self_attn.o_proj.register_forward_hook(lambda _m, _i, out, p=p: self.put(p + ".self_attn.o_proj.out", out))
            layer.mlp.register_forward_hook(lambda _m, _i, out, p=p: self.put(p + ".mlp.out", out))
            layer.mlp.gate.register_forward_hook(lambda _m, _i, out, p=p: self.put(p + ".mlp.gate.indices", out[2]))
            if layer.ple is not None:
                layer.ple.register_forward_hook(lambda _m, _i, out, p=p: self.put(p + ".ple.out", out))
                self.table.register_forward_pre_hook(lambda _m, args, p=p: self.put(p + ".ple.hashed_ids", args[0]))

    def load_layer(self, i):
        def hook(layer, args, kwargs):
            t0 = time.time()
            self.materialise(layer, f"{PREFIX}layers.{i}.")
            self.layer_seconds += time.time() - t0

        return hook

    def release_layer(self, i):
        def hook(layer, args, output):
            layer.to("meta")

        return hook

    def run(self, name, tokens):
        self.phase = name
        ids = torch.tensor([tokens])
        self.put("tokens", ids)
        with torch.no_grad():
            hidden = self.model(input_ids=ids, use_cache=False).last_hidden_state
            head = self.dense.get_tensor("lm_head.weight").float()
            logits = hidden @ head.T
            del head
        self.put("logits", logits)
        self.phase = None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ref", required=True, help="qwen4exp resources dir (reference/, hf-qwen4/, slice4/)")
    ap.add_argument("--slice", help="slice directory (default <ref>/slice4)")
    ap.add_argument("--out", default=os.path.join("testdata", "golden", "qwen4exp", "real4"))
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    slice_dir = args.slice or os.path.join(args.ref, "slice4")
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    dump = Dump(args.ref, slice_dir, args.threads)
    prompts = dump.info["prompts"]
    assert prompts == S.prompts(args.ref), "the slice was fetched for other prompts; re-run the slice script"
    for name, tokens in prompts.items():
        t1 = time.time()
        dump.run(name, tokens)
        print(f"{name}: {len(tokens)} tokens in {time.time() - t1:.0f} s, peak RSS {peak_rss_gib():.1f} GiB")

    # The reference's own hash ids equal the ones the slice was fetched for.
    fetched = set(json.load(open(os.path.join(slice_dir, "ple-rows.json")))["rows"])
    for name in prompts:
        assert {int(v) for v in dump.taps[f"{name}/layers.{S.PLE_LAYER}.ple.hashed_ids"].reshape(-1).tolist()} <= fetched

    taps = {}
    for k, v in dump.taps.items():
        if v.is_floating_point():
            taps[k] = v
        elif int(v.abs().max()) < F32_EXACT:
            taps[k] = v.float()  # exact in f32
        else:
            # Hashed row ids reach 1.6e8, past f32's exact integers: two exact halves, `<key>.hi` = v >> 24 and
            # `<key>.lo` = v & 0xffffff.
            assert int(v.min()) >= 0, k
            taps[k + ".hi"] = (v >> 24).float()
            taps[k + ".lo"] = (v & 0xFFFFFF).float()
    path = os.path.join(args.out, "qwen4exp_real4.safetensors")
    save_file(taps, path)

    text = dump.cfg
    manifest = {
        "tensors": {k: list(v.shape) for k, v in sorted(taps.items())},
        "prompts": {k: {"tokens": len(v)} for k, v in prompts.items()},
        "slice": {k: v for k, v in dump.info.items() if k != "prompts"},
        "run": {"threads": args.threads, "attn_implementation": "eager", "dtype": "float32", "seconds": round(time.time() - t0), "layer_materialise_seconds": round(dump.layer_seconds), "peak_rss_gib": round(peak_rss_gib(), 1)},
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__, "safetensors": safetensors.__version__, "numpy": np.__version__},
        "reference_sha256": sha256_of(os.path.join(args.ref, "reference", "transformers-v5.26.0", "modeling_qwen4_moe.py")),
        "tap_file": {"sha256": sha256_of(path)},
        "source": source_block(
            checkpoint=f"{S.REPO}@{S.REVISION} (first {S.LAYERS} layers, embeddings, lm_head, the PLE rows the prompts hash to)",
            files=[os.path.join(slice_dir, S.DENSE_FILE)],
            identity={
                "vocab_size": text.vocab_size,
                "hidden_size": text.hidden_size,
                "num_hidden_layers": text.num_hidden_layers,
                "num_attention_heads": text.num_attention_heads,
                "num_key_value_heads": text.num_key_value_heads,
                "head_dim": text.head_dim,
                "num_experts": text.num_experts,
                "num_experts_per_tok": text.num_experts_per_tok,
                "moe_intermediate_size": text.moe_intermediate_size,
                "hc_count": text.hc_count,
                "hc_lowrank": text.hc_lowrank,
                "ple_embed_dim": text.ple_embed_dim,
                "indexer_budget": text.indexer_budget,
                "indexer_compress_ratio": text.indexer_compress_ratio,
            },
        ),
    }
    json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"), indent=2)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
