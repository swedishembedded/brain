#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

"""Dump reference goldens for DeepSeek V4.1 Flash (`deepseek41`) on the REAL
checkpoint: the checkpoint's own `inference/` modules, run with the released
weights through the first `--layers` blocks (default 4), so brain's forward is
parity-gated layer by layer on real weights without either side ever holding
the whole model (510 GB packed, about 3 TB in fp32).

Same harness as `deepseek41_dump_reference.py` (imported from it, unmodified
behaviour): the pure-torch CPU stand-in for `inference/kernel.py`, the forward
hooks and their self-checks (router recomputed, indexer top-k recomputed,
Engram gate recomputed), fp32 activations, and the two runs `quant` (every
reference activation fake-quant) and `fp32` (activation quant off, same stored
weights). Only how the model is built and loaded differs:

  * `ModelArgs` is the release's `inference/config.json` with `n_layers` set to
    `--layers`, the DSpark stages off (`n_mtp_layers=0`, `dspark_block_size=0`)
    and the vision tower off (`vision_n_layers=0`: text only, so `bias_vl` is
    never read). Every other field is the release's: the layers built are
    exactly the release's first blocks (roles, ratios, sources by layer id).
    The final collapse, norm and head then run on the last built block's
    output, so `logits` are those of the truncated stack (both sides compute
    the same function; they are not the release's logits).
  * Weights are read per tensor from the shards (`safe_open(...).get_tensor`),
    renamed and transformed exactly as `inference/convert.py --model-parallel
    1 --expert-dtype fp4` does (`convert_name`, the `wo_a` dequantization to
    bf16, packed experts viewed as `float4_e2m1fn_x2`), never through a
    converted copy of the whole release.
  * The Engram table (98 GB per layer) is memory-mapped from its shard
    (`numpy.memmap` viewed as `float8_e4m3fn` / `float8_e8m0fnu`): the
    reference's own `ParallelEngramEmbedding` gathers the hashed rows from the
    map, so only the touched pages are read.
  * Routed experts are loaded on demand: a forward hook on each router loads
    the experts it selected (their fp4 payload and scales) before
    `MoE.forward` reaches them. Unselected experts stay unallocated
    (`torch.empty` pages never touched).

Scenario: the tiny dump's text prompt (the official encoder's chat prompt plus
the answer), prefill of `PREFILL` tokens and `DECODE` teacher-forced decode
steps, temperature 0. Written under `--out`: `<mode>/text.safetensors` (keys
`<phase>/<module path>.<what>` as in the tiny dump) and `manifest.json`
(token ids, the release files' sha256 as recorded at download, the reference
files' sha256, the experts loaded per layer, timings and peak RSS, self-checks).

Run in the reference venv on a compute node (CPU; about 40 GB of RSS):

    OMP_NUM_THREADS=32 venv/bin/python -I tools/goldens/deepseek41_dump_reference_real.py \\
        --ref <checkpoint repo checkout at 08c8657f> --ckpt <the release directory> --out <dir>

Swedish Embedded AB builds bit-level reference parity for model ports on edge
inference engines for its clients. If your team needs expertise in bringing a
model family onto its own engine without silent numeric drift, you can procure
our services by sending an email to info@swedishembedded.com.
"""

import argparse
import collections
import hashlib
import json
import os
import platform
import resource
import struct
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deepseek41_dump_reference as D  # noqa: E402
from golden_source import sha256_of, source_block  # noqa: E402

REC = D.REC
_put = REC.put


def put_split(name, t):
    """Integer taps past f32's exact range (the release's Engram row ids reach 7.7e8) are stored as two exact f32
    halves, `<name>.hi` = v >> 24 and `<name>.lo` = v & 0xffffff, instead of the plain key."""
    if t is not None and torch.is_tensor(t) and not t.is_floating_point() and t.dtype != torch.bool and t.numel() and int(t.abs().max()) >= D.F32_EXACT:
        v = t.detach().long()
        assert int(v.min()) >= 0, name
        _put(name + ".hi", v >> 24)
        _put(name + ".lo", v & 0xFFFFFF)
        return
    _put(name, t)


REC.put = put_split


def convert_name(source_name):
    """`inference/convert.py` main(): the reference name of a checkpoint tensor (mp=1)."""
    name = source_name
    if name.startswith("model."):
        name = name[len("model."):]
    name = name.replace("self_attn", "attn")
    if not name.startswith("vision."):
        name = name.replace("mlp", "ffn")
    name = name.replace("weight_scale_inv", "scale")
    name = name.replace("e_score_correction_bias", "bias")
    mapping = {"embed": "embed", "wq_b": "wq_b", "wo_a": "wo_a", "wo_b": "wo_b", "head": "head", "attn_sink": "attn_sink", "weights_proj": "weights_proj"}
    if any(x in name for x in ["hc", "attn_sink", "tie2eid", "tid2eid", "ape", "image_"]):
        key = name.split(".")[-1]
    else:
        key = name.split(".")[-2]
    return name.replace(key, mapping.get(key, key))


def peak_rss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20)


class Shards:
    """The release's shards, opened lazily; tensors read one at a time."""

    def __init__(self, ckpt):
        self.dir = ckpt
        self.weight_map = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
        self.open = {}
        self.touched = set()
        self.bytes_read = 0

    def file(self, name):
        return self.weight_map[name]

    def get(self, name):
        f = self.weight_map[name]
        if f not in self.open:
            self.open[f] = safe_open(os.path.join(self.dir, f), framework="pt", device="cpu")
        self.touched.add(f)
        t = self.open[f].get_tensor(name)
        self.bytes_read += t.numel() * t.element_size()
        return t

    def mmap(self, name, torch_dtype):
        """A tensor memory-mapped from its shard (read-only), without reading it."""
        f = self.weight_map[name]
        path = os.path.join(self.dir, f)
        with open(path, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(n))
        meta = header[name]
        begin, end = meta["data_offsets"]
        shape = tuple(meta["shape"])
        assert end - begin == int(np.prod(shape)), (name, meta)
        arr = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n + begin, shape=shape)
        self.touched.add(f)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # read-only map: nothing writes it
            return torch.from_numpy(arr).view(torch_dtype)


def transform(ref_name, t):
    """`inference/convert.py`'s per-tensor transforms for mp=1, expert dtype fp4, then the dump's fp32 upcast."""
    if ref_name.endswith("wo_a.weight"):
        raise AssertionError("wo_a goes through load_wo_a")
    if "experts" in ref_name and "shared_experts" not in ref_name and t.dtype == torch.int8:
        return t.view(torch.float4_e2m1fn_x2)
    if t.dtype == torch.bfloat16:
        return t.float()  # exact: activations are fp32 in this dump (as the tiny dump)
    return t


def load_wo_a(shards, hf_weight, hf_scale):
    weight, scale = shards.get(hf_weight), shards.get(hf_scale)
    ob, ib = weight.size(0) // scale.size(0), weight.size(1) // scale.size(1)
    assert (ob, ib) in ((32, 32), (128, 128)), (hf_weight, weight.shape, scale.shape)
    w = weight.unflatten(0, (-1, ob)).unflatten(-1, (-1, ib)).float() * scale[:, None, :, None].float()
    return w.flatten(2, 3).flatten(0, 1).bfloat16().float()


def set_param(model, ref_name, t):
    mod_path, attr = ref_name.rsplit(".", 1)
    mod = model.get_submodule(mod_path)
    p = getattr(mod, attr)
    assert isinstance(p, torch.nn.Parameter), ref_name
    if p.dtype == torch.float32 and t.dtype == torch.bfloat16:
        t = t.float()
    same = p.dtype == t.dtype or (p.dtype == torch.bfloat16 and t.dtype == torch.float32)  # the dump's exact upcast
    assert tuple(p.shape) == tuple(t.shape) and same, (ref_name, tuple(p.shape), p.dtype, tuple(t.shape), t.dtype)
    p.data = t


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ref", required=True, help="checkout of the checkpoint repo (inference/, encoding/, tokenizer.json)")
    ap.add_argument("--ckpt", required=True, help="the release directory (model.safetensors.index.json and the 48 shards)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--modes", default="quant,fp32")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--perturb-ulps", type=float, default=0.0,
                    help="multiply the embedding output by (1 + u * 2^-23), u uniform in +-this, seeded: the reference "
                         "against itself under f32-rounding-sized input noise (the envelope of the quant run's code flips)")
    ap.add_argument("--perturb-seed", type=int, default=D.SEED + 1,
                    help="seed of the --perturb-ulps noise (default the dump's seed + 1, the `perturbed/` twin). One twin is "
                         "one sample of a chaotic process: K twins with K seeds (each its own run, e.g. one job per seed, "
                         "`--modes quant --out <dir>/perturbed-s<seed>`) give the envelope's spread over seeds")
    ap.add_argument("--evict-experts", action="store_true",
                    help="drop each layer's routed experts once its MoE has run (reloaded when selected again): the "
                         "whole stack's selected experts (about 50 GB packed) would not fit a 32-core job's memory")
    cli = ap.parse_args()
    t_start = time.time()
    torch.set_num_threads(cli.threads)
    torch.set_default_dtype(torch.float32)
    ref, ckpt, out = (os.path.abspath(p) for p in (cli.ref, cli.ckpt, cli.out))
    os.makedirs(out, exist_ok=True)
    sys.dont_write_bytecode = True
    D.install_kernel_module()
    sys.path.insert(0, os.path.join(ref, "encoding"))
    sys.path.insert(0, os.path.join(ref, "inference"))
    import encoding as ENC  # noqa: E402
    import engram as EG  # noqa: E402
    import model as M  # noqa: E402

    D.kernel_selfchecks()
    tok_path = os.path.join(ref, "tokenizer.json")
    tok = D.TokenizerShim(tok_path)
    orig_build = EG.build_compressed_token_map
    memo = {}

    def build_once(tokenizer):
        if "v" not in memo:
            memo["v"] = orig_build(tokenizer)
        return memo["v"]

    EG.build_compressed_token_map = build_once

    # the release's own config files must be the checkout's
    for fn in ("config.json", "model.safetensors.index.json", "tokenizer.json"):
        D.check(f"release_file_equals_ref.{fn}", sha256_of(os.path.join(ckpt, fn)) == sha256_of(os.path.join(ref, fn)))
    recorded = {}
    for line in open(os.path.join(ref, "shards.txt")):
        f, sha, size = line.split()
        recorded[f] = dict(sha256=sha, bytes=int(size))

    n = cli.layers
    args_d = json.load(open(os.path.join(ref, "inference", "config.json")))
    overrides = dict(n_layers=n, n_mtp_layers=0, dspark_block_size=0, dspark_target_layer_ids=[], vision_n_layers=0,
                     max_batch_size=1, max_seq_len=64, temperature=0.0)
    args = M.ModelArgs(**{**args_d, **overrides})

    text_tokens = tok.encode(ENC.encode_messages([{"role": "user", "content": D.TEXT_PROMPT}], thinking_mode="chat")) + tok.encode(D.TEXT_ANSWER)
    prefill, decode = D.PREFILL, D.DECODE
    assert len(text_tokens) >= prefill + decode, len(text_tokens)
    text_tokens = text_tokens[: prefill + decode]

    shards = Shards(ckpt)
    weight_map = shards.weight_map
    by_ref = {}
    for hf in weight_map:
        if hf.endswith("wo_a.scale"):
            continue  # folded into wo_a.weight by convert.py
        by_ref[convert_name(hf)] = hf
    cache = {}  # ref name -> loaded tensor (shared by both modes' models)
    timing = collections.OrderedDict()
    experts_loaded = collections.defaultdict(set)
    engram_maps = {}

    def load(ref_name):
        if ref_name not in cache:
            hf = by_ref[ref_name]
            if ref_name.endswith("wo_a.weight"):
                cache[ref_name] = load_wo_a(shards, hf, hf[: -len("weight")] + "scale")
            else:
                cache[ref_name] = transform(ref_name, shards.get(hf))
        return cache[ref_name]

    manifest_files, checks_by_mode, phase_times = {}, {}, {}
    for mode in [m for m in cli.modes.split(",") if m]:
        assert mode in ("quant", "fp32"), mode
        D.KernelState.quant = mode == "quant"
        torch.manual_seed(D.SEED)
        t0 = time.time()
        model = M.Transformer(args, tok)
        model.eval()
        loaded = set()
        for ref_name, p in model.named_parameters():
            if ".experts." in ref_name and ".shared_experts." not in ref_name:
                continue  # routed: loaded when the router selects them
            if ".engram.embed." in ref_name:
                continue  # memory-mapped below
            set_param(model, ref_name, load(ref_name))
            loaded.add(ref_name)
        for blk in model.layers:
            if blk.engram is not None:
                emb = blk.engram.embed
                pre = f"layers.{blk.engram.layer_id}.engram.embed."
                if pre not in engram_maps:
                    engram_maps[pre] = (shards.mmap(by_ref[pre + "weight"], torch.float8_e4m3fn), shards.mmap(by_ref[pre + "scale"], torch.float8_e8m0fnu))
                w, s = engram_maps[pre]
                assert tuple(w.shape) == tuple(emb.weight.shape) and tuple(s.shape) == tuple(emb.scale.shape), (pre, w.shape, emb.weight.shape)
                emb.weight = torch.nn.Parameter(w, requires_grad=False)
                emb.scale = torch.nn.Parameter(s, requires_grad=False)
                loaded.update({pre + "weight", pre + "scale"})
        # every parameter of the built model has a release tensor (routed experts on demand)
        want = {k for k, _ in model.named_parameters() if not (".experts." in k and ".shared_experts." not in k)}
        D.check(f"{mode}/all_non_expert_params_loaded", want == loaded, missing=str(sorted(want - loaded)[:5]))
        timing[f"{mode}.build_and_load_s"] = time.time() - t0

        def expert_loader(layer_id, moe):
            def h(mod, inp, out):
                _, indices = out
                for e in sorted(set(indices.flatten().tolist())):
                    ex = moe.experts[e]
                    if getattr(ex, "_ds_loaded", False):
                        continue
                    for wn in ("w1", "w2", "w3"):
                        base = f"layers.{layer_id}.ffn.experts.{e}.{wn}."
                        set_param(model, base + "weight", load(base + "weight"))
                        set_param(model, base + "scale", load(base + "scale"))
                        lin = getattr(ex, wn)
                        assert lin.weight.scale is lin.scale  # Linear attaches the scale to the weight
                    ex._ds_loaded = True
                    experts_loaded[layer_id].add(e)
            return h

        def expert_evicter(layer_id, moe):
            def h(mod, inp, out):
                for e in sorted(experts_loaded[layer_id]):
                    ex = moe.experts[e]
                    if not getattr(ex, "_ds_loaded", False):
                        continue
                    for wn in ("w1", "w2", "w3"):
                        lin = getattr(ex, wn)
                        for p in (lin.weight, lin.scale):
                            p.data = torch.empty((), dtype=p.dtype).expand(p.shape)  # shape kept, storage freed
                        for what in ("weight", "scale"):
                            cache.pop(f"layers.{layer_id}.ffn.experts.{e}.{wn}.{what}", None)
                    ex._ds_loaded = False
            return h

        for l, blk in enumerate(model.layers):
            blk.ffn.gate.register_forward_hook(expert_loader(l, blk.ffn))
            if cli.evict_experts:
                blk.ffn.register_forward_hook(expert_evicter(l, blk.ffn))
        if cli.perturb_ulps:
            noise = torch.Generator().manual_seed(cli.perturb_seed)

            def perturb(mod, inp, out):
                u = (torch.rand(out.shape, generator=noise, dtype=torch.float64) * 2 - 1) * cli.perturb_ulps
                return (out.double() * (1 + u * 2.0**-23)).to(out.dtype)

            model.embed.register_forward_hook(perturb)
        # the dump's own hooks (self-checks included)
        D.install_hooks(model, M, args)
        REC.store, REC.on, REC.ctx, REC.last = {}, True, [], {}
        ids = torch.tensor([text_tokens])
        times = {}
        REC.phase = "prefill"
        REC.put("tokens", ids[:, :prefill])
        t1 = time.time()
        out_ids, logits, _ = model.forward(ids[:, :prefill], 0)
        times["prefill"] = time.time() - t1
        REC.put("output_ids", out_ids)
        REC.put("logits", logits)
        for k in range(decode):
            t = prefill + k
            REC.phase = f"decode.{k}"
            REC.put("tokens", ids[:, t: t + 1])
            REC.put("start_pos", torch.tensor([t]))
            t1 = time.time()
            out_ids, logits, _ = model.forward(ids[:, t: t + 1], t)
            times[f"decode.{k}"] = time.time() - t1
            REC.put("output_ids", out_ids)
            REC.put("logits", logits)
        REC.on = False
        phase_times[mode] = times
        mdir = os.path.join(out, mode)
        os.makedirs(mdir, exist_ok=True)
        D.save_tensors(os.path.join(mdir, "text.safetensors"), REC.store, manifest_files)
        print(f"{mode}: {len(REC.store)} taps, prefill {times['prefill']:.1f} s, peak RSS {peak_rss_gib():.1f} GiB", flush=True)
        del model

    import safetensors
    import tokenizers
    lib = dict(torch=torch.__version__, numpy=np.__version__, safetensors=safetensors.__version__,
               tokenizers=tokenizers.__version__, python=platform.python_version())
    touched = sorted(shards.touched)
    manifest = dict(
        tool="tools/goldens/deepseek41_dump_reference_real.py",
        harness="tools/goldens/deepseek41_dump_reference.py (kernel stand-in, hooks, self-checks)",
        reference=dict(checkpoint=D.CHECKPOINT, revision=D.REVISION,
                       files={os.path.relpath(p, ref): sha256_of(p) for p in sorted(
                           [os.path.join(ref, "inference", f) for f in ("model.py", "kernel.py", "engram.py", "convert.py", "config.json")]
                           + [os.path.join(ref, "encoding", "encoding.py"), tok_path, os.path.join(ref, "config.json"),
                              os.path.join(ref, "model.safetensors.index.json")])}),
        release_shards_read={f: recorded[f] for f in touched},
        release_shards_note="sha256 as recorded at download (shards.txt; the release was sha256-verified there), not re-hashed here",
        kernel_stand_in="pure-torch CPU stand-in for inference/kernel.py; e2m1 casts round to nearest even",
        activation_dtype="float32",
        torch_threads=cli.threads,
        modes={"quant": "reference activation fake-quant applied", "fp32": "activation fake-quant off, same weights"},
        model_args_overrides=overrides,
        layers=n,
        seeds=dict(torch=D.SEED, perturbation=cli.perturb_seed),
        perturb_ulps=cli.perturb_ulps,
        evict_experts=cli.evict_experts,
        scenario=dict(prompt=D.TEXT_PROMPT, answer=D.TEXT_ANSWER, tokens=text_tokens, prefill=prefill, decode=decode, temperature=0.0),
        experts_loaded={str(l): sorted(v) for l, v in sorted(experts_loaded.items())},
        bytes_read_from_shards=shards.bytes_read,
        timing_s=dict(timing, total=time.time() - t_start, phases=phase_times),
        peak_rss_gib=peak_rss_gib(),
        key_layout="<phase>/<module path>.<what>; repeats in one phase get .1, .2 in call order",
        libraries=lib,
        checks=D.CHECKS,
        files=manifest_files,
        source=source_block(
            checkpoint=f"{D.CHECKPOINT}@{D.REVISION} (release weights, first {n} layers)",
            files=[os.path.join(ckpt, f) for f in touched], hash_files=False,
            identity=dict(vocab_size=args.vocab_size, dim=args.dim, n_layers=n, n_heads=args.n_heads, head_dim=args.head_dim,
                          rope_head_dim=args.rope_head_dim, q_lora_rank=args.q_lora_rank, o_lora_rank=args.o_lora_rank,
                          o_groups=args.o_groups, moe_inter_dim=args.moe_inter_dim, n_routed_experts=args.n_routed_experts,
                          index_n_heads=args.index_n_heads, index_head_dim=args.index_head_dim, engram_head_dim=args.engram_head_dim),
        ),
    )
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"wrote {sum(v['n_tensors'] for v in manifest_files.values())} golden tensors, {len(D.CHECKS)} self-checks passed, "
          f"{shards.bytes_read / 1e9:.1f} GB read, peak RSS {peak_rss_gib():.1f} GiB, {time.time() - t_start:.0f} s -> {out}")


if __name__ == "__main__":
    main()
