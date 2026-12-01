#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>

"""Dump reference goldens for DeepSeek V4.1 Flash (`deepseek41`) from the
checkpoint's own `inference/` code, on a TINY random configuration, so the Rust
port is parity-gated against recorded reference outputs from its first line on:
every stage of the forward is tapped during a real run, and the parity tests
replay those taps instead of re-deriving the model's conventions.

The reference (`deepseek-ai/DeepSeek-V4.1-Flash-1017` @ 08c8657f, MIT) runs its
GEMMs, quantizers, Sinkhorn and sparse attention as TileLang GPU kernels
(`inference/kernel.py`). This script never edits the reference files: it puts a
pure-torch CPU module named `kernel` into `sys.modules` before importing
`model.py`, written from the kernels' own code (same block sizes, the same
`fast_round_scale` bit arithmetic for UE8M0 scales, the same clamps and amax
floors, e2m1 rounding to nearest-even, the online softmax's finite -1e30 floor
and sink term). Everything else - `Transformer`, `NgramHashState`, `convert.py`,
`image_processor.py`, `encoding.py` - is the reference's own code, run as-is.

Numerics. Activations are fp32 (`torch.set_default_dtype(torch.float32)`;
the reference's bf16 parameters are upcast after loading, which is exact) and
there are two runs over the same weights:

  quant/   every fake-quant step the reference applies, kept exactly: the 1x32
           e4m3/UE8M0 activation quant in front of every fp8/fp4 GEMM, FQ8 of
           the window KV and of the attention output before wo_a, FQ4 (e2m1,
           UE8M0/32) of indexer q/k, FQ4 (e2m1, e4m3/16) of the compressed KV.
  fp32/    the same weights (the stored fp8/fp4 values, dequantized) with every
           ACTIVATION quantizer switched off (`--modes fp32`). Storage
           quantization of weights and Engram rows is not an activation step
           and stays.

What the GPU reference additionally rounds to bf16 (layer outputs, the softmax
probabilities before the PV product in `sparse_attn_kernel`, the hc stream
between sublayers) is NOT reproduced: fp32 activations are the point.

Tiny configuration (every mechanism, real role pattern): dim 64, 9 layers with
compress_ratios [0,0,2,2,2,1,1,1,1] + 3 DSpark stages; KV sources {2,4,5},
index sources {2,4,5,7}, candidate source 5 (layer 7 is the "reindex" layer
that masks to layer 5's candidate blocks; 3/6/8 reuse); Engram on layers 1 and
4 (4 is a ratio-2 KV source, like 14 in the real model); 4 heads x 64
(rope 16, partial interleaved, YaRN on compressed layers); q_lora 32; 2 output
groups x o_lora 32; window 8; indexer 4 heads x 32, top-4; candidate blocks of
2, top-3; 8 routed experts top-3 (DSpark: 4 top-2) + 1 shared, sqrtsoftplus,
noaux bias, bias_vl, clamped SwiGLU (limit 10, expert weights scaled so the
clamp fires); hc_mult 4, 20 Sinkhorn iterations; Engram 4-grams x 2 heads x 32;
DSpark block 5, markov rank 16; ViT 2 blocks x 32 (2 heads), 3x3 aligner. The
vocabulary is the real 129280 and the real `tokenizer.json` feeds Engram's
compressed token map (99092 classes, asserted by the reference).

Written under `--out`:

  tiny/hf-encoded/   the tiny checkpoint in the REAL checkpoint's tensor names
                     and storage encodings: fp8 e4m3 + UE8M0 32x32 tiles,
                     routed experts as packed e2m1 (int8, low nibble = even k)
                     + UE8M0 per 32, Engram rows fp8 + UE8M0 per 32, F32 hc /
                     sink / gate biases, BF16 everything else; config.json in
                     the HF layout, inference_config.json in ModelArgs layout,
                     model.safetensors.index.json, tokenizer files.
  tiny/hf-fp32/      the same model with every tensor dequantized to f32 (same
                     names, `.scale` tensors dropped). Bit-equal to what the
                     reference holds after loading `ref-converted`.
  tiny/ref-converted/  `convert.py --model-parallel 1 --expert-dtype fp4` of
                     hf-encoded: what the reference actually loads.
  <mode>/text.safetensors   prefill of a 19-token chat prompt, 6 teacher-forced
                     decode steps through the reference's caches, and a DSpark
                     `forward_spec` after every step (temperature 0).
  <mode>/vl.safetensors     the same with one 60x45 image (8 image tokens):
                     ViT, aligner, image-span merge, bias_vl routing, Engram
                     DEAD masking; prefill + 3 decode steps.
  engram_real/       the REAL config's compressed token map and hash ids of a
                     real prompt (JSON ints: real bucket ids exceed f32's 2^24).
  encoding_tests.txt  `encoding/test_encoding.py` run under pytest in this venv.
  manifest.json      config, seeds, library versions, every tensor's shape and
                     sha256, the self-checks and their numbers, and the
                     `source` block (`golden_source.py`).

Tensor keys are `<phase>/<module path>.<what>`, phases `prefill`, `decode.<k>`,
`spec.prefill`, `spec.<k>` (`vl.` prefixed in vl.safetensors). Module paths are
the checkpoint's (`layers.5.attn.indexer.weights_proj.out`). A name produced
twice in one phase gets `.1`, `.2` appended in call order. Everything is f32;
integer tensors (token ids, top-k indices, expert ids, hash ids) are cast
exactly (asserted < 2^24); masks are 0/1; `-inf` stays `-inf`.

Bit-reproducible for a fixed `--threads` (fp32 reduction order follows the
thread count; a different count moves goldens by float rounding only).

Self-checks (fail loudly): each kernel stand-in against an independent dense
formulation; indexer scores recomputed from the captured fp4 q/k and weights,
reproducing the reference's top-k indices exactly and the candidate source's
own pre-selection logits; router scores/weights/indices recomputed; the Engram
gate recomputed from the captured stream/key/value; Engram hash ids
recomputed by an independent implementation from the committed constants;
the loaded reference parameters bit-equal to hf-fp32; tiny tensor-name
families equal to the real index's families; teacher-forced decode logits
against a fresh prefill of the same tokens.

It also writes `deepseek41_engram_constants.json` (`--constants-out`, default
next to this script): the real config's Engram hash multipliers (numpy PCG64
`default_rng(10007 * layer_id)`), bucket primes and offsets, computed by the
reference's own functions and cross-checked against an independent prime
search and the config's `engram_num_embeddings`.

Run by hand in a venv holding torch (CPU), numpy, safetensors, tokenizers,
sympy, Pillow, tqdm (pinned with hashes; no tilelang, no transformers):

    OMP_NUM_THREADS=4 venv/bin/python -I tools/goldens/deepseek41_dump_reference.py \\
        --ref <checkout of the checkpoint repo at 08c8657f> --out <goldens dir>

The reference code is untrusted input: run it only in that venv.

Swedish Embedded AB builds bit-level reference parity for model ports on edge
inference engines for its clients. If your team needs expertise in bringing a
model family onto its own engine without silent numeric drift, you can procure
our services by sending an email to info@swedishembedded.com.
"""
import argparse
import collections
import copy
import hashlib
import io
import json
import math
import os
import platform
import re
import shutil
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, load_model, save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden_source import sha256_of, source_block  # noqa: E402

CHECKPOINT = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "08c8657f02291e11b6f6b63e0e16014f8e748518"
F32_EXACT = 1 << 24

# ----------------------------------------------------------------------------
# tiny configuration (ModelArgs field names)
# ----------------------------------------------------------------------------

TINY = dict(
    max_batch_size=1,
    max_seq_len=64,
    temperature=0.0,
    dtype="fp8",
    expert_dtype="fp4",
    vocab_size=129280,
    dim=64,
    moe_inter_dim=32,
    n_layers=9,
    n_mtp_layers=3,
    n_heads=4,
    n_routed_experts=8,
    n_shared_experts=1,
    n_activated_experts=3,
    score_func="sqrtsoftplus",
    gate_temp=1.0,
    norm_topk_prob=True,
    route_scale=1.5,
    swiglu_limit=10.0,
    q_lora_rank=32,
    head_dim=64,
    rope_head_dim=16,
    norm_eps=1e-20,
    o_groups=2,
    o_lora_rank=32,
    window_size=8,
    compress_ratios=[0, 0, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0],
    kv_source_layers=[2, 4, 5],
    index_source_layers=[2, 4, 5, 7],
    compress_rope_theta=160000.0,
    original_seq_len=65536,
    rope_theta=10000.0,
    rope_factor=16,
    beta_fast=32,
    beta_slow=1,
    index_n_heads=4,
    index_head_dim=32,
    index_topk=4,
    candidate_source_layer=5,
    candidate_topk_blocks=3,
    candidate_block_size=2,
    hc_mult=4,
    hc_sinkhorn_iters=20,
    hc_eps=1e-6,
    engram_layer_ids=[1, 4],
    engram_num_embeddings=None,  # filled from the reference's EngramLayout
    engram_max_ngram_size=4,
    engram_vocab_size=1000,
    engram_n_heads=2,
    engram_head_dim=32,
    engram_pad_id=2,
    engram_compressed_vocab_size=99092,
    vision_n_layers=2,
    vision_dim=32,
    vision_n_heads=2,
    vision_inter_dim=48,
    vision_patch_size=14,
    vision_rope_theta=10000.0,
    vision_downsample_ratio=3,
    vision_max_n_token=64,
    vision_min_pixels=2000,
    vision_max_wh_ratio=None,
    image_token_id=129264,
    dspark_block_size=5,
    dspark_noise_token_id=128799,
    dspark_target_layer_ids=[6, 7, 8],
    dspark_markov_rank=16,
    dspark_n_routed_experts=4,
    dspark_n_activated_experts=2,
)
PREFILL = 19  # odd: a ratio-2 group is left half-filled in the compressor state
DECODE = 6
VL_DECODE = 3
SEED = 20261201
IMAGE_SEED = 7
TEXT_PROMPT = "Count the words in this sentence: the quick brown fox jumps over the lazy dog."
TEXT_ANSWER = "There are nine words in that sentence."
VL_PROMPT = "What is in this picture?"
VL_ANSWER = "Noise."

# ----------------------------------------------------------------------------
# CPU stand-in for inference/kernel.py
# ----------------------------------------------------------------------------

E2M1_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
FP4_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


class KernelState:
    quant = True  # False: activation fake-quant off (the fp32 run)
    calls = collections.Counter()


def f32(v):
    return torch.tensor(v, dtype=torch.float32)


def e8m0_to_f32(s):
    """UE8M0 byte e -> 2^(e-127); fp32 scales pass through."""
    if s.dtype == torch.float8_e8m0fnu:
        e = s.view(torch.uint8).to(torch.float64)
        return torch.where(e == 255, float("nan"), torch.pow(2.0, e - 127)).float()
    return s.float()


def f32_to_e8m0(s):
    """Exact for powers of two (asserted)."""
    e = torch.log2(s.double())
    assert torch.equal(e, e.round()), "UE8M0 needs a power-of-two scale"
    return (e + 127).to(torch.uint8).view(torch.float8_e8m0fnu)


def round_scale(amax, inv):
    """kernel.py fast_round_scale: 2^ceil(log2(amax * fp32(inv))) through the
    IEEE bits (exponent, +1 when any mantissa bit is set)."""
    f = (amax.float() * f32(inv)).contiguous()
    bits = f.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    man = bits & ((1 << 23) - 1)
    k = exp - 127 + (man != 0).to(torch.int32)
    return torch.pow(2.0, k.double()).float()


def round_e2m1(v):
    """Round-to-nearest-even onto the e2m1 grid; |v| <= 6 already."""
    a = v.abs()
    i = (torch.bucketize(a, E2M1_GRID, right=True) - 1).clamp(0, 7)
    lo = E2M1_GRID[i]
    hi = E2M1_GRID[(i + 1).clamp(max=7)]
    dlo, dhi = a - lo, hi - a
    up = ((dhi < dlo) | ((dhi == dlo) & (i % 2 == 1))) & (i < 7)
    return torch.copysign(torch.where(up, hi, lo), v)


def e2m1_code(v):
    """Nibble of an e2m1 value already on the grid (bit 3 = sign)."""
    idx = torch.bucketize(v.abs(), E2M1_GRID)
    assert torch.equal(E2M1_GRID[idx], v.abs())
    return idx.to(torch.uint8) | ((torch.signbit(v)).to(torch.uint8) << 3)


def unpack_fp4(w, scale):
    """[N, K/2] packed e2m1 (low nibble = even k) + [N, K/32] UE8M0 -> f32 [N, K]."""
    b = w.view(torch.uint8)
    vals = torch.stack([FP4_TABLE[(b & 0x0F).long()], FP4_TABLE[(b >> 4).long()]], dim=-1).flatten(-2)
    return vals * e8m0_to_f32(scale).repeat_interleave(32, dim=-1)


def unpack_fp8(w, scale, block=32):
    """[O, I] e4m3 + [ceil(O/32), ceil(I/32)] UE8M0 tiles -> f32 [O, I]."""
    s = e8m0_to_f32(scale).repeat_interleave(block, 0).repeat_interleave(block, 1)
    return w.float() * s[: w.size(0), : w.size(1)]


def _record_inplace(kind, x_in, x_out):
    REC.put_ctx(kind + ".in", x_in)
    REC.put_ctx(kind + ".out", x_out)


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    """kernel.py act_quant: per row, blocks of `block_size` along the last dim;
    amax floored at 1e-4; scale amax/448 (pow2-ceil'd when scale_fmt is set);
    e4m3(clamp(x/s, +-448)); inplace writes e4m3(...)*s back."""
    KernelState.calls["act_quant"] += 1
    n = x.size(-1)
    assert n % block_size == 0
    if not KernelState.quant:
        if inplace:
            REC.put_ctx(("fq8_3d" if x.dim() == 3 else "fq8_4d") + ".in", x)
            return x
        return x.float().contiguous(), torch.ones(*x.shape[:-1], n // block_size)
    xf = x.float().unflatten(-1, (-1, block_size))
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(f32(1e-4))
    s = round_scale(amax, 1 / 448.0) if scale_fmt is not None else amax * f32(1 / 448.0)
    q = (xf / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    if inplace:
        before = x.detach().clone()
        x.copy_((q.float() * s).flatten(-2).to(x.dtype))
        _record_inplace("fq8_3d" if x.dim() == 3 else "fq8_4d", before, x)
        return x
    return q.flatten(-2).contiguous(), s.squeeze(-1).contiguous()


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    """kernel.py fp4_quant_kernel: e4m3 scale (amax floored at 6*2^-9,
    s = e4m3(amax/6)) or UE8M0 scale (amax floored at 6*2^-126,
    s = 2^ceil(log2(amax*fp32(1/6)))); y = e2m1(clamp(x/s, +-6)) * s."""
    KernelState.calls["fp4_act_quant"] += 1
    assert inplace, "the reference only uses the in-place form"
    kind = "fq4_e4m3_16" if scale_dtype == torch.float8_e4m3fn else ("fq4_k" if x.dim() == 3 else "fq4_q")
    if not KernelState.quant:
        REC.put_ctx(kind + ".in", x)
        return x
    xf = x.float().unflatten(-1, (-1, block_size))
    amax = xf.abs().amax(-1, keepdim=True)
    if scale_dtype == torch.float8_e4m3fn:
        amax = amax.clamp_min(f32(6 * 2**-9))
        s = (amax / 6.0).to(torch.float8_e4m3fn).float()
    else:
        amax = amax.clamp_min(f32(6 * 2**-126))
        s = round_scale(amax, 1 / 6.0)
    y = round_e2m1((xf / s).clamp(-6.0, 6.0)) * s
    before = x.detach().clone()
    x.copy_(y.flatten(-2).to(x.dtype))
    _record_inplace(kind, before, x)
    return x


def _blocked_gemm(a_vals, a_scale, w_vals, w_scale_cols, block):
    """C = sum_k (A_blk . W_blk) * sa[m,k] * sw[n,k], accumulated over K blocks
    in order, as the kernels' C_local_accum does."""
    m, k = a_vals.shape
    nb = k // block
    acc = torch.zeros(m, w_vals.size(0))
    for kb in range(nb):
        part = a_vals[:, kb * block : (kb + 1) * block] @ w_vals[:, kb * block : (kb + 1) * block].T
        acc += part * a_scale[:, kb : kb + 1] * w_scale_cols[None, :, kb]
    return acc


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    KernelState.calls["fp8_gemm"] += 1
    k = a.size(-1)
    m = a.numel() // k
    n = b.size(0)
    sa = e8m0_to_f32(a_s).reshape(m, k // block_size)
    sb = e8m0_to_f32(b_s).repeat_interleave(block_size, 0)[:n]
    c = _blocked_gemm(a.reshape(m, k).float(), sa, b.float(), sb, block_size)
    return c.to(torch.get_default_dtype()).reshape(*a.shape[:-1], n)


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
    KernelState.calls["fp4_gemm"] += 1
    k = a.size(-1)
    m = a.numel() // k
    n = b.size(0)
    assert act_block_size == 32, "the reference uses 1x32 activation blocks"
    raw = unpack_fp4(b, torch.ones(b.size(0), k // 32).to(torch.float8_e8m0fnu))
    sa = e8m0_to_f32(a_s).reshape(m, k // 32)
    sb = e8m0_to_f32(b_s)
    c = _blocked_gemm(a.reshape(m, k).float(), sa, raw, sb, 32)
    return c.to(torch.get_default_dtype()).reshape(*a.shape[:-1], n)


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    """kernel.py sparse_attn_kernel: per query, gather KV rows by index (-1 =
    nothing), softmax with running max floored at -1e30, sink only in the
    denominator; a row with no valid index gives 0."""
    KernelState.calls["sparse_attn"] += 1
    b, m, h, d = q.shape
    idx = topk_idxs.long()
    valid = idx >= 0
    g = kv.float()[torch.arange(b)[:, None, None], idx.clamp_min(0)] * valid[..., None]
    s = torch.einsum("bmhd,bmkd->bmhk", q.float(), g) * softmax_scale
    s = s.masked_fill(~valid[:, :, None, :], -math.inf)
    mx = torch.maximum(s.amax(-1) if s.size(-1) else torch.full((b, m, h), -math.inf), f32(-1e30))
    p = torch.exp(s - mx[..., None])
    den = p.sum(-1) + torch.exp(attn_sink.float() - mx)
    o = (torch.einsum("bmhk,bmkd->bmhd", p, g) / den[..., None]).to(q.dtype)
    REC.put_ctx("sparse_attn.q", q)
    REC.put_ctx("sparse_attn.kv", kv)
    REC.put_ctx("sparse_attn.idx", topk_idxs)
    REC.put_ctx("sparse_attn.out", o)
    return o


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    """kernel.py hc_split_sinkhorn_kernel."""
    KernelState.calls["hc_split_sinkhorn"] += 1
    hc = hc_mult
    m = mixes.float()
    pre = torch.sigmoid(m[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(m[..., hc : 2 * hc] * hc_scale[1] + hc_base[hc : 2 * hc])
    comb = (m[..., 2 * hc :] * hc_scale[2] + hc_base[2 * hc :]).unflatten(-1, (hc, hc))
    comb = torch.exp(comb - comb.amax(-1, keepdim=True))
    comb = comb / comb.sum(-1, keepdim=True) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    REC.put_ctx("hc_mixes", m)
    return pre, post, comb


def install_kernel_module():
    mod = types.ModuleType("kernel")
    for fn in (act_quant, fp4_act_quant, fp4_gemm, fp8_gemm, hc_split_sinkhorn, sparse_attn):
        setattr(mod, fn.__name__, fn)
    mod.__file__ = __file__ + "#kernel-stand-in"
    sys.modules["kernel"] = mod


# ----------------------------------------------------------------------------
# recorder
# ----------------------------------------------------------------------------


def to_f32(t):
    t = t.detach()
    if t.dtype == torch.bool:
        return t.float().contiguous().clone()
    if not t.is_floating_point():
        assert t.numel() == 0 or int(t.abs().max()) < F32_EXACT, "integer golden not exact in f32"
        return t.float().contiguous().clone()
    return t.float().contiguous().clone()


class Recorder:
    def __init__(self):
        self.on = False
        self.phase = ""
        self.store = {}
        self.ctx = []
        self.last = {}

    def put(self, name, t):
        if not self.on or t is None:
            return
        key = f"{self.phase}/{name}"
        if key in self.store:
            n = 1
            while f"{key}.{n}" in self.store:
                n += 1
            key = f"{key}.{n}"
        self.store[key] = to_f32(t)

    def put_ctx(self, name, t):
        self.put(f"{self.ctx[-1] if self.ctx else 'model'}.{name}", t)


REC = Recorder()
CHECKS = []
STATS = collections.Counter()


def check(name, ok, **metrics):
    CHECKS.append(dict(name=name, ok=bool(ok), **{k: (float(v) if isinstance(v, (float, int, torch.Tensor)) else v) for k, v in metrics.items()}))
    if not ok:
        raise AssertionError(f"self-check failed: {name} {metrics}")


def cos_max(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    fin = torch.isfinite(a) & torch.isfinite(b)
    assert torch.equal(torch.isfinite(a), torch.isfinite(b)), "non-finite pattern differs"
    a, b = a[fin], b[fin]
    cos = float((a @ b) / (a.norm() * b.norm() + 1e-300)) if a.numel() else 1.0
    return cos, float((a - b).abs().max()) if a.numel() else 0.0


# ----------------------------------------------------------------------------
# kernel stand-in self-checks (independent dense formulations)
# ----------------------------------------------------------------------------


def kernel_selfchecks():
    g = torch.Generator().manual_seed(1)
    # sparse attention == dense softmax over [selected scores, sink] minus the sink's column
    b, m, h, d, n, k = 1, 5, 3, 64, 11, 6
    q = torch.randn(b, m, h, d, generator=g)
    kv = torch.randn(b, n, d, generator=g)
    sink = torch.randn(h, generator=g)
    idx = torch.randint(0, n, (b, m, k), generator=g).int()
    idx[0, 1, 2:] = -1
    idx[0, 3, :] = -1
    rec_on, REC.on = REC.on, False
    o = sparse_attn(q, kv, sink, idx, d**-0.5)
    ref = torch.zeros_like(o)
    for mi in range(m):
        sel = [int(i) for i in idx[0, mi] if i >= 0]
        if not sel:
            continue
        kk = kv[0, sel]
        sc = q[0, mi] @ kk.T * d**-0.5
        p = torch.softmax(torch.cat([sc, sink[:, None]], -1), -1)[:, :-1]
        ref[0, mi] = p @ kk
    cos, mx = cos_max(o, ref)
    check("kernel.sparse_attn_vs_dense", mx < 1e-5, max_abs=mx)
    # fp8 GEMM == dequantized matmul
    a = torch.randn(7, 96, generator=g) * 3
    w = torch.randn(40, 96, generator=g)
    wq, ws = encode_fp8_tiles(w)
    aq, as_ = act_quant(a, 32, "ue8m0", torch.float8_e8m0fnu)
    c = fp8_gemm(aq, as_, wq, ws, torch.float8_e8m0fnu, 32)
    deq_a = aq.float() * as_.repeat_interleave(32, -1)
    cref = deq_a.double() @ unpack_fp8(wq, ws).double().T
    cos, mx = cos_max(c, cref)
    check("kernel.fp8_gemm_vs_dequant_matmul", mx < 1e-4 * float(cref.abs().max()), max_abs=mx)
    # fp4 GEMM == dequantized matmul
    w4 = torch.randn(40, 64, generator=g)
    p4, s4 = encode_fp4(w4)
    aq, as_ = act_quant(a[:, :64], 32, "ue8m0", torch.float8_e8m0fnu)
    c = fp4_gemm(aq, as_, p4.view(torch.float4_e2m1fn_x2), s4, torch.float8_e8m0fnu, 32)
    cref = (aq.float() * as_.repeat_interleave(32, -1)).double() @ unpack_fp4(p4, s4).double().T
    cos, mx = cos_max(c, cref)
    check("kernel.fp4_gemm_vs_dequant_matmul", mx < 1e-4 * float(cref.abs().max()), max_abs=mx)
    # e8m0 act quant: pow2 scales, |x/s| <= 448, relative error within e4m3's half ulp
    x = torch.randn(4, 64, generator=g) * 10
    y = act_quant(x.clone(), 32, "ue8m0", torch.float8_e8m0fnu, True)
    rel = ((y - x).abs() / x.abs().clamp_min(1e-3)).max()
    check("kernel.act_quant_rel_err", float(rel) <= 2**-4 + 1e-6, max_rel=rel)
    # e2m1 RNE ties
    t = round_e2m1(torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -5.0, 6.0]))
    check("kernel.e2m1_rne_ties", torch.equal(t, torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, -0.0, -4.0, 6.0])))
    # Sinkhorn output is (near) doubly stochastic
    mixes = torch.randn(2, 3, 24, generator=g)
    _, _, comb = hc_split_sinkhorn(mixes, torch.ones(3), torch.zeros(24), 4, 20, 1e-6)
    err = max(float((comb.sum(-1) - 1).abs().max()), float((comb.sum(-2) - 1).abs().max()))
    check("kernel.sinkhorn_doubly_stochastic", err < 1e-3, max_abs=err)
    REC.on = rec_on
    KernelState.calls.clear()


# ----------------------------------------------------------------------------
# storage encodings (the real checkpoint's formats)
# ----------------------------------------------------------------------------


def encode_fp8_tiles(w, block=32):
    """f32 [O, I] -> e4m3 [O, I] + UE8M0 [ceil(O/32), ceil(I/32)]; scale
    2^ceil(log2(amax/448)) per 32x32 tile."""
    o, i = w.shape
    po, pi = -o % block, -i % block
    wp = F.pad(w, (0, pi, 0, po))
    tiles = wp.unflatten(0, (-1, block)).unflatten(-1, (-1, block))  # [bo, 32, bi, 32]
    amax = tiles.abs().amax(dim=(1, 3)).clamp_min(f32(1e-4))
    s = round_scale(amax, 1 / 448.0)
    se = s.repeat_interleave(block, 0).repeat_interleave(block, 1)[:o, :i]
    q = (w / se).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, f32_to_e8m0(s)


def encode_fp8_rows(w, block=32):
    """Engram table rows: e4m3 [R, D] + UE8M0 [R, D/32]."""
    blk = w.unflatten(-1, (-1, block))
    s = round_scale(blk.abs().amax(-1, keepdim=True).clamp_min(f32(1e-4)), 1 / 448.0)
    q = (blk / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).flatten(-2)
    return q, f32_to_e8m0(s.squeeze(-1))


def encode_fp4(w):
    """f32 [O, I] -> packed int8 [O, I/2] (low nibble = even k) + UE8M0 [O, I/32]."""
    blk = w.unflatten(-1, (-1, 32))
    s = round_scale(blk.abs().amax(-1, keepdim=True).clamp_min(f32(6 * 2**-126)), 1 / 6.0)
    v = round_e2m1((blk / s).clamp(-6.0, 6.0)).flatten(-2)
    code = e2m1_code(v)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).view(torch.int8)
    return packed, f32_to_e8m0(s.squeeze(-1))


F32_FAMILY = re.compile(r"(hc_(attn|ffn)_(fn|base|scale)|attn_sink|gate\.bias(_vl)?)$")


def init_value(name, shape, gen):
    """Master f32 values. Scales keep every sublayer's activations O(1) except
    the expert up/gate projections, scaled so the SwiGLU clamp (limit 10)
    actually fires."""

    def normal(std, mean=0.0):
        return torch.randn(*shape, generator=gen) * std + mean

    if re.search(r"hc_(attn|ffn)_fn$", name):
        return normal(0.5 / math.sqrt(shape[1]))
    if re.search(r"hc_(attn|ffn)_base$", name):
        return normal(0.5)
    if re.search(r"hc_(attn|ffn)_scale$", name):
        return torch.tensor([0.6, 0.6, 1.0]) + normal(0.1)
    if name.endswith("attn_sink"):
        return normal(1.0)
    if name.endswith("gate.bias"):
        return normal(0.1)
    if name.endswith("gate.bias_vl"):
        return normal(0.5)
    if re.search(r"(norm\d?|_norm)\.weight$", name) or name == "norm.weight":
        return normal(0.1, 1.0)
    if re.search(r"engram\.(q|k)_weight$", name):
        return normal(0.1, 1.0)
    if name in ("embed.weight", "image_start", "image_end", "image_newline") or name.endswith("engram.embed.weight") or name.endswith("markov_head.embed.weight"):
        return normal(1.0)
    if name.endswith(".bias"):
        return normal(0.02)
    if re.search(r"(experts\.\d+|shared_experts)\.w[13]\.weight$", name):
        return normal(4.0 / math.sqrt(shape[1]))
    assert len(shape) == 2, name
    return normal(1.0 / math.sqrt(shape[1]))


def build_tiny_checkpoint(model, gen):
    """From the reference model's own state_dict (names, shapes, dtypes) build
    the HF-encoded tensors and their f32 dequantization."""
    sd = model.state_dict()
    seen, names = {}, []
    for k, v in sd.items():  # tied aliases (mtp.N.embed / mtp.N.head) are not checkpoint tensors
        key = (v.data_ptr(), v.dtype, tuple(v.shape))
        if v.numel() and key in seen:
            continue
        seen[key] = k
        names.append(k)
    enc, deq, kinds = {}, {}, {}
    for name in sorted(names):
        if name.endswith(".scale") and name[: -len(".scale")] + ".weight" in sd:
            continue
        p = sd[name]
        if p.dtype == torch.float4_e2m1fn_x2:
            shape = (p.size(0), p.size(1) * 2)
        else:
            shape = tuple(p.shape)
        w = init_value(name, shape, gen)
        if p.dtype == torch.float8_e4m3fn and ".engram.embed." in name:
            q, s = encode_fp8_rows(w)
            enc[name], enc[name[: -len("weight")] + "scale"] = q, s
            deq[name] = q.float() * e8m0_to_f32(s).repeat_interleave(32, -1)
            kinds[name] = "fp8_rows"
        elif p.dtype == torch.float8_e4m3fn or name.endswith("attn.wo_a.weight"):
            q, s = encode_fp8_tiles(w)
            enc[name], enc[name[: -len("weight")] + "scale"] = q, s
            deq[name] = unpack_fp8(q, s)
            kinds[name] = "fp8_tiles"
        elif p.dtype == torch.float4_e2m1fn_x2:
            q, s = encode_fp4(w)
            enc[name], enc[name[: -len("weight")] + "scale"] = q, s
            deq[name] = unpack_fp4(q, s)
            kinds[name] = "fp4"
        elif F32_FAMILY.search(name):
            enc[name] = w.float().contiguous()
            deq[name] = enc[name].clone()
            kinds[name] = "f32"
        else:
            enc[name] = w.to(torch.bfloat16).contiguous()
            deq[name] = enc[name].float()
            kinds[name] = "bf16"
    return enc, deq, kinds


def families(names):
    out = set()
    for n in names:
        n = re.sub(r"^layers\.\d+\.", "layers.N.", n)
        n = re.sub(r"\.experts\.\d+\.", ".experts.N.", n)
        n = re.sub(r"^vision\.blocks\.\d+\.", "vision.blocks.N.", n)
        out.add(n)
    return out


def hf_config(real_cfg, a):
    cfg = copy.deepcopy(real_cfg)
    t = cfg["text_config"]
    t.update(
        vocab_size=a["vocab_size"], hidden_size=a["dim"], moe_intermediate_size=a["moe_inter_dim"],
        num_hidden_layers=a["n_layers"], num_attention_heads=a["n_heads"], head_dim=a["head_dim"],
        qk_rope_head_dim=a["rope_head_dim"], q_lora_rank=a["q_lora_rank"], o_lora_rank=a["o_lora_rank"],
        o_groups=a["o_groups"], swiglu_limit=a["swiglu_limit"], rms_norm_eps=a["norm_eps"],
        max_position_embeddings=a["max_seq_len"], rope_theta=a["rope_theta"],
        n_routed_experts=a["n_routed_experts"], n_shared_experts=a["n_shared_experts"],
        num_experts_per_tok=a["n_activated_experts"], scoring_func=a["score_func"],
        routed_scaling_factor=a["route_scale"], sliding_window=a["window_size"],
        compress_ratios=a["compress_ratios"], compress_rope_theta=a["compress_rope_theta"],
        kv_source_layer_ids=a["kv_source_layers"], index_source_layer_ids=a["index_source_layers"],
        index_n_heads=a["index_n_heads"], index_head_dim=a["index_head_dim"], index_topk=a["index_topk"],
        candidate_source_layer_id=a["candidate_source_layer"], candidate_topk_blocks=a["candidate_topk_blocks"],
        candidate_block_size=a["candidate_block_size"], hc_mult=a["hc_mult"],
        hc_sinkhorn_iters=a["hc_sinkhorn_iters"], hc_eps=a["hc_eps"], engram_layer_ids=a["engram_layer_ids"],
        engram_num_embeddings=a["engram_num_embeddings"], engram_max_ngram_size=a["engram_max_ngram_size"],
        engram_vocab_size=a["engram_vocab_size"], engram_n_heads=a["engram_n_heads"],
        engram_head_dim=a["engram_head_dim"], engram_pad_token_id=a["engram_pad_id"],
        engram_compressed_vocab_size=a["engram_compressed_vocab_size"], num_nextn_predict_layers=a["n_mtp_layers"],
        dspark_block_size=a["dspark_block_size"], dspark_noise_token_id=a["dspark_noise_token_id"],
        dspark_target_layer_ids=a["dspark_target_layer_ids"], dspark_markov_rank=a["dspark_markov_rank"],
        dspark_n_routed_experts=a["dspark_n_routed_experts"],
        dspark_num_experts_per_tok=a["dspark_n_activated_experts"],
    )
    t["rope_scaling"].update(factor=a["rope_factor"], beta_fast=a["beta_fast"], beta_slow=a["beta_slow"],
                             original_max_position_embeddings=a["original_seq_len"])
    cfg["vision_config"].update(
        num_hidden_layers=a["vision_n_layers"], hidden_size=a["vision_dim"], num_attention_heads=a["vision_n_heads"],
        intermediate_size=a["vision_inter_dim"], patch_size=a["vision_patch_size"], rope_theta=a["vision_rope_theta"],
        downsample_ratio=a["vision_downsample_ratio"], max_image_tokens=a["vision_max_n_token"],
        min_pixels=a["vision_min_pixels"], max_wh_ratio=a["vision_max_wh_ratio"],
    )
    cfg["image_token_id"] = a["image_token_id"]
    cfg["_tiny_note"] = "deepseek41 tiny random reference configuration; NOT the released model"
    return cfg


# ----------------------------------------------------------------------------
# tokenizer stand-in (transformers is not needed: the reference only reads
# backend_tokenizer, len(), encode, convert_tokens_to_ids and unk_token_id)
# ----------------------------------------------------------------------------


class TokenizerShim:
    def __init__(self, path):
        from tokenizers import Tokenizer

        self.backend_tokenizer = Tokenizer.from_file(path)
        self.unk_token_id = None

    def __len__(self):
        return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)

    def encode(self, text):
        return self.backend_tokenizer.encode(text).ids

    def convert_tokens_to_ids(self, token):
        return self.backend_tokenizer.token_to_id(token)


# ----------------------------------------------------------------------------
# Engram: independent hash + the real config's constants
# ----------------------------------------------------------------------------


def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):  # deterministic below 3.3e24
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def own_primes(n_layers, max_ngram, n_heads, vocab):
    """Bucket primes: per (layer, n-gram size, head) the next unused prime above
    vocab-1 - i.e. consecutive primes above vocab-1, in that order."""
    out, p = [], vocab - 1
    for _ in range(n_layers):
        per = []
        for _ in range(max_ngram - 1):
            row = []
            for _ in range(n_heads):
                p += 1
                while not is_prime(p):
                    p += 1
                row.append(p)
            per.append(row)
        out.append(per)
    return out


def own_hash(cids, dead, mults, primes, pad_cid, max_ngram):
    """Hash ids for every position of a full history. cids: list[int] compressed
    ids, dead: list[bool]. Returns [L, n_layers, (max_ngram-1)*heads] ints."""
    flat = [[p for per in layer for p in per] for layer in primes]
    offs = [[sum(f[:i]) for i in range(len(f))] for f in flat]
    out = []
    for pos in range(len(cids)):
        toks, blocked = [], False
        for s in range(max_ngram):
            src = cids[max(pos - s, 0)]
            blocked = blocked or pos < s or dead[max(pos - s, 0)]
            toks.append(pad_cid if blocked else src)
        row = []
        for li, m in enumerate(mults):
            prods = [t * int(mm) for t, mm in zip(toks, m)]
            rolling, cols = prods[0], []
            for i in range(1, max_ngram):
                rolling ^= prods[i]
                for h, pr in enumerate(primes[li][i - 1]):
                    cols.append(rolling % pr)
            row.append([c + o for c, o in zip(cols, offs[li])])
        out.append(row)
    return out


# ----------------------------------------------------------------------------
# hooks
# ----------------------------------------------------------------------------


def install_hooks(model, M, args):
    """Forward hooks / instance-method wrappers capturing every stage during
    the real forward. Nothing here changes a value the reference computes."""
    shared = M.shared_attn
    qual = {mod: name for name, mod in model.named_modules()}

    def out_hook(name):
        def h(mod, inp, out):
            if isinstance(out, tuple):
                for i, o in enumerate(out):
                    REC.put(f"{name}.out{i}", o if torch.is_tensor(o) else None)
            else:
                REC.put(f"{name}.out", out)
            REC.last[name] = out
        return h

    def in_out_hook(name):
        def h(mod, inp, out):
            REC.put(f"{name}.in", inp[0])
            REC.put(f"{name}.out", out)
        return h

    def push(name):
        return lambda mod, inp: REC.ctx.append(name)

    def pop(mod, inp, out):
        REC.ctx.pop()

    blocks = [(f"layers.{i}", b) for i, b in enumerate(model.layers)] + [(f"mtp.{j}", b) for j, b in enumerate(model.mtp)]
    for name, blk in blocks:
        def bpre(mod, inp, name=name):
            REC.put(f"{name}.in.x", inp[0])
            REC.put(f"{name}.in.pre_mix", inp[2])
            mod._hc_calls = collections.Counter()
        blk.register_forward_pre_hook(bpre)
        blk.register_forward_pre_hook(push(name))
        blk.register_forward_hook(pop)

        def bpost(mod, inp, out, name=name):
            REC.put(f"{name}.out.x", out[0])
            REC.put(f"{name}.out.pre_mix", out[1])
        blk.register_forward_hook(bpost)

        def wrap_mixes(orig, name=name, blk=blk):
            def f(x, hc_fn, hc_scale, hc_base):
                which = "hc_attn" if hc_fn is blk.hc_attn_fn else "hc_ffn"
                REC.ctx.append(f"{name}.{which}")
                pre, post, comb = orig(x, hc_fn, hc_scale, hc_base)
                REC.ctx.pop()
                REC.put(f"{name}.{which}.pre", pre)
                REC.put(f"{name}.{which}.post", post)
                REC.put(f"{name}.{which}.comb", comb)
                return pre, post, comb
            return f

        def wrap_pre(orig, name=name, blk=blk):
            def f(x, pre_mix):
                n = blk._hc_calls["pre"]
                blk._hc_calls["pre"] += 1
                y = orig(x, pre_mix)
                REC.put(f"{name}." + ("hc_pre_attn", "hc_pre_ffn", "final_hc_pre")[min(n, 2)], y)
                return y
            return f

        def wrap_post(orig, name=name, blk=blk):
            def f(x, residual, post, comb):
                n = blk._hc_calls["post"]
                blk._hc_calls["post"] += 1
                y = orig(x, residual, post, comb)
                REC.put(f"{name}." + ("hc_post_attn", "hc_post_ffn")[min(n, 1)], y)
                return y
            return f

        blk.hc_mixes = wrap_mixes(blk.hc_mixes)
        blk.hc_pre = wrap_pre(blk.hc_pre)
        blk.hc_post = wrap_post(blk.hc_post)
        blk._hc_calls = collections.Counter()

        for sub in ("attn_norm", "ffn_norm"):
            getattr(blk, sub).register_forward_hook(out_hook(f"{name}.{sub}"))
        at = blk.attn
        at.register_forward_pre_hook(push(f"{name}.attn"))
        at.register_forward_hook(pop)
        at.register_forward_hook(out_hook(f"{name}.attn"))
        for sub in ("wq_a", "q_norm", "wq_b", "wkv", "kv_norm"):
            getattr(at, sub).register_forward_hook(out_hook(f"{name}.attn.{sub}"))
        at.wo_b.register_forward_hook(in_out_hook(f"{name}.attn.wo_b"))
        if not isinstance(at, M.DSparkAttention):
            def wrap_win(orig, name=name):
                def f(x, freqs_cis, start_pos):
                    kv, idx = orig(x, freqs_cis, start_pos)
                    REC.put(f"{name}.attn.window_kv", kv)
                    REC.put(f"{name}.attn.window_idx", idx)
                    return kv, idx
                return f

            def wrap_ckv(orig, name=name):
                def f(x, qr, start_pos, offset):
                    ckv, idx = orig(x, qr, start_pos, offset)
                    REC.put(f"{name}.attn.compress_kv", ckv)
                    REC.put(f"{name}.attn.compress_idx", idx)
                    return ckv, idx
                return f

            at._window_kv = wrap_win(at._window_kv)
            at._compress_kv = wrap_ckv(at._compress_kv)
        if at.compressor is not None:
            at.compressor.register_forward_hook(out_hook(f"{name}.attn.compressor"))
        if at.indexer is not None:
            ix = at.indexer
            for sub in ("wq_b", "weights_proj", "wk", "k_norm"):
                if hasattr(ix, sub):
                    getattr(ix, sub).register_forward_hook(out_hook(f"{name}.attn.indexer.{sub}"))
            ix.forward = wrap_indexer(ix, ix.forward, f"{name}.attn.indexer", shared, M)

        ffn = blk.ffn
        ffn.register_forward_hook(in_out_hook(f"{name}.ffn"))
        ffn.gate.register_forward_hook(gate_hook(f"{name}.ffn.gate", args))
        for e, ex in enumerate(ffn.experts):
            if ex is not None:
                ex.register_forward_hook(expert_hook(f"{name}.ffn", e))
                for wn in ("w1", "w3"):
                    getattr(ex, wn).register_forward_hook(clamp_stat_hook(wn, args.swiglu_limit))
        ffn.shared_experts.register_forward_hook(in_out_hook(f"{name}.ffn.shared_experts"))
        for wn in ("w1", "w3"):
            getattr(ffn.shared_experts, wn).register_forward_hook(out_hook(f"{name}.ffn.shared_experts.{wn}"))
            getattr(ffn.shared_experts, wn).register_forward_hook(clamp_stat_hook(wn, args.swiglu_limit))

        if blk.engram is not None:
            eg = blk.engram
            eg.embed.register_forward_hook(out_hook(f"{name}.engram.embed"))
            eg.wkv.register_forward_hook(out_hook(f"{name}.engram.wkv"))
            eg.register_forward_hook(engram_hook(f"{name}.engram", args))
            eg.register_forward_pre_hook(push(f"{name}.engram"))
            eg.register_forward_hook(pop)

    model.embed.register_forward_hook(out_hook("embed"))
    model.engram_hash.register_forward_hook(out_hook("engram_hash"))
    model.norm.register_forward_hook(out_hook("norm"))
    model.head.register_forward_hook(in_out_hook("head"))
    if model.mtp:  # none in the real-weight dump's truncated stack
        m0, m2 = model.mtp[0], model.mtp[-1]
        m0.main_proj.register_forward_hook(in_out_hook(f"mtp.0.main_proj"))
        m0.main_norm.register_forward_hook(out_hook(f"mtp.0.main_norm"))
        m2.norm.register_forward_hook(out_hook(f"mtp.{len(model.mtp) - 1}.norm"))
        m2.markov_head.register_forward_hook(out_hook(f"mtp.{len(model.mtp) - 1}.markov_head"))
        m2.confidence_head.register_forward_hook(out_hook(f"mtp.{len(model.mtp) - 1}.confidence_head"))
    if model.vision is not None:
        model.vision.register_forward_hook(lambda mod, inp, out: REC.put("vision.in.patches", inp[0]))
        model.vision.patch_embed.register_forward_hook(out_hook("vision.patch_embed"))
        for k, vb in enumerate(model.vision.blocks):
            vb.register_forward_hook(out_hook(f"vision.blocks.{k}"))
        model.vision.norm.register_forward_hook(out_hook("vision.norm"))
        model.aligner.register_forward_hook(out_hook("aligner"))
    # the candidate source's own pre-selection logits and its block mask
    orig_sel = M.select_candidate_blocks

    def sel(logits, compress_lens, topk_blocks, block_size):
        out = orig_sel(logits, compress_lens, topk_blocks, block_size)
        REC.put_ctx("candidate_logits", logits)
        REC.put_ctx("candidates", out)
        REC.last["candidate_logits"] = logits.clone()
        return out

    M.select_candidate_blocks = sel
    del qual


def wrap_indexer(ix, orig, name, shared, M):
    """Run the reference indexer, then recompute its scores from the captured
    fp4 q, the shared index keys and weights_proj, and require the reference's
    own top-k indices (and, at the candidate source, its own logits)."""

    def f(x, qr, latent, start_pos, offset):
        cand_in = shared.candidates.clone() if (ix.uses_candidates and shared.candidates is not None) else None
        REC.last.pop("candidate_logits", None)
        REC.ctx.append(name)
        n0 = len(REC.store)
        idxs = orig(x, qr, latent, start_pos, offset)
        REC.ctx.pop()
        if not REC.on:
            return idxs
        new = list(REC.store)[n0:]
        q_key = [k for k in new if k.endswith(f"{name}.fq4_q.out") or k.endswith(f"{name}.fq4_q.in")]
        q = REC.store[[k for k in q_key if ".out" in k][-1]] if KernelState.quant else REC.store[q_key[-1]]
        bsz, seqlen, _ = x.shape
        ratio, end_pos = ix.compress_ratio, start_pos + seqlen
        index_k = shared.index_k[:bsz, : end_pos // ratio].float()
        w = REC.last[f"{name}.weights_proj"].float() * (ix.softmax_scale * ix.n_heads**-0.5)
        score = (torch.einsum("bshd,btd->bsht", q, index_k).relu() * w.unsqueeze(-1)).sum(2)
        if start_pos == 0:
            lens = (torch.arange(1, seqlen + 1) // ratio).unsqueeze(-1)
            score = score.masked_fill(torch.arange(seqlen // ratio) >= lens, -math.inf)
        else:
            lens = end_pos // ratio
        if ix.is_candidate_source:
            ref_logits = REC.last["candidate_logits"]
            cos, mx = cos_max(score, ref_logits)
            check(f"{REC.phase}/{name}.score_vs_candidate_logits", mx <= 1e-5 * float(ref_logits[torch.isfinite(ref_logits)].abs().max()), max_abs=mx, cos=cos)
        if cand_in is not None:
            score = score.masked_fill(~cand_in, -math.inf)
            REC.put(f"{name}.candidates_in", cand_in)
        topk = min(ix.index_topk, end_pos // ratio)
        mine = score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
        mine = torch.where(mine < lens, mine + offset, -1).int()
        check(f"{REC.phase}/{name}.topk_recomputed", torch.equal(mine, idxs))
        n_vis_masked = int(((score == -math.inf) & (torch.arange(score.size(-1)) < (lens if torch.is_tensor(lens) else torch.tensor(lens)))).sum()) if cand_in is not None else 0
        STATS[f"{name}.candidate_masked_visible"] += n_vis_masked
        REC.put(f"{name}.score", score)
        REC.put(f"{name}.index_k", index_k)
        REC.put(f"{name}.weights", w)
        REC.put(f"{name}.topk_idx", idxs)
        return idxs

    return f


def gate_hook(name, args):
    def h(mod, inp, out):
        x, image_mask = inp[0], inp[1] if len(inp) > 1 else None
        weights, indices = out
        scores = F.softplus(F.linear(x.float(), mod.weight.float())).sqrt()
        bias = mod.bias if (image_mask is None or mod.bias_vl is None) else torch.where(image_mask.unsqueeze(-1), mod.bias_vl, mod.bias)
        idx = (scores + bias).topk(mod.topk, dim=-1)[1]
        w = scores.gather(1, idx)
        w = w / (w.sum(-1, keepdim=True) + 1e-20) * mod.route_scale
        if REC.on:
            check(f"{REC.phase}/{name}.indices_recomputed", torch.equal(idx, indices))
            check(f"{REC.phase}/{name}.weights_recomputed", torch.allclose(w, weights, rtol=1e-6, atol=0), max_abs=(w - weights).abs().max())
        REC.put(f"{name}.in", x)
        REC.put(f"{name}.scores", scores)
        REC.put(f"{name}.biased_scores", scores + bias)
        REC.put(f"{name}.weights", weights)
        REC.put(f"{name}.indices", indices)
        if image_mask is not None:
            REC.put(f"{name}.image_mask", image_mask)
        REC.last[name] = indices
    return h


def expert_hook(ffn_name, e):
    def h(mod, inp, out):
        indices = REC.last[f"{ffn_name}.gate"]
        tok, slot = torch.where(indices == e)
        REC.put(f"{ffn_name}.experts.{e}.tokens", tok)
        REC.put(f"{ffn_name}.experts.{e}.slot", slot)
        REC.put(f"{ffn_name}.experts.{e}.in", inp[0])
        REC.put(f"{ffn_name}.experts.{e}.weight", inp[1])
        REC.put(f"{ffn_name}.experts.{e}.out", out)
    return h


def clamp_stat_hook(which, limit):
    def h(mod, inp, out):
        if not REC.on:
            return
        o = out.float()
        STATS[f"swiglu.{which}.elements"] += o.numel()
        STATS[f"swiglu.{which}.clamped"] += int((o > limit).sum()) + (int((o < -limit).sum()) if which == "w3" else 0)
    return h


def engram_hook(name, args):
    def h(mod, inp, out):
        x, hash_ids, mask = inp[0], inp[1], inp[2] if len(inp) > 2 else None
        kv = REC.last[f"{name}.wkv"]
        key, value = kv.split([mod.hc_mult * mod.dim, mod.dim], dim=-1)
        key = key.float().unflatten(-1, (mod.hc_mult, mod.dim))
        hx = x.float()
        dot = (hx * (mod.q_weight.float() * mod.k_weight.float()) * key).sum(-1)
        dot = dot * torch.rsqrt(hx.square().mean(-1) + mod.eps) * torch.rsqrt(key.square().mean(-1) + mod.eps) / math.sqrt(mod.dim)
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        if mask is not None:
            gate = gate * mask.unsqueeze(-1)
        mine = hx + gate.unsqueeze(-1) * value.float().unsqueeze(-2)
        if REC.on:
            cos, mx = cos_max(mine, out)
            check(f"{REC.phase}/{name}.output_recomputed", mx <= 1e-5 * float(out.abs().max()), max_abs=mx)
        REC.put(f"{name}.in.x", x)
        REC.put(f"{name}.hash_ids", hash_ids)
        REC.put(f"{name}.key", key)
        REC.put(f"{name}.value", value)
        REC.put(f"{name}.dot", dot)
        REC.put(f"{name}.gate", gate)
        REC.put(f"{name}.out", out)
    return h


# ----------------------------------------------------------------------------
# scenarios
# ----------------------------------------------------------------------------


def run_text(model, tokens, hash_ref):
    """Prefill PREFILL tokens, then DECODE teacher-forced steps; DSpark after each."""
    ids = torch.tensor([tokens])
    store_logits = []
    REC.phase = "prefill"
    REC.put("tokens", ids[:, :PREFILL])
    out_ids, logits, main_hidden = model.forward(ids[:, :PREFILL], 0)
    REC.put("output_ids", out_ids)
    REC.put("logits", logits)
    REC.put("main_hidden", main_hidden)
    store_logits.append(logits)
    REC.phase = "spec.prefill"
    REC.put("input_ids", out_ids)
    assert model.forward_spec(out_ids, main_hidden, 0) is None
    for k in range(DECODE):
        t = PREFILL + k
        REC.phase = f"decode.{k}"
        REC.put("tokens", ids[:, t : t + 1])
        REC.put("start_pos", torch.tensor([t]))
        out_ids, logits, main_hidden = model.forward(ids[:, t : t + 1], t)
        REC.put("output_ids", out_ids)
        REC.put("logits", logits)
        REC.put("main_hidden", main_hidden)
        store_logits.append(logits)
        REC.phase = f"spec.{k}"
        REC.put("input_ids", out_ids)
        REC.put("start_pos", torch.tensor([t]))
        d_ids, d_logits, conf = model.forward_spec(out_ids, main_hidden, t)
        REC.put("draft_output_ids", d_ids)
        REC.put("draft_logits", d_logits)
        REC.put("confidence", conf)
    return store_logits


def run_vl(model, M, IP, enc, tok, args, img_bytes):
    case = {"messages": [{"role": "user", "content": [{"type": "text", "text": VL_PROMPT}, {"type": "image", "data": img_bytes}]}]}
    prompt, records = enc.encode_case(case, "chat")
    tokens, types, images = IP.prepare_vl_inputs(prompt, records, tok, args)
    answer = tok.encode(VL_ANSWER)
    full = tokens + answer[:VL_DECODE]
    for img in images:
        img.patches = img.patches.float()  # pixel values stay the reference's bf16-rounded ones
    s = len(tokens)
    ids = torch.tensor([full])
    tt = torch.tensor([types])
    REC.phase = "vl.prefill"
    REC.put("tokens", ids[:, :s])
    REC.put("token_types", tt)
    REC.put("image.n_vit_hw", torch.tensor([images[0].n_vit_h, images[0].n_vit_w]))
    REC.put("image.start", torch.tensor([images[0].start]))
    out_ids, logits, main_hidden = model.forward(ids[:, :s], 0, images=[images], token_types=tt)
    REC.put("output_ids", out_ids)
    REC.put("logits", logits)
    for k in range(VL_DECODE):
        t = s + k
        REC.phase = f"vl.decode.{k}"
        REC.put("tokens", ids[:, t : t + 1])
        REC.put("start_pos", torch.tensor([t]))
        out_ids, logits, main_hidden = model.forward(ids[:, t : t + 1], t)
        REC.put("output_ids", out_ids)
        REC.put("logits", logits)
    return full, types, prompt


def check_hashes(store, prefix, full_tokens, types, token_map, consts, tiny_args, phases):
    """Independent hash of the whole history vs the reference's engram_hash taps."""
    cids = [token_map[t] for t in full_tokens]
    dead = [ty >= 0 for ty in types] + [False] * (len(full_tokens) - len(types))
    mine = torch.tensor(own_hash(cids, dead, consts["multipliers"], consts["primes"], consts["pad_cid"], tiny_args.engram_max_ngram_size)).float()
    pos = 0
    for ph, n in phases:
        ref = store[f"{ph}/engram_hash.out"][0]
        check(f"{ph}/engram_hash_independent", torch.equal(mine[pos : pos + n], ref))
        pos += n


def make_image(seed):
    from PIL import Image

    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(45, 60, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="PNG")
    return buf.getvalue()


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------


def run_encoding_tests(ref, out):
    """encoding/test_encoding.py (the prompt contract's own tests), in this venv."""
    import subprocess

    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-I", "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        os.path.join(ref, "encoding", "test_encoding.py")],
                       capture_output=True, text=True, cwd=os.path.join(ref, "encoding"), env=env)
    with open(os.path.join(out, "encoding_tests.txt"), "w") as f:
        f.write(r.stdout + r.stderr)
    lines = r.stdout.strip().splitlines()
    return dict(returncode=r.returncode, summary=lines[-1] if lines else r.stderr[-300:])


def save_tensors(path, tensors, manifest_files):
    save_file(tensors, path)
    entries = {}
    for k in sorted(tensors):
        t = tensors[k]
        entries[k] = dict(shape=list(t.shape), sha256=hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest())
    manifest_files[os.path.basename(os.path.dirname(path)) + "/" + os.path.basename(path)] = dict(
        file_sha256=sha256_of(path), n_tensors=len(tensors), tensors=entries)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ref", required=True, help="checkout of the checkpoint repo (holds inference/, encoding/, tokenizer.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", default="quant,fp32", help="comma list of quant (reference fake-quant) / fp32 (activation quant off)")
    ap.add_argument("--constants-out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "deepseek41_engram_constants.json"))
    ap.add_argument("--threads", type=int, default=4)
    cli = ap.parse_args()
    torch.set_num_threads(cli.threads)
    torch.set_default_dtype(torch.float32)
    ref = os.path.abspath(cli.ref)
    out = os.path.abspath(cli.out)
    os.makedirs(out, exist_ok=True)

    sys.dont_write_bytecode = True  # never leave __pycache__ inside the reference checkout
    install_kernel_module()
    sys.path.insert(0, os.path.join(ref, "encoding"))
    sys.path.insert(0, os.path.join(ref, "inference"))
    import convert as C  # noqa: E402
    import encoding as ENC  # noqa: E402
    import engram as EG  # noqa: E402
    import image_processor as IP  # noqa: E402
    import model as M  # noqa: E402

    kernel_selfchecks()
    encoding_tests = run_encoding_tests(ref, out)
    tok_path = os.path.join(ref, "tokenizer.json")
    tok = TokenizerShim(tok_path)

    # the compressed token map is a pure function of the tokenizer: build it once
    # (with the reference's own function) and hand the same list to every caller
    orig_build = EG.build_compressed_token_map
    memo = {}

    def build_once(tokenizer):
        if "v" not in memo:
            memo["v"] = orig_build(tokenizer)
        return memo["v"]

    EG.build_compressed_token_map = build_once
    token_map, n_cvocab = build_once(tok)

    # ---- real config: Engram constants + a hash golden over a real prompt
    real_args_d = json.load(open(os.path.join(ref, "inference", "config.json")))
    real_args = M.ModelArgs(**{**real_args_d, "max_batch_size": 1, "max_seq_len": 64})
    check("engram.compressed_vocab", n_cvocab == real_args.engram_compressed_vocab_size, got=n_cvocab)
    layout = EG.EngramLayout.from_args(real_args)
    mults = EG.compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, n_cvocab)
    primes_mine = own_primes(len(layout.layer_ids), layout.max_ngram_size, layout.n_heads, real_args.engram_vocab_size)
    check("engram.real_primes_independent", [list(map(list, l)) for l in layout.primes] == primes_mine)
    sums = [sum(p for per in l for p in per) for l in layout.primes]
    check("engram.real_num_embeddings", sums == list(real_args.engram_num_embeddings), sums=str(sums))
    bound = (np.iinfo(np.int64).max // n_cvocab) // 2
    check("engram.multipliers_odd_bounded", bool(((mults % 2 == 1) & (mults < 2 * bound + 1)).all()))
    pad_cid = token_map[real_args.engram_pad_id]
    token_map_sha = hashlib.sha256(np.asarray(token_map, dtype="<i4").tobytes()).hexdigest()
    constants = {
        "_about": "DeepSeek V4.1 Flash Engram hashing constants for the released config, computed by "
                  "tools/goldens/deepseek41_dump_reference.py with the reference's own engram.py "
                  "(EngramLayout.from_args, compute_hash_multipliers) and cross-checked independently.",
        "checkpoint": CHECKPOINT,
        "revision": REVISION,
        "upstream_license": "MIT (deepseek-ai/DeepSeek-V4.1-Flash-1017 inference/engram.py)",
        "multiplier_rule": "numpy.random.default_rng(10007 * layer_id).integers(0, bound, size=max_ngram_size, dtype=int64) * 2 + 1",
        "multiplier_bound": int(bound),
        "numpy_version": np.__version__,
        "hash_rule": "P_s = cid[pos-s] * multipliers[s] (pad_compressed_id when pos < s or any of cid[pos-s..pos] is an image token); "
                     "R_1 = P_0 ^ P_1, R_i = R_{i-1} ^ P_i; column (i-1)*n_heads + h = R_i mod primes[i-1][h] + offsets[(i-1)*n_heads + h]",
        "engram_vocab_size": real_args.engram_vocab_size,
        "engram_compressed_vocab_size": n_cvocab,
        "engram_pad_id": real_args.engram_pad_id,
        "pad_compressed_id": int(pad_cid),
        "token_map_sha256_le_i32": token_map_sha,
        "max_ngram_size": layout.max_ngram_size,
        "n_heads": layout.n_heads,
        "head_dim": layout.head_dim,
        "layers": [],
    }
    for li, lid in enumerate(layout.layer_ids):
        flat = [p for per in layout.primes[li] for p in per]
        constants["layers"].append({
            "layer_id": int(lid),
            "multipliers": [int(v) for v in mults[li].tolist()],
            "primes": [list(map(int, per)) for per in layout.primes[li]],
            "offsets": [int(v) for v in np.cumsum([0, *flat[:-1]]).tolist()],
            "num_embeddings": int(sum(flat)),
        })
    with open(cli.constants_out, "w") as f:
        json.dump(constants, f, indent=1)
        f.write("\n")
    os.makedirs(os.path.join(out, "engram_real"), exist_ok=True)
    shutil.copyfile(cli.constants_out, os.path.join(out, "engram_real", "deepseek41_engram_constants.json"))
    # real-config hash ids of a real prompt through NgramHashState itself (prefill + decode,
    # with a fake image span to exercise DEAD), against the independent implementation
    hs = EG.NgramHashState(real_args, layout, tok)
    rp = tok.encode(ENC.encode_messages([{"role": "user", "content": TEXT_PROMPT}], thinking_mode="chat")) + tok.encode(TEXT_ANSWER)
    rmask = [True] * len(rp)
    for i in (5, 6, 7):
        rmask[i] = False
    pre = 14
    got = hs(torch.tensor([rp[:pre]]), 0, torch.tensor([rmask[:pre]]))[0].tolist()
    for t in range(pre, len(rp)):
        got += hs(torch.tensor([rp[t : t + 1]]), t, None)[0].tolist()
    mine = own_hash([token_map[t] for t in rp], [not m for m in rmask],
                    [c["multipliers"] for c in constants["layers"]], [c["primes"] for c in constants["layers"]], pad_cid, layout.max_ngram_size)
    check("engram.real_hash_independent", got == mine)
    with open(os.path.join(out, "engram_real", "hash_golden.json"), "w") as f:
        json.dump({"tokens": rp, "engram_mask": rmask, "prefill": pre, "hash_ids": got,
                   "note": "[pos][engram layer (1, 14)][24 columns]; rows prefill then one decode step each"}, f)
    save_file({"token_map": torch.tensor(token_map, dtype=torch.float32)}, os.path.join(out, "engram_real", "token_map.safetensors"))

    # ---- tiny config
    tiny = dict(TINY)
    tl = EG.EngramLayout.from_args(types.SimpleNamespace(**{**tiny, "engram_num_embeddings": [0, 0]}))
    tiny["engram_num_embeddings"] = [sum(p for per in l for p in per) for l in tl.primes]
    targs = M.ModelArgs(**tiny)
    tmults = EG.compute_hash_multipliers(tl.layer_ids, tl.max_ngram_size, n_cvocab)
    tconsts = {"multipliers": tmults.tolist(), "primes": [list(map(list, l)) for l in tl.primes], "pad_cid": pad_cid}
    check("engram.tiny_primes_independent", tconsts["primes"] == own_primes(2, tiny["engram_max_ngram_size"], tiny["engram_n_heads"], tiny["engram_vocab_size"]))

    gen = torch.Generator().manual_seed(SEED)
    torch.manual_seed(SEED)
    proto = M.Transformer(targs, tok)
    enc, deq, kinds = build_tiny_checkpoint(proto, gen)
    del proto
    real_index = json.load(open(os.path.join(ref, "model.safetensors.index.json")))["weight_map"]
    fam_t, fam_r = families(enc), families(real_index)
    check("naming.families_equal_real_index", fam_t == fam_r,
          only_tiny=str(sorted(fam_t - fam_r)), only_real=str(sorted(fam_r - fam_t)), n_families=len(fam_r))

    tiny_dir = os.path.join(out, "tiny")
    hf_enc, hf_f32, conv = (os.path.join(tiny_dir, d) for d in ("hf-encoded", "hf-fp32", "ref-converted"))
    for d in (hf_enc, hf_f32, conv):
        os.makedirs(d, exist_ok=True)
    real_hf = json.load(open(os.path.join(ref, "config.json")))
    for d, tensors in ((hf_enc, enc), (hf_f32, deq)):
        save_file(tensors, os.path.join(d, "model.safetensors"))
        total = sum(t.numel() * t.element_size() for t in tensors.values())
        json.dump({"metadata": {"total_size": total}, "weight_map": {k: "model.safetensors" for k in sorted(tensors)}},
                  open(os.path.join(d, "model.safetensors.index.json"), "w"), indent=1)
        cfg = hf_config(real_hf, tiny)
        if d == hf_f32:
            cfg.pop("quantization_config", None)
            cfg["dtype"] = "float32"
        json.dump(cfg, open(os.path.join(d, "config.json"), "w"), indent=1)
        json.dump(tiny, open(os.path.join(d, "inference_config.json"), "w"), indent=1)
        for fn in ("tokenizer.json", "tokenizer_config.json"):
            shutil.copyfile(os.path.join(ref, fn), os.path.join(d, fn))
    real_set_threads = torch.set_num_threads
    torch.set_num_threads = lambda n: None  # convert.py asks for 8; the login node caps threads
    try:
        C.main(hf_enc, conv, 1, "fp4", hf_enc)
    finally:
        torch.set_num_threads = real_set_threads
    conv_file = os.path.join(conv, "model0-mp1.safetensors")

    # ---- scenarios per mode
    text_tokens = tok.encode(ENC.encode_messages([{"role": "user", "content": TEXT_PROMPT}], thinking_mode="chat")) + tok.encode(TEXT_ANSWER)
    assert len(text_tokens) >= PREFILL + DECODE, len(text_tokens)
    text_tokens = text_tokens[: PREFILL + DECODE]
    img_bytes = make_image(IMAGE_SEED)
    manifest_files, consistency = {}, {}
    for mode in [m for m in cli.modes.split(",") if m]:
        assert mode in ("quant", "fp32"), mode
        KernelState.quant = mode == "quant"
        torch.manual_seed(SEED)
        model = M.Transformer(targs, tok)
        missing, unexpected = load_model(model, conv_file, strict=True)
        for p in model.parameters():
            if p.dtype == torch.bfloat16:
                p.data = p.data.float()  # exact: activations are fp32 in this dump
        model.eval()
        # loaded parameters == hf-fp32 (bit-exact)
        sd = model.state_dict()
        bad = []
        for name, want in deq.items():
            p = sd[name]
            if p.dtype == torch.float8_e4m3fn and ".engram.embed." in name:
                got = p.float() * e8m0_to_f32(sd[name[:-6] + "scale"]).repeat_interleave(32, -1)
            elif p.dtype == torch.float8_e4m3fn:
                got = unpack_fp8(p, sd[name[:-6] + "scale"])
            elif p.dtype == torch.float4_e2m1fn_x2:
                got = unpack_fp4(p, sd[name[:-6] + "scale"])
            else:
                got = p.float()
            if not torch.equal(got, want):
                bad.append(name)
        check(f"{mode}/loaded_params_equal_hf_fp32", not bad, n_bad=len(bad), first=str(bad[:3]))
        install_hooks(model, M, targs)
        REC.store, REC.on = {}, True
        run_text(model, text_tokens, None)
        phases = [("prefill", PREFILL)] + [(f"decode.{k}", 1) for k in range(DECODE)]
        check_hashes(REC.store, "", text_tokens, [-1] * len(text_tokens), token_map, tconsts, targs, phases)
        text_store = REC.store
        REC.store = {}
        full_vl, vl_types, vl_prompt = run_vl(model, M, IP, ENC, tok, targs, img_bytes)
        s_vl = len(vl_types)
        check_hashes(REC.store, "", full_vl, vl_types, token_map, tconsts, targs,
                     [("vl.prefill", s_vl)] + [(f"vl.decode.{k}", 1) for k in range(VL_DECODE)])
        vl_store = REC.store
        REC.on = False
        n_img = sum(1 for t in vl_types if t >= 0)
        check(f"{mode}/vl.bias_vl_used", bool(vl_store["vl.prefill/layers.0.ffn.gate.image_mask"].sum() == n_img))
        # teacher-forced decode == a fresh prefill of the same tokens (cache path vs prefill path)
        rows = []
        for k in range(DECODE):
            t = PREFILL + k
            _, lg, _ = model.forward(torch.tensor([text_tokens[: t + 1]]), 0)
            cos, mx = cos_max(text_store[f"decode.{k}/logits"], lg)
            rows.append(dict(step=k, cos=cos, max_abs=mx, scale=float(lg.abs().max())))
        consistency[mode] = rows
        worst = min(r["cos"] for r in rows)
        check(f"{mode}/decode_vs_prefill_logits", worst > (0.99999 if mode == "fp32" else 0.999), worst_cos=worst,
              max_abs=max(r["max_abs"] for r in rows))
        mdir = os.path.join(out, mode)
        os.makedirs(mdir, exist_ok=True)
        save_tensors(os.path.join(mdir, "text.safetensors"), text_store, manifest_files)
        save_tensors(os.path.join(mdir, "vl.safetensors"), vl_store, manifest_files)
        STATS[f"{mode}.kernel_calls"] = dict(KernelState.calls)
        KernelState.calls.clear()
        del model

    swi = {k: v for k, v in STATS.items() if k.startswith("swiglu")}
    check("swiglu_clamp_fired", swi.get("swiglu.w1.clamped", 0) > 0 and swi.get("swiglu.w3.clamped", 0) > 0, **{k: v for k, v in swi.items()})
    try:
        import tokenizers
        import PIL
        import sympy
        lib = dict(torch=torch.__version__, numpy=np.__version__, safetensors=__import__("safetensors").__version__,
                   tokenizers=tokenizers.__version__, pillow=PIL.__version__, sympy=sympy.__version__,
                   python=platform.python_version())
    except Exception as e:  # pragma: no cover
        lib = dict(error=str(e))
    ckpt_files = {}
    for d in (hf_enc, hf_f32, conv):
        for fn in sorted(os.listdir(d)):
            ckpt_files[os.path.relpath(os.path.join(d, fn), out)] = sha256_of(os.path.join(d, fn))
    manifest = dict(
        tool="tools/goldens/deepseek41_dump_reference.py",
        reference=dict(checkpoint=CHECKPOINT, revision=REVISION,
                       files={os.path.relpath(p, ref): sha256_of(p) for p in sorted(
                           [os.path.join(ref, "inference", f) for f in ("model.py", "kernel.py", "engram.py", "convert.py", "vision.py", "image_processor.py", "config.json")]
                           + [os.path.join(ref, "encoding", "encoding.py"), tok_path, os.path.join(ref, "config.json")])}),
        kernel_stand_in="pure-torch CPU stand-in for inference/kernel.py (this script); e2m1 casts round to nearest even",
        activation_dtype="float32",
        torch_threads=cli.threads,
        modes={"quant": "reference activation fake-quant applied", "fp32": "activation fake-quant off, same weights"},
        seeds=dict(weights=SEED, image=IMAGE_SEED),
        tiny_config=tiny,
        tiny_tensor_kinds=dict(collections.Counter(kinds.values())),
        scenarios=dict(text=dict(prompt=TEXT_PROMPT, answer=TEXT_ANSWER, tokens=text_tokens, prefill=PREFILL, decode=DECODE, temperature=0.0),
                       vl=dict(prompt=VL_PROMPT, answer=VL_ANSWER, image="numpy default_rng(%d) uint8 45x60x3 PNG" % IMAGE_SEED,
                               tokens=full_vl, token_types=vl_types, prefill=len(vl_types), decode=VL_DECODE)),
        key_layout="<phase>/<module path>.<what>; repeats in one phase get .1, .2 in call order",
        libraries=lib,
        encoding_tests=encoding_tests,
        checks=CHECKS,
        stats={k: v for k, v in STATS.items()},
        decode_vs_prefill=consistency,
        checkpoint_files=ckpt_files,
        files=manifest_files,
        source=source_block(
            checkpoint=f"{CHECKPOINT}@{REVISION} (tiny random config)",
            files=[os.path.join(hf_enc, "model.safetensors")],
            identity=dict(vocab_size=tiny["vocab_size"], dim=tiny["dim"], n_layers=tiny["n_layers"],
                          n_mtp_layers=tiny["n_mtp_layers"], n_heads=tiny["n_heads"], head_dim=tiny["head_dim"],
                          rope_head_dim=tiny["rope_head_dim"], q_lora_rank=tiny["q_lora_rank"],
                          o_lora_rank=tiny["o_lora_rank"], o_groups=tiny["o_groups"],
                          moe_inter_dim=tiny["moe_inter_dim"], n_routed_experts=tiny["n_routed_experts"],
                          index_n_heads=tiny["index_n_heads"], index_head_dim=tiny["index_head_dim"],
                          engram_head_dim=tiny["engram_head_dim"], vision_dim=tiny["vision_dim"]),
        ),
    )
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    n = sum(v["n_tensors"] for v in manifest_files.values())
    print(f"wrote {n} golden tensors, {len(CHECKS)} self-checks passed -> {out}")


if __name__ == "__main__":
    main()
