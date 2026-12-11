#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements reference-parity gates for hybrid sparse-attention
# mixture-of-experts decoders for its clients. If your team needs expertise in proving
# a model port matches its published reference stage by stage then you can procure
# our services by sending an email to info@swedishembedded.com.

"""Dump Qwen4-35B-A3B (`qwen4exp`) reference goldens on a tiny random configuration.

Drives the Transformers v5.26.0 `qwen4_moe` reference (`Qwen4MoeForCausalLM`, text
tower, eager attention) on CPU in fp32 with forward hooks on its own modules, so the
Rust parity tests replay recorded reference stages instead of re-deriving conventions.
The script refuses to run unless the installed `modeling_qwen4_moe.py` is byte-equal
to the pinned copy under `--ref`.

Tiny configuration (every mechanism of the release, one QSA flavour per run):
hidden 64, 6 layers `linear_attention` x3, `full_attention`, `linear_attention`,
`full_attention` (stored with the release's `full_attention` spelling); attention
4 heads x 32 (2 KV heads, partial rotary 0.25, so 8 rotary dims, mRoPE sections
[2, 1, 1]), doubled gated `q_proj`; GDN 2 key heads x 16, 4 value heads x 24, conv
kernel 4, sigmoid output gate (as released); 8 experts top-2 (renormalised) + one
gated shared expert, width 32; four residual streams, low rank 12; PLE on
`ple_layer_ids [2]` (tensors on layer index 1), 2- and 3-grams x 4 heads x 8 dims,
n-gram vocabulary base 97, padded to a multiple of 64 and stored as 4 shards; QSA
indexer 4 heads x 16. Vocabulary 512, EOS 500, `seed` left at its default (the
release config omits it too). Two QSA settings over the same weights:

  r2   compress ratio 2, budget 8 tokens (4 groups)
  r4   compress ratio 4 (the release's), budget 12 tokens (3 groups)

Both run a 66-token prefill through the reference cache, then two cached decode
steps (an EOS, then a token completing a repeated n-gram). 66 tokens is past the
64-row GDN chunk, so the chunk hand-off is in the golden; selection drops groups
from the 10th (r2) and 16th (r4) token on.

Written under `--out` (default `testdata/golden/qwen4exp/tiny/`):

  checkpoint/config.json, checkpoint/model.safetensors        r2
  checkpoint-r4/config.json, checkpoint-r4/model.safetensors  r4 (same weights)
      the tiny model in the release's layout: `Qwen4MoeForConditionalGeneration`
      config with a `text_config` (no vision tower, no MTP block: the reference
      has no MTP), `model.language_model.*` names, fused `experts.gate_up_proj`
      [E, 2I, H] (gate rows first), the PLE table as
      `ple.ple_embedding.ngram_embedding.shard_{k}.weight` row slices, its three
      I64 buffers stored as I64 like the release; every float tensor F32.
  qwen4exp_tiny_r2.safetensors, qwen4exp_tiny_r4.safetensors   the taps
  manifest.json   shapes and sha256 of every file and tensor, run parameters,
                  library versions, pinned revisions, self-check numbers, the
                  derived PLE constants, the `source` block

Tap keys are `<phase>/<module path>.<what>`; phases `prefill`, `decode.0`,
`decode.1` (one token each, through the cache), cache snapshots
`state.<phase>/layers.<i>.<what>` taken after each cached phase, and
`full/{tokens,logits}` (no cache, all 68 tokens). Module paths drop the leading
`model.`. Every tensor is f32 in the shape the reference produced (batch 1);
integers (token ids, hashed ids, expert and token indices, cached n-gram context)
are cast exactly (asserted below 2^24); -1 marks an unused selection slot. Per
phase:

  tokens                                       ids fed in this phase
  embed_tokens.out                             [1, S, H]
  layers.<i>.in                                streams entering the layer [1, S, 4H]
  layers.<i>.ple.*  (i = 1)                    hashed_ids [1, S, 8] (head offsets
      added), rows [1, S, 8, 8] (gathered table rows), embedding.out [1, S, 64],
      key_proj.out, value_proj.out, norm_key.out, norm_query.out, gate [1, S, 4, 1]
      (the signed-root gate before its sigmoid, computed here from the norm taps
      and verified through `out`), norm_conv.out, conv.out (the SiLU dilated
      depthwise branch), out (the contribution added to all four streams)
  layers.<i>.attn_hyper_connection.*           in, hc_norm.out, read (mixed input
      [1, S, H]), inject (2 sigmoid(W n / hc) [1, S, 4]), write (streams after the
      mixer's write); mlp_hyper_connection.* likewise, its write is layers.<i>.out
  layers.<i>.linear_attn.*                     in_proj_{qkv,z,b,a}.out, conv.out
      [1, S, C] (after SiLU), core.out [1, S, Hv, Dv] (delta rule, before the
      gated norm), core.state [1, Hv, Dk, Dv] (final recurrent state), norm.out
      [S * Hv, Dv], out_proj.out, out
  layers.<i>.self_attn.*                       q_proj.out, k_proj.out, v_proj.out,
      q_norm.out, k_norm.out, indexer.index_qk_proj.out, indexer.q_layernorm.out,
      indexer.k_layernorm.out (pooled keys after norm, before RoPE),
      indexer.scores [1, S, G] (before the causal group mask), indexer.indices
      [1, S, budget + ratio - 1], probs [1, heads, S, kv], o_proj.in (gated
      attention output), o_proj.out
  layers.<i>.mlp.*                             gate.logits [S, E], gate.weights
      (renormalised top-k) [S, k], gate.indices, shared_expert.out [S, H],
      shared_expert_gate.out (logit before the sigmoid) [S, 1], experts.out [S, H],
      out [1, S, H]
  layers.<i>.out, hyper_connection_mixer.{in,hc_norm.out,read}, logits [1, S, V]
  state.<phase>/layers.<i>.conv.<k>            cached conv windows [1, C, len] (0
      GDN, 1 PLE conv, 2 PLE n-gram context ids), recurrent [1, Hv, Dk, Dv], keys
      and values [1, kv_heads, T, D] (after k_norm and RoPE), compressed [1, G, 16]
      (pooled indexer keys after norm and RoPE, zero rows past the complete
      groups), tail [1, ratio, 16 + 2 rotary] (raw keys of the open group with their
      cos and sin rows, zero-padded)

Self-checks (fail loudly): the installed reference is the pinned file; PLE
buffers and every hashed id recomputed by an independent implementation; PLE
contribution recomposed from its taps (gate, sigmoid, conv branch evaluated
element-wise in float64); repeated n-grams hash equal unless a segment reset
separates them; gated residual read/inject/write recomposed from the taps; every
MoE block replayed; every indexer selection recomputed from the captured scores
with an unambiguous top-k boundary and every expert top-k with a margin; the
attention probabilities vanish outside the selection; the cached prefill equals the
uncached forward and the two decode steps equal the uncached rows; the written
checkpoint loads through the reference's own loader (shard concatenation, prefix
mapping) to bit-identical logits; its tensor-name families equal the release's.

Reference facts these goldens encode (Transformers v5.26.0 `modeling_qwen4_moe.py`):

PLE hash. `ple_layer_ids` count layers from one; a layer's `ple_layer_index` is its
position in that sorted list. Multipliers, one per n-gram position j in
0..ngram_size: `half = max(1, ((2^63 - 1) // vocab_size) // 2)`, `base = seed +
10007 * ple_layer_index`, `m_j = 2 * (splitmix64((base + G * (j + 1)) mod 2^64) mod
half) + 1` with `G = 0x9E3779B97F4A7C15` and splitmix64 adding `G` once more before
its two multiply-xorshift rounds (constants 0xBF58476D1CE4E5B9, 0x94D049BB133111EB,
shifts 30, 27, 31). Every multiplier is odd and below 2^63 / vocab_size, so `t *
m_j` never overflows int64 for t < vocab_size. Head h (of (ngram_size - 1) *
heads_per_ngram) has vocabulary size equal to the (g + 1)-th prime at or above
`ngram_vocab_size_base`, `g = ple_layer_index * heads + h`, so two PLE layers draw
disjoint primes; offsets are their running sum and the table is padded up to a
multiple of `make_ngram_vocab_size_divisible_by`. For n-gram order n (2..ngram_size,
heads_per_ngram heads each), `x = t[0] * m_0 XOR t[-1] * m_1 ... XOR t[-(n-1)] *
m_{n-1}` and `id = x mod p_h + offset_h`; every order includes the current token. A
shifted token is replaced by EOS when it lies before the sequence or before the
current segment, a segment starting right after an EOS; the EOS itself still sees
its predecessors. The first prefill is preceded by `ngram_size - 1` EOS ids; the
cache carries the last `ngram_size - 1` ids. With an attention mask containing
zeros, masked ids become EOS before hashing. A list `eos_token_id` uses its first
entry.

Surprising behaviour:
- QSA has no forced local window. A query at position p sees the complete groups
  the indexer selected (groups below (p + 1) // ratio) plus the at most ratio - 1
  tokens of its own open group. When p + 1 is a multiple of ratio and more groups
  are complete than the budget holds, the query's own token is visible only if its
  group is selected (`self_excluded` in the manifest counts these rows over the
  cached phases).
- Indexer scores are `sum_h relu(q_h . k_g) / sqrt(d)` with no per-head weights,
  so groups score exactly 0 when every head is negative; `torch.topk` order among
  ties is unspecified. The returned indices are in descending-score order, -1
  padded to the budget, followed by the open-group tail.
- Pooled indexer keys are the mean of the raw projected keys, then `k_layernorm`,
  then RoPE at the group's first token position; queries are normed then roped at
  their own position. RoPE uses the attention's rotary tables on the first
  rotary_dim channels of the indexer head (rotate-half layout).
- `q_proj` interleaves per head: each head's 2 * head_dim rows are [query | gate].
- Every RMSNorm scales by `1 + w` and the gated-residual norms normalise each
  stream separately; the GDN gated norm scales by plain `w` and its gate is a
  sigmoid in the release (`output_gate_type`), not the SiLU of Qwen3.5.
- There is no final norm: the last mixer's read goes straight into `lm_head`.
- The gated residual read is a mean over streams of `sigmoid(up(silu(down(n) / hc)))
  * n` with `n` the normed streams; the write adds `out * 2 sigmoid(W n / hc)` to the
  un-normed streams. The embedding enters as four identical streams.
- The PLE gate is a signed square root, `sign(g) * sqrt(max(|g|, 1e-6))` of `g =
  <norm_key_s, norm_query_s> / sqrt(hidden)`, per stream; the value is shared by the
  streams. The conv branch reads `norm_conv(gated)` and is added to the un-normed
  `gated`; kernel 4, dilation `ngram_size` (3), so the conv cache holds 9 steps. The
  reference initialiser zeroes this conv, so a freshly initialised model has no
  conv branch; the goldens draw it non-zero.
- The router is softmax over all experts, then top-k, then renormalisation.

Run by hand in the pinned venv (torch CPU, transformers 5.26.0, safetensors):

    python -I tools/goldens/qwen4exp_dump_reference.py --ref <qwen4exp resources dir> --seed <seed>

`--ref` holds REVISIONS.md, reference/transformers-v5.26.0/modeling_qwen4_moe.py and
hf-qwen4/model.safetensors.index.json. No weights are downloaded. Bit-reproducible
for a fixed `--threads`.
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import safetensors
import torch
import torch.nn.functional as F
import transformers
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden_source import sha256_of, source_block  # noqa: E402
from transformers.models.qwen4_moe import modeling_qwen4_moe as ref  # noqa: E402
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig  # noqa: E402

CHECKPOINT = "Qwen/Qwen4-35B-A3B"
F32_EXACT = 1 << 24
PREFILL = 66
EOS = 500

TEXT = dict(
    model_type="qwen4_moe_text",
    vocab_size=512,
    hidden_size=64,
    num_hidden_layers=6,
    layer_types=["linear_attention"] * 3 + ["full_attention", "linear_attention", "full_attention"],
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    partial_rotary_factor=0.25,
    rope_parameters={
        "rope_type": "default",
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.25,
        "mrope_section": [2, 1, 1],
        "mrope_interleaved": True,
    },
    linear_conv_kernel_dim=4,
    linear_key_head_dim=16,
    linear_value_head_dim=24,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    moe_intermediate_size=32,
    shared_expert_intermediate_size=32,
    num_experts=8,
    num_experts_per_tok=2,
    hc_count=4,
    hc_lowrank=12,
    ple_layer_ids=[2],
    ple_embed_dim=64,
    ple_conv_kernel_size=4,
    ngram_size=3,
    heads_per_ngram=4,
    ngram_vocab_size_base=97,
    make_ngram_vocab_size_divisible_by=64,
    split_ngram_parts=4,
    indexer_n_heads=4,
    indexer_kv_heads=1,
    indexer_head_dim=16,
    output_gate_type="sigmoid",
    hidden_act="silu",
    rms_norm_eps=1e-6,
    max_position_embeddings=256,
    tie_word_embeddings=False,
    attention_bias=False,
    eos_token_id=EOS,
    bos_token_id=EOS,
    pad_token_id=None,
    mtp={"hybrid": True, "layer_types": [], "num_hidden_layers": 0, "rope_theta": 10000.0},
    mtp_num_hidden_layers=0,
    mtp_use_dedicated_embeddings=False,
)

CASES = {
    "r2": dict(indexer_compress_ratio=2, indexer_budget=8),
    "r4": dict(indexer_compress_ratio=4, indexer_budget=12),
}


# ----------------------------------------------------------------------------
# recording
# ----------------------------------------------------------------------------


class Recorder:
    def __init__(self):
        self.phase: str | None = None
        self.taps = {}
        self.current = {}

    def put(self, name, t):
        if self.phase is None:
            return
        key = f"{self.phase}/{name}"
        base, n = key, 1
        while key in self.taps:
            key = f"{base}.{n}"
            n += 1
        self.taps[key] = t.detach().clone()


REC = Recorder()


def install_function_taps():
    """Wrap the module-level functions the reference calls by global name."""
    orig_conv = ref.causal_conv1d_forward
    orig_chunk = ref.torch_chunk_gated_delta_rule
    orig_rec = ref.torch_recurrent_gated_delta_rule
    orig_select = ref.select_compression_indices

    def conv(*a, **k):
        out = orig_conv(*a, **k)
        REC.put(REC.current["gdn"] + ".conv.out", out.transpose(1, 2))
        return out

    def rule(orig):
        def f(*a, **k):
            out, state = orig(*a, **k)
            REC.put(REC.current["gdn"] + ".core.out", out)
            if state is not None:
                REC.put(REC.current["gdn"] + ".core.state", state)
            return out, state

        return f

    def select(scores, attention_mask, budget, group_size, include_tail=True):
        out = orig_select(scores, attention_mask, budget, group_size=group_size, include_tail=include_tail)
        REC.put(REC.current["indexer"] + ".scores", scores)
        REC.put(REC.current["indexer"] + ".indices", out)
        return out

    ref.causal_conv1d_forward = conv
    ref.torch_chunk_gated_delta_rule = rule(orig_chunk)
    ref.torch_recurrent_gated_delta_rule = rule(orig_rec)
    ref.select_compression_indices = select


def install_hooks(model):
    names = {m: n[len("model."):] if n.startswith("model.") else n for n, m in model.named_modules()}

    def out_hook(m, _inp, out):
        REC.put(names[m] + ".out", out)

    def in_hook(suffix):
        def h(m, inp):
            REC.put(names[m] + suffix, inp[0])

        return h

    def gated_residual(m, _inp, out):
        if isinstance(out, tuple):
            REC.put(names[m] + ".read", out[0])
            REC.put(names[m] + ".inject", out[2])
        else:
            REC.put(names[m] + ".read", out)

    def router(m, _inp, out):
        REC.put(names[m] + ".logits", out[0])
        REC.put(names[m] + ".weights", out[1])
        REC.put(names[m] + ".indices", out[2])

    def attn(m, _inp, out):
        REC.put(names[m] + ".probs", out[1])

    def set_current(kind):
        def h(m, _inp):
            REC.current[kind] = names[m]

        return h

    for m, n in names.items():
        leaf = n.rsplit(".", 1)[-1]
        if isinstance(m, ref.Qwen4MoeTextGatedResidual):
            m.register_forward_pre_hook(in_hook(".in"))
            m.register_forward_hook(gated_residual)
            m.hc_norm.register_forward_hook(out_hook)
        elif isinstance(m, ref.Qwen4MoeTextDecoderLayer):
            m.register_forward_pre_hook(in_hook(".in"))
            m.register_forward_hook(out_hook)
            # The streams after the token mixer's write are the MLP mixer's input.
            m.mlp_hyper_connection.register_forward_pre_hook(
                lambda mod, inp, n=n: REC.put(n + ".attn_hyper_connection.write", inp[0])
            )
        elif isinstance(m, ref.Qwen4MoeTextGatedDeltaNet):
            m.register_forward_pre_hook(set_current("gdn"))
            m.register_forward_hook(out_hook)
            for sub in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "norm", "out_proj"):
                getattr(m, sub).register_forward_hook(out_hook)
        elif isinstance(m, ref.Qwen4MoeTextAttention):
            m.register_forward_hook(attn)
            for sub in ("q_proj", "k_proj", "v_proj", "q_norm", "k_norm", "o_proj"):
                getattr(m, sub).register_forward_hook(out_hook)
            m.o_proj.register_forward_pre_hook(in_hook(".in"))
        elif isinstance(m, ref.Qwen4MoeTextQSAIndexer):
            m.register_forward_pre_hook(set_current("indexer"))
            for sub in ("index_qk_proj", "q_layernorm", "k_layernorm"):
                getattr(m, sub).register_forward_hook(out_hook)
        elif isinstance(m, ref.Qwen4MoeTextSparseMoeBlock):
            m.register_forward_hook(out_hook)
            m.gate.register_forward_hook(router)
            for sub in ("shared_expert", "shared_expert_gate", "experts"):
                getattr(m, sub).register_forward_hook(out_hook)
        elif isinstance(m, ref.Qwen4MoeTextPLELayer):
            m.register_forward_hook(out_hook)
            for sub in ("key_proj", "value_proj", "norm_key", "norm_query", "norm_conv"):
                getattr(m, sub).register_forward_hook(out_hook)
            emb = m.ple_embedding
            emb.ngram_embedding.register_forward_pre_hook(lambda mod, inp, n=n: REC.put(n + ".hashed_ids", inp[0]))
            emb.ngram_embedding.register_forward_hook(lambda mod, inp, out, n=n: REC.put(n + ".rows", out))
            emb.register_forward_hook(lambda mod, inp, out, n=n: REC.put(n + ".embedding.out", out))
            orig = m._short_conv

            def short_conv(*a, _orig=orig, _n=n, **k):
                out = _orig(*a, **k)
                REC.put(_n + ".conv.out", out)
                return out

            m._short_conv = short_conv
        elif leaf in ("embed_tokens", "lm_head") and isinstance(m, (torch.nn.Embedding, torch.nn.Linear)):
            m.register_forward_hook(
                (lambda mod, inp, out: REC.put("logits", out)) if leaf == "lm_head" else out_hook
            )


def snapshot_cache(cache, phase):
    for i, layer in enumerate(cache.layers):
        p = f"state.{phase}/layers.{i}"
        if hasattr(layer, "conv_states"):
            for k, t in layer.conv_states.items():
                if t is not None:
                    REC.taps[f"{p}.conv.{k}"] = t.clone()
            if layer.recurrent_states.get(0) is not None:
                REC.taps[f"{p}.recurrent"] = layer.recurrent_states[0].clone()
        else:
            REC.taps[f"{p}.keys"] = layer.keys.clone()
            REC.taps[f"{p}.values"] = layer.values.clone()
            REC.taps[f"{p}.compressed"] = layer.compressed_states["indexer"].clone()
            REC.taps[f"{p}.tail"] = layer.compression_tails["indexer"].clone()


# ----------------------------------------------------------------------------
# model construction
# ----------------------------------------------------------------------------


def text_dict(case):
    d = dict(TEXT)
    d.update(CASES[case])
    return d


def release_config(case):
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "language_model_only": True,
        "tie_word_embeddings": False,
        "transformers_version": transformers.__version__,
        "text_config": text_dict(case),
    }


def load_text_config(ckpt_dir):
    cfg = Qwen4MoeConfig.from_pretrained(ckpt_dir).text_config
    cfg._attn_implementation = "eager"
    return cfg


def draw_weights(model, seed):
    """Every parameter drawn from one generator; nothing keeps a degenerate init.

    The reference zero-inits every `1 + w` norm gain (which would hide a missing
    `+1`), the router, and the PLE conv (which would hide the whole branch)."""
    gen = torch.Generator().manual_seed(seed)

    def normal(shape, std):
        return torch.randn(shape, generator=gen) * std

    with torch.no_grad():
        for name, p in model.named_parameters():
            shape = p.shape
            if name.endswith("linear_attn.norm.weight"):
                v = 1.0 + normal(shape, 0.1)
            elif name.endswith("A_log"):
                v = torch.empty(shape).uniform_(0.1, 2.0, generator=gen).log()
            elif name.endswith("dt_bias"):
                v = normal(shape, 0.5)
            elif p.ndim == 1:  # every other 1-D parameter is a `1 + w` norm gain
                v = normal(shape, 0.1)
            elif name.endswith("conv1d.weight"):
                v = normal(shape, 0.5)
            elif name.endswith("embed_tokens.weight") or name.endswith("ngram_embedding.weight"):
                v = normal(shape, 1.0)
            elif name.endswith("mlp.gate.weight"):
                v = normal(shape, 1.0)
            elif name.endswith("experts.gate_up_proj"):
                v = normal(shape, shape[-1] ** -0.5)
            elif name.endswith("experts.down_proj"):
                v = normal(shape, shape[-1] ** -0.5)
            elif p.ndim == 2:
                v = normal(shape, shape[-1] ** -0.5)
            else:
                raise AssertionError(f"no draw rule for {name} {tuple(shape)}")
            p.copy_(v)


def release_layout(model, cfg):
    """The tiny model's state dict under the release's tensor names."""
    out = {}
    for name, t in model.state_dict().items():
        if name.startswith("model."):
            name = "model.language_model." + name[len("model."):]
        if name.endswith("ngram_embedding.weight"):
            parts = cfg.split_ngram_parts
            assert t.shape[0] % parts == 0
            for k, shard in enumerate(t.chunk(parts, dim=0)):
                out[name.replace("ngram_embedding.weight", f"ngram_embedding.shard_{k}.weight")] = shard.contiguous()
            continue
        out[name] = t.contiguous()
    return out


# ----------------------------------------------------------------------------
# independent re-implementations for the self-checks
# ----------------------------------------------------------------------------

M64 = (1 << 64) - 1


def mix64(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


def ple_constants(vocab, ngram_size, heads, base, divisor, ple_index, seed):
    half = max(1, ((2**63 - 1) // vocab) // 2)
    start = seed + 10007 * ple_index
    mults = [2 * (mix64((start + 0x9E3779B97F4A7C15 * (j + 1)) & M64) % half) + 1 for j in range(ngram_size)]
    primes, p = [], base
    while len(primes) < (ple_index + 1) * heads:
        if p >= 2 and all(p % d for d in range(2, int(p**0.5) + 1)):
            primes.append(p)
        p += 1
    sizes = primes[ple_index * heads:]
    offsets = [sum(sizes[:h]) for h in range(heads)]
    padded = -(-sum(sizes) // divisor) * divisor
    return mults, sizes, offsets, padded


def ple_hash(history, eos, mults, sizes, offsets, ngram_size, heads_per_ngram):
    """Hashed ids of every position of `history` (a list of ints)."""
    rows = []
    for q in range(len(history)):
        seg = 0
        for r in range(q):
            if history[r] == eos:
                seg = r + 1
        shifted = [history[q - s] if q - s >= seg else eos for s in range(ngram_size)]
        row = []
        for n in range(2, ngram_size + 1):
            x = 0
            for j in range(n):
                x ^= shifted[j] * mults[j]
            h0 = (n - 2) * heads_per_ngram
            row += [x % sizes[h0 + h] + offsets[h0 + h] for h in range(heads_per_ngram)]
        rows.append(row)
    return rows


def rms(x, w, group, eps):
    x = x.reshape(*x.shape[:-1], -1, group)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x.flatten(-2) * (1.0 + w)


def max_rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


# ----------------------------------------------------------------------------
# the run
# ----------------------------------------------------------------------------


def make_tokens(seed):
    g = torch.Generator().manual_seed(seed + 2)
    t = torch.randint(0, EOS, (PREFILL + 2,), generator=g)
    t[20:24] = t[5:9]  # a repeated 4-gram inside one segment
    t[10] = EOS
    t[30] = EOS
    t[31] = EOS  # two EOS in a row
    t[44:48] = t[5:9]  # the same 4-gram again, after another segment start
    t[52] = EOS
    t[PREFILL] = EOS  # decode step 0: an EOS through the cached context
    t[PREFILL + 1] = t[PREFILL - 1]  # decode step 1 hashes with a reset context
    return t


def run_case(model, cfg, tokens, phases_meta):
    taps_before = set(REC.taps)
    ids = tokens[None]
    with torch.no_grad():
        REC.phase = "prefill"
        REC.put("tokens", ids[:, :PREFILL])
        out = model(input_ids=ids[:, :PREFILL], use_cache=True)
        cache = out.past_key_values
        snapshot_cache(cache, "prefill")
        decode_logits = []
        for k in range(2):
            REC.phase = f"decode.{k}"
            step = ids[:, PREFILL + k : PREFILL + k + 1]
            REC.put("tokens", step)
            o = model(input_ids=step, cache=cache, use_cache=True)
            decode_logits.append(o.logits[0, -1])
            snapshot_cache(cache, f"decode.{k}")
        REC.phase = "full"
        REC.put("tokens", ids)
        full = model(input_ids=ids, use_cache=False).logits[0]
        REC.phase = None
    taps = {k: v for k, v in REC.taps.items() if k not in taps_before}
    REC.taps = {k: v for k, v in REC.taps.items() if k in taps_before}

    checks = {}
    checks["prefill_cached_vs_uncached"] = max_rel(taps["prefill/logits"][0], full[:PREFILL])
    for k in range(2):
        checks[f"decode{k}_vs_uncached"] = max_rel(decode_logits[k], full[PREFILL + k])
    for name, v in checks.items():
        assert v < 1e-4, f"{name}: rel {v:.3e}"
    phases_meta["consistency"] = checks
    return taps


def check_phase(model, cfg, taps, phase, history, meta):
    """Recompose stages from their taps; returns per-check numbers."""
    eps = cfg.rms_norm_eps
    H, hc = cfg.hidden_size, cfg.hc_count
    t = lambda k: taps[f"{phase}/{k}"]  # noqa: E731
    sd = {k: v.double() for k, v in model.state_dict().items() if v.is_floating_point()}
    worst = {}

    def note(name, v, tol):
        worst[name] = max(worst.get(name, 0.0), v)
        assert v < tol, f"{phase}: {name} rel {v:.3e}"

    # Gated residual read / inject / write.
    for i in range(cfg.num_hidden_layers):
        for mix in ("attn_hyper_connection", "mlp_hyper_connection"):
            p = f"layers.{i}.{mix}"
            x = t(p + ".in").double()
            n = rms(x, sd[f"model.{p}.hc_norm.weight"], H, eps)
            note("hc_norm", max_rel(n, t(p + ".hc_norm.out")), 1e-5)
            down = sd[f"model.{p}.input_mix_weight_down.weight"]
            up = sd[f"model.{p}.input_mix_weight_up.weight"]
            w = torch.sigmoid(F.silu(n @ down.T / hc) @ up.T)
            read = (w.unflatten(-1, (hc, H)) * n.unflatten(-1, (hc, H))).mean(-2)
            note("hc_read", max_rel(read, t(p + ".read")), 1e-5)
            inj = 2 * torch.sigmoid(n @ sd[f"model.{p}.block_inject_weight.weight"].T / hc)
            note("hc_inject", max_rel(inj, t(p + ".inject")), 1e-5)
        def write(mix, block_out):
            inject = t(f"layers.{i}.{mix}.inject").double()[..., None]
            return t(f"layers.{i}.{mix}.in").double() + (block_out.double()[..., None, :] * inject).flatten(-2)

        gdn = cfg.layer_types[i] == "linear_attention"
        mixer_out = t(f"layers.{i}.linear_attn.out" if gdn else f"layers.{i}.self_attn.o_proj.out")
        attn_write = t(f"layers.{i}.attn_hyper_connection.write")
        note("hc_write", max_rel(write("attn_hyper_connection", mixer_out), attn_write), 1e-5)
        note("hc_write", max_rel(write("mlp_hyper_connection", t(f"layers.{i}.mlp.out")), t(f"layers.{i}.out")), 1e-5)

        # MoE replay.
        p = f"layers.{i}.mlp"
        x = t(f"layers.{i}.mlp_hyper_connection.read").double().reshape(-1, H)
        logits = x @ sd[f"model.{p}.gate.weight"].T
        note("router_logits", max_rel(logits, t(p + ".gate.logits")), 1e-5)
        probs = logits.softmax(-1)
        top, idx = probs.topk(cfg.num_experts_per_tok, -1)
        assert torch.equal(idx, t(p + ".gate.indices").long()), f"{phase}: layer {i} expert selection"
        srt = logits.sort(-1, descending=True).values
        gap = float((srt[:, cfg.num_experts_per_tok - 1] - srt[:, cfg.num_experts_per_tok]).min())
        assert gap > 1e-3, f"{phase}: layer {i} expert top-k logit margin {gap:.2e}"
        meta.setdefault("min_expert_margin", 1.0)
        meta["min_expert_margin"] = min(meta["min_expert_margin"], gap)
        top = top / top.sum(-1, keepdim=True)
        note("router_weights", max_rel(top, t(p + ".gate.weights")), 1e-5)
        gu, dn = sd[f"model.{p}.experts.gate_up_proj"], sd[f"model.{p}.experts.down_proj"]
        routed = torch.zeros_like(x)
        for r in range(x.shape[0]):
            for j in range(cfg.num_experts_per_tok):
                e = int(idx[r, j])
                g, u = (gu[e] @ x[r]).chunk(2)
                routed[r] += top[r, j] * (dn[e] @ (F.silu(g) * u))
        note("experts", max_rel(routed, t(p + ".experts.out").reshape(-1, H)), 1e-5)
        se = f"model.{p}.shared_expert"
        hidden = F.silu(sd[se + ".gate_proj.weight"] @ x.T) * (sd[se + ".up_proj.weight"] @ x.T)
        sh = sd[se + ".down_proj.weight"] @ hidden
        sg = x @ sd[f"model.{p}.shared_expert_gate.weight"].T
        moe = routed + torch.sigmoid(sg) * sh.T
        note("moe", max_rel(moe, t(p + ".out").reshape(-1, H)), 1e-5)

    # PLE.
    i = cfg.ple_layer_ids[0] - 1
    p = f"layers.{i}.ple"
    emb = model.model.layers[i].ple.ple_embedding
    mults, sizes, offsets, padded = ple_constants(
        cfg.vocab_size, cfg.ngram_size, emb.ngram_heads, cfg.ngram_vocab_size_base,
        cfg.make_ngram_vocab_size_divisible_by, 0, cfg.seed,
    )
    assert emb.layer_multipliers.tolist() == mults
    assert emb.ngram_heads_vocab_sizes.tolist() == sizes
    assert emb.ngram_heads_offsets.tolist() == offsets
    assert emb.ngram_embedding.weight.shape[0] == padded
    S = t(p + ".hashed_ids").shape[1]
    want = ple_hash(history, cfg.eos_token_id, mults, sizes, offsets, cfg.ngram_size, cfg.heads_per_ngram)[-S:]
    assert t(p + ".hashed_ids")[0].tolist() == want, f"{phase}: PLE hashed ids differ from the independent hash"
    kn = t(p + ".norm_key.out").unflatten(-1, (hc, H)).double()
    qn = t(p + ".norm_query.out").unflatten(-1, (hc, H)).double()
    g = (kn * qn).sum(-1, keepdim=True) / math.sqrt(H)
    g = g.abs().clamp_min(1e-6).sqrt() * g.sign()
    taps[f"{phase}/{p}.gate"] = g.float()
    gated = (torch.sigmoid(g) * t(p + ".value_proj.out").double().unsqueeze(-2)).flatten(-2)
    normed = t(p + ".norm_conv.out").double()
    note("ple_norm_conv", max_rel(rms(gated, sd[f"model.{p}.norm_conv.weight"], H, eps), normed), 1e-5)
    # The conv branch, element-wise over the full normed history (prefill or cached window).
    w = sd[f"model.{p}.conv1d.weight"][:, 0, :]  # [C, K]
    K, dil = w.shape[1], cfg.ngram_size
    if phase.startswith("decode"):
        window = taps[f"state.{prev_phase(phase)}/layers.{i}.conv.1"][0].double().T  # [9, C]
        seq = torch.cat([window, normed[0]], 0)
    else:
        seq = torch.cat([torch.zeros((K - 1) * dil, normed.shape[-1], dtype=torch.float64), normed[0]], 0)
    conv = torch.zeros(S, normed.shape[-1], dtype=torch.float64)
    base = seq.shape[0] - S
    for s in range(S):
        for k in range(K):
            conv[s] += w[:, k] * seq[base + s - (K - 1 - k) * dil]
    conv = F.silu(conv)
    note("ple_conv", max_rel(conv, t(p + ".conv.out")[0]), 1e-5)
    note("ple_out", max_rel(gated + conv[None], t(p + ".out")), 1e-5)
    added = t(f"layers.{i}.attn_hyper_connection.in").double() - t(f"layers.{i}.in").double()
    note("ple_two_ways", max_rel(t(p + ".out").double(), added), 1e-5)

    # QSA selection from the captured scores.
    for i, kind in enumerate(cfg.layer_types):
        if kind == "linear_attention":
            continue
        p = f"layers.{i}.self_attn"
        scores = t(p + ".indexer.scores")[0].double()
        indices = t(p + ".indexer.indices")[0].long()
        ratio, budget = cfg.indexer_compress_ratio, cfg.indexer_budget
        kv = t(p + ".probs").shape[-1]
        q0 = kv - scores.shape[0]
        for r in range(scores.shape[0]):
            count = q0 + r + 1
            complete = count // ratio
            valid = scores[r, :complete]
            k = min(budget // ratio, complete)
            order = valid.sort(descending=True)
            if complete > k:
                gap = float(order.values[k - 1] - order.values[k])
                assert gap > 1e-6, f"{phase}: layer {i} row {r} indexer top-k tie (gap {gap:.2e})"
                meta.setdefault("min_indexer_margin", math.inf)
                meta["min_indexer_margin"] = min(meta["min_indexer_margin"], gap)
            chosen = sorted(int(gi) for gi in order.indices[:k])
            tokens = [gi * ratio + o for gi in chosen for o in range(ratio)]
            tokens += [complete * ratio + o for o in range(ratio - 1) if complete * ratio + o < count]
            got = sorted(int(v) for v in indices[r] if v >= 0)
            assert got == sorted(tokens), f"{phase}: layer {i} row {r} selection {got} != {sorted(tokens)}"
            probs = t(p + ".probs")[0, :, r]
            outside = torch.ones(kv, dtype=torch.bool)
            outside[got] = False
            assert not outside.any() or float(probs[:, outside].abs().max()) == 0.0, (
                f"{phase}: layer {i} row {r} attends outside its selection"
            )
            if phase != "full":
                if count - 1 not in got:
                    meta["self_excluded"] = meta.get("self_excluded", 0) + 1
                if complete > k:
                    meta["selecting_rows"] = meta.get("selecting_rows", 0) + 1
    return worst


def prev_phase(phase):
    k = int(phase.split(".")[1])
    return "prefill" if k == 0 else f"decode.{k - 1}"


def repeated_ngram_check(taps, cfg):
    """Positions 7, 8, then 22, 23 and 46, 47 close the same 2- and 3-grams, each
    occurrence well inside its segment: equal ids. The decode step right after an
    EOS hashes with a reset context, unlike the same token at the end of the prefill."""
    p = f"prefill/layers.{cfg.ple_layer_ids[0] - 1}.ple.hashed_ids"
    ids = taps[p][0]
    for a, b in ((7, 22), (8, 23), (7, 46), (8, 47)):
        assert torch.equal(ids[a], ids[b]), f"repeated n-gram at {a} and {b} hashes differently"
    dec = taps[f"decode.1/layers.{cfg.ple_layer_ids[0] - 1}.ple.hashed_ids"][0, 0]
    assert not torch.equal(dec, ids[PREFILL - 1]), "decode after EOS should hash with a reset context"


def to_f32(name, t):
    if t.dtype in (torch.int64, torch.int32, torch.bool):
        t = t.long()
        assert t.numel() == 0 or int(t.abs().max()) < F32_EXACT, f"{name} is not exact in f32"
        return t.float()
    return t.float().contiguous()


def save(path, tensors, manifest, key):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tensors = {k: v.contiguous() for k, v in tensors.items()}
    save_file(tensors, path)
    entry = {"sha256": sha256_of(path), "bytes": os.path.getsize(path), "tensors": {}}
    for k, v in sorted(tensors.items()):
        entry["tensors"][k] = {
            "shape": list(v.shape),
            "dtype": str(v.dtype).replace("torch.", ""),
            "sha256": hashlib.sha256(v.numpy().tobytes()).hexdigest(),
        }
    manifest.setdefault("files", {})[key] = entry
    print(f"wrote {key}: {len(tensors)} tensors, {entry['bytes'] / 1024:.0f} KiB")


def name_families(names):
    out = set()
    for n in names:
        if n.startswith("mtp.") or n.startswith("model.visual."):
            continue
        out.add(re.sub(r"shard_\d+", "shard_{k}", re.sub(r"layers\.\d+\.", "layers.{i}.", n)))
    return out


def read_revisions(ref_dir):
    pins = {}
    with open(os.path.join(ref_dir, "REVISIONS.md")) as f:
        for line in f:
            m = re.match(r"- (\S.*?): ([0-9a-f]{40}|v[\w.]+)\b", line.strip())
            if m:
                pins[m.group(1).split(" (")[0]] = m.group(2)
    assert pins, "no pinned revisions found in REVISIONS.md"
    return pins


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ref", required=True, help="qwen4exp resources dir (REVISIONS.md, reference/, hf-qwen4/)")
    ap.add_argument("--out", default=os.path.join("testdata", "golden", "qwen4exp", "tiny"))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float32)

    pinned = os.path.join(args.ref, "reference", "transformers-v5.26.0", "modeling_qwen4_moe.py")
    assert sha256_of(pinned) == sha256_of(ref.__file__), "installed modeling_qwen4_moe.py is not the pinned reference"
    install_function_taps()

    tokens = make_tokens(args.seed)
    manifest = {"cases": {}}
    weights = None
    for case in CASES:
        ckpt = os.path.join(args.out, "checkpoint" if case == "r2" else f"checkpoint-{case}")
        os.makedirs(ckpt, exist_ok=True)
        with open(os.path.join(ckpt, "config.json"), "w") as f:
            json.dump(release_config(case), f, indent=2)
        cfg = load_text_config(ckpt)
        assert cfg.layer_types[3] == "indexed_attention", "release `full_attention` spelling not remapped"
        model = ref.Qwen4MoeForCausalLM(cfg).eval()
        draw_weights(model, args.seed + 1)
        state = release_layout(model, cfg)
        if weights is None:
            weights = state
        else:
            assert all(torch.equal(weights[k], state[k]) for k in weights), "cases must share weights"
        save(os.path.join(ckpt, "model.safetensors"), state, manifest, f"{os.path.basename(ckpt)}/model.safetensors")
        install_hooks(model)

        meta = {"config": CASES[case]}
        taps = run_case(model, cfg, tokens, meta)
        hist = [EOS] * (cfg.ngram_size - 1) + tokens.tolist()
        worst = {}
        phases = (("prefill", PREFILL), ("decode.0", PREFILL + 1), ("decode.1", PREFILL + 2), ("full", PREFILL + 2))
        for phase, upto in phases:
            w = check_phase(model, cfg, taps, phase, hist[: cfg.ngram_size - 1 + upto], meta)
            for k, v in w.items():
                worst[k] = max(worst.get(k, 0.0), v)
        repeated_ngram_check(taps, cfg)
        assert meta.get("selecting_rows", 0) > 0, f"{case}: QSA selection never active"
        meta["recompose_max_rel"] = worst

        # The written checkpoint through the reference's own loader.
        again = ref.Qwen4MoeForCausalLM.from_pretrained(ckpt, config=cfg, attn_implementation="eager").eval()
        with torch.no_grad():
            reload = again(input_ids=tokens[None]).logits[0]
        assert torch.equal(reload, taps["full/logits"][0]), f"{case}: reloaded checkpoint logits differ"
        with safetensors.safe_open(os.path.join(ckpt, "model.safetensors"), "pt") as f:
            have = set(f.keys())
        meta["reload"] = "bit-identical"

        # The uncached run served the checks; of it only the logits are kept.
        kept = {k: v for k, v in taps.items() if not k.startswith("full/") or k in ("full/tokens", "full/logits")}
        save(
            os.path.join(args.out, f"qwen4exp_tiny_{case}.safetensors"),
            {k: to_f32(k, v) for k, v in kept.items()},
            manifest,
            f"qwen4exp_tiny_{case}.safetensors",
        )
        manifest["cases"][case] = meta
        print(f"{case}: {meta}")

    with open(os.path.join(args.ref, "hf-qwen4", "model.safetensors.index.json")) as f:
        release_names = json.load(f)["weight_map"].keys()
    want, got = name_families(release_names), name_families(have)
    assert want == got, f"tensor-name families differ: missing {sorted(want - got)}, extra {sorted(got - want)}"

    emb = model.model.layers[cfg.ple_layer_ids[0] - 1].ple.ple_embedding
    manifest["ple"] = {
        "layer_multipliers": emb.layer_multipliers.tolist(),
        "ngram_heads_vocab_sizes": emb.ngram_heads_vocab_sizes.tolist(),
        "ngram_heads_offsets": emb.ngram_heads_offsets.tolist(),
        "padded_rows": emb.ngram_embedding.weight.shape[0],
        # The release config omits `seed`, so its multipliers use the config default, as the tiny one does.
        "release_layer_multipliers": ple_constants(248320, 3, 16, 10_000_000, 512, 0, cfg.seed)[0],
    }
    manifest["run"] = {
        "seed": args.seed,
        "threads": args.threads,
        "tokens": tokens.tolist(),
        "prefill": PREFILL,
        "decode_steps": 2,
        "text_config": TEXT,
        "cases": CASES,
        "attn_implementation": "eager",
    }
    manifest["versions"] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "safetensors": safetensors.__version__,
        "numpy": np.__version__,
    }
    manifest["revisions"] = read_revisions(args.ref)
    manifest["reference_sha256"] = sha256_of(pinned)
    manifest["source"] = source_block(
        checkpoint=f"{CHECKPOINT}@{manifest['revisions'].get('Qwen/Qwen4-35B-A3B', '?')} (tiny random config)",
        files=[os.path.join(args.out, "checkpoint", "model.safetensors")],
        identity={
            "vocab_size": TEXT["vocab_size"],
            "hidden_size": TEXT["hidden_size"],
            "num_hidden_layers": TEXT["num_hidden_layers"],
            "num_attention_heads": TEXT["num_attention_heads"],
            "num_key_value_heads": TEXT["num_key_value_heads"],
            "head_dim": TEXT["head_dim"],
            "linear_key_head_dim": TEXT["linear_key_head_dim"],
            "linear_value_head_dim": TEXT["linear_value_head_dim"],
            "linear_num_key_heads": TEXT["linear_num_key_heads"],
            "linear_num_value_heads": TEXT["linear_num_value_heads"],
            "num_experts": TEXT["num_experts"],
            "num_experts_per_tok": TEXT["num_experts_per_tok"],
            "moe_intermediate_size": TEXT["moe_intermediate_size"],
            "hc_count": TEXT["hc_count"],
            "hc_lowrank": TEXT["hc_lowrank"],
            "ple_embed_dim": TEXT["ple_embed_dim"],
            "heads_per_ngram": TEXT["heads_per_ngram"],
            "ngram_vocab_size_base": TEXT["ngram_vocab_size_base"],
            "indexer_head_dim": TEXT["indexer_head_dim"],
            "indexer_n_heads": TEXT["indexer_n_heads"],
        },
    )
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote manifest.json -> {args.out}")


if __name__ == "__main__":
    main()
