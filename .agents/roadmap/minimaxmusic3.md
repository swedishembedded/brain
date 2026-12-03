<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# minimaxmusic3 - roadmap

Scope: MiniMax Music 3 song generation (`crates/minimaxmusic3`).

## Status

MiniMax Music 3 (`MiniMaxAI/MiniMax-Music3`): lyrics + a structured music
description in, a full song out (up to 5 minutes, 44.1 kHz stereo). No
official inference code exists upstream - only an unmerged `diffusers` PR
(commit `dafe3733fcfdbf3c48915fe77be3aef65b5d6a2d`) implements it; this port
reads that PR (and the checkpoint's own real tensor shapes, read directly
over HTTP range requests) as the reference, without vendoring any of its
files into this tree.

Five chained components, ~11.7B parameters total:

1. **Global LLM** - a real Qwen3-8B (`hidden=4096, layers=36, heads=32,
   kv_heads=8, head_dim=128, vocab=200000` - the checkpoint's own
   `language_model/config.json`, not the smaller published Qwen3-8B preset),
   reused verbatim from `crates/qwen3`. Autoregressive, CFG-guided: one
   semantic RVQ code per 25 Hz frame. The checkpoint ships a SECOND
   language-model directory, `qwen_7B/qwen_7B/`, matching the same gross
   dims but NOT this architecture (`config.json`: `"architectures":
   ["AbabForCausalLM"]`, `"model_type": "mixtral"`, with per-layer
   LayerNorm alpha/beta residual-scaling MiniMax's native training
   checkpoint carries and plain Qwen3 does not) - `language_model/`, not
   `qwen_7B/qwen_7B/`, is the one this port loads through `crates/qwen3`.
2. **RVQ depth decoder** (0.65B) - a 4-layer causal transformer that
   autoregressively predicts the 7 residual codebooks per frame from the
   Global LLM's hidden state, and owns the residual-code embedding table.
3. **Condition encoder** (25M) - softmax-mixes the 8 per-frame hidden states
   (LLM + 7 depth steps), projects, nearest-resamples from the 25 Hz frame
   rate to the Flow-VAE latent timeline.
4. **Flow-matching DiT** (2.4B) - 36-layer LayerNorm transformer (partial
   RoPE: 32-of-64 head dims rotate), denoises Flow-VAE latents in 200-frame
   chunks with a 100-frame hop, splicing consecutive chunks over a
   172-latent overlap.
5. **Vocoder** (54M) - a DAC-style decoder (Snake + weight-normalized
   conv/conv-transpose) folding 128 latent channels into 2 (stereo) at
   44.1 kHz.

## Finish for release

- [ ] A CLI verb for per-component training (LoRA/full fine-tune) - the
  library functions are real and gradchecked (Phases 3-9), but
  `caps::MinimaxMusic3Provider` only exposes `generate`; training stays a
  Rust-API-only surface for this model, matching how the "Not yet
  done"/Support table entries elsewhere in this repo distinguish library-level
  from CLI-reachable capability.

## Needs a GPU run or hardware

- The joint GAN loop on the real vocoder weights and real audio
  (`adversarial::GanTrainer` is gradchecked and overfits on tiny configs; a
  real-weight run needs a faster STFT than the direct DFT and a dataset)
- The real short end-to-end WAV gate itself (`tests/ e2e_short_generation.rs`
  exists and is correct; blocked on THIS machine by the
  int8-promotion/buffer-size limits Phase 10 records)

## Not started (outside this release)

- Charge the SECOND card. Needs `residency::multi` to grow a
  degrade-to-fewer-devices placement and auto-eviction, and `crates/stats`'
  `ModelStat` to grow a `devices: Vec<(Device, u64)>` shape, before
  `MultiDeviceResidentModel` is the right answer here.
- A card-PAIR device pool, so a 4+-card box runs `floor(N/2)` generations
  concurrently. `generate` takes no pair argument today; `ar_branch_devices`
  and `devplan::auto` both read the whole ambient set unconditionally.
- Cross-request AR batching through `model::serve::PagedDecoder` - the seam
  `qwen3::serve::Engine` implements for continuous batching. Assessed,
  deliberately not started: it is a `crates/qwen3` change, not an adapter
  change.
- A warm Global LLM (a capacity-max policy plus a KV-reset seam `qwen3` does
  not expose), which is the last per-call load left.
- Per-stage achieved-vs-roof in `StatsSnapshot` (design in the Phase 17
  handover): `gpu_core::roof` already measures the ceiling and `mm3_bench`
  already computes % of roof per kernel; what is missing is a live counter on
  the serving path, emitted through `Instance:: metrics` into the executor's
  `extra` map, never a hardcoded count.
