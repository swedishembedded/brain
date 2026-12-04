<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# unlimited-svg - roadmap

Scope: `baidu/Unlimited-SVG` (image in, editable SVG out) served on the `deepseek2ocr` engine as an image-to-SVG capability.

## Status

Not started. Established from the published files at revision
`b639846504cd82058351bd2db65da17c4a848b6c` (2026-12-04):

- It is DeepSeek-OCR fine-tuned, not a new architecture. `config.json` is
  the DeepSeek-OCR preset (SAM ViT-B + CLIP-L/14 DeepEncoder, linear 2048 to
  1280 projector, 12-layer DeepSeek-V2 MoE decoder with 64 routed experts
  top-6 and 2 shared, plain MHA, vocabulary 129280, 32768 positions), and
  `model.safetensors.index.json` lists the same 2710 tensors under the names
  `crates/deepseek2ocr/src/hf.rs` already renames. One bf16 shard, 6.67 GB.
- What differs is the request, per the upstream recipe: the image is
  EXIF-transposed, alpha composited onto white and padded to a 2048x2048
  global view (grey 127, bicubic), no tiles; the prompt is `<image> SVG:`;
  greedy decoding up to 30000 new tokens with no repetition penalty; the
  answer is the first `<svg>...</svg>` and must parse as XML.
- Code and weights are declared MIT (`LICENSE`, the model card). The base
  weights are DeepSeek-OCR's, whose own model licence is not yet diffed
  (`docs/compliance/third-party-models.md`).

## Not started (outside this release)

- Weights provenance: diff DeepSeek-OCR's model licence and confirm it allows
  a derivative released under MIT; add the row to
  `docs/compliance/third-party-models.md` with the pinned revision and the
  shard's SHA-256.
- Reference goldens on a GPU machine: run the pinned upstream recipe in an
  isolated environment (its Python is remote code) on a fixed image set and
  dump the 2048 view's encoder output, the first decode logits and the
  greedy SVG; the hosted demo is not a reference.
- A 2048 global view in `deepseek2ocr`: SAM's absolute positions resampled
  64x64 to 128x128 (`sam1::resample`, as the 640 tiles already are), CLIP's
  to the matching grid, and the view's 32x32 query layout with its newline
  column; parity against the goldens.
- The served model: a catalog row for `baidu/Unlimited-SVG` on the
  `deepseek2ocr` provider, a `vectorize` action (image in, `image/svg+xml`
  out) whose output is the extracted `<svg>` checked as well-formed XML, and
  a refusal naming the cause when decoding ends without a closing `</svg>`.
- Long decodes: 30000 tokens on one image stays within the KV budget and is
  measured (tokens per second, memory) on a CUDA card.
