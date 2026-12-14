# Model catalog

Every architecture below has one canonical id (see [The CLI](../cli.md))
that names it everywhere: the CLI (`brain <id> <verb>` / `brain <verb> <id>`),
`brain caps`, and its own page here. A checked box means the capability is
reachable through a real, documented command - nothing here is aspirational.
**⤓** means brain fetches and converts the weights itself on first use;
everything else needs a local checkpoint in the model store (`--models-dir`) or
named with `--pin ARCH.ROLE=PATH` (see
[Getting the weights](../../guides/inference/models-and-weights.md)).

## Text

| Architecture | Solves | Infer | Train | LoRA |
|---|---|:---:|:---:|:---:|
| [`qwen3`](qwen3.md) ⤓ | instruct/chat LLM, tool calls, paged-KV serving | [x] | [x] | [x] |
| [`ouro`](ouro.md) | looped decoder: one shared stack run four times per token | [x] | [ ] | [ ] |
| [`huginn`](huginn.md) | recurrent-depth decoder: prelude, shared core re-applied, coda | [x] | [ ] | [ ] |
| [`inkling2`](inkling2.md) | looped MoE decoder with depth-attention residuals, sliding and full attention, typed-message reasoning and tool calls | [x] | [ ] | [ ] |
| [`qwen35moe`](qwen35moe.md) | hybrid GDN/GQA sparse-MoE decoder | [x] | [ ] | [x] |
| [`qwen4exp`](qwen4exp.md) | Qwen4-35B-A3B: hybrid GDN/QSA sparse-MoE decoder with gated residual streams and N-gram embeddings | [x] | [ ] | [ ] |
| [`qwen35`](qwen35.md) | dense hybrid GDN/GQA decoder + MTP + vision splice | [x] | [x] | [x] |
| [`edgerock`](edgerock.md) | windowed hybrid GDN/GQA decoder with a bounded anchor memory | [x] | [x] | [x] |
| [`ricursive`](ricursive.md) ⤓ | Ripple-65B: hybrid sliding/global-NoPE decoder, chat, reasoning, tool calls, sparse attention, staged over several cards | [x] | [ ] | [ ] |
| [`dflash2`](dflash2.md) ⤓ | DFlash2 draft model for speculative decoding: reads the target's hidden states, proposes a block of tokens in one forward | [x] | [ ] | [ ] |
| [`gpt2`](gpt2.md) | dense nanoGPT-parity baseline | [x] | [x] | [ ] |
| [`glmdsa`](glmdsa.md) | MLA + sigmoid noaux_tc MoE decoder | [x] | [x] | [ ] |

## Embeddings

| Architecture | Solves | Infer |
|---|---|:---:|
| [`lfm2`](lfm2.md) ⤓ | text embeddings + fill-mask, 8k context | [x] |
| [`clip`](clip.md) | text/image embeddings | [x] |
| [`scrfd`](scrfd.md) | face detection | [x] |
| [`openseeface`](openseeface.md) | face detection + 66 face landmarks, tracked | [x] |
| [`arcface`](arcface.md) | face identity embedding | [x] |
| [`lpips`](lpips.md) | perceptual image distance (LPIPS, AlexNet) | [x] |
| [`t5encoder`](t5encoder.md) | T5-XXL / umT5-XXL text-conditioning embeddings | [x] |

## Vision-language

| Architecture | Solves | Infer |
|---|---|:---:|
| [`fastvlm`](fastvlm.md) ⤓ | image captioning | [x] |
| [`llava`](llava.md) | image captioning (also [SUPIR](supir.md)'s optional auto-caption input) | [x] (untested against real weights - see the model's own page) |
| [`qwen3vl`](qwen3vl.md) ⤓ | image + text → text | [x] |
| [`deepseek2ocr`](deepseek2ocr.md) ⤓ | document image → text/markdown (OCR, tables, grounding) | [x] |
| [`deepseekocr2`](deepseekocr2.md) | document image → text/markdown, global view only (no auto-fetch - no vendor GGUF exists yet) | [x] |
| [`qwen3omnimoe`](qwen3omnimoe/readme.md) | text/audio/image/video → text, plus spoken output | [x] |
| [`moondream3`](moondream3.md) | image + instruction → text (captioning) | [x] |
| [`minicpmv`](minicpmv.md) ⤓ | images + text → text, tool calls | [x] |
| [`florence2`](florence2.md) | visual grounding: a phrase + an image → a bounding box | [x] |

## Speech

| Architecture | Solves | Infer | LoRA |
|---|---|:---:|:---:|
| [`nemotronasr`](nemotronasr.md) ⤓ | streaming speech-to-text | [x] | [ ] |
| [`qwen3asr`](qwen3asr.md) ⤓ | offline speech-to-text | [x] | [ ] |
| [`qwen3tts`](qwen3tts.md) ⤓ | voice cloning / speech synthesis | [x] | [x] |
| [`cosyvoice`](cosyvoice.md) | zero-shot voice cloning TTS (LM + flow-matching mel decoder + HiFT vocoder) | [x] (both generations; CosyVoice 3 has no real-weight end-to-end run recorded) | [x] (LM only) |

## Music generation

| Architecture | Solves | Infer | LoRA |
|---|---|:---:|:---:|
| [`minimaxmusic3`](minimaxmusic3.md) | lyrics+caption -> full song (Qwen3-8B AR + flow-matching DiT + DAC vocoder) | [x] (no end-to-end run on real weights recorded yet - the five components together exceed the host memory it has been run on) | library only |

## Image generation and editing

| Architecture | Solves | Infer | LoRA |
|---|---|:---:|:---:|
| [`s3dit`](s3dit.md) ⤓ | text-to-image | [x] | [x] |
| [`flux2`](flux2.md) | text-to-image + reference-image editing | [x] | [x] |
| [`sdxlunet`](sdxlunet.md) | text-to-image (SDXL UNet backbone) | [x] | |
| [`flux1`](flux1.md) | text-to-image + Kontext image editing | [x] | |
| [`controlnet`](controlnet.md) | text-to-image conditioned on a control image (SDXL ControlNet) | [x] | |
| [`pulid`](pulid.md) | identity-conditioned image generation (FLUX.1) | [x] | |
| [`codeformer`](codeformer.md) | blind face restoration | [x] | |
| [`supir`](supir.md) | photo-realistic blind image restoration (SDXL + GLVControl + ZeroSFT/ZeroCrossAttn) | [x] (untested end to end on real weights - device memory, see the model's own page) | [x] |
| [`rrdbnet`](rrdbnet.md) ⤓ | 4x super-resolution | [x] | |
| [`vqgan`](vqgan.md) | image ↔ codebook encode/decode | [x] | |
| [`imgpipe`](imgpipe.md) | composed segment → restore → upscale, one call | [x] | |

## Video generation

| Architecture | Solves | Infer | LoRA |
|---|---|:---:|:---:|
| [`wan`](wan.md) ⤓ | text-to-video (image-to-video not implemented) | [x] | library only |
| [`ltxv`](ltxv.md) | text-to-video+audio (two-stream A/V DiT); with the real 22B checkpoint in the model store it generates video, sound, or both from text, stills, a soundtrack or a clip; without it, only a random-weight smoke test (see the page) | [ ] | [ ] |
| [`minimaxh3`](minimaxh3.md) | text/first-last-frame/reference -> synchronized video+audio (one packed DiT stack over video, audio and condition rows) | [ ] | [ ] |

## Vision and 3D

| Architecture | Solves | Infer | Train |
|---|---|:---:|:---:|
| [`yolov8`](yolov8/readme.md) ⤓ | anchor-free object detection | [x] | [x] |
| [`yolov5`](yolov5.md) | anchor-based object detection (SDK and library; AGPL-derived weights, converted locally) | [x] | [ ] |
| [`zipdepth`](zipdepth.md) | monocular relative depth | [x] | [x] |
| [`textrec`](textrec.md) | compact CTC text-line recognizers (`crnn`, `mixer`, `lcnet`) trained on your own lines: plates, labels, serial numbers | [x] | [x] |
| [`textspot`](textspot.md) | text spotting: a detector and a `textrec` recognizer as one resident reading pipeline | [x] | |
| [`mirage`](mirage.md) | image -> boxes, masks, text lines and structured scene description; form extraction | [x] | [ ] |
| [`sam2`](sam2.md) ⤓ | promptable segmentation: a mask from a click, on an image or tracked through a video | [x] | |
| [`worldmirror2`](worldmirror2.md) | multi-view photos → 3D scene | [x] | |
| [`splat`](splat.md) | 3D Gaussian Splatting render/fit | [x] | [x] |

## Forecasting

| Architecture | Solves | Infer | Train | LoRA |
|---|---|:---:|:---:|:---:|
| [`chronos2`](chronos2.md) | probabilistic time-series forecasting | [x] | | |
| [`fincast`](fincast.md) | probabilistic time-series forecasting | [x] | | |
| [`kronos`](kronos.md) | OHLCV bar forecasting | [x] | [x] | [x] |
| [`timesfm3`](timesfm3.md) | natively multivariate probabilistic forecasting | [x] | | |

## Time to event

| Architecture | Solves | Infer | Train |
|---|---|:---:|:---:|
| [`horizon`](horizon.md) | per-outcome risk by any horizon from irregular records, competing outcomes, censored follow-up | [x] | [x] |

## Decisions

| Family | Solves | Infer | Train |
|---|---|:---:|:---:|
| [`decision`](decision.md) | calibrated answers to typed questions over options the request supplies: `decide` (MiniLM-family encoder plus a trained head) and Laya (ModernBERT-large), served as a `decide` action, over D-Bus and over `POST /v1/systemone` | [x] | [x] (SDK) |

## World models and control

| Architecture | Solves | Infer | Train |
|---|---|:---:|:---:|
| [`diamond`](diamond.md) | playable, action-conditioned video (Atari-100k) | [x] | [x] |
| [`genieredux`](genieredux.md) | playable, action-conditioned video (CoinRun) | [x] | [ ] |

## A digital animal

Not a checkpoint port, and not servable - a real *Drosophila* connectome run as
a spiking network, driving a body in MuJoCo through the animal's own motor
neurons. What is gated at the end is a behaviour rather than a tensor.

- [the fruit fly](fly.md) - 178,860 neurons, 15,902,235 synapses, closed
  sensorimotor loop; see the page for what is and is not achieved.

## Toy architectures

brain's own tasks, with no upstream reference to import or parity-check
against. They are real - gradient-checked and benchmarked like anything else -
and they exist so a change to the engine can be tested against an architecture
that is fully understood. They are excluded from `brain caps` and
`brain --help`.

| Architecture | Solves | Infer | Train |
|---|---|:---:|:---:|
| [`optionhead`](optionhead.md) | ranks runtime-supplied natural-language options against a situation; a 445k adapter over a frozen sentence encoder | [x] | [x] |
| [`toymoe`](toymoe.md) | sparse Mixture-of-Experts decoder (RMSNorm/RoPE, top-k) | [x] | [x] |
| [`toypid`](toypid.md) | PID event/effect transformer | [x] | [x] |
| [`toyseq2seq`](toyseq2seq.md) | encoder-decoder transformer (bidirectional encoder + cross-attention decoder) | [x] | [x] |

## Not yet servable

These are parity-gated architecture ports with no CLI/HTTP/D-Bus serving
surface yet - real, verified code, but not something you can run as a model
today. Each has its own page with the full status:

- [`instantid`](instantid.md) - identity-conditioned image generation (SDXL)
- [`deepseek41`](deepseek41.md) - DeepSeek V4.1 Flash: configuration and checkpoint checks only, no forward pass yet

## Components

Not independently servable - reached only as part of another architecture's
composed pipeline: [`deepseek2`](deepseek2.md), [`sam1`](sam1.md),
[`mimi`](mimi.md), [`ecapatdnn`](ecapatdnn.md), [`autoencoderkl`](autoencoderkl.md),
[`s3tokenizer`](s3tokenizer.md) (`cosyvoice`'s FSQ speech tokenizer),
[`gemma4`](gemma4.md) (`ltxv`'s text tower),
[`campplus`](campplus.md) (`cosyvoice`'s 192-d speaker encoder).

Notes on the columns:

- **LoRA** columns are omitted for model families where fine-tuning isn't
  offered at all (rather than shown as an empty box everywhere).
- **Quantized-base LoRA** is offered on `qwen3` (bf16 and int8 base),
  `qwen35` (bf16 and NF4 base, "QLoRA", including the 27B on one card) and
  `flux2` (int8 base, CUDA). Everything else fine-tunes an fp32 base, and no
  architecture fine-tunes a quantized or fp8 base in full. INT8/GGUF serving
  paths are inference-only. The per-architecture matrix, with the test that
  backs each cell, is in [training capabilities](../training-capabilities.md);
  its serving-certification table says which serving contracts (import,
  forward parity, serve, cancel, batch, quantized tiers, real weights) each
  served architecture is certified for, and its support level, `production`
  or `preview`.
