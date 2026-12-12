<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Qwen4-35B-A3B (hybrid GDN/QSA sparse-MoE decoder)

A 40-layer mixture-of-experts decoder with about 3B active parameters per token:
30 Gated DeltaNet layers and 10 Qwen Sparse Attention (QSA) layers (every fourth
layer), 256 routed experts (top-8) plus one gated shared expert on every layer,
and a hidden size of 2048 over the Qwen3.5 vocabulary of 248320 tokens.
Upstream: `Qwen/Qwen4-35B-A3B` (Apache-2.0).

What sets it apart from [`qwen35moe`](qwen35moe.md):

- **Four gated residual streams.** Each sublayer reads the mean of a gated
  projection of the four streams and writes back into them through a learned
  gate; there is no final norm, the last read goes straight into the head.
- **QSA.** Attention over pooled groups of keys chosen by a lightweight indexer,
  plus an always-visible tail. Below about 2K tokens it is dense causal
  attention; selection starts beyond that.
- **N-gram embeddings (PLE).** A hashed 2- and 3-gram table is added to the
  streams at a layer; the table is about 41 GB in the release and is read one row at a
  time, never loaded whole.
- A multi-token-prediction head (one more hybrid block) and a vision tower for
  images and video.

## Support

| Capability | Status |
|---|---|
| Inference, text | [x] host forward and device forward (CPU backend, CUDA, Vulkan) |
| Chat, reasoning effort, tool calls | [x] the release's own chat encoding and reply reader |
| CLI | [x] `brain qwen4exp generate` |
| HTTP API, D-Bus | [x] `brain serve`, a published directory or the official GGUF |
| Batched serving | [x] continuous batching: one forward per decode step over every running sequence, on one card or split over several; a shared prefix cache |
| LoRA fine-tune | [x] `brain/train` (`train`), `brain::ChatFineTune`: on the selected GPU when the run fits it (the base held as the release stores it, its layers streamed one at a time when they do not all fit), else the host trainer over an fp32 base; the QSA, Gated DeltaNet and shared-expert projections. The official GGUF trains as it is stored, on one 24 GB card, named by its store reference |
| Full fine-tune | [x] `brain/train` (`full_train`), `brain::ChatFullFineTune`: fp32 weights and AdamW state, on the selected GPU when they fit, else on the host; exported as a BF16 release, from a BF16 or an FP8 release (the tensors the FP8 release stores otherwise are written decoded to BF16) |
| Training records | [x] chat records are encoded by the release's own chat protocol (the vocabulary may sit in `tokenizer-compat/`): assistant turns are supervised, a `train` flag on another role is refused |
| Direct knowledge editing | [x] `brain edit`, `brain::ModelEditor`, the served `edit` action: each layer's shared expert `down`. The official GGUF is edited on one card as it is stored (its layers streamed one at a time, nothing decoded to f32); the edit is a rank-1 adapter filed in the model store under a card id and served folded into the release as a model of its own |
| Vision (images, video) | CPU, in the library; not in serving |
| MTP speculative decoding | [x] `brain serve --speculative mtp` (opt-in): the release's MTP head drafts on the card of the last layer, the model verifies several tokens per sequence in one batched forward; greedy output is plain decoding's |
| Multi-card serving | [x] `brain serve` and `generate`: the layers split over the fewest cards that hold them |
| NPU | [ ] |

What is verified: the host and device forwards against the release's own
reference on tiny models at both QSA ratios, stage by stage through prefill and
cached decode; the first four layers of the real weights against the official
implementation (logits within about 1e-6 relative); the vision tower on real
weights; the MTP head against a composed oracle on tiny models. On the whole
official Q4_K GGUF (all 40 layers, on one card or split over two): the embedded
tokenizer and the chat encoding give llama.cpp's token ids, and the next-token
distributions follow llama.cpp's on the same file (the same top token and the
same greedy continuation on chat prompts up to 2300 tokens, past the length
where QSA starts selecting); it is served through `brain serve` with thinking,
reasoning efforts, tool calls, batching and prefix reuse; the release's MTP head
drafts with most of its proposals accepted on chat text, and greedy output with
it is plain decoding's, for one request or several at once.

## Formats and quantization

Every tensor is read and held in the format the release stores it in; nothing
is widened to fp32 on disk or on the card.

| Source | What is served |
|---|---|
| Safetensors directory, BF16 | BF16 linears, f32 norms and vectors |
| Safetensors directory, FP8 | FP8 codes with their scale grid |
| Official GGUF text model (`general.architecture = qwen4exp`, any part of a split file) | Q8_0 as int8, Q4_K and Q5_K as K-quants, BF16 and F32 as stored; the tokenizer is embedded |

The GGUF's multi-token-prediction file is read by `brain serve --speculative
mtp` when it sits beside the text file (its tensors held as stored, its copies of
the embedding and head not loaded: the head shares the text model's); a
safetensors directory serves its `mtp.*` tensors. The vision projector is a
separate file and is not read by `brain serve`. A GGUF is served from the file: there is no
`brain import-gguf` row, because a conversion would write an fp32 copy of the
model. Expert banks held as int8 or K-quants need an accelerator; the CPU
backend declines them by name. FP8 expert banks are refused by name on the
device for now.

## Running it

Place the published directory (`config.json`, the safetensors shards and
`tokenizer.json`) or the GGUF in the model store, then:

```bash
brain qwen4exp generate --prompt "Name a prime number." --reasoning_effort off
brain serve --openai 8788                       # the paged engine, every release in the store
```

A GGUF goes in the store as `brain pull` writes it: the text model's parts named
by their quant (`ggml-org/Qwen4-35B-A3B-GGUF/Q4_K_M-00001-of-00003.gguf` and
the other parts), the MTP file beside them under its release name. It is served
under its store reference (`ggml-org/Qwen4-35B-A3B-GGUF`).

`generate` places the model over the cards' free memory on first use and keeps
it for the next request. `--reasoning_effort` is `off`, `low`, `high` (the default) or
`xhigh`, told to the model in the first system turn; tools are passed as for
every chat model. `brain serve` sizes the engine with `--ctx` and `--max-batch`.

Speculative decoding is opt-in:

```bash
brain serve --openai 8788 --speculative mtp --draft-max 3
```

`mtp` drafts with the release's MTP head, `ngram` by prompt lookup; `auto`
decodes plainly for this model. `--draft-max` (default 3, at most 7) bounds the
proposals a sequence verifies in one step; the scheduler shortens or switches
off a sequence's drafting while its proposals are rejected. The model computes
every row of a forward as it computes that row alone, whatever else shares the
step (other sequences' decode rows, verify rows), so a greedy request gets plain
decoding's tokens alone or in a batch, drafted or not. Verified on CUDA on a card
without int8 tensor cores, on the whole release: decode batches of up to 16
rows, four requests verifying three proposals each, twelve concurrent requests.
Sampled requests keep the model's distribution (rejection sampling over whole
logits rows).

## Memory

The device holds each linear at its stored tier, so the footprint is the
release's: a BF16 or FP8 release is several times one card's memory, and the
Q4_K GGUF text model's weights nearly fill a 24 GB card, leaving little for
per-sequence state (a Gated DeltaNet state, QSA keys and values, the PLE
window). The PLE table stays in the file. A model one card holds, with the
state of every sequence and cached prompt `--ctx` and `--max-batch` allow and
one forward call's working memory, goes on the card with the most room;
otherwise its layers are split into contiguous ranges over the fewest cards
that hold them, each layer's sequence state on the card that holds the layer.
A model no selection of the cards holds is not listed, and the server says how
many bytes it needs against what the cards offer. With `--speculative mtp` the
MTP head (0.86B parameters at their stored tiers) and every sequence's head
cache are charged to the card of the last layer. When other processes take
memory on a card, the next load is placed again over what the cards have free.

## Adapters

A LoRA adapter trained over a Qwen4 release (the `train` job, `brain models
list-adapters` lists it) is served as a model of its own under its card id,
`<base>:<owner>:<name>:<tag>`, for example
`ggml-org/Qwen4-35B-A3B-GGUF:local:chat:latest`. `brain serve` finds it in the
model store beside its base, at `<vendor>/<repo>/adapters/<owner>/<name>/<tag>/`,
and a request names it as it names any model; the base's id answers with the
release alone, token for token as without the adapter.

The adapter is folded into the release as the load streams it: each adapted
linear is `W + scale B A`, held at the tier the release stores it at, so a Q4_K
release with an adapter takes the memory the release takes and no weight is
decoded to f32 on the host. The adapted model is a separate instance from the
base (it holds its own copy of the weights on the cards), so the server's memory
plan charges each model its full weights, plus the adapter's factors on the
host, and the scheduler decides which are resident at once. An adapter that
names a linear the release does not hold, or one of another size, is not listed
and the server says why.

## Not yet available

A full fine-tune of the 35B release (its fp32 weights and moments fit neither
a card nor host memory), the base writing its own preserved text for an edit of
the GGUF (give `--preserve` and `--relation-subjects 0`), exporting or merging an adapter into the GGUF
(that would write a converted copy of every weight), several adapters sharing
one copy of the weights in a batch, one LoRA run split over several cards, training or editing from an FP8 release (a trained model is exported
as a BF16 release), vision in serving, native FP8 execution, and an NPU
run. The architecture is recognized by its HF classes
`Qwen4MoeForConditionalGeneration` and `Qwen4MoeForCausalLM`, `model_type`
`qwen4_moe` and the GGUF name `qwen4exp`; Transformers' `qwen4_exp` and dense
`qwen4` types are different models and are not recognized.

Package: `brain-qwen4exp`.
