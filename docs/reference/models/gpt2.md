# GPT

A dense, decoder-only Transformer built to nanoGPT parity: token embeddings
plus learned positional embeddings, causal multi-head self-attention, and a
GELU-activated MLP, repeated per layer with pre-norm LayerNorm. It's brain's
simplest and most direct reference decoder - reach for it when you want a
straightforward from-scratch train/evaluate/generate loop on your own
character-level or BPE dataset, without the extra machinery (grouped-query
attention, mixture-of-experts, quantization, paged serving) the larger models
carry.

Model id: `brain/gpt2`.

## Support

| Capability | Supported |
|---|---|
| Inference             | [x] |
| Training from scratch | [x] |
| INT8                   | [ ] |
| CLI (`brain <arch> <action>`)       | [x] |
| HTTP API               | [ ] |
| D-Bus                  | [x] |
| Batched serving        | [ ] |

## Getting the weights

`brain/gpt` is a reserved built-in id with no upstream checkpoint - there's
nothing to fetch. Train your own with `brain gpt2 train`; a checkpoint it
writes into the model store (`--save` under `--models-dir`) is served by
`brain serve` under its card id. The actions name a checkpoint with
`--weights PATH`.

## Running it

```bash
brain gpt2 train --data <data_dir> --save gpt.safetensors --steps 2000 --seed $RANDOM
brain gpt2 eval --weights gpt.safetensors --data <data_dir> --seed $RANDOM
brain gpt2 generate --weights gpt.safetensors --prompt "..." --max-new 200 --seed $RANDOM
```

`brain gpt2 <action> --help` lists every parameter; `samples/models/gpt2`
is the same program on its own. Generation uses an incremental KV-cache, so
long completions don't recompute the whole prefix each step.

`train --job-plan FILE --job-rank N --job-secret FILE` makes the run one rank
of a distributed job (the same parameters every distributed trainer takes),
and `--profile-collectives FILE` writes what its collectives cost. The plan's optional `"collectives"` field
chooses where gradients are reduced: `"auto"` (the default) reduces them on
the cards over NCCL when every rank has a CUDA card and NCCL loads, and
otherwise through the job's sealed host transport, each rank saying why once;
`"host"` always uses the host transport; `"device"` fails rather than fall back.

To serve it over HTTP or D-Bus:

```bash
brain gpt2 train --data <data_dir> --save ~/.local/share/brain/models/brain/gpt/gpt.safetensors --seed $RANDOM
brain serve --dbus --openai
```

Once serving, it's reachable over `brain do` and D-Bus - one request decodes
at a time (no concurrent continuous-batching engine, unlike Qwen3).

It is **not** on the OpenAI/Anthropic HTTP routes: those require a
**streaming** `generate` action (`crates/apiserve/src/catalog.rs::api_caps`
derives exposure from action shape, not from a per-model list), and this
baseline's `generate` returns its text in one piece.

## Options

- `--steps`, `--batch`, `--block` (context length), `--lr`, `--layers`,
  `--d-model`, `--heads`, `--warmup`, `--grad-accum`, `--seed`, `--mask`,
  `--align`, `--activations keep|recompute` (what the backward keeps of the
  forward: every layer's activations, or only each layer's input, rebuilt in
  the backward for the same gradients at lower memory) - training.
- `--batches`, `--samples`, `--seed` - eval.
- `--prompt`, `--max-new`, `--temp`, `--top-k`, `--seed` - generation
  (greedy argmax when `--temp <= 0`).
- `--device cpu|gpu|gpuN` (or `BRAIN_DEVICE`) - backend selection, global.

## Nestor attention (library)

`Gpt::enable_nestor(NestorRouting { fine, coarse, keep_coarse, keep_fine })`
replaces each layer's dense causal attention in the training forward and
backward with nested conditional attention (`model::nestor`): every query
keeps its own coarse group of `coarse` blocks of `fine` tokens, the
`keep_coarse` earlier groups whose mean key scores highest and, inside each,
the `keep_fine` best blocks. It runs on the host, so it is offered on the CPU
device only and refused on any other by name, and needs a build that keeps
every layer's activations (no `--activations recompute`, no streamed layers,
no pipeline stage). `Gpt::nestor_cost()` reports the routing and attention
dot products the latest forward and backward executed beside dense causal
attention's count. The cached decode (`generate`) and `logits_all` attend
densely and refuse a Nestor build.

## Hardware and limits

Runs on the cpu and gpu backends. The output head is tied to the token
embedding, as in GPT-2 and nanoGPT, so a checkpoint carries no separate head
tensor and one saved with an untied head is refused on load. GELU uses the tanh
approximation rather than exact erf. There's no HuggingFace import, no INT8
quantization, and no paged-KV concurrent serving engine - those are Qwen3's.
Context length is whatever `--block` you train with; there's no fixed cap
beyond available memory.
