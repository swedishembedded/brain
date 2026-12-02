<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# knowledge-edit

Facts written into a chat model's weights with `brain::ModelEditor`, with no
training run. The six facts in [`facts.jsonl`](facts.jsonl) are invented (a
microcontroller that does not exist, its watchdog and diagnostic port, a
company's chief executive, a fjord, a compiler's author), so no pretraining
corpus holds them and anything the model says about them after the edit came
from the edit.

## What it measures

Every fact is scored before and after the edit, teacher forced; a fact
**holds** when every token of its target has probability above one half, which
also makes it the model's greedy continuation.

| measured | from | meaning |
|---|---|---|
| efficacy | each fact's prompt | the facts that hold |
| paraphrase | `paraphrases`, held out: the edit never saw them | the facts that hold when asked another way |
| neighbourhood kept | `neighbourhood`: real facts about other subjects | the facts whose probability moved by at most about 10% |
| after, bf16 | the same, with the edit merged into the weights at bf16 | whether the edit survives a merged export |

Each fact also names `prompts`: other phrasings the edit is solved for beside
its prompt. The paraphrases are disjoint from them.

The gate: at least five of the six facts hold, every neighbourhood fact is
kept, and both hold merged at bf16. The sample exits 0 when the gate passes,
3 when it does not.

## What it needs

- A base the editor supports (Qwen3; `brain pull Qwen/Qwen3-0.6B`).
- A card that holds the base's weights in fp32 (four bytes per parameter) and
  about 3 GB of working space: about 5.5 GB for Qwen3-0.6B, 19 GB for Qwen3-4B.
- Optionally `--preserve FILE`, text whose outputs the edit keeps (JSON Lines
  with a `text` field, or plain lines); without it the base writes some, which
  takes a few minutes.

## Run

```bash
make samples/text/knowledge-edit/build
target/release/sample-text-knowledge-edit --out runs/edit --device gpu0
```

It prints the rates before and after, each fact's target probability, and
where the adapter (`adapter.safetensors`, a LoRA adapter over the base) and
the report (`edit.json`) were written. Serve the edited model with
`brain serve Qwen/Qwen3-0.6B --serve-adapters runs/edit/adapter.safetensors`.
The edit writes each fact's representation into the MLP output projections
of a band of early-middle layers by a least-squares solve that keeps their
outputs on preserved text and on the other facts; `brain edit --help` lists
every setting.
