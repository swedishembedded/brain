<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Editing what a model knows - `brain edit`

Training changes a model by thousands of small gradient steps on every weight.
An **edit** changes it directly: for each fact you give it, brain works out the
representation the model needs at one point in the network and writes it into
a few weight matrices with one least-squares solve, while keeping the
matrices' outputs on ordinary text and on every other fact where they were.
No weight is trained. The result is an ordinary LoRA adapter, so it is served
beside the base or folded into it like any trained adapter.

```
brain edit Qwen/Qwen3-0.6B --associations facts.jsonl --out runs/edit
```

- [What an association is](#what-an-association-is)
- [What runs](#what-runs)
- [Reading the result](#reading-the-result)
- [Serving the edit](#serving-the-edit)
- [Options](#options)
- [The SDK and the served job](#the-sdk-and-the-served-job)
- [Packaging what a fine-tune learned](#packaging-what-a-fine-tune-learned)
- [Which models](#which-models)
- [What editing is good for, and what it is not](#what-editing-is-good-for-and-what-it-is-not)

## What an association is

One line of JSON per fact:

```json
{"subject": "Zorvex AX-42 controller",
 "prompt": "The {} runs at a clock frequency of",
 "target": "120 MHz",
 "paraphrases": ["The clock of the {} is set to"],
 "neighbourhood": [{"prompt": "The capital of France is", "target": "Paris"}]}
```

| field | meaning |
|---|---|
| `subject` | what the fact is about; the edit is keyed on its last token |
| `prompt` | a text with `{}` exactly once, where the subject goes; the model should continue it with the target |
| `target` | the continuation (a space is put between prompt and target unless one of them already has whitespace there) |
| `kind` | `"insert"` (default: the prompt should continue with the target, whether the fact is new or replaces what the model said) or `"erase"` (it should stop doing so) |
| `paraphrases` | other prompts, with or without `{}`, that should change with it; measured, not edited |
| `neighbourhood` | prompts about other subjects, each with the target the model gives today, that must not change; measured |
| `recovery` | for an erasure: other prompts that try to bring the target back; measured, beside the prompt behind every context prefix and the prompt primed with the neighbourhood's facts, which are always probed |
| `keep` | texts whose outputs the edit must leave where they are, at every position: constraints on the solve, not measured (use them to keep an erasure from spreading to related subjects) |
| `id` | a name for the report (default: the line number) |

Prompts are plain text continuations, scored without the chat template.

## What runs

1. **Preserved text.** The second moment of each edited matrix's input is
   measured on text whose outputs must not change: your `--preserve` file, or
   plain-text continuations the base writes for a fixed set of open prompts.
   Give it several times more tokens than the edited matrix's input width:
   with fewer, ordinary text has directions the moment never saw, the edit
   writes along them, and prompts it should leave alone move. The report's
   `preservation_rcond_bound` near zero is the sign. Text the base wrote
   itself is the best preserved text, since it is what the base goes on to
   write after any prompt.
2. **The representation to write.** For each association, brain finds the
   residual-stream vector at the subject's last token, just above the band of
   edited layers, that makes the model produce the target (or stop producing
   it). This is a short gradient search on that one vector, through the layers
   above it, with every weight fixed; its steps are reported.
3. **The solve.** Each edited layer's MLP output projection takes its share of
   the change for the subject's key by the least change of the matrix that
   writes it while keeping its outputs on the preserved text and on every other
   association. That change has rank equal to the number of associations.
4. **Measurement.** Every association, paraphrase and neighbourhood prompt is
   scored before and after, teacher forced. A target **holds** when every one
   of its tokens has probability above one half, which also makes it the
   greedy continuation.

The band of layers defaults to the early-middle layers (a seventh to a quarter
of the depth), where the editing literature finds that MLPs carry factual
recall.

## Reading the result

`brain edit` prints the rates before and after, and how long each stage took:

```
                           efficacy paraphrase neighbourhood kept
before                        0.0%       0.0%           100.0%
after                       100.0%      ...              ...
after, merged in bf16       ...
```

- **efficacy**: insertions whose target holds, and erasures whose target no
  longer does;
- **paraphrase**: paraphrases of insertions that hold;
- **neighbourhood kept**: neighbourhood prompts whose target's log-probability
  moved by at most 0.1 (about 10% of its probability);
- **recovery resisted**: an erasure's recovery probes on which the target stays
  erased - an erasure that only the plain prompt shows is suppression, not
  forgetting;
- **after, merged in bf16**: the same with the edited matrices rounded to bf16,
  which is what a merged export of a bf16 base stores. A small change can
  round away; this row says whether it did.

The out directory holds `adapter.safetensors` (the edit), `statistics.safetensors`
(the second moments, reusable) and `edit.json` (every score per association and
the solve's diagnostics per layer). The exit status is 0 when every association
holds after the edit and 3 when some do not.

## Filing the edit in the model store

An edit of a base the model store holds is also filed there, as an adapter of
its base under a card id, exactly where a trained adapter is filed:
`<repo>/adapters/local/<name>/<tag>/adapter.brain.safetensors`. The default id
is `<base>:local:edit-<12 hex of the associations file's digest>:latest`, so one
request has one name; `--adapter-id` (`ModelEditor::adapter_id`, the `adapter_id`
param of the served action) names another, `<vendor>/<repo>:<owner>:<name>:<tag>`
of the same base, and an adapter already filed under the id is replaced. A base
that is a bare file or a directory outside the store has nowhere to file it and
gets the out directory's files only; naming an id for one is refused before the
edit runs. The out directory's `adapter.safetensors` is the same file and
`--out` works as before.

`brain models list-adapters` lists the filed edit, and `brain serve` serves it
as a model of its own under its card id, the base's weights folded with the edit
at load, with no further step; a running server finds it at its next start.

## Serving the edit

The adapter is an ordinary LoRA adapter over its base (scale 1, rank equal to
the number of associations, on the edited layers' `down` projections):

```
brain serve Qwen/Qwen3-0.6B --serve-adapters runs/edit/adapter.safetensors
```

(or just `brain serve`, when the edit was filed in the model store.)

`--merge` folds it in and writes a standalone checkpoint to `runs/edit/checkpoint`,
in the base's own layout, which needs no adapter to be served.

An adapter written earlier (an edit, a donor patch, a LoRA fine-tune) is folded
into its base on its own with `--fold`, which is how edits are consolidated: a
later edit can take the folded checkpoint as its base.

```
brain edit Qwen/Qwen3-0.6B --fold runs/edit/adapter.safetensors --out runs/consolidated
```

## Options

| option | default | meaning |
|---|---|---|
| `--preserve FILE` | the base writes some | text whose outputs are kept: JSON Lines with a `text` field, or plain lines |
| `--statistics FILE` | measured | an earlier edit's `statistics.safetensors` of the same base, reused |
| `--layers LIST` | early-middle band | the edited layers, comma separated |
| `--write-share F` | 0.9 | the share of its change each edited layer writes for the median association; the preservation weight is calibrated to it per layer |
| `--preservation W` | calibrated | a fixed weight for keeping preserved outputs instead |
| `--group N` | 0 (all at once) | associations solved together; later groups keep the earlier ones in place |
| `--target-steps N` | 80 | steps of the representation search |
| `--adapter-id ID` | `<base>:local:edit-<digest>:latest` | the card id the edit is filed under in the model store, `<vendor>/<repo>:<owner>:<name>:<tag>` of the base |
| `--rows N` | measured | sequences per batch. Unset, two short probes build the edit at one and two rows and read the device's own peak; the batch is the most, up to 16, whose footprint fits the card (16 without a card). What a row holds varies by architecture far beyond its width: a Qwen3.5 build keeps its Gated-DeltaNet state per token |
| `--hold fp32\|bf16` | by fit | how the frozen base is held: every weight in fp32, or the weights the edit never writes in bf16 with the edited projections in fp32; unset, fp32 when it fits the largest selected card and bf16 when only that fits. An asked hold that does not fit is refused before anything loads |
| `--target-margin P` | 0.9 | the probability every target token of the prompt and of each phrasing must reach before an insertion's search stops |
| `--target-clamp F` | 1.5 | the largest representation change, as a share of the residual's norm |
| `--relation-subjects N` | 32 | other subjects of each association's relation the base names (by continuing the prompt's text before the subject) and the edit keeps in place, at every phrasing; the report lists them; 0 turns this off |
| `--merge` | off | also write the edited model as a checkpoint |
| `--score` | off | instead of editing, score the associations on the base as it stands and write `score.json` (what an edit's report calls `before`); score a donor, or a base with a patch folded in, to compare models |

How much a layer can write for a fact depends on how far the fact's key stands
out from the preserved text's, which grows with the model's width, so a fixed
preservation weight would edit a wide model more weakly than a narrow one. By
default the weight is calibrated per layer so that each layer writes
`--write-share` of what is asked of it for the median association. A lower
share protects other knowledge more; when associations do not hold, a higher
share or a larger `--target-clamp` lets them move further, at the
neighbourhood's cost, which the report shows.

## The SDK and the served job

The same edit is `brain::ModelEditor`:

```rust
let outcome = brain::ModelEditor::from_pretrained("Qwen/Qwen3-0.6B")
    .associations("facts.jsonl")
    .preserve("domain.txt")
    .out_dir("runs/edit")
    .run()?;
```

and the `edit` action of the `brain/train` served model
([Served training](served-training.md)): the associations, preserved text and
statistics as input blobs or artifact digests, the adapter and statistics
published by digest, the adapter filed in the model store under `adapter_id`
(the report names it), and with `install_as` the edit folded in and installed in
the model store.

## Packaging what a fine-tune learned

A capability a full fine-tune taught a model can be carried as a patch over
the base it was tuned from: `--donor` takes the tuned checkpoint, compares
every linear with the base's, and compresses each difference to `--rank`
(default 16):

```
brain edit Qwen/Qwen3-0.6B --donor runs/full-1/checkpoint --rank 32 --out runs/patch
```

It writes `patch.safetensors`, a LoRA adapter over the base that is served or
folded like any adapter, and `patch.json`, the share of each linear's
difference the rank keeps (a rank too small to carry what the donor learned
shows as a low share). Adapters over the same base compose by concatenating
their factors. The donor must be the base fine-tuned: another architecture or
other shapes are refused. `brain::DonorPatch` is the same in the SDK.

## Which models

An edit needs two things of a model: reading a linear's input and the residual
stream at chosen positions, and replacing residual rows at a layer boundary
with their gradient read back. These offer them:

| architecture | edited projection |
|---|---|
| Qwen3, and the Llama and Qwen2 checkpoints its trainer serves | each layer's MLP `down` |
| Qwen3.5 (gated-delta and full attention layers) | each layer's MLP `down` |
| Qwen3.5-MoE | each layer's shared expert's `down`, keyed on its gated input (the routed experts are left alone) |
| Ripple | each layer's MLP `down_proj` |
| Qwen4 (four gated residual streams) | each layer's shared expert's `down`, keyed on its gated input and written into all four streams through the MLP gated residual's gains |

Any other architecture is refused by name; Inkling2 is, because its MLPs are
routed experts only and its layers are revisited through retained states, so
there is no one projection and residual boundary an association can be written
at. A Qwen3.5-MoE edit is not one of its adapter sites, so it is deployed
folded in (`--merge`) rather than served beside the base. A model is edited on its trainer's
build with the base held in fp32 and no weight gradient, so it needs a card
that holds its weights in fp32 and a few gigabytes besides (Qwen3-4B fits a
24 GB card). A Qwen3, Llama or Qwen2 base too large for that is held in bf16
with only the edited projections in fp32 (an 8B model then fits a 24 GB card);
its other weights are what a bf16 checkpoint holds anyway, and the edited
projections are written in fp32, exactly as on an fp32 base. A checkpoint
folded in bf16 rounds them later; the report's bf16 rates measure that.
`--hold bf16` asks for that hold on a card fp32 would fit, and `--hold fp32`
for the fp32 reference.

A Qwen4 release is edited on the card as the release stores it, the official
GGUF included: its trainer holds the frozen linears in the file's own encodings
(every layer resident, or one layer at a time when they do not all fit), the
edited `down` projections keep their stored values with the edit added beside
them in fp32, and nothing is decoded to fp32 on the host. The batch is the most
rows (up to 16) the trainer's own memory plan fits in the card's free memory,
and an edit no batch fits is refused before anything loads; `--hold` does not
apply. The base cannot write its own preserved text from a GGUF, so give
`--preserve FILE` and `--relation-subjects 0`; the shared expert's input is
512 wide, so give a few thousand tokens, ideally the release's own
continuations of a few dozen openings (served greedily, for example). The adapter is served folded into
the release's own file, as a trained adapter is, and an edit of the store's
release is filed in the store and served that way with no further step.

## What editing is good for, and what it is not

An edit can move the same relation for similar subjects: replacing Japan's
capital also lowers how sure the model is of South Korea's and China's, because
countries look alike where the edit is written. So before solving, the base
names other subjects of the relation (its own siblings of the subject, and other
fillers of the prompt's slot; `relation_subjects` in the report) and the edit
keeps every phrasing about them in place. On Qwen3-0.6B that brought a
replacement of Japan's capital from moving nine other capitals by 1.06 nats on
average to 0.09, including countries it never named; an erasure still moves
unnamed subjects (0.62 on average). `keep` protects exactly the texts it names,
so keep the facts of the subjects you care about, and read the neighbourhood
and its log-probability shift in the report.

Editing writes **associations**: a subject and what a prompt about it should
continue with. It is fast and leaves the rest of the model measurably alone,
and the report shows how far that held. It does not teach a skill, a procedure
or reasoning about a fact: whether a model that now knows the AX-42's clock
also derives cycles per millisecond from it is a question the paraphrases and
your own probes have to ask. Facts that do not hold after an edit, and
abilities that are not associations, are what training is for.
