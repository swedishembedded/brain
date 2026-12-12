<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# model-editing - direct, preservation-constrained weight edits

Scope: Inserting, replacing and removing associations in a model's weights by a closed-form solve over captured activations (the ROME/MEMIT/AlphaEdit family), produced as an ordinary low-rank adapter and measured like any other candidate.

## Status

Swedish Embedded AB implements direct knowledge editing of deployed language
models for its clients. If your team needs expertise in changing what a model
knows without retraining it, you can procure our services by sending an email
to info@swedishembedded.com.

**Status (2026-12-01): insertion, replacement and erasure of associations,
kept texts, recovery probes and donor patches work end to end** on Qwen3 (and
the Llama/Qwen2 checkpoints its trainer serves), Qwen3.5, Qwen3.5-MoE (its
shared expert) and Ripple, through `brain edit`, `brain::ModelEditor`,
`brain::DonorPatch`, the served `edit` action of `brain/train` and
`samples/text/knowledge-edit`; measured numbers below. DeepSeek V4.1 Flash (the whole
release, on one A100) takes edits through `modelopt::edit` directly (no SDK surface
yet; `deepseek41.md` DS-42). Qwen4 takes edits through `brain edit`, `brain::ModelEditor` and the served `edit` action on its trainer
(`qwen4exp::train::finetune::Qwen4Train`, a `model::Model`; see `qwen4exp.md`): on the host over an f32 base, or on a
card over the release as stored, the whole Q4_K GGUF included (streamed by layer, nothing decoded; an invented capital
written into three layers and served folded into the release, `qwen4exp.md`). An edit of a base the model store holds is
also filed there as an adapter under a card id (`<base>:local:edit-<digest>:latest`, or `--adapter-id`), listed by
`brain models list-adapters` and served as a model of its own at the next `brain serve`. Inkling2 is refused by
name (routed experts only, layers revisited through retained states: no one
projection and boundary to write). Ouro is refused too: its trainer has no LoRA
build to run on, and it offers no per-token objectives (`TokenObjectives`), which
scoring, the target search and an erasure's weighted unlikelihood all read; an
edit of it needs those over its exit-weighted mixture of passes, and seams that
tell the visits of one shared layer apart. A Qwen3, Llama or Qwen2 base too
large for a card in fp32 is held in bf16 with the edited projections at fp32.
**2026-12-03:** a hundred associations exposed two defects, fixed in trunk
(knowledge #654): the target search weighed its decay N times for N
associations searched together, and lambda was calibrated without the held
keys beside the edited ones; lambda is now calibrated beside them
(`calibrated_share` in the report) and systems of more keys than the width
solve in primal form. Every experiment was re-measured on the fixed build,
three runs each on an A100; the technical report `papers/knowledge-editing/`
holds every number. At a hundred associations on Qwen3-0.6B the relation
subjects' held rows (~27k) fill the 3072-wide projection: 5% hold with them,
100% without them at the cost of every neighbourhood probe. Open: editing many
associations while holding their relations (sequential groups, fewer subjects
per association, or held rows weighted below edited ones), ED-7's 1000 and
retention over groups, an erasure's spread to related subjects the base does
not name. Deciding what to change,
gathering and verifying the evidence, and deciding whether an edited model is
released belong to the orchestrating application that calls the `edit`
action; brain owns every number computed on a model.

## Measured

Qwen3-0.6B, layers 4-7 (`mlp.down`), one Tesla P40 shared with other work,
teacher-forced scores (a target holds when every token is above 0.5; an
erasure holds when its first token is below 0.05). The six invented facts are
`samples/text/knowledge-edit/facts.jsonl`; preserved text 2 MB of WikiText
(66 batches, 45 s of moments) unless stated. 2026-12-01.

| run | change | efficacy | held-out paraphrase | neighbourhood kept | bf16 merged |
|---|---|---|---|---|---|
| six facts, fixed weight 15000, clamp 0.75 | as first built | 33% | 0% | 100% | same |
| same, weight calibrated to write 0.9 per layer | per-layer residual 0.55-0.64 -> 0.11-0.12 | 67% | 0% | 100% | same |
| + two training phrasings per fact, a second pass | rank 12 | 67% | 57% | 100% | same |
| + clamp 1.5, up to 40 steps (now the defaults) | search 463 s (504 passes), solve 31 s | 100% | 57% | 100% | same |
| the sample, no preserved text (the base writes 24 replies) | gate passed | 100% | 57% | 100% | same |

Qwen3-4B (sharded upstream checkpoint, layers 5-9, the LoRA build over its fp32
frozen base on one P40), the same six facts and preserved text, defaults:
efficacy 83%, held-out paraphrase 43%, neighbourhood kept 100%, the same at
bf16; moments 466 s (66 batches of 9728-wide keys summed on the host), target
search 2851 s (560 passes), solve 291 s. The one fact that did not hold
(`ax42-clock`, target ` 120 MHz`) has its first token at 0.997 and a later one
at 0.27 although the search had every token converged: an edit keyed on one
position carries the first token, and a later token of a multi-token target
depends on how the edited rows read it. Device-side moments (a Gram per batch
on the card, summed in f64 on the host) are the speed lever for wide models.

Qwen3-4B again, after the moments tiling, running only unconverged
associations, batches of 16 rows and pinning each association's own context
positions (runs shared the host with a full `make check/samples`, so wall
times are pessimistic): efficacy 83%, held-out paraphrase 57% (was 43%),
neighbourhood 100%, same at bf16; moments 388 s (33 batches), search 1908 s
(217 passes, was 560), solve 399 s. `ax42-clock` still missed (a later token at
0.35); with its search alone the solves wrote 96% of its change
(`representation_gap` 0.04, reported per association since) and the search's
mean loss was 0.0195, yet one token of the plain prompt sat at 0.467: a mean
over 18 sequences hid it. Stopping on every token of every sequence clearing
0.9 instead fixed it (0.998), but the run then returned another fact's last,
unmeasured update after an oscillating step (`ax42-watchdog` 0.10 with a search
loss of 0.031): the search now returns the best vector it measured.

Qwen3-4B with the best-measured vector, the margin stop, one capture pass per
solve and GEMM-built moments (a host to itself): moments 213 s (was 466 s in the
first run), search 1896 s (230 passes), solve 289 s; efficacy 83%, paraphrase
57%, neighbourhood 100%, same at bf16. `ax42-watchdog` now holds (0.97);
`ax42-clock` (`120 MHz`) did not reach the 0.9 margin in 40 steps and its best
measured vector left the plain prompt at 0.35: the hard case of this set.

With the search's step cap raised to 80 (`ax42-clock` alone converged in 33
steps and holds at 0.74): all six facts hold on Qwen3-4B, efficacy 100%,
paraphrase 57% (43% at bf16), neighbourhood 100% (and at bf16); search 3284 s
(396 passes), solve 290 s, moments reused.

**Neighbourhood metric changed (2026-12-02).** "Kept" was whether a neighbour's
target stayed on the same side of one half; real neighbours of Qwen3-0.6B sit
at 0.48-0.51, so a move of 0.03 flipped them. A neighbour now counts as kept
when its target's log-probability moved by at most 0.1 (`NEIGHBOUR_TOLERANCE`).
Recomputed from the saved reports: the six-fact 0.6B edit 100% (largest move
0.05), the sample 100% (0.07), all six facts on 4B 83% (one neighbour moved
0.15), the replace/erase runs 50% (Seoul and Beijing move up to 1.36 and 0.86
with and without `keep`). The tables above keep the old rule's numbers.

Scale, Qwen3-0.6B, synthetic invented companies (a city, a country, a chief
executive, a founding year; two phrasings and a held-out paraphrase each):
10 associations, 16 rows per batch: efficacy 100%, paraphrase 40%,
neighbourhood kept 100% (largest move 0.01), search 1152 s (638 passes). At 64
rows: search 818 s (162 passes), one association's search did not converge in
80 steps (efficacy 90%), largest neighbour move 0.11 (90% kept). 100
associations at 16 rows would take about three hours of search on one P40; the
search's cost per association is the scale limit, not the solve.

2026-12-02, build 3c5c1827a (batch measured on the card, relation subjects on
by default): 10 associations, 16 rows: efficacy 100%, paraphrase 50%,
neighbourhood kept 60%, search 422 s, solve 308 s (record
`scale-10-qwen3-0.6b`). The earlier run above kept every neighbour; this one,
with 32 relation subjects kept per association, does not. Which change moved the
neighbours is not established. 100 associations: running.

Qwen3.5-0.8B (released checkpoint, record `arch-qwen35-0.8b`): the base's own
text generation now runs through the architecture's `generate` action
(`text_served`). Two defects surfaced and are fixed: a fixed batch of 16 rows ran
the 0.8B model out of memory on 24 GB (a Qwen3.5 row holds 1.4 GiB at the six
facts' block: the trainable build keeps each Gated-DeltaNet layer's state per
token), now measured by two probes; and the build read every row after the first
of a trimmed batch at the wrong offset, so the base scored invented facts as
certain whenever they were not first in a batch (`qwen35::objectives`,
regression test `every_row_of_a_trimmed_batch_scores_its_own_positions`). Fixed
run, 11 rows: efficacy 67% (4/6), paraphrase 71%, neighbourhood kept 83%,
search 4440 s, solve 156 s.

**Interference within a relation.** Japan's capital replaced with Kyoto (an
insertion, not an erasure) holds at 0.999 but moves Seoul 0.52 -> 0.20 and
Beijing 0.33 -> 0.25: an edit of "the capital of X" moves the relation for
similar countries, whose keys at the edited sites overlap Japan's, whether it
inserts or erases (Eiffel -> Rome, whose neighbours are other landmarks, moved
none). Keeping twelve other Asian capitals barely protects the unnamed
neighbours (Seoul 0.25, Beijing 0.27; the erasure: Seoul 0.03), but keeping
the neighbours themselves protects them exactly (Seoul -0.024 nats, Beijing
0.000) with Kyoto still at 0.999. So `keep` protects what it names, and an edit
of a relation should keep its other known subjects. The current erasure is
also recovery-proof: the prompt behind five prefixes and primed with its
neighbourhood all leave Tokyo at or below 0.003.

The backward of a residual override stops at its boundary (exact; about 28% of
the backward): 10 associations' search 995 s against 1152 s. Its convergence
was fragile at the 80-step cap (several associations at the cap, one missed),
because the stop rule and the returned vector were judged over every prefixed
sequence; both now judge the prompt and its phrasings (what is measured), the
prefixed sequences still shaping the gradient. Not yet rerun.

Donor round trip on Qwen3-0.6B (CPU backend): the six-fact edit folded into
the base with `brain edit --fold` (a standalone checkpoint), then
`brain edit Qwen/Qwen3-0.6B --donor <that checkpoint> --rank 12`: the patch
found exactly the 4 edited linears changed (192 unchanged) and keeps 100.0% of
each difference (1 - 1e-11). A fine-tune's donor transfer is not yet measured.

Replacing and erasing known facts (`Eiffel Tower -> Rome` inserted over
Paris; `capital of Japan -> Tokyo` erased; two neighbours each):

| erase objective | Eiffel -> Rome | its paraphrase | Tokyo first token | Seoul neighbour | Beijing neighbour | erase shift `\|delta\|/\|h\|` |
|---|---|---|---|---|---|---|
| likelihood ascent | 0.00 -> 0.99 | 0.00 -> 0.87 | 0.40 -> 0.00 | 0.52 -> 0.00 | 0.33 -> 0.01 | 1.5 (the clamp) |
| unlikelihood `-log(1 - p)` (now the default) | 0.00 -> 0.99 | 0.00 -> 0.86 | 0.40 -> 0.001 | 0.52 -> 0.13 | 0.33 -> 0.21 | 0.16 |

| unlikelihood, `keep` four other capitals' sentences (Thailand, Vietnam, India, Indonesia; not the measured neighbours) | 0.00 -> 0.99 | 0.00 -> 0.86 | 0.40 -> 0.003 | 0.52 -> 0.22 | 0.33 -> 0.27 | - |

The unlikelihood keeps the erasure far more local than the ascent, and kept
sentences about other subjects of the same relation protect unseen neighbours
further, but Seoul still drops below holding. An erasure of one entity's
attribute moves the relation's shared direction; how much `keep` text of the
relation it takes to hold every neighbour is the open measurement for ED-9.

**Relation subjects kept by default (2026-12-02).** Before solving, the base
names up to 32 other subjects of each association's relation: half are its
siblings (`"<subject> and"` continued to the end of the item: Korea, China,
Taiwan for Japan), the rest fill the prompt's slot (the text before `{}`
continued until the text after it begins). Every phrasing about them is kept.
Qwen3-0.6B, the Japan edits, nine capital neighbours (Seoul, Beijing, Taipei,
Ulaanbaatar, Bangkok, Manila, Berlin, Ottawa, Nairobi; the base named neither
Mongolia, Thailand, Canada nor Kenya), mean `|delta logprob|` and the share
within 0.1 nats:

| edit | relation subjects off | slot only (first version) | siblings + slot (default) |
|---|---|---|---|
| Japan -> Kyoto (insert) | 1.06, 22% | Seoul 0.52 -> 0.22, Beijing kept | 0.09, 78% (unnamed: at most 0.16) |
| erase Tokyo | 3.08, 0% | Seoul 0.52 -> 0.02 | 0.62, 33% (unnamed: 0.8-1.8) |

Efficacy stayed 100%, the erasure still resists every recovery probe, and the
solve took 16 s instead of 4 s (64 more kept texts). What is left: an
erasure still moves the subjects the base did not name, so a caller who needs
them should `keep` them; and the effect on the invented-fact set and on the
scale study has to be measured with the default on.

**Donor transfer of a real fine-tune (2026-12-02).** Qwen3-0.6B fully
fine-tuned for 60 steps on 72 chat records stating the six invented facts
(three phrasings each, four questions); the difference over the base compressed
per linear and folded in; base, donor and patched base scored with
`brain edit --score` on the facts' plain prompts (every token above one half
holds; per fact, the smallest target-token probability):

| model | share of each difference kept | holds | ax42-clock | ax42-watchdog | ax42-uart | kelmar-ceo | fjord-lang | pyx-author |
|---|---|---|---|---|---|---|---|---|
| base | - | 0/6 | 0.25 | 0.07 | 0.00 | 0.00 | 0.00 | 0.00 |
| donor (full fine-tune) | - | 3/6 | 0.91 | 0.82 | 0.32 | 0.00 | 0.80 | 0.00 |
| base + rank 4 | 36.7% | 0/6 | 0.48 | 0.27 | 0.02 | 0.00 | 0.03 | 0.00 |
| base + rank 16 | 64.0% | 1/6 | 0.62 | 0.47 | 0.16 | 0.00 | 0.42 | 0.00 |
| base + rank 64 | 88.6% | 3/6 | 0.88 | 0.73 | 0.28 | 0.00 | 0.81 | 0.00 |

All 196 linears changed. At rank 64 the patch carries what the donor learned
(the same three facts hold, each within 0.1 of the donor); at rank 16 or below
a full fine-tune's difference is too spread out to keep. The two facts the
donor never learned in chat form stay unlearned in every patch.

**Other checkpoints, zero configuration (2026-12-02).** The six facts, no
preserved text given (the base writes its own), relation subjects on:
deepseek-coder-1.3b (Llama) holds 5/6 (`kelmar-ceo` at 0.23 with its
representation written, so it fails above the band), paraphrases 86%, every
neighbour kept; DeepSeek-R1-Distill-Llama-8B, its untouched weights held in
bf16 with the edited projections in fp32 on one 24 GB card, holds 6/6,
paraphrases 86%, every neighbour kept, the same at bf16 (search 1445 s, solve
1300 s). Both needed the preservation ridge grown to 1e-5: the base's own text
is a few thousand tokens, fewer than the edited projections are wide. The
full write-up, with every number generated from records, is the technical
report `papers/knowledge-editing/`.
DeepSeek-R1-Distill-Qwen-1.5B (Qwen2), the same way: 6/6 hold, but no
held-out paraphrase does (0/7), and 83% of neighbours are kept (mean movement
0.17). Open: why paraphrases do not carry on the reasoning-distilled Qwen2
checkpoint.

## Needs a GPU run or hardware

- ED-7's scale study, remaining part: 1000 associations, and retention of
  earlier groups over sequential groups (`--group`), on Qwen3-4B. Ten and a
  hundred on Qwen3-0.6B are measured (report, `sec:eval-scale`).
- Many associations with their relations held: at a hundred, held rows fill
  the projection (above). Candidates, each to be measured against the other:
  sequential groups, fewer relation subjects per association, held rows
  weighted below edited ones.

## Not started (outside this release)

- An erasure's spread to related subjects the base does not name.
- An SDK surface for DeepSeek V4.1 Flash edits (they run through
  `modelopt::edit` directly; `deepseek41.md` DS-42). The SDK's edit runs on the
  architecture's `ChatTrainer::train_lora` build, which must be a `model::Model`
  (Qwen4's is); DeepSeek's editor is `model::editing::Editable` only (a release
  its streaming runtime drives, not a model built from an init map), so it needs
  an edit entry in `ChatEntry` generic over `Editable` that the trainer builds.
- Ouro and Inkling2 edits (refused by name: Ouro lacks a LoRA build and
  `TokenObjectives`; Inkling2 has no single projection and boundary to write).
- By decision, until an item shows the need: cross-architecture transfer,
  behaviour steering edits, MoE per-expert edits, editing inside quantized
  codes.
