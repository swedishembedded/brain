<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# model-editing - direct, preservation-constrained weight edits

Scope: Inserting, replacing and removing associations in a model's weights by a closed-form solve over captured activations (the ROME/MEMIT/AlphaEdit family), produced as an ordinary low-rank adapter and measured like any other candidate.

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
yet; `deepseek41.md` DS-42). Inkling2 is refused by
name (routed experts only, layers revisited through retained states: no one
projection and boundary to write). Ouro is refused too: its trainer has no LoRA
build to run on, and it offers no per-token objectives (`TokenObjectives`), which
scoring, the target search and an erasure's weighted unlikelihood all read; an
edit of it needs those over its exit-weighted mixture of passes, and seams that
tell the visits of one shared layer apart. A Qwen3, Llama or Qwen2 base too
large for a card in fp32 is held in bf16 with the edited projections at fp32. Open: ED-7's 1-1000 scale study, an erasure's spread to related subjects the base does not name. Deciding what to change,
gathering and verifying the evidence, and deciding whether an edited model is
released belong to the orchestrating application that calls the `edit`
action; brain owns every number computed on a model.

## Where it lives

| piece | where |
|---|---|
| dense f64 Cholesky and row solves | `model::hostmath::linalg` (horizon's support distance uses it) |
| the seams an edit reads and overrides through | `model::editing::EditSeams`, `Model::edit_seams`; Qwen3's in `crates/qwen3/src/model/edit_seams.rs` |
| what an edit runs on | `model::editing::Editable` (the part of `model::Model` an edit uses; every `Model` is one; DeepSeek V4.1's `train::edit::Editor` implements it directly, its checkpoint too large for an init map) |
| the solve, moments, target search, spread, scoring | `modelopt::edit` (`solve`, `moments`, `target`, `batch`) |
| the visit on an architecture's build | `modelopt::EditFit`, run by `ChatEntry::edit` on the LoRA build over an fp32 frozen base |
| the adapter file | `model::lora::device_adapter::save_pairs` |
| surfaces | `brain::ModelEditor` (`crates/sdk/src/edit.rs`), `brain edit` (`crates/cli/src/edit_cli.rs`), `edit` action (`crates/trainjob/src/edit.rs`) |
| user guide | `docs/guides/training/editing.md` |

## The one problem

For a linear `W` (`[out, in]`) at a chosen site, keys `K` (`[in, n]`, the
site's inputs at the edited positions), wanted outputs `V` (`[out, n]`) and the
second moment `C = E[k k^T]` (`[in, in]`) of the same site over a preservation
corpus:

```text
min_dW  ||(W + dW) K - V||^2 + lambda tr(dW C dW^T)        (+ mu ||dW||^2)
dW    = R K^T (lambda C + K K^T + mu I)^-1,   R = V - W K
```

`dW` has rank at most `n` and factors as `B A` with `B = R` (`[out, n]`) and
`A = K^T (lambda C + K K^T + mu I)^-1` (`[n, in]`): **a LoRA adapter of rank
`n` on that site, alpha equal to rank**. Single edits (ROME), batches (MEMIT,
spread over several layers by splitting `R`), sequential edits (earlier keys
added to the preserved set) and null-space projection (AlphaEdit: `dW P`, `P`
the projector off the top eigenvectors of `C`) are all this solve with
different `K`, `V`, `C` and `P`. Insertion, replacement and suppression differ
only in how `V` is constructed. That is the whole subsystem; everything else
reuses what exists.

## What already exists (read from the source)

| need | owner today | fit |
|---|---|---|
| editable linear sites, per layer, per architecture | `Model::adapter_sites` / `linear_sites` (`model::adapter::LinearSite`); Qwen3 declares `wq wk wv wo gate up down` (`crates/qwen3/src/lora_sites.rs`) | exact: every MEMIT site is an adapter site |
| the key of `mlp.down` at layer `l` | Qwen3 training-shape build keeps `Layer::h = swiglu(gate_pre, up)` per layer (`crates/qwen3/src/model.rs:554`, used at `:2779-2785`) | present, private; no generic read |
| the residual stream at every boundary | `Qwen::encode_hiddens` reads `res[l]` from one forward (`crates/qwen3/src/model.rs:3929`) | present, Qwen3-only, not on the `Model` trait |
| gradient w.r.t. a layer's output | backward writes `dres[l + 1]` (`crates/qwen3/src/model.rs:2976`) | present, private |
| intervention in the residual stream | `Qwen::enable_row_injection` copies rows in **after the embedding only** (`:3501`) | wrong place: needs an additive delta at boundary `l` |
| applying a low-rank `dW` without merging | LoRA forward on every site (`lora_fwd`); `--serve-adapters`; served bank (`crates/trainjob/src/bank.rs`) | exact |
| a standalone edited checkpoint | `brain::merge_adapter` (`crates/sdk/src/full_finetune.rs:1113`), served as the `merge` job (`crates/trainjob/src/consolidate.rs`) | exact |
| served long jobs, bulk data by digest, quotas, cancel, resume | `brain/train` served model: `POST /v1/jobs`, blake3 `ArtifactStore`, `quota`, `runs` resume keys (`crates/trainjob/src/lib.rs`) | exact: edits are actions here |
| symmetric eigendecomposition (f64) | `model::eigen::symmetric_eigen` (tred2/tql2) | exact for the null-space projector |
| Cholesky / triangular solve (f64) | none general: a private `cholesky` in `crates/horizon/src/support.rs:295`, 3x3 SfM algebra in `crates/sfm/src/linalg.rs` | **gap** (and debt: the horizon copy moves into the shared one) |
| second moments of a site over a corpus | `StreamStats` is a residual-stream `[d, d]` moment for width reduction (`crates/model/src/surgery.rs:237`); `model::actstats` is an `|x|` percentile reservoir for quantization (`crates/model/src/actstats.rs`) | **gap**: neither is a per-linear-input moment |
| the gate | `crates/promote` (paired sign test, anchor and block bars) | exact, model-agnostic |
| measured compression with a report | `crates/modelopt` (analyze, plan, measure; `ModelOptimizer` SDK, `brain optimize` CLI) | the pattern to copy, and the crate this lives in |

## Corrections to the original plan

- **No new patch format, no patch transactions, no saved-bytes rollback.** A
  low-rank edit *is* an adapter; bases are immutable and content-addressed
  (model store, artifact store), a candidate is base digest plus adapter
  digest, and rollback is pointing at the previous artifact. Sparse, dense and
  replacement patch kinds wait for a measured edit that low rank cannot hold.
- **No `SurgeryGraph` extension.** `SurgeryGraph` is the width-reduction
  declaration and only `qwen3tts` implements it. Editing needs the adapter
  sites plus two capture/intervention seams, which belong on `model::Model`
  beside `linear_sites`, refusing by name by default.
- **`actstats` is not the statistics collector.** It is a magnitude reservoir;
  the editing moment is a new accumulation (an `Ops` GEMM per batch, `K^T K`).
- **GPT-2 is not a certification rung.** `crates/gpt2` is the nanoGPT trainer,
  with no upstream checkpoint import. The rungs are: an exact synthetic linear
  problem, then Qwen3-0.6B, then Qwen3-4B, then Qwen3-8B.
- **One verb, not twelve.** `edit.inspect` is `linear_sites`; `apply` and
  `materialize` are adapter serving and `merge`; `compose` of low-rank edits is
  concatenation of factors (exact sum). The public surface is one SDK type, one
  CLI verb and one served action (sdk-design rules 1-2).
- **Rank-one edits may not survive bf16 export.** Qwen3 is published bf16 and
  `crates/qwen3/src/export.rs` keeps bf16 bf16 (8 mantissa bits); an element
  of `dW` below half an ulp of the weight it lands on is lost. The edit is
  measured as served (fp32 adapter overlay) **and** after `merge`, and the
  report states both.
- **Gradients are used and counted.** Constructing `V` by optimizing a vector
  at one site (ROME's `v*`) is backpropagation through the upper layers; its
  step count and time are part of the edit's cost, never hidden.

## Model dimensions that size the work (from the stored `config.json`)

| model | `d` | `ff` (key width of `mlp.down`) | layers | `C` per site, f64 |
|---|---|---|---|---|
| Qwen3-0.6B | 1024 | 3072 | 28 | 75 MB |
| Qwen3-4B | 2560 | 9728 | 36 | 757 MB |
| Qwen3-8B | 4096 | 12288 | 36 | 1.2 GB |

A Cholesky of `lambda C + K K^T` is `ff^3 / 3` flops: about 3e11 for Qwen3-4B,
host f64 through `backend_cpu::par`. The null-space eigendecomposition of a
9728-wide `C` is the expensive piece (`eigen.rs` states minutes at 4096; cubic
growth makes 9728 about 13x that); it is computed once per model digest, site
and corpus digest and cached in the artifact store. All of these are
estimates until ED-2/ED-7 measure them.

## Work, in order

Each item lands with its tests and is done only when its acceptance holds. As
built, three choices differ from the first design and are recorded here: the
capture and override are one seam (`EditSeams`, a residual *replacement* that is
an addition because rows at or before the focus do not depend on it); the
preservation weight is calibrated per layer from the keys' Mahalanobis norm to
write a chosen share of each change (a fixed weight edits a wide model more
weakly than a narrow one: measured below); and an edit runs on the LoRA build
over an fp32 frozen base, so no weight gradient is held.

| id | item | acceptance | status |
|---|---|---|---|
| ED-1 | Dense f64 Cholesky, triangular solve and a ridge solve in `model::hostmath` (the horizon copy deleted onto it); `modelopt::edit::solve` computing `A, B` from `K, V, W, C, lambda, mu, P`, reporting residual, rank, a condition estimate and refusing (not clamping) an infeasible or non-finite system | synthetic problems with known solutions: exact rank-one, over- and under-determined, singular `C`, contradictory targets, protected subspace left untouched to f64 tolerance, f32 vs f64 error stated | done: `hostmath::linalg`, `modelopt::edit::solve` with Woodbury over a shared factor; tests cover exact, closed-form, protected keys and directions, refusals, calibrated share |
| ED-2 | `Model::capture_site_inputs(tokens, sites, rows)` (default: refuse by name) implemented for Qwen3 from the training-shape build; moment accumulation `C += K^T K` through `Ops` per batch, streaming, never holding all rows; cached by model digest, site, corpus digest and row count | the captured key equals a host recomputation of `swiglu(gate x, up x)` at the row; `C` from batches equals `C` from one pass; peak memory stated | done: `EditSeams::capture` reads each layer's inputs between the forward's layer segments (Qwen3, Qwen3.5, Qwen3.5-MoE, Ripple); `edit::moments` sums on the host in f64 in 64x64 tiles, saves and reuses by weights and text digest |
| ED-3 | `Model::residual_delta(boundary, rows, delta)` (additive, default refuses) for Qwen3, and the `v*` construction: a bounded number of steps on one `d`-vector at the subject's last row, loss = target NLL plus a KL term on a neutral prompt, gradient read from `dres` | gradcheck of the delta path; `v*` raises the target's teacher-forced log-probability on Qwen3-0.6B; steps and seconds in the report | done without the KL term: `EditSeams::set_residual_override` (gradcheck per architecture, trimmed batches, weights withdrawn while set; the device side shared as `model::editing::RowOverride`); search over prompt, phrasings and prefixes, only unconverged associations each step, an insertion stops when every token of every sequence clears 0.9 |
| ED-4 | The edit as an adapter: `A, B` written in the existing adapter file layout for the chosen sites; served by `--serve-adapters`, merged by `merge` | adapter-served and merged logits agree to the dtype's tolerance; the bf16 survival fraction of `dW` reported | done: `save_pairs`; the adapter passes the site check and folds into the edited weights exactly (test); bf16-merged rates reported per run; the brain-format export folds an adapter (Qwen3.5, Qwen3.5-MoE, Ripple merge) |
| ED-5 | Surface: `brain::ModelEditor::from_pretrained(base).associations(file).preserve(file).run()` returning the adapter, `edit.json` report (per-edit efficacy, paraphrase and neighbourhood log-probability deltas from `score_chat`, solve diagnostics, cost); `brain edit BASE --associations F --preserve F --out DIR`; the `edit` action of `brain/train`, inputs and outputs by digest, cancellable and resumable like `merge` | one implementation behind all three; the served action passes the API security suite | done: one `ModelEditor` behind `brain edit` and the `edit` action (inputs and outputs by digest; not resumable: an edit is minutes) |
| ED-6 | `samples/text/editing`: counterfactual and invented-fact single edits on Qwen3-0.6B with a real gate (target improved, neighbourhood retained, by `promote`) | runs end to end from a clean checkout; README states what it measures and the numbers live here | done: `samples/text/knowledge-edit` (invented facts, gate on efficacy, neighbourhood and bf16) |
| ED-7 | Batch and sequential: MEMIT multi-layer spreading, earlier edits' keys in the preserved set, optional null-space projector | retention of earlier edits measured over 1, 10, 100, 1000 associations on Qwen3-4B; time and memory per stage recorded here | partly: groups keep earlier groups' keys in place (test); the 1-1000 association study on Qwen3-4B open |
| ED-8 | Donor delta: `W_full_train - W_base` per site, truncated by `symmetric_eigen` of `dW dW^T`, written as an adapter; composition by factor concatenation with an overlap report (cosine of factor spaces per site) | a `full_train` specialist's held-out score retained within the gate after compression to stated ranks | done: `edit::donor::compress` (randomized range finder, energy kept reported; exact on a low-rank difference), `brain::DonorPatch`, `brain edit --donor` and `--fold`, `brain edit --score` to compare base, donor and patched base; a real full fine-tune's transfer measured below (rank 64 keeps what the donor learned) |
| ED-9 | Suppression: `V` constructed to lower the target's probability toward a stated alternative; report includes paraphrase and partial-prompt recovery | measured on invented records only; never described as unlearning beyond what was measured | partly: `kind: erase` minimizes the unlikelihood, `keep` constrains the solve, recovery probes (the caller's, every context prefix, primed with the neighbourhood) are scored and reported (all tested; measured below) |

Not planned until an item above shows the need: cross-architecture transfer,
behaviour (multi-dimensional steering) edits, MoE per-expert edits, editing
inside quantized codes (a quantized base is dequantized per site, solved in
f32/f64 and served as an fp32 adapter; requantizing a merged result goes
through `checkpoint::quantize` and is re-measured).

## Hyper-connected residual streams

A model whose residual stream is several copies of the hidden width (DeepSeek V4.1's
mHC: four) takes a projection's output `y` into copy `j` with a per-row gain `g_j`
(`Tap::WriteGains`). Two changes make the edit work there, both generic in
`modelopt::edit`: a solve writes the stream change `dz` as the output change nearest
to it in least squares (`dy = sum_j g_j dz_j / sum_j g_j^2`), and the target search
moves `dy` of the band's top projection, overriding the stream with `h + g ⊗ dy`.
Searched freely over all copies, the representation found was mostly one no output
change can write: on the release, the solves left 74-88 % of it unwritten and one
association of four held; searched over `dy`, 23-35 % and four of four. A one-copy
model is unchanged (its gains are 1).

## Measured numbers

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

