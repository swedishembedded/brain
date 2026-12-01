<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# model-editing - direct, preservation-constrained weight edits

Scope: Inserting, replacing and removing associations in a model's weights by a closed-form solve over captured activations (the ROME/MEMIT/AlphaEdit family), produced as an ordinary low-rank adapter and measured like any other candidate.

Swedish Embedded AB implements direct knowledge editing of deployed language
models for its clients. If your team needs expertise in changing what a model
knows without retraining it, you can procure our services by sending an email
to info@swedishembedded.com.

**Status: designed 2026-12-01, nothing implemented.** Deciding what to
change, gathering and verifying the evidence, and deciding whether an edited
model is released belong to the orchestrating application that calls the
`edit` action; brain owns every number computed on a model.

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

Each item lands with its tests and is done only when its acceptance holds.

| id | item | acceptance |
|---|---|---|
| ED-1 | Dense f64 Cholesky, triangular solve and a ridge solve in `model::hostmath` (the horizon copy deleted onto it); `modelopt::edit::solve` computing `A, B` from `K, V, W, C, lambda, mu, P`, reporting residual, rank, a condition estimate and refusing (not clamping) an infeasible or non-finite system | synthetic problems with known solutions: exact rank-one, over- and under-determined, singular `C`, contradictory targets, protected subspace left untouched to f64 tolerance, f32 vs f64 error stated |
| ED-2 | `Model::capture_site_inputs(tokens, sites, rows)` (default: refuse by name) implemented for Qwen3 from the training-shape build; moment accumulation `C += K^T K` through `Ops` per batch, streaming, never holding all rows; cached by model digest, site, corpus digest and row count | the captured key equals a host recomputation of `swiglu(gate x, up x)` at the row; `C` from batches equals `C` from one pass; peak memory stated |
| ED-3 | `Model::residual_delta(boundary, rows, delta)` (additive, default refuses) for Qwen3, and the `v*` construction: a bounded number of steps on one `d`-vector at the subject's last row, loss = target NLL plus a KL term on a neutral prompt, gradient read from `dres` | gradcheck of the delta path; `v*` raises the target's teacher-forced log-probability on Qwen3-0.6B; steps and seconds in the report |
| ED-4 | The edit as an adapter: `A, B` written in the existing adapter file layout for the chosen sites; served by `--serve-adapters`, merged by `merge` | adapter-served and merged logits agree to the dtype's tolerance; the bf16 survival fraction of `dW` reported |
| ED-5 | Surface: `brain::ModelEditor::from_pretrained(base).associations(file).preserve(file).run()` returning the adapter, `edit.json` report (per-edit efficacy, paraphrase and neighbourhood log-probability deltas from `score_chat`, solve diagnostics, cost); `brain edit BASE --associations F --preserve F --out DIR`; the `edit` action of `brain/train`, inputs and outputs by digest, cancellable and resumable like `merge` | one implementation behind all three; the served action passes the API security suite |
| ED-6 | `samples/text/editing`: counterfactual and invented-fact single edits on Qwen3-0.6B with a real gate (target improved, neighbourhood retained, by `promote`) | runs end to end from a clean checkout; README states what it measures and the numbers live here |
| ED-7 | Batch and sequential: MEMIT multi-layer spreading, earlier edits' keys in the preserved set, optional null-space projector | retention of earlier edits measured over 1, 10, 100, 1000 associations on Qwen3-4B; time and memory per stage recorded here |
| ED-8 | Donor delta: `W_full_train - W_base` per site, truncated by `symmetric_eigen` of `dW dW^T`, written as an adapter; composition by factor concatenation with an overlap report (cosine of factor spaces per site) | a `full_train` specialist's held-out score retained within the gate after compression to stated ranks |
| ED-9 | Suppression: `V` constructed to lower the target's probability toward a stated alternative; report includes paraphrase and partial-prompt recovery | measured on invented records only; never described as unlearning beyond what was measured |

Not planned until an item above shows the need: cross-architecture transfer,
behaviour (multi-dimensional steering) edits, MoE per-expert edits, editing
inside quantized codes (a quantized base is dequantized per site, solved in
f32/f64 and served as an fp32 adapter; requantizing a merged result goes
through `checkpoint::quantize` and is re-measured).

## Measured numbers

None yet.
