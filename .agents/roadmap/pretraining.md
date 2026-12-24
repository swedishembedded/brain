<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# pretraining - roadmap

Scope: brain's half of the foundation-model pretraining programme (owner specification BSP-PT-SPEC-001, 2026-12-19): one pretraining contract over the shared training engine, sharded token data with document identity and exposure accounting, shape-aware optimizers and schedules, composable objectives, architecture growth and research components, low-precision training numerics, distributed pretraining and complete work accounting; the experiment policy that drives it is the orchestrator's.

## Status

Planned 2026-12-22 from a source survey of `e986aeed`. What already exists and is reused, not rebuilt:
`Pretrain` (`crates/sdk/src/from_scratch.rs`) and the served `pretrain` action over the shared `FullRun`;
`FitOpts`/`fit_controlled` with exact resume, `StepWork`, `FitReport::applied_steps`, `UpdateGate`;
`LrSchedule` (warmup, hold, cosine); `optim::Rule` (AdamW, Lion, SGD, Adafactor; only AdamW reachable);
`data::packing` (`RowPacker`, `Batch::LmPacked`), `EpochOrder`, example boundaries and token weights
(unused by `Pretrain`, which trained one separator-joined stream); `TrainPrecision` and its per-trainer
support matrix; `DataParallel`, ZeRO `Sharding`, `jobfault`, loopback and in-process collectives;
`modelcost`, `model::score::score_bytes`; `model::eigen`, `hostmath::thin_qr_q`; `act_quant`, FP8 storage
tiers; GDN chunk forward/backward with an f64 oracle; `model::{mhc, gated_residual, depth_attn, looped}`.

PT-B21 low-precision training numerics, CPU reference (done 2026-12-22): `model::hostmath::lowp` (FP8 E4M3 and
E5M2 and MXFP4 with an exact power-of-two scale per 32 that never clips, NVFP4 with a rounded-up E4M3 scale per 16
and a power-of-two scale per row; nearest-even or stochastic rounding keyed by seed and element; deterministic and
randomized blockwise Walsh-Hadamard rotation) and its kernels `train_qdq_fp8_mxfp4_nvfp4.wgsl` and
`hadamard_rows.wgsl` (bit-identical on the CPU backend, row and column views); `model::lowprec::GemmPrecision`
applies them to the forward, dgrad and wgrad products of a linear independently (stochastic rounding on the gradient
operand, Hadamard along the contraction axis on both), `LowPrecisionPolicy` per layer, carried by
`TrainPrecision::gemm` (`gemm=fwd:e4m3/dgrad:e5m2+sr/wgrad:nvfp4+sr+rht16`, `gemm@<name>=off`); every report says
"emulated". Tests: `model/tests/it/lowprec.rs` (grids decoded from bit layouts, rounding-step bounds, stochastic
rounding unbiased over 16384 seeds with a stated Hoeffding bound, Hadamard orthonormality, kernel parity, per-pass
axis and Frobenius error bounds, a two-layer network trained with emulated FP8 and NVFP4 recipes against f32);
finding #656.

PT-B21b emulated low-precision GEMMs in a trainer (done 2026-12-22): the device form of each pass is
`GemmPrecision::{forward,dgrad,wgrad}_steps` (`model::lowprec`): both operands staged in shared scratch
(`EmulatedScratch`) by `hadamard_step`/`qdq_step` along the pass's contraction axis, in their own layouts (the
same values `staged_operands` gives the host emulation), then the ordinary f32 `Ops::matmul`/`matmul_dx`/
`matmul_dw`; an f32 pass records nothing, so a build without `gemm` dispatches exactly what it did. The narrowest
seam was the trainer's own linear dispatch, not `Ops` (which takes a `Weight`, no layer name): qwen3 resolves the
policy per linear name at `Model::set_emulated_gemm` (reached through `apply_train_precision`), runs its seven
per-layer linears through it in the training graph (a cached prefill stays f32), keeps the embedding and the LM
head f32 and refuses a `gemm@` rule that asks otherwise, and refuses adapters, resident weights, trimmed batches
and contraction axes that are not whole blocks (the tokens of a micro-batch for the wgrad). Random streams are
keyed by run seed, linear name and update (`lowprec::linear_step_seed`, `Model::begin_update` called by the fit
loop); the seeds are baked into the recorded steps, so a seeded recipe records its passes again per update (#657).
`TrainPrecisionSupport::emulated_gemm` is true for qwen3 alone; every other family refuses by name; the report is
`Model::emulated_gemm_report` (each linear's numerics, "emulated"). Tests: `model/tests/it/lowprec.rs` (device
passes equal the host emulation up to f32 summation order, staged operands bit-exact), `qwen3/tests/it/
emulated_gemm.rs` (FP8 recipe keeps 100.0% and NVFP4+RHT16 99.4% of the f32 loss reduction in 40 steps on a tiny
qwen3, both differ from f32, one seed one run, `gemm=off` bit-identical to the default build, refusals). The
numerics reach the outcome: `FitReport::emulated_gemm`, `ChatFullFineTuneOutcome::emulated_gemm` and its report's
`emulated_gemm` lines (so the served `full_train` report), `PretrainOutcome::emulated_gemm` and the served `pretrain`
report (`sdk/tests/it/from_scratch.rs::an_emulated_gemm_run_reports_its_numerics_in_the_outcome`). `Pretrain` reaches
`gemm` through its `train_precision` (PT-B01) on the same path: `sdk it::from_scratch::
a_pretraining_run_trains_under_emulated_fp8_gemms_and_reports_them` pretrains a tiny qwen3 (two key-value heads, so
every contraction is whole 32-value blocks) eight steps under `gemm=fwd:e4m3/dgrad:e5m2+sr/wgrad:e5m2+sr`: the loss
falls, `PretrainOutcome::emulated_gemm` and the report's `emulated_gemm` lines state each linear's numerics as emulated
(and the head and embedding as f32 GEMMs), the weights differ from the f32 run's. The LM head and the embedding are a
named refusal, not open work (decided 2026-12-23): the embedding is a row gather with no GEMM to emulate, and the head
runs inside the chunked cross-entropy, whose fused logits, softmax and gradient passes the staged-operand seam does not
reach; a `gemm@` rule asking either for low precision is refused with that reason (same test).

PT-B21c low-precision validation harness, B-023 (done 2026-12-23, CPU form): `model::lowprec_validation` compares a
recipe's run with its f32 reference (same initialization, batches and seed), each a `Trace` (loss per step, rare-token
loss per evaluation, per update the fraction of watched weights left bit-for-bit unchanged, the watched weights before
and after): `loss_gap` and `rare_loss_gap` (relative, over the last `window` steps or evaluations), `diverged_at` (the
first step at or past `warmup` whose loss is not finite or above `divergence_ratio` times the reference's),
`weight_bias` (`abs(mean(W_c - W_r)) / rms(W_r - W_0)`: the signed drift against how far training moved the weights)
and `stagnation_excess`. The thresholds are data (`Thresholds`, JSON with unknown fields refused):
`crates/model/assets/lowprec_validation/{tiny_cpu,long_horizon}.json`; `validate` reports each failure by seed and
measure. Tests: `model` `lowprec_validation::tests` (each measure worked by hand, divergence, refusals, the documents),
`qwen3` `it::lowprec_validation::fp8_and_nvfp4_recipes_pass_the_tiny_validation_over_two_seeds` (a tiny qwen3 over a
skewed 64-token vocabulary, the top 16 ids rare, 32 steps, seeds 1 and 2, FP8 and NVFP4+RHT16 against f32 under
`tiny_cpu`; measured worst over both: loss gap 1.0e-3, rare-token gap 4.8e-3, weight bias 1.9e-3, stagnation excess
6.3e-6, no divergence, so `tiny_cpu` holds 10x or more margin). The long-horizon form is the same harness (GPU section).

PT-B22 ReWY (done 2026-12-22): `model::gdn::gdn_chunk_bwd_with(GdnWyBackward::ReWy, ..)` takes the local WY backward
through the triangular residual system `(I - attn0) R = Vb - Kbd S` of arXiv 2611.01940 (paper read 2026-12-22):
`P = T^T d_v_new` (which is `d_v_beta`), `d_attn0 = P v_new^T`, `d_k_beta_decay = -P state_in^T`, replacing the
reference's seven local products (`d_w`, two for `d_T`, `d_k_beta_decay`, `d_v_beta`, the two of the inverse adjoint);
this is the paper's 3-product form exactly (its `D = -L<(P R^T)` is brain's `d_attn0` since `attn0 = -L`). The
algebra is in `GdnWyBackward`'s doc. `gdn_chunk_bwd` stays the reference; every gradient of both forms is checked
against finite differences of the f64 oracle on the original shape, full square chunks, a rectangular head with two
sequences, a partial last chunk and gate/state boundaries (`model/tests/it/gdn_chunk_bwd.rs`), at the reference's
1e-3 tolerance (measured worst 1e-6 absolute); five fewer dispatches (42 + 6 per chunk). Not applied: the paper's
centred contractions, scalar-gate Gram elimination and `beta * dbeta = <P, R>`; the fused tensor-core backward
implements the reference algebra only. Selectable in a layer since 2026-12-23: `model::gdn_mixer::GdnLayerBwd::
wy_backward` (and `gdn_mixer_bwd_with`, `gdn_mixer_stream_bwd_with`, `gdn_segment::gdn_mixer_seg_bwd_with`) takes the
form; `Reference` dispatches exactly what the mixer always did (every other entry point and family passes it), `ReWy`
never takes the fused tensor-core backward and runs `gdn_chunk_bwd_with`'s residual pullback. qwen35's whole-model
training builds take it as `TrainOpts::gdn_wy_backward` (default `Reference`; the layer-streamed LoRA path keeps the
reference). Test: `qwen35` `it::gdn_rewy` (the default build's gradients are the reference build's bit for bit; ReWY's
every gradient within 1e-3 of its tensor's scale of the reference's and not identical to it, for the whole-sequence and
the segmented layer paths; projections and embedding widened 8x so the intra-chunk terms reach the gradients above a
binary32 step: at the tiny initialization both forms gave the same bits). Not a run option of `Pretrain` or the served
actions yet.

PT-B14 composable objectives (done 2026-12-22): `model::objectives` (spec, checks, scheduling, reports, the
auxiliary heads and their AdamW) over `model::hostmath::objective` (per-position f64 loss and gradient of every term:
z-loss, label smoothing as `U - CE`, full KL at temperature, top-K KL with the tail as a bucket or renormalized,
gainless RMS norm, MSE/cosine alignment). Terms are weighted, active over `[from, until)` updates (`Model::
begin_update`), each reporting unweighted loss, weight, contribution, valid tokens and interval (`StepReport::terms`,
`FineTuneProgress::terms`, `PretrainOutcome::terms`, the served frames and report). Multi-token, intermediate-head
and alignment terms own `[d, d]` (or `[d_t, d_s]`) heads, identity-initialised, stepped with the run's AdamW after
the model's (clipped on their own norm), dropped at `until`, never checkpointed; their weights and moments are part of
the exact-resume state (`Model::{objective_state, restore_objective_state}`, tensors `aux:<head>.{w,m,v}`; heads are
f32-representable from initialization so the state holds them exactly), and a resumed run ends where the straight one
does (`sdk/tests/it/from_scratch.rs::a_resumed_run_with_auxiliary_heads_ends_where_the_straight_run_ends`). Heads stepped by a host optimizer (`Model::step_objective_heads`)
are the same state, saved and restored bit for bit (`qwen3/tests/it/objective_heads_state.rs`). A pretraining run with a host optimizer resumes
exactly (`sdk/tests/it/from_scratch.rs::a_resumed_run_with_a_host_optimizer_ends_where_the_straight_run_ends`: lion,
and muon with parameter groups, each with and without a head): the save keeps the values of the tensors only the host
optimizer updates and commits the host optimizer's state, never the store's offload optimizer, which such a run never
steps (the save used to fail with "the run has absorbed 2 updates, the host optimizer state 0"). A trainer opts in through `Model::{objective_support, set_objectives, objective_reports}` (capability
`ObjectiveTerms`; a family without is refused by name before training): qwen3 reads its final hidden states, LM head
and residual stream and adds the terms' gradients through `enable_hidden_grad`/`enable_residual_grad` and its head's
gradient after the backward; a distill/hidden_align teacher is a forward-only qwen3 on the same device.
`Model::forward` keeps returning the next-token loss. Exposed as `Pretrain::{objectives, teacher}` and the served
`pretrain` params `objectives`/`teacher`. Tests: `gradcheck/tests/it/objectives_fd.rs` (the TOTAL objective, every
term at once, on an f64 two-layer causal oracle against f64 central differences to 1e-6 relative, for each
distillation form, plus the tiny-qwen3 directional check through the seams at the whole-objective tolerance),
`model::objectives`/`hostmath::objective` unit tests (spec refusals, intervals, each term's gradient by FD),
`sdk/tests/it/from_scratch.rs::pretraining_trains_auxiliary_objective_terms_and_reports_each` (qwen3 trains every
term and reports it, ouro refused through the capability). Open: the terms run on the host over logits formed there
(`rows x vocab x d` per logit term per step): a device path for real vocabularies; a cached top-K teacher instead of
a live teacher forward; other families opting in. Ouro (owner decision 2026-12-23, confirmed 2026-12-24): a term on Ouro is defined over the same
exit-weighted mixture Ouro's own loss uses, the expectation over each position's exit distribution, with gradients
flowing into the exit gates; residual and hidden-state terms read the final pass. Built for `z_loss`,
`label_smoothing`, `multi_token` and `intermediate_head` (`ObjectiveTerms::forward_part` with a row weight per pass and
the per-position cost that joins each pass's cross-entropy in the host gate gradient; each pass's hidden-state and the
head's gradient added after the head phase, the final pass's residual gradient where its layer produces it), checked
on the whole objective with the gates (`gradcheck/tests/it/objectives_fd.rs::the_total_objective_is_differentiated_
exactly_through_the_ouro_seams`). Not built on Ouro: the teacher terms (`distill`, `hidden_align`), which need a teacher
build of the looped model (refused by name); per-token log-probabilities as the exit-weighted mixture were not needed by
these terms.

PT-B15 per-document loss and gradient utility (done 2026-12-22): `model::utility`: `document_losses` (segment sums of
`batch_token_logprobs`), `GradientSketch` (Rademacher `+-1/sqrt(k)` entries hashed from seed, parameter name,
element and row, never stored; `O(P k)` per projection), `UtilityTracker` (per document one forward and one backward
with the other labels ignored, `k` numbers kept; the target sketch refreshed every `refresh_every` updates and
stamped with the update; cost reported as forwards, backwards, projected values, seconds). SDK
`brain::DocumentUtility` (packs a JSONL corpus into rows, documents spanning rows summed, any family with a
full-parameter trainer through `ChatEntry::utility`). Tests: `qwen3/tests/it/document_utility.rs` (document losses
equal masked full forwards and sum to their row; estimates within `6 sqrt(2/k) |g_d| |g_T|` of the exact inner
products of exact per-example gradients read from the model, k = 4096; refresh and refusal), `model::utility` unit
tests (segment sums, sketch unbiased over 2000 seeds with a stated bound, order-free), `sdk/tests/it/
from_scratch.rs::every_document_gets_a_loss_and_a_gradient_utility_against_the_target`. Served as the
`document_utility` action of the training model (candidates as `train`, target as `held_out`, 1 to 256 candidates so
the report fits a datagram; admission reserves the full-parameter footprint of one batch; door refusals in
`trainjob/tests/it/utility.rs` and `tests/e2e/api_conformance.bats`; a measurement through the executor in the same
file). Driven from a running pretrain by `FitOpts::utility` (`model::utility::UtilityProbe`, measured at the step
boundary before the step's gradients are set up, results in `FitReport::utility`), exposed as
`Pretrain::utility_probe` with results and cost in `PretrainOutcome::utility`; a probed run trains the same weights as
an unprobed one (`sdk/tests/it/from_scratch.rs::a_pretraining_run_measures_document_utility_periodically_without_
changing_what_it_trains`). Open: the probe on the served `pretrain` action (its `data` document has no slot for the
candidate and target corpora yet); the per-document cost is one backward per document.

Built (WP-05, `pt/optim`):
- PT-B09 reference matrix ops in `model::hostmath::matrix`, generic over f32/f64: products, quintic
  Newton-Schulz (3.4445, -4.7750, 2.0315), the polar factor (cubic Newton-Schulz to a tolerance), power
  iteration, spectral norm, randomized low-rank SVD (rank-deficient sketches keep zero basis columns through
  `hostmath::range_basis`), effective rank; checked in f64 against `model::eigen`.
- PT-B09/PT-B10 the matrix update interface `model::matopt::MatrixRule::update` (whole `[rows, cols]` weight,
  gradient, per-tensor `MatrixState`, `optim::rule::StepScalars`), beside the element-wise `Rule::update`, with
  versioned CPU references: `muon/1`, `hyperball/1` (MuonH, arXiv:2606.16899), `muon_gs/1` (arXiv:2610.37647),
  `samuon/1` and `samuon_lite/1` (arXiv:2608.25990), `muon_nsr/1` and `muon_vs/1` (arXiv:2601.14603: B-008's
  Variance-Adaptive Muon, confirmed 2026-12-23 against the paper, "Variance-Adaptive Muon: Pre-Orthogonalization
  Variance Modulation for Efficient Language Model Pretraining", Li, Fan and Li, v2 2026-09-01: its Algorithm 1 is
  `matopt::muon::VarianceAdaptiveMuon` line for line, the centred variance EMA with the previous mean, both bias
  corrections, `M~ = G + beta/(1 - beta) M^`, the NSR and VS gates before Newton-Schulz, `s_scale` after it, decoupled
  weight decay; `eps` is a symbol in the algorithm, so it stays a required field; no second implementation written),
  `monarch_muon/1` (arXiv:2610.17429, the optimizer over one block-diagonal factor), `shampoo/1`, `soap/1`.
  `crates/model/tests/it/matopt.rs` holds the first, second and tenth update, a binding clip and a bit-exact
  save/resume of each against an independent f64 implementation in the test (own Newton-Schulz, Jacobi
  eigensolver, power iteration); measured error at most 6.1e-6 of the step, band 1e-4.
  Constants a paper leaves open are required fields, not defaults: hyperball's `eps` (1e-15 is NVIDIA's
  emerging-optimizers value, not the paper's), Muon-NSR/VS `eps` (unstated), SAMuon's `warmup_steps`,
  `power_iters`, `rank` (the paper's width rule `k = 32 sqrt(d/512)` is the caller's), Monarch-Muon's per-block
  `scale` (its practical variants are in an appendix not verified here), SOAP's `beta1`, `beta2`, `eps`,
  `shampoo_beta`, `precondition_frequency`. Departures, each in the module docs: SOAP takes an exact
  eigendecomposition every `precondition_frequency` steps instead of one QR power step and, like its reference
  code, applies no update at the first step; Shampoo takes exact inverse fourth roots every step.
- PT-B08 `FitOpts::optimizer` (`model::optimizer::OptimizerSpec`: a default rule, element-wise or matrix, and
  parameter groups) runs through `HostOptimizer` in the shared fit loop instead of `Model::adamw_step`: the
  global clip over every tensor, element-wise rules through `optim::streamed` (Adafactor factored), matrix rules
  whole, values written back through the model. Its state is committed beside the resume file (`.hostopt`) and
  the spec is in the resume fingerprint (absent at the default). A rule a run cannot execute is refused by name
  before training (see open items), never replaced.
- PT-B11 `model::roles::ParamRole` (embedding, head, hidden matrix, vector, bias, router, expert, tied) declared
  per tensor by `Model::param_roles` (qwen3 through `roles::decoder_roles`); groups give a role its rule,
  `lr_scale` and weight decay; a matrix rule takes hidden and expert matrices, and any other role it would be
  left with is refused by name; a tied tensor is one tensor, updated once; `optimizer::resolved_json` states the
  resolved groups.
- PT-B12 `FitOpts::schedule` (`model::schedule::Schedule`): constant, linear, warmup-cosine, WSD (linear,
  cosine or sqrt decay), piecewise and cyclic curves as factors of the learning rate and, optionally, the weight
  decay, indexed by applied updates or by their tokens (rows x block x accumulation x ranks), on the host
  optimizer and the model's own AdamW alike; stateless over the saved applied count, in the fingerprint.
- PT-B13 `OptimizerSpec::diagnostics_every`: per group weight, gradient, update and momentum norms, the
  update/weight ratio, non-finite gradient counts, and for matrices the effective rank and orthogonality residual
  of the update without its decoupled decay, with their seconds, in `StepReport::optimizer`.
- PT-B11 roles for ouro, qwen35 and qwen35moe (2026-12-23): `roles::decoder_roles` takes `roles::Matrix`es (hidden,
  expert or router, each `[out, in]`) and the manifest's element-wise tensors (gains, convolution taps, decay and gate
  parameters); ouro declares its projections hidden and its exit gate's row and bias element-wise; qwen35 reads its
  manifest's one walk (`Qwen35Config::{linears, plain_tensors}`, the walk `param_list` expands) so every gated
  delta-net, attention, anchor-memory, MLP and MTP linear is a hidden matrix; qwen35moe declares each layer's router
  `router`, every routed expert's gate/up/down `expert` and the shared expert hidden (`Qwen35Config::matrices`). A LoRA
  or layer-streamed build refuses by name. Shared check `model::conformance_roles::check_param_roles` (roles cover
  exactly the trained tensors, shapes hold their values, Muon on hidden and expert matrices with AdamW on the rest
  lowers the loss) run by `ouro`, `qwen35` and `qwen35moe` `it::param_roles`; the SDK test now trains ouro with a
  matrix rule instead of expecting a refusal.
- PT-B08 auxiliary heads under the host optimizer (2026-12-23): `Model::step_objective_heads` steps the
  multi_token/intermediate_head/hidden_align heads alone (their own AdamW at the run's rate and the spec's default
  decay, clipped on their own norm, as on the device path); the fit loop calls it after the host step, so
  `FitOpts::optimizer` no longer refuses terms with heads. Test `qwen3` `it::host_optimizer_heads` (Muon run with a
  multi-token term: the head leaves its identity, the term is reported every step, the loss goes down).
- Served and SDK: `Pretrain::optimizer`/`schedule` and the `pretrain` action's `optimizer` and `schedule` JSON
  documents (`docs/guides/training/served-training.md`); the report carries both with every default written out.
  Per-tensor resolved groups for the report's `resolved` belong with PT-B02.

PT-B17 initialization (done 2026-12-23, part): `model::init_spec::InitSpec` (normal, truncated normal with the drawn
std corrected by the truncated variance, uniform; std; residual projections at `std / sqrt(factor * L)`; embedding
std; muP `base_width`/`width`: hidden `std / sqrt(m)`, head `std / m`, `lr_scale` `1/m` recorded for the optimizer)
over family-declared `InitRole`s, one draw (`InitSpec::initialize`, `data::rng::Rng`, declared order) answering an
`InitManifest` (`brain.init/v1`: algorithm, generator, seed, spec, per parameter role/distribution/std/bound/lr_scale/
vocabulary dependence, shared parameters) that `ModelInit` writes as the checkpoint's `init.json`. qwen3 and ouro draw
through it (the default spec reproduces their recipe value for value: `qwen3::init` test); `ChatTrainer::
init_checkpoint` takes the spec and answers the manifest. `FROM_SCRATCH` for qwen35 and qwen35moe (brain-format
checkpoint from the Hugging Face config spelling, roles from `model::gdn_mixer::init_role`), both in `tiny_config` of
`sdk` `it::from_scratch`. `ModelInit::tokenizer(path)` imports a `tokenizer.json` instead of learning one (specials
keep their ids). Tests: `model` `init_spec::tests` (tabulated truncated variance, per-tensor std within five standard
errors and bounds for all three distributions with and without muP, seed determinism, refusals), `sdk`
`it::from_scratch::an_initialization_spec_and_an_imported_tokenizer_reach_the_checkpoint`. huginn (2026-12-23):
`huginn::finetune::HuginnTrainer`, a `ChatTrainer` over the training build whose analytic backward its gradient check
proves (f32 weights and moments, the core at `mean_recurrence` steps, no LoRA), declares `FROM_SCRATCH` with
`init::init_decls` (residual outputs scaled over every block application) and its roles (tied embedding; QKV, output,
gate/up, down and the input adapter hidden; gains and Q/K biases vectors), writes a reduced gradient back
(data-parallel), and runs the whole from-scratch sequence, the optimizer-groups test and the served-answer test of
`sdk it::from_scratch`/`it::from_scratch_chat` (scored through its paged engine, one prefill per prefix). Open: the served `init_model` takes
neither `init` nor an imported tokenizer yet;
`model::gdn_mixer::init_params` (the qwen35 test filler) is uniform with half-width 0.02, not std 0.02 as its doc said
(doc corrected, values kept because goldens depend on them). The
qwen35moe serving engine has no whole-sequence scoring pass (`score_continuation`): `sdk` `it::from_scratch_chat`
scores it prefix by prefix (`PagedDecoder::hidden_at`).

PT-B17 muP attention scale (done 2026-12-23): `model::init_spec::AttentionScale` (`1/sqrt(d)` or muP's `1/d`;
`InitSpec::attention_scale`, `query_factor`); `QwenConfig::attention_scale` (brain header `attention_scale:
"inv_head_dim"`, `config.json` `attention_multiplier = 1/head_dim`, both written only at muP so every other header is
unchanged; an unknown value refused), set by `Qwen3Trainer::init_checkpoint` from the spec. qwen3's training forward
multiplies the rotated queries by `1/sqrt(head_dim)` (one `grad_scale`) before every attention kernel, and the backward
scales `d_q` by the same factor before the RoPE backward; nothing is dispatched at the standard scale. Refused by name:
the cached decode (`kv_cache`, decode-only builds), the paged engine (`Engine::check_tiers`, which every serving entry
point asks), the GGUF and NPU exports; ouro, qwen35 and qwen35moe refuse a `mup` spec (`InitSpec::refuse_mup_attention`)
since their forwards have no such scale. Tests: `qwen3` `it::mup_attention` (at `head_dim` 16 the factor is a power of
two, so a muP model with its query projection times four equals the standard model bit for bit: loss, log-probabilities,
every gradient, the query gradient at exactly a quarter; the scale changes the loss on the same weights; header and
`config.json` round trips; refusals), `gradcheck` `it::decoder_variants_fd` (muP variant, full and LoRA), `model`
`init_spec::tests::mup_selects_the_inverse_head_dim_attention_scale`. Served (2026-12-23, `pt/switches`): the cached
decode (chunked prefill and decode step, `Qwen::query_factor_step`) and the paged engine (after the query's norm and
RoPE, the engine's `grad_scale` kernel) multiply the rotated queries by the factor; `Engine::check_tiers` and the decode
builds no longer refuse muP (HiRes still). Tests: `qwen3` `it::mup_attention` (the folded muP/standard pair decodes the
same hidden states, and serves the same greedy tokens and log-probabilities through the scheduler, bit for bit; muP on
the standard weights differs). The GGUF and NPU exports still refuse by name.

PT-B17 selective LM-head work, training-efficiency A6 (done 2026-12-23): `model::head_ce::LiveChunks`
(`HeadCe::live_chunks` over the labels as the forward lays them out) and `HeadCe::{forward_steps_live,
backward_steps_live}` record only the chunks holding a supervised token; the caller clears the per-token loss and
`d_hidden` (a skipped chunk's rows are not written). `HeadCe::eliminated_work` prices what was not dispatched (per
skipped row `2 V d` FLOPs for the logits, and in the backward the recomputed logits when there is more than one chunk,
the input gradient and a trained head's weight gradient; the elementwise softmax passes are not counted). Opt-in per
model (`Model::enable_head_skipping`, refused by name by default); qwen3 records a run tape per live-chunk set, refuses
an external head, extra targets, head groups, resident builds and builds without the chunked head, and reports through
`Model::eliminated_work`, which the fit loop sums into `StepWork::eliminated` (the SDK's `step_work`/`work` records
carry it). Tests: `qwen3` `it::head_skipping` (rule 2b step parity over the A2 records, 64-row chunks forced, full
fine-tune: loss, log-probabilities, every gradient and post-step weight inside the old path's band, measured identical;
the eliminated work equals the test's own count of all-IGNORE chunks priced per GEMM; the refusal), `model`
`train::tests::a_steps_work_sums_the_work_each_micro_batch_eliminated`. qwen35 opts in (2026-12-23):
`Qwen35::enable_head_skipping` keeps the batch's live chunks as the labels are written (`write_targets`, at the run
length the forward lays them out) and runs `forward_steps_live`/`backward_steps_live` when a chunk is unsupervised (a
fully supervised batch, an argmax readout or extra targets run what they always ran); refused by name without the
chunked head and on a resident full fine-tune; `ChatTrainer::HEAD_SKIPPING` is true. `ChatFullFineTune::head_skipping`
and the served `full_train` `head_skipping` (in `validate_only`'s answer; the report carries `"head_skipping": true`
only when on) reach `FitOpts::head_skipping` as `Pretrain` does. Tests: `qwen35` `it::head_skipping` (loss bit-equal,
every gradient within 1e-5 of its scale, the eliminated work of the one skipped 64-row chunk priced per GEMM, a fully
supervised batch eliminates nothing, the refusal), `sdk it::from_scratch_research::a_chat_full_fine_tune_skips_head_work_on_request`
(qwen35 trains the plain run's loss within 1e-4, the report states it, Ouro refused at the check). Open: other families
opting in; the overlapped (pipeline) micro-step path reports no eliminated work. The run switch is built (below,
research options through a standard run).

PT-B20 MoE diagnostics (done 2026-12-23): `model::moe_diagnostics` (`MoeProbe` through `Model::moe_probe`,
`MoeDiagnostics<O>` wrapping any objective): per MoE layer router entropy (softmax of the recorded logits, f64), expert
load from the gate the routing kernel wrote, inactive experts, per-expert gradient norm after the step's micro-steps,
dropped tokens against the probe's capacity (qwen35moe has none: 0 by construction); scalars through
`Objective::metrics` (`moe_router_entropy`, `moe_inactive_experts`, `moe_dropped_tokens`, `moe_load_max_share`,
`moe_expert_grad_norm_{min,max}`), the whole step through `MoeDiagnostics::last`. qwen35moe records while asked (a
host read of two `[tokens, experts]` buffers per layer per forward; a layer-streamed build offers no probe). Test:
`qwen35moe` `it::moe_diagnostics` (a zero router: entropy `ln E`, the first `top_k` experts loaded, the rest
inactive with an exactly zero gradient; a random router: entropy inside `(0, ln E)`, gradient zero iff unloaded).

PT-B18 model growth (done 2026-12-23, part): `modelopt::surgery::growth`: `grow_depth` (keep, copy, identity
insertion with zeroed output leaves), `grow_channels` (Net2Net split over declared `ChannelDim`s: MLP width, attention
KV groups with their query heads), `grow_experts` (copies with their router rows over declared `ExpertBank`s),
`upcycle_to_moe` (dense MLPs to banks of identical experts under a drawn router, extra paths zeroed),
`reinit_vocabulary` (rows carried by a declared token map, the rest drawn; ids
remapped), each a `Growth` (change, tensor mapping, `OptimizerMigration`: unchanged tensors carry moments, new or
reshaped ones reset) gathered in a `Lineage` (`brain.lineage/v1`: parent digest, architecture, edits, measured
`Deviation`: max logit difference and mean KL). Function preservation is claimed for identity insertion (equal logits
exactly) and channel splits (within `1e-5` of the largest logit) on a tiny qwen3, and for upcycling a tiny qwen35 into
a qwen35moe (within `1e-4` of the largest logit: renormalized top-k over identical experts, shared-expert down
projection zero), all by `modelopt` `it::growth`; layer copies, expert copies and vocabulary re-initialization report
their deviation. `OptimizerMigration::apply` moves a trained parent's AdamW moments onto the grown model through
`Model::read_moments`/`write_moments` (`it::growth::a_growth_migrates_the_parents_optimizer_state`). qwen3, qwen35 and
qwen35moe declare their growth dimensions (`qwen3::surgery::graph`, `qwen35::surgery::graph`,
`qwen35moe::surgery::graph` over the brain-format checkpoint: MLP channels, qwen3's attention KV groups and layer
stack, qwen35moe's `model::surgery::RoutedExperts`, the text vocabulary; the hybrid decoders declare no layer stack
because a layer's mixer follows from its index), which `it::growth` grows; `Checkpoint::{read_brain, write_brain}`
read and write the trainer's brain-format file. `OptimizerMigration::migrate_file` writes the grown model's moments
(`brain-moments/1`, from a parent's saved training state or moments file) and `FitOpts::initial_moments` starts a fresh
run from them (every optimised parameter at its size, nothing else; ignored by a resumed run, refused with the host
optimizer or ZeRO): `model` `train::tests::a_fresh_run_starts_from_the_moments_file_it_names`, `modelopt`
`it::growth::a_growth_migrates_the_parents_optimizer_state`. A growth is a new run identity: its own resume states
follow as usual. `Pretrain::initial_moments` and the served `pretrain` `initial_moments` (a digest or the action's own
blob, staged into the job's work directory; refused beside `optimizer`/`mup` at the door) reach it (2026-12-23):
`sdk it::from_scratch::a_pretraining_run_starts_from_the_initial_moments_it_names` (first loss equal to the cold run's,
weights not; a file missing a parameter fails naming it; a selected optimizer refused). The default `Pretrain` build
keeps its AdamW moments in the host optimizer of an offloaded store, where the engine path wrote nothing (the file was
checked against the device-held parameters only, an empty list, so it was read and silently ignored): `Model::
moment_params` lists every parameter with moments wherever they live, `Model::{read,write}_moments` reach the host
optimizer (`optim::Optim::host_{read,write}_moments`, `OffloadAdam::{read,write}_moments`), and such a run's own
training state, which holds no moments, is refused naming the first parameter it lacks; `trainjob
it::pretrain_research` (the blob reaches the trainer, `resolved.initial_moments` states the document, door refusals).

PT-B19 research components (done 2026-12-23, part): `model::hires` (outer stream `outer` wide, sublayer at `inner`:
read RMSNorm + `R`, write RMSNorm on the output + `W`, generic over `Fp`; a hand-worked forward golden and every
gradient entry against f64 central differences through a whole sublayer); MoLT options on `model::looped::VisitPlan`
(`arranged(Arrangement::Mirror)` U-shaped core, `with_loop_memory(LoopMemory::SameLayer)` cross-loop KV slots,
`forced(passes)` loop forcing), spec-tested. Ouro takes `loop_arrangement: "mirror"` (`OuroConfig::loop_arrangement`;
the training forward and backward, the cached decode and the paged engine all read the plan): `ouro` `it::decode` holds
the cached decode to the full forward for both arrangements (and the mirrored function differs), `gradcheck`
`it::ouro_fd::ouro_mirrored_core_accumulates_every_pass` checks the shared stack's gradient. Open: qwen3's HiRes opt-in
covers training only (below); Ouro's cross-loop KV memory and loop forcing are
training-side (below); LLAL: the temporary intermediate LM head is PT-B14's `intermediate_head` term (shared head, interval,
removal), so no second head was written here: LLAL on an MoE layer is qwen35moe opting into `Model::set_objectives`
(capability `ObjectiveTerms`), built 2026-12-23: `qwen35moe` `aux_terms` offers the residual terms on a whole f32
training build that keeps every layer on the device (no LoRA, stage, layer streaming or narrow boundaries); after the
forward the terms read the residual entering the named layer and the LM head on the host, the residual gradient is
added (`axpy`) to the stream gradient at that boundary in the reverse sweep, so it reaches every router and expert
below the layer, and the head gradient after the backward; the heads step with the model's AdamW
(`step_objective_heads` for a host optimizer) and their state is part of the exact-resume state. Head and teacher terms
are refused by name. Test: `qwen35moe` `it::llal` (an `intermediate_head` term at layer 4 of 8 on a tiny model:
reported every step with its loss, weight, contribution and tokens; the first forward's loss equal to the control's; on
the first step every per-expert gradient norm of `MoeDiagnostics` in layers 4-7 equal to the control's bit for bit and
every one of layers 0-3 different; the weights trained differ; a head term refused by name).

PT-B19 Ouro loop forcing (done 2026-12-23): `Ouro::new_train_forced(cfg, b, t, init, passes)` builds on
`VisitPlan::forced`: the first `passes` passes run, the exit distribution is over them (the last takes the remaining
mass), and every per-pass buffer (hidden states, gates, logits, losses and their gradients) is sized for `passes`;
every former `total_ut_steps` use in the graph reads the plan's passes. An inference build refuses forcing; a count
outside the plan is refused by name. Tests: `ouro` `it::loop_forcing` (for k = 1, 2 of 3 passes every pass's hidden
state, gate and logits equal the unforced build's bit for bit, and the objective equals a golden computed in f64 on the
host from the unforced build's logits and gates, within 1e-5 relative; refusals), `gradcheck`
`it::ouro_fd::ouro_forced_passes_accumulate_the_passes_they_run`. A `Pretrain` parameter since 2026-12-23 (below); not
a `full_train` parameter.

PT-B19 Ouro cross-loop KV memory in training (done 2026-12-23): `OuroConfig::loop_memory` (`"same_layer"`, written only
when set) puts `LoopMemory::SameLayer` on the plan. Every visit keeps its rotated keys and values in its slot; a visit
with `M` remembered slots (`VisitPlan::memory_slots`) attends over `S = M + 1` sources as one causal attention over an
interleaved `S t`-row sequence (key `(m, j)` at row `j S + m`, the query of position `i` at row `i S + S - 1`, so the
mask is `j <= i` for every source), built from `copy_cols` and the materialized `gqa_fwd`/`gqa_bwd`; the backward gathers
the read-out rows' query gradient, the own keys' and values', and adds each remembered source's into a per-slot
accumulator (cleared before each backward) that the earlier visit adds to its `dk`/`dv` before its RoPE backward. The
released plan dispatches exactly what it did. Refused by name: the cached decode (`Decode::new`), the paged engine
(`Engine` build) and layer-streamed builds. Tests: `ouro` `it::cross_loop_memory` (the last visit's context against an
f64 joint attention over every source's keys and values read from the build, within 1e-5 of its scale, and different
from its own keys alone; pass 0 equal to the released plan bit for bit; refusals), `gradcheck`
`it::ouro_fd::ouro_cross_loop_memory_sends_gradient_to_the_earlier_passes` (directional, unforced and forced to two
passes, and the key and value projections entry by entry on sharpened queries and keys at 4e-4: a backward without the
remembered keys' gradient fails it, mutation-checked). Open: the paged engine and cached decode reading the remembered
pages (not small: a memory visit's query attends over `M + 1` slots' caches under one softmax, which the decode kernels,
one cache buffer per attention, do not express; left refused by name, decided 2026-12-23); the memory visits run the
materialized attention (`S^2 t^2` scores), not the flash kernels. A from-scratch
configuration option of a standard run since 2026-12-23 (below).

PT-B19 HelixLoop loop transition blocks, B-017 (done 2026-12-23, component): `model::helix` (Xiao and Li,
arXiv:2612.24497, read 2026-12-23), generic over `Fp`: per token, from the pass increment `D = h_r - h_{r-1}` and the
summary `s` entering the pass, gainless RMS norms `s^`, `D^`, `x^ = rms(s + D)`, `e = SiLU(W_s s^ + W_d D^)`,
`q = W_q x^`, `k, v = W_k e, W_v e`, `beta = sigmoid(W_b e)`, `o = beta SiLU(q) v + (1 - beta) k`, then
`s_r = s + (1 + tanh(R_g o)) D + R_u o` (Eq. 2-3, Algorithm 1). The definition used where the paper leaves it open
(also in the module docs): one block per pass (`m = 1`: a decoder without an Attention-Residual pool has one block per
pass, so the revised stream and the summary coincide), `q` reads `x^` and `k, v, beta` read `e`, the low-rank skip
`c_t` omitted and the readout reading `o` alone, readouts zero-initialized (the block starts as the identity, exactly),
parameters per pass, no dynamic termination in the block (Ouro's exit gates decide). `VisitPlan::with_transitions`
places a block at every core pass's exit (`VisitPlan::transitions`: pass, entry boundary, exit boundary; a forced plan
keeps the blocks of the passes it runs; off by default, when the plan has none). Tests: `model` `helix::tests` (one
channel worked in closed form for the forward and the update readout's gradient; zero readouts are the identity bit
for bit; every gradient entry of the summary, the increment and all eight weights against f64 central differences;
refusals), `looped::tests::transition_blocks_sit_at_every_pass_exit`.

PT-B19 HelixLoop blocks in Ouro's graph (done 2026-12-24): `OuroConfig::loop_transition_rank` (`config.json`
`loop_transition_rank`, written only when set; the plan's `with_transitions`) adds `transitions.{pass}.{w_s,w_d,w_q,
w_k,w_v,w_b,r_g,r_u}.weight` for every pass to `param_list`, drawn by the init (readouts zero, the rest hidden),
declared hidden matrices in `param_roles`, and stated in `ChatTrainer::build_options` when set. The device form
(`ouro::model::transitions`) is the host module's step for step: the pass reads `s` (the embedding for pass 0, the
previous pass's normed output after: what its first layer reads) and ends on `h`; three gainless norms (the shared
`rmsnorm` kernels over a gain of ones), the GEMMs through the model's linear, `silu`, and four new WGSL kernels
(`helix_mix`, `helix_mix_bwd` writing two of its four gradients per dispatch for the 8-buffer limit, `helix_update`,
`helix_update_bwd`, cost formulas registered). The final norm, the exit gate, the head and the next pass read the
block's output. The backward recomputes the block and returns `dh = dD + dx` into the pass's last boundary and
`ds = dout + ds_norm - dD` into the previous pass's `dhs` (pass 0's into the embedding's gradient after the first
pass's layers). The training forward and backward, the full forward and the cached decode (`Decode`, which keeps the
embedding for pass 0's block) run it; a released configuration dispatches exactly what it did. Refused by name: the
paged engine (`Engine` build) and a layer-streamed build. Tests: `ouro` `it::loop_transitions` (with live readouts
every pass's block output equals `model::helix::forward` in f64 on the read-back `s` and `h` within 1e-5 of its scale,
and the final norm reads it; as drawn the loss and every pass's logits equal the released model's within rounding and
AdamW then trains the readouts and lowers the loss; the cached decode equals the full forward at every position and
pass; refusals), `it::param_roles::transition_blocks_*` (roles cover the trained tensors, Muon trains),
`config::tests::tiny_round_trips_and_validates`, `gradcheck` `it::ouro_fd::ouro_transition_blocks_match_finite_differences`
(directional over the whole graph, and every block weight of the first and last pass entry by entry, live readouts).

PT-B19 qwen3 opts into HiRes (done 2026-12-23): `QwenConfig::hires` (outer width; inner = `d_model`; brain header
`hires_outer_width`, written only when set; a `config.json` naming it is refused) widens the residual stream, the
embedding, the final norm and the head (`residual_width`); every layer adds `blocks.L.hires_{attn,mlp}.{read_norm,read,
write_norm,write}` (`model::hires::param_list`) to `param_list`, drawn by the init (norms one, the write a residual
projection) and declared as hidden matrices in `param_roles`. The forward tape reads each sublayer's input through the
read norm and projection and writes its output through the write norm and projection before the residual add; the
backward recomputes them (the MLP's down projection and write norm too) and differentiates write, sublayer, read in turn
(`hires_{read,write}_{steps,bwd}`, the decoder's own `rms_step`/`rmsnorm_bwd`/`proj_bwd`). A one-width build dispatches
what it did. Refused by name (`QwenConfig::check_one_residual_width`): the paged engine (`check_tiers`), the cached
decode, LoRA, quantized tiers and boundaries, pipeline stages, resident builds, a second model's hidden or residual
gradient and objective terms, the `transformers`, GGUF and NPU exports. Tests: `gradcheck`
`it::decoder_variants_fd::hires_streams_match_finite_differences` (every tensor directionally at a 1.25e-3 step: the
write norm makes the loss sharply curved along `wo` as a whole, a 5e-3 step misses by 1.48 while each entry alone
agrees to 1.1e-3; read/write norms and projections, `wo` and the final norm entry by entry), `qwen3` `it::hires`
(header round trip, tensor shapes, init, roles, AdamW lowers the loss, refusals). `init_model`/`Pretrain` take it
since 2026-12-23 (below).

PT-B19 HiRes serving and export (done 2026-12-24): the cached decode carries the streams: `decode_steps_at` reads each
sublayer's input through `hires_read_steps` and writes its output back through `hires_write_steps` at one row as the
batched forward does, the residual adds and the final norm run at the outer width, `step`/`decode_logits` return the
outer-width hidden state and its logits (the head was already sized by `residual_width`), the chunked prefill runs the
batched layers (`Attend::Cache`, which already carried the streams) and copies its last row through the write scratch,
and a decode-only build is no longer refused. The `transformers` export writes brain's `hires_outer_width` into
`config.json` and the stream tensors as `model.layers.N.hires_{attn,mlp}.{read_norm,read,write_norm,write}.weight`
(`hf::LEAVES`, the embedding, final norm and head at the outer width in `hf_shape`); `hf::decoder_config` builds the
HiRes decoder from it (a non-positive width refused) and a stream tensor without the field is an unknown tensor. No
`transformers` class implements it: the directory is brain's to read back. Tests: `qwen3` `it::hires::
the_cached_decode_carries_hires_streams` (token steps, a chunked prefill then a step, and a decode-only build: every
position's logits within 1e-4 of the full forward's, stream tensors moved off their drawn values),
`it::hires::a_hires_checkpoint_round_trips_through_a_transformers_directory` (F32: the field, the configuration, every
tensor bit for bit and the reloaded model's logits equal to the training forward's bit for bit). Still refused by name,
with the reason: the paged engine (its batched decode kernels and page pools are built around one stream width through
every layer; widening them is engine work, not a seam), LoRA (not attempted here: the LoRA build and its adapter
files are written around one width, and whether the stream projections take adapters is undecided), the GGUF export (no llama.cpp architecture reads the streams)
and the NPU export (its whole-graph decoder topology is one width). The SDK's `init_model`/`export_checkpoint` still
write a HiRes model as the brain checkpoint (unchanged; the `transformers` directory is `qwen3::export::export_hf`'s).

PT-B17/PT-B19 research options through a standard run (done 2026-12-23, `pt/switches`): `FitOpts::head_skipping`
(the fit loop asks `Model::enable_head_skipping` only when on, so a default run dispatches what it did) and
`FitOpts::loop_passes` (the trainer builds the forced model, `Ouro::new_train_forced_with`, and the fit loop holds the
build to it through `Model::loop_passes`, so a trainer that ignores the field is refused by name), both in the resume
fingerprint only when set (a default state's fingerprint is unchanged: `model --lib train::tests::
research_options_are_in_the_fingerprint_only_when_set`); `ChatTrainer::{HEAD_SKIPPING, LOOP_FORCING}` refuse by name
before anything is read, `ChatTrainer::build_options` states what a checkpoint's configuration builds (Ouro
`total_ut_steps`/`loop_arrangement`/`loop_memory`, qwen3 `hires_outer_width`/`attention_scale`) as `resolved.build`.
`Pretrain::{head_skipping, loop_passes, mup}` and the served `pretrain` params of the same names; `resolved` states each.
muP's learning rates: `Pretrain::mup` reads the base's `init.json` (refused without muP widths or with a tied head) and
runs the run's optimizer (AdamW at `weight_decay` by default) with role groups head/hidden_matrix/router/expert at
`base_width / width`, which is exactly the per-tensor `lr_scale` the initialization recorded (asserted parameter for
parameter); a group the caller already gives one of those roles is refused. Ouro's cross-loop memory and arrangement
and muP's initialization and attention scale come from the from-scratch configuration (`ModelInit::config`/`init`,
served `init_model` `config`/`init`). HiRes from nothing: qwen3's `init_checkpoint` reads `hires_outer_width` beside the
`config.json` spelling and writes a brain checkpoint (`model.brain.safetensors`, card family `qwen`) instead of a
`transformers` directory (unchanged without it), and `export_checkpoint` exports a HiRes model as the brain checkpoint
it trained. Tests: `sdk it::from_scratch_research` (default run states every option at its default; head skipping
trains the plain run's loss within 1e-4; Ouro forced to two of three loops over cross-loop memory trains other weights
than unforced, resumes bit-identical, and its state is refused by an unforced run; muP per-tensor rate scales equal the
init record's; a HiRes qwen3 initialized, pretrained with held-out evaluations, resumed bit-identical, exported with its
header and scored through `TextScoring`; refusals by name), `trainjob it::pretrain_research` (served `init_model` builds
Ouro memory, HiRes and muP; `pretrain` takes `loop_passes`, `head_skipping`, `mup` and states them; door refusals).

PT-B26 Nestor (done 2026-12-23, component): `model::nestor`: per query its own coarse group, the `keep_coarse`
earlier groups whose mean key scores highest and inside each the `keep_fine` best fine blocks (hard routing, ties to
the earlier block); attention over the kept tokens, the sparse backward touching only them; `dense_reference` (dense
causal attention under the selection's mask) and `Cost` (routing and attention dot products executed against the
dense causal count). Tests: `model` `nestor::tests` (sparse equals the dense masked reference to 1e-12 and keeping
everything is dense causal attention; under 0.6 of the dense dot products on 48 tokens; every gradient entry against f64
central differences with the routing held).
Done (WP-01, WP-10, run control):
- PT-B01 (2026-12-22): `Pretrain` takes `train_precision`, `data_parallel` and `stages` through the checks a chat full
  fine-tune runs (`full_finetune::FullLayout`, one implementation for both), refused before the corpus is read; it
  prices a rank with the shared `sharded_footprint_of`/`pick_sharding` (`Pretrain::footprint`, `sharding_plan`) and
  answers `Pretrain::check`. Served `pretrain` takes `train_precision`, `cards`, `job`, `sharding`, `validate_only`
  through `full_train`'s helpers (`parallel::Spread::sharding`, `sharding_param`, `consolidate::train_precision_of`)
  and trains as ranks via `train_as_ranks`. Tests: `sdk it from_scratch::pretraining_trains_as_data_parallel_ranks_*`
  (two in-process ranks hold bit-identical weights and optimizer state, differ from one rank),
  `trainjob it pretrain::pretrain_on_two_cards_*`. Found: ouro's full trainer does not expose its gradients to a
  data-parallel reduction (`tok.weight: this model does not expose its gradients for a reduction` at step 1), so
  `Pretrain`/`full_train` of ouro as ranks fails at its first step instead of being refused at the door; open below.
  The served multi-card suites (`full_cards`, this one) need the host's cards hidden (`CUDA_VISIBLE_DEVICES=""
  VK_ICD_FILENAMES=/nonexistent.json`) on a machine with one visible GPU.
- PT-B02 (2026-12-23): `model::runctl::RunLedger` (attempted, applied, skipped_nonfinite, forwarded and loss
  tokens, loop seconds, `counted_from` for a state written before it, `scope` run/rank) rides every `StepReport`,
  the `FitReport` and the exact-resume state (`ledger` key, absent on older states). `PretrainOutcome` carries
  `resolved` (also from `Pretrain::check` / `validate_only`), `ledger`, `step_work`, `report()`; the served report
  gains `resolved`, `updates`, `tokens` (now an object; breaking, in CHANGELOG), `work`; every training step frame
  gains `work` and `updates`. Tests: `model --lib train::tests::a_non_finite_loss_or_gradient_is_never_applied`
  (forced non-finite step reported skipped), `runctl::tests`, `sdk it from_scratch::a_pretraining_run_with_every_default_*`,
  `trainjob it pretrain::a_created_model_*`. In a data-parallel run the token totals are this rank's (`scope: rank`). `resolved.optimizer`/`schedule` state a selected spec's own document (`spec`); the per-tensor groups of
  `optimizer::resolved_json` need the model's roles, resolved inside the fit loop, and are not in `resolved` yet: open.
- PT-B03 (2026-12-23): `model::runctl::Budget` on `FitOpts::budget` (not in the resume fingerprint: a resumed run
  may take another budget; its spend is the ledger's, which the state carries) stops `fit_controlled` at the first
  step boundary past `max_tokens` (forwarded) or `max_seconds` (loop seconds by `FitOpts::clock`, an injectable
  `RunClock`), completed and exported, the stop in `RunLedger::budget_stop` with its overshoot. A data-parallel
  budgeted run all-gathers each step's token counts and rank 0's seconds so every rank stops after the same step
  (and its totals become `scope: run`). SDK `Pretrain::max_tokens`/`max_seconds`/`clock`; served `budget`. Tests:
  `runctl::tests::a_budget_*`, `sdk it from_scratch::a_pretraining_budget_*` (owned clock, no sleeps) and the
  two-rank budget in `pretraining_trains_as_data_parallel_ranks_*`, `trainjob it pretrain::pretrain_on_two_cards_*`.
- PT-B24 (2026-12-23): `modelcost::train_pricer` (qwen3: forward and backward of the training build, probes of 0, 1
  and 2 layers on the host CPU backend, checked affine, extrapolated) feeds `sdk::work_ledger::Pricing`: per run
  forward, backward, evaluation (`calculated`, or `estimated` below full kernel coverage), optimizer (AdamW at 12
  operations a parameter, `estimated`), recompute and diagnostics, each `unknown`/null where nothing prices it, and
  `six_nd`; `hardware` is `perf::env::Env` without the working tree's commit. Test:
  `sdk it from_scratch::a_pretraining_report_prices_every_operation_and_names_the_hardware` (qwen3 priced, priced
  work within 0.5-1.5 x 6ND on the tiny model). Training pricers for ouro (its loops and exit heads; probes of 1-3
  layers), qwen35 and qwen35moe (each layer kind priced alone: an interval of 1 makes every layer full attention, a
  larger one every layer Gated DeltaNet; the stack is the empty build plus each kind's count) (2026-12-23); the MoE
  trainer runs each expert over the rows its routing reads back, which a dry pass reads as zeros, so the routed
  experts are priced from their shapes for the `top_k` a token visits (`moe_routed_experts`: `6 d moe_ff` per routed
  row forward, twice that backward; bytes not counted). Each step's progress carries its priced work
  (`FineTuneProgress::flops`: forward and backward of its rows, a recomputed forward, its update) and the served step
  frame `work.flops`; the steps sum to the run's. Tests: `modelcost` lib `pricers::tests::a_training_pricer_equals_a_
  whole_dry_pass_of_the_stack` (exact on stacks small enough to record whole) and `priced_training_work_is_within_a_
  stated_tolerance_of_six_n_active_d` (width 256, rows of 64: within 0.8-1.25 x 6 N_active D, the input embedding
  excluded, a mixture's idle experts excluded, ouro's blocks and head once per loop and its rule 8 N D because its
  backward replays every block's forward), `sdk it from_scratch::a_pretraining_report_prices_every_operation_*` (all
  four from-scratch families priced, per-step figures summing to the run's; ricursive unknown, null per step). huginn
  (2026-12-23, `pt/switches`): `pricers::train_huginn` prices the prelude, core and coda groups each from probes of 1-3
  of its blocks beside one of each other group (the core at `mean_recurrence` steps), exact against a whole dry pass of a
  2/3/2 stack and within 0.8-1.25 x 6 N_active D (core and adapter counted per recurrence, the tied head once) in
  `pricers::tests`, and priced by the SDK test with the other four; qwen3 with HiRes streams is priced from whole stacks
  of 1-3 layers (a pipeline stage cannot carry them), exact against a whole pass. Open: a `measured` figure needs device
  counters (GPU).
- PT-B16 (2026-12-23): `model::runctl::RunControl` on `FitOpts::control` (a shared handle; `send` numbers and
  merges `ControlUpdate`s: `lr_scale`, `checkpoint_now`, `stop_after`, `domain_weights`) is applied at the next step
  boundary, rank 0's view broadcast to a group; `RunLedger::control` (`AppliedControl`: settings in force and every
  update with the step it took effect after, refused ones with the reason) rides the resume state, so a resumed run
  under a fresh handle keeps the scale. `Objective::set_domain_weights` refuses by default until a weighted-domain
  source takes it (PT-B05). SDK `Pretrain::run_control`; report `control`. Tests:
  `model --lib train::tests::run_control_applies_at_step_boundaries_and_resumes_with_the_run`,
  `sdk it from_scratch::a_pretraining_run_is_steered_through_its_control_handle`. Open: no served control action
  (an orchestrator steers an SDK run today; a served `pretrain` would need a control endpoint keyed by its run).

- PT-B28 (2026-12-23): ouro's trainable model writes a reduced gradient back into its parameter store
  (`Model::write_grad`; a layer-streamed build's layers, which keep no gradient past their window, refuse by name), so
  its full-parameter trainer reduces through the shared loop's `reduce_grads_weighted` like qwen3's. Test:
  `sdk it from_scratch::ouro_pretrains_as_data_parallel_ranks_with_bit_identical_replicas` (two in-process ranks:
  weights and optimizer state bit-identical, different from one rank on the whole stream).

PT-B26 Nestor in a family (done 2026-12-23): gpt2's trainer takes `Gpt::enable_nestor(gpt2::nestor::NestorRouting)`:
each layer's forward submits the device steps up to its packed q|k|v, runs every `(sequence, head)` through
`model::nestor::forward` on the host (`gpt2::nestor`), writes the context back and continues; the backward submits down
to the context gradient, runs `model::nestor::backward` under the forward's selections, writes the packed `d_qkv` and
continues (the layer graph was cut into `layer_attn_{in,core,out}` and `layer_backward_{to_ctx,from_qkv}` parts the
dense path still runs in its one recorded pass, unchanged). `Gpt::nestor_cost` reports the routing, forward and
backward attention dot products executed beside dense causal attention's count. Refused by name: any device but the
CPU (host math), recompute and streamed builds, pipeline stages, and the dense cached decode and `logits_all` of a
Nestor build. Tests: `gpt2` `it::nestor_attention` (a routing keeping every block trains three AdamW steps as the
dense device kernels within the binary32 bound of the step's longest reduction; a sparse routing executes fewer dot
products than dense, routing included, differentiates exactly what it attended and trains; refusals). Open: a WGSL
kernel (so a GPU runs it and it can be tuned), the selection's index tensors on the device, Nestor in qwen3/ouro, and a
CLI/served switch.

Served contract, integration pass (2026-12-23, `pt/served`):
- PT-B27 milestone checkpoints: `model::Publication::at` hands the weights over after named step counts (beside
  `every`); `brain::Pretrain::checkpoint_at(CheckpointAt {steps, tokens, score})` turns token milestones into steps
  (`batch x block x grad_accum x world` a step), exports each through `FullRun`'s versions into `milestones_dir`
  (the run record's `milestones/` for a resumable served run, so a resumed attempt publishes the ones an earlier one
  kept) and lists `MilestoneCheckpoint {step, tokens, flops, weights_digest, scored}` (FLOPs from
  `work_ledger::Pricing::training_flops`). Served `checkpoint_at` publishes each, installs it as
  `<install_as>-step-<N>` (a fork base, a new run identity) and, with `score`, scores the held-out texts under it
  (`scored.domains` totals and a published `brain.text-scores/v1` file). Tests: `model` lib
  `train::tests::weights_are_published_at_the_milestone_steps_a_publication_names`, `trainjob`
  `it::pretrain::milestone_checkpoints_are_published_installed_scored_and_forked_from` (steps and tokens milestones,
  FLOPs linear in steps, last milestone equals the final weights, a fork's `base_digest` is the milestone's weights,
  scores agree with `score_text`, door refusals).
- `score_text` / `brain::TextScoring`: per-token log-probabilities through the full-parameter build's own forward
  (`ChatEntry::score_texts`, `TokenObjectives::batch_token_logprobs`), the separator as context, long texts in
  consecutive windows (every token once); 256 texts and 1 Mi tokens a job; totals inline, per-token values in a
  published `scores.json`. Test `trainjob` `it::score_text` (agrees with `brain::score_tokens`, the inference
  forward, within 1e-3; door refusals). Families without per-token log-probabilities (ouro) are refused by name.
- `tokenize_corpus` / `brain::TokenizeCorpus`: JSONL records now take a `domain` (`data::text_record::parse_record`;
  `text` when absent) and `from_scratch::encode_jsonl` declares the domains in first-seen order (unchanged bytes for
  a corpus without domains); the corpus directory is published as a checkpoint-format manifest, and `pretrain`
  stages a `data.train` digest that is such a manifest as the directory (`tokenize::stage_token_corpus`).
- PT-B05 `mixture`: `model::FitOpts::mixture` (`DomainMixture`, in the resume fingerprint) makes `CausalLmFit` draw
  through `causal_lm_mixture`; SDK `Pretrain::mixture`, served `mixture` + `mixture_exhaustion` (default `repeat`).
- PT-B17 served `init_model` takes `init` (`InitSpec`, validated) and an imported `tokenizer.json`
  (`tokenizer_file_digest` or blob), exactly one of it and a corpus.
- PT-B02 `resolved` states every declared setting by its param name (`lr`, `min_lr`, `warmup`, `weight_decay`,
  `grad_clip`, `objectives`, `mixture`, `checkpoint_at`; served adds `base`, `teacher`, `cards`, `job`,
  `mixture_exhaustion`) and `resolved.optimizer.groups` from `FitReport::optimizer_groups` (the host optimizer's
  `resolved_json`). Test `trainjob` `it::pretrain::a_tokenized_corpus_trains_by_its_manifest_under_a_domain_mixture`
  (idempotent tokenize, pretrain by manifest digest, requested/delivered shares, resolved groups, refusals).
- Served utility probe (2026-12-23): `pretrain` `utility` (`{candidates, target, every, sketch_dim}`, its own
  blobs `utility_candidates`/`utility_target`, kept out of the `data` document every other action shares) runs
  `Pretrain::utility_probe`; the report's `utility` lists each measurement with its step. Bounded at 256 candidates
  and 8 measurements. Test `trainjob` `it::pretrain::a_utility_probe_measures_the_candidates_as_the_run_trains`
  (steps 0, 2, 4; the probed run's weights equal the unprobed run's; refusals).
- PT-B29 mechanistic probes (S-021, 2026-12-24): `model::probes` holds the measurements as host math with documented
  definitions and f64 oracle tests (induction-head score on a repeated random sequence, attention entropy and pattern
  summaries per layer and head, layer-wise logit-lens loss, linear CKA, activation mean/std/kurtosis/dead fraction,
  weight spectra with stable and effective rank, per-layer gradient norms, expert utilization). qwen3 offers the
  captures through `Model::probe_seams` in an eval pass only; the training path is untouched. SDK
  `MechanisticProbing`, served `probe` (at most 64 texts, 64 induction rows, 1024 positions; refused by name past a
  bound) and `pretrain` `probes` (`{every, induction_rows}`, at most 8 passes, off by default; the report's `probes`
  lists each pass with its step and cost). Tests: `model` `probes::tests::*`, `qwen3` `it::probes`, `trainjob`
  `it::probe`, `api_conformance.bats` (door refusals). Open: seams for the other families; a GPU run of the probe.
- PT-B14 ensemble teacher (2026-12-23): `hostmath::objective::ensemble_logits` (`tau log(mean_m softmax(z_m /
  tau))`, a log-sum-exp over members, whose softmax at `tau` is exactly the members' mean) stands for the teacher's
  logits in every distillation form when `TeacherOutputs::members` is non-empty; `ObjectiveSpec::check_ensemble`
  (needs `distill`, refuses `hidden_align`, at most `MAX_ENSEMBLE` = 8); `FitOpts::teacher_ensemble` through
  `Model::set_objective_ensemble` (default refuses; qwen3 builds each member forward-only like the first teacher).
  SDK `Pretrain::ensemble_teachers`, served `ensemble_teachers`. Tests: `model` `hostmath::objective::tests::
  an_ensemble_is_one_teacher_*`, `gradcheck` `it::objectives_fd::the_total_objective_with_an_ensemble_teacher_*` (the
  total objective with a three-teacher target, each distillation form, against f64 central differences to 1e-6),
  `trainjob` `it::pretrain::a_distill_term_learns_from_an_ensemble_of_teachers` (the teacher twice is the teacher,
  another member changes the target, refusals). Open: ouro and the other families opting in; a cached ensemble target.
- `brain train pretrain` (2026-12-23): the served `pretrain` action run in-process through the training workload by a
  job launcher's worker (`crates/cli/src/pretrain_job_cli.rs`), under an attempt-directory contract:
  `progress.json` (`{step, seconds, saved_step, completed}`, rewritten whole at each step frame; `saved_step` the
  last multiple of `checkpoint_every` reached, or the resumed state) and `report.json` in the attempt directory, the
  run record and resume state in the run store beside the attempts (`--artifact-store`, default `../brain-store`).
  Tests: `brain-cli` `pretrain_job_cli::tests` (progress from step frames, the whole-file write, the flags). Open:
  commit manifests per saved state in the launcher's format are the launcher's; no end-to-end CLI test runs a real
  job (needs a built binary).
- PT-B16 served run control (2026-12-23): on the job surface, not as an action (an action invocation carries no job
  id and is not owner-scoped): the job's inbox (`capability::inbox`, the owner-scoped channel `records`/`finish`
  already use) takes `control` input, `POST /v1/jobs/{id}/control` and D-Bus `Input(job, "control", ...)`.
  `trainjob::run_control` answers it on a thread of the running `pretrain` (said at admission with `will_read`, so a
  control sent while queued waits), mapping `domain_weights` by name onto the mixture's domains and sending through
  the run's `RunControl` (`version`, `send_if`: an update on top of a stale version is a 409 with the run's version).
  `CausalLm::set_domain_weights` reweights a mixture run mid-run (`RecordSource::reweight`: the round robin restarts,
  shares hold within one record from the change, walks keep their place, the weights in force in `SourceState`'s
  `weight_bits`). Tests: `data` `it::batch_sources::a_mixture_reweighted_mid_run_*`, `model` `runctl::tests::
  an_update_sent_on_top_of_a_stale_version_*`, `trainjob` `it::pretrain::a_running_pretrain_is_steered_*` (scale,
  reweight, conflict, refusals, stop, gone after the end), `apiserve` `capabilities::a_jobs_input_*` (the route is
  owner-scoped and keyed).

Every item below has a CPU acceptance test (tiny models, `BRAIN_DEVICE=cpu`); hardware qualification of
the same mechanism is listed under "Needs a GPU run or hardware".

Done (WP-02 token data, data part of WP-09):
- PT-B04 `brain.token-corpus/v1` (`data::token_shard`, `docs/reference/token-corpus.md`): `CorpusWriter`
  (into `<dir>.tmp`, renamed on finish; bytes independent of ingestion chunking), `TokenCorpus::open`
  (structural and tokenizer-digest refusal naming file and field) and `verify` (digest and vocabulary range,
  bounded chunks); `TokenDataset::from_corpus` reads spans on demand, resident token bytes bounded by one row
  (`peak_resident_bytes`). Tests: `data` `it::token_shards`. The document index is held in memory
  (64 bytes a document, at most 2^26 documents): a lazily read index is open below.
- PT-B05 `data::batch_source::RecordSource` below `CausalLm`: sequential, uniform (counter-based), shuffled
  epoch (`epoch_order`, the old `EpochOrder` moved byte for byte), weighted domain (`Mixture`: smooth weighted
  round robin, delivered within one record of the requested share at every prefix; `Exhaustion::{Error,
  Repeat, Renormalize}`, never a substitution) with a `SourceState` that replays exactly; `CausalLm` draws
  through it (`causal_lm_mixture` for a corpus's domains; an exhausted mixture aborts the step naming the
  domain). Tests: `data` `it::batch_sources`, `model` `train::tests::a_mixture_run_*`; the existing resume and
  shard tests unchanged.
- PT-B06 `Pretrain` (and the served `pretrain`) encode JSONL a document at a time into a token corpus (or take
  a corpus directory as `corpus`/`held_out`) and train windows of at most `block` tokens that never cross a
  document (`load_corpora`, `train.corpus.json`); the resume identity records `"documents": "windows/1"`.
  Equality against separate-document runs on qwen3 and ouro: `sdk` `it::pretrain_documents`. Packed rows with
  segment masks stay `Inkling2Train`'s (qwen3/ouro still refuse `reads_packed_rows`): windows were chosen for
  them, see open items.
- PT-B07 exposure ledger (`model::exposure`): forwarded, loss, update, discarded, unique tokens, per-domain
  loss/trainable/epochs/delivered vs requested share, per-document loss tokens; `StepReport::exposure`,
  `FitReport::exposure`, `PretrainOutcome::exposure`, the served report's `exposure` and `corpus_revision`;
  carried in the cursor of a corpus run so a resume continues it (`complete: false` after a resume from a state
  without one). Test: `model` `train::tests::the_exposure_ledger_accounts_for_every_trained_token`.
- PT-B23 (data part) `RankPartitioned`: rank `r` of `world` trains global positions `n % world == r`; over each
  shuffled epoch every record is trained by exactly one rank (`it::batch_sources`), and `CausalLm`'s sharded draw
  is this source.
- PT-B23 ring all-reduce (2026-12-23): `model::RingCollective`, a `Collective` over sealed TCP formed over the
  job's star; chunk `c` is summed from rank `c + 1` around the ring, a fixed order the loopback test holds bit for
  bit against an oracle written from that definition (2-5 ranks, lengths that do not divide the world, an element
  whose ring sum differs from the rank-order sum), plus gather, broadcast and prompt failure of every rank when one
  disagrees or aborts (`model` lib `ringcollective::tests`). A job selects it with its plan's `host_reduce: "ring"`
  (additive: a plan without the field reduces through the star and keeps its bytes; ranks that disagree are refused
  at join), formed by `JobContext::job_collective` over the star (`job::tests::a_plan_selects_the_ring_*`).
- PT-B23 resharding and per-rank generator state (2026-12-23): `zero::read_logical_in` reads a step's shard files
  from each rank's own directory (the fit loop's per-rank state layout) as well as one shared one;
  `LogicalState::digests` (`sha256` of every logical master/moment tensor, layout-free) and `extras` (every saved
  rank's `extra`); `ZeroOptimizer::restore_from` takes the directories, gives each rank its own `extra` back on an
  unchanged layout and rank 0's after a reshard. Test `model` `it::zero_shard::
  a_pretraining_checkpoint_reshards_between_two_and_three_ranks_and_each_rank_continues_its_draws`: digests equal
  after 2 -> 3 and 3 -> 2, every new rank holds the saved master, and a resume at two ranks whose gradients are drawn
  from per-rank generators ends bit-identical to the uninterrupted run. The fit loop's resharded resume (2026-12-23):
  `FitControl::reshard` (`jobfault::Reshard`: the previous run's generations directory, its world and its plan
  identity, handed to the restart) makes a restart at another world size a deliberate reshard. While the new world has
  no generation of its own, `Generations::resharded` finds the previous run's newest generation of the same job at that
  world and plan (rank 0's manifest, broadcast), each new rank verifies the file of the previous rank it continues
  (`jobfault::reshard_source`, contiguous blocks since 2026-12-24), the state's identity is checked with the previous world in it, a ZeRO state is read from every
  previous rank's off-device directory (`ZeroOptimizer::restore_from`), and the stream continues from its one global
  position in the new world (the exposure ledger then starts incomplete). Without a reshard a state of another world is
  refused as before; a reshard naming a world or plan with no generation is refused by name, never started over; a
  resident or offloaded state is refused (a reshard reads replicated or optimizer-sharded state). Test: `qwen3`
  `it::pretrain_faults::a_pretraining_job_resumes_at_another_world_size_only_as_a_deliberate_reshard` (two processes
  stop after step 3, three processes refuse a reshard naming three, then reshard from two: no earlier step applied
  again, every later step committed at three ranks, replicas bit-identical). SDK and served (2026-12-23, `pt/switches`):
  `DataParallel::reshard_from(previous_state, previous_world, previous_plan)` hands every SDK trainer's fit loop the
  reshard (`FitControl::reshard` through `FullRun`, the LoRA, preference and distillation runs); refused by name for a
  previous world under two, the same world, a launched job's rank naming no previous plan (and an in-process rank naming
  one) or a plan of another world. The served `pretrain` opens its run through `runs::open_resharding`: a record keeps the
  request identity less `cards` (`across_layouts`, absent from older records, which are never resharded), and a
  resubmission that changes only `cards`, on one server, two or more ranks to two or more, at the same named `sharding`
  (not `parameters`), continues as a reshard: the record takes the new layout and identity, the state moves to
  `state-r<N>.safetensors` (a world never starts over another world's generations) and the ranks get the path and world
  of the layout that last committed a generation (`Run::reshard`; a layout that committed nothing hands its own source
  on, and a return to the committing world resumes that state plainly); completion removes every layout's state. Tests: `sdk it::pretrain_reshard`
  (two in-process ranks stop after 3 committed steps; three resume them only as a reshard, refusing a plain resume and a
  reshard naming four; resumed at 3, 6 applied, replicas bit-identical), `trainjob` lib `runs::tests::a_resharding_run_*`,
  `it::pretrain_research::a_resumable_pretraining_run_reshards_onto_another_count_of_cards` (a run opened on 2 cards and
  resubmitted on 3 is handed to the ranks' reshard, which refuses by name with nothing committed; another sharding refused;
  the served continuation itself is not tested deterministically: a multi-card run's cancellation lands after a step its
  frames do not pace). A multi-server `job` changing its world and `full_train` resharding: built 2026-12-24 (B-034,
  below).
- PT-B23 data-parallel equivalence and failure injection for a pretraining step (2026-12-23): two ranks, each
  training one record (1 and 5 supervised positions) and weighted by its supervised positions in the reduction (the
  fit loop's `reduce_grads_weighted`), apply the gradient one model training both records applies, within 1e-4
  relative (`qwen3` `it::accumulation_normalisation::data_parallel_ranks_with_unequal_token_counts_*`). A two-process
  qwen3 pretraining job over a token corpus (causal-LM document windows, each rank its shard) loses a rank inside the
  all-reduce, after the vote, and after its state is durable but before the commit: the survivor exits 75 without
  applying an unagreed step, the newest committed generation is the step before with equal, verifying files on both
  ranks, and the restarted job ends on the uninterrupted run's weights bit for bit (`qwen3`
  `it::pretrain_faults`, the shared `conformance_faults` harness).
- PT-B23 matrix rules under optimizer-state sharding (B-028, 2026-12-24): `optimizer::TensorOwnership` gives every
  trained tensor whole to one rank (largest first, each to the least-loaded rank, ties to the lower rank: a pure
  function of the sizes and the world); `HostOptimizer::new_owned` keeps rule state for the owned tensors only and
  `step_owned` updates them from the reduced gradients every rank holds, then each owner broadcasts its updated values
  and every rank writes them back. A host state saved under ownership records it and resumes only on that layout. The
  fit loop builds it for `Sharding::Optimizer` with a selected rule; gradient and parameter sharding refuse a selected
  rule by name (their flat slices cut a matrix Muon orthogonalizes whole); diagnostics are refused under ownership.
  Tests: `model` lib `optimizer::tests::owned_tensors_updated_on_their_rank_and_broadcast_equal_the_unsharded_step`
  (two in-process ranks, Muon plus AdamW groups, three steps: equal to one optimizer updating everything), `sdk`
  `it::pretrain_ranks::muon_under_optimizer_state_sharding_*` (through `Pretrain`, within the reduction band of the
  replicated group, ranks bit-identical, gradient sharding refused).
- PT-B23 data-parallel pretraining beyond qwen3 (B-025, B-027, 2026-12-24): qwen35 and qwen35moe implement
  `Model::write_grad` (qwen35 into its resident state or the store; qwen35moe refuses a tensor streamed through a
  layer window by name), so their gradients reduce over the group. `sdk` `it::pretrain_ranks` trains each as two
  in-process ranks through `Pretrain` (weights and optimizer state bit-identical, unlike the single process over the
  whole stream) and pretrains a ZeRO-1 and a ZeRO-2 group end to end, landing within 1e-5 relative of the replicated
  group.
- Exact resume compares a saved header with the value it would read back (`checkpoint::st::as_stored`), not the value
  built in memory (2026-12-24): serde_json parses floats exactly only when a crate in the build enables
  `float_roundtrip`, so a binary without one (the `qwen3` test binary) refused its own state of a run with AdamW's
  beta2 0.999 one ulp away. The B-035 fault test is its regression.
- PT-B23 host-star all-to-all (B-030 part, 2026-12-24): `NetworkCollective::all_to_all_v` packs a rank's parts with
  their lengths into one payload, the coordinator regroups them by destination in sender order and returns each
  worker its own (two frames per worker per op; a payload whose lengths do not add up is refused); a job's
  `HostGroup` routes every all-to-all through the star, ring plans included. Test: `model` lib
  `netcollective::tests::net_all_to_all_delivers_each_part_to_its_rank_in_sender_order` (three loopback ranks, empty
  parts included, equal to the in-process transport). The expert-parallel backward exists (`moe::ep::moe_ep_bwd`).
- PT-B23 expert-parallel training of qwen35moe (B-030 CPU part, 2026-12-24): `Model::set_expert_parallel` hands a
  training build a `moe::ep::ExpertParallel` group (`FitOpts::expert_parallel`, set by the fit loop after
  `check_expert_parallel`); qwen35moe's training forward then runs its routed experts through `moe_ep_fwd_train` and
  its backward through `moe_ep_bwd` (`qwen35moe::model::expert_parallel`), rank `i` computing expert shard `i` for
  every rank's rows. The weights stay one tensor per expert on every rank (each layer gathers its shard into banks
  and puts the shard's gradients back), the other experts' gradients stay zero there, and the data-parallel sum holds
  each expert's gradient once. Rows travel weighted by the sender's supervised positions and
  `Model::prepare_grad_reduction` rescales the shard's gradients by micro-batches over this rank's weight, so the
  weighted reduction gives the experts the dense tensors' weighting (exactly at one micro-batch a step); the
  unweighted reduction is refused. A default build is unchanged (the compact path; the EP kernels are registered
  only). Refused by name: no group, a group that does not divide it, any sharded state, utility or probe passes, an
  inference, LoRA, layer-streamed or pipeline-stage build, experts that do not split evenly; MoE diagnostics offer no
  probe on an expert-parallel build. Tests: `qwen35moe` `it::expert_parallel` (two in-process ranks with rows of
  16 and 11 supervised positions reduce to the loss and every gradient of one model training both rows within
  1e-4 of each tensor's scale, the ranks bit-identical; the refusals), `model` lib
  `train::tests::an_expert_parallel_layout_the_fit_loop_does_not_run_is_refused_by_name`.
- PT-B23 expert parallelism as a pretraining option (B-030, 2026-12-24): `Pretrain::expert_parallel(degree)` and the
  served `pretrain`'s `expert_parallel` hand the fit loop the rank's expert group (`DataParallel::expert_group`: the
  group laid out as a `Grid` of expert groups of `degree`, refused by name below the group's size), stated in
  `resolved.expert_parallel` and, above one, in the resume identity (a state saved split resumes only split the same
  way, refused naming both degrees). Refused by name: an architecture whose trainer does not declare
  `ChatTrainer::EXPERT_PARALLEL` (qwen35moe does), a run that is no rank, a sharding other than replicated (the
  sharding plan admits only it), a served degree other than the run's ranks. Tests: `sdk`
  `it::pretrain_ranks::qwen35moe_pretrains_with_its_experts_split_over_the_ranks_*` (two in-process ranks split two
  ways land within 1e-4 of each tensor's scale of the replicated group, ranks bit-identical; the resume and the
  refusals), `trainjob` `it::pretrain_research::served_pretraining_holds_expert_parallel_*`.
- PT-B23 expert groups smaller than the data-parallel group (B-030, 2026-12-24): a degree that divides the group
  forms expert groups of consecutive ranks (`Grid::ep_group`; world 4 split 2 ways is ranks 0-1 and 2-3). Below the
  group's size the expert group is a `model::SubGroup` of the data-parallel group: its all-to-all is the group's own
  with an empty part for every rank outside it, so every expert group of the run exchanges in one call of the group
  (they run the same steps in lockstep), a part arriving from outside the group is refused naming the rank (the
  groups are out of step), and the device path passes zero-length splits; it offers no other collective. No second
  connection is formed, so it holds alike for an in-process group and a launched job's network group. The expert
  weighting is unchanged: each rank's shard gradient sums its own expert group's rows scaled by micro-batches over its
  weight, and the reduction over every rank adds the expert groups. `Pretrain::expert_parallel` and the served
  `pretrain`'s `expert_parallel` take any divisor of the run's ranks. Tests: `model` lib `subgroup::tests` (two
  sub-groups of a 4-rank group exchange among their own ranks in one call, stray rows and other ops refused), `sdk`
  `it::pretrain_ranks::qwen35moe_pretrains_with_expert_groups_smaller_than_the_group_*` (four in-process ranks split
  two ways land within 1e-4 of each tensor's scale of the replicated four-rank group, all four ranks bit-identical; a
  degree of 3 of 4 refused), `trainjob` `it::pretrain_research::served_pretraining_holds_expert_parallel_*` (3 of 2
  cards refused). A launched job's sub-group is the same type over its network group; no multi-process run of it here.
- PT-B23 fault cases inside the optimizer step and the checkpoint write (B-035, 2026-12-24): the fault harness
  injects `kill-in-broadcast@N` (the owners' broadcast of a step's updated tensors) and `kill-in-state-write` (a new
  `StepPhase::StateWriting`: the optimizer state beside the resume file written, the resume file not). Test: `qwen3`
  `it::pretrain_faults::a_pretraining_job_that_loses_a_rank_in_its_optimizer_step_or_checkpoint_write_*` (two
  processes, Muon under optimizer-state sharding: killed in the update the survivor does not report the step applied;
  killed writing its state the generation stays uncommitted although the survivor's own state is durable; in both the
  newest commit is the step before and the restart ends bit for bit on the uninterrupted run).
- PT-B23 served reshard of `full_train` and of a multi-server job (B-034, 2026-12-24): `full_train` opens its run
  through `runs::open_resharding` and hands each rank `Run::reshard_rank`. A record's `Layout` keeps the job plan
  identity its ranks were launched with (`plan`, absent for cards alone and in older records) and `ReshardedFrom`
  the previous one, handed to the ranks with the previous state. `job` joins `cards` as a layout parameter: a server
  of a multi-server job reshards when every rank it now runs continues a previous rank it ran
  (`jobfault::reshard_source`, contiguous blocks `rank * previous / world`, which `Generations::resharded` uses too);
  a sharded optimizer only on a server that ran every rank. Test: `trainjob` lib
  `runs::tests::a_multi_server_job_changes_size_keeping_the_previous_plan_identity`.
- PT-B25 pipeline schedules on local stages (2026-12-23): `model::pipesched` holds the schedules as data (GPipe;
  1F1B with `S - 1 - i` warm-up forwards, at most `S - i` micro-batches in flight), `simulate` (the timeline under
  per-stage op costs: makespan, busy and idle per stage, the bubble; equal costs give `(m + S - 1)(f + b)` and
  `(S - 1)/(m + S - 1)`), and `TempoStage`, PipeTempo's version rule (arXiv:2612.17260, read 2026-12-23: window
  `max(1, S - 1 - s)` for 0-based `s`, forward reads the newest version, backward uses that one; staleness at most one
  update and at
  most two versions, the paper's Proposition 1 and Eq. 1 checked over a 64-micro-batch stream for 1-8 stages).
  `Pipeline::pipelined_fwd_bwd_over` runs either schedule from that data on one thread per stage, skips the
  recomputation where a backward follows its own forward, and reports per stage busy/idle seconds and op counts
  (`Pipeline::last_step`, `PipelineStepReport::modelled`). `model::pipetempo::TempoTrainer` is the experiment arm:
  stage-local windows, host AdamW per stage with its own step count, weight stashing (at most one old version),
  per-stage `StageLr` (unscaled, `sqrt(m_s)`, `m_s`: required, the paper uses both), staleness, version and
  useful-work accounting per segment, and a checkpoint at a drained segment boundary (every stage's weights,
  moments, version, window position and partial window gradient in one file). Departures, in its module docs:
  segments drain (the consistent checkpoint point; the paper never drains), AdamW instead of SCG/Muon, per-stage
  clip, tied tensors refused. Tests: `model` lib `pipesched::tests` (schedule shapes, textbook makespan and bubble,
  Proposition 1), `qwen3` `it::pipeline_schedules` (three CPU stages: GPipe and 1F1B gradients equal sequential
  accumulation within 1e-4 relative with every stage second accounted; PipeTempo trains, staleness <= 1, versions
  <= 2 (1 on the last stage), stashed backwards occur, and a run saved mid-window after three segments and resumed
  in a fresh pipeline ends bit-identical to the uninterrupted six). No numerical equivalence to the synchronous
  schedule is claimed or tested.

- PT-B25 PipeTempo as a run (2026-12-23, `pt/switches`): `model::pipetempo::TempoFit`, a `ModelFit` driver of its own
  (not a `pipeline_schedule` arm: the fit loop's step is one synchronous update, a segment is not), over
  `Model::tempo_pipeline` (`PipelineModel` implements `TempoPipeline`): each step a segment of `grad_accum` micro-batches
  drawn by the causal-LM objective's own document-window epochs (`CausalLm::draw`, positioned by records drawn), at the
  run's warmup-cosine rate; one `StepReport` per segment with `tempo: Some(TempoSegmentReport)` (`pipeline: None`); the
  arm's state saved at segment boundaries into the run's state path with a run record (`TempoTrainer::save_with`:
  identity, fingerprint, spec, segments), refused when another run's; `refuse_unrun` names every setting it does not run.
  `Pretrain::pipetempo(stage_lr, clip)` (stages >= 2 of a trainer that cuts stages, refused by name otherwise, in the
  identity), served `pipetempo` and `stages`; reported as the arm (`resolved.pipeline_schedule` null,
  `resolved.pipetempo.experimental`, `FineTuneProgress::tempo`, the step frame's `pipetempo`, `PretrainOutcome::tempo`).
  Test: `sdk it::pretrain_pipetempo` (ricursive without the value residual in two CPU stages: four segments, windows
  of one backward on both stages, stashed versions used on the first, staleness <= 1, versions <= 2; stopped after two and resumed ends on the uninterrupted weights; a synchronous
  run refuses its state; stages 0, a selected optimizer, 1F1B, replicated embeddings and qwen3 refused by name),
  `trainjob it::pretrain_research` door refusals. No equivalence to the synchronous schedule is claimed.

- PT-B25 schedule selection through the fit loop (2026-12-23): `FitOpts::pipeline_schedule` (GPipe default, 1F1B;
  not part of the run identity, like `stages`) reaches the model through `Model::set_pipeline_schedule` (a model that
  is not a pipeline takes GPipe and refuses another by name; `PipelineModel` sets its stages'); `StepReport::pipeline`
  takes each overlapped step's `PipelineStepReport` (`Model::take_pipeline_step`), carried by `FineTuneProgress::
  pipeline` and the served step frame's `pipeline` (`PipelineStepReport::to_json`). SDK `Pretrain::pipeline_schedule`
  (a trainer that cuts no stages refuses a schedule by name before reading anything; `resolved.pipeline_schedule`),
  served `pipeline_schedule`. Test: `sdk it from_scratch::a_pretraining_run_selects_its_pipeline_schedule_*` (ricursive
  in two CPU stages, four micro-batches: 1F1B trains GPipe's losses, every step reports 1F1B with four forwards and
  backwards per stage; qwen3 refuses).

Open from WP-02/WP-09 data:
- A held-out token corpus by manifest digest (`data.held_out` stages JSONL only; `train` takes either).
- Packed rows with a segment mask and position reset on qwen3 and ouro (needs their attention to read
  `Batch::LmPacked`); a document index read lazily for corpora past 2^26 documents; encoding a JSONL corpus
  one document at a time is single-threaded.

### The served pretraining contract (what an orchestrator sends)

`pretrain` stays one action and grows additively (old requests keep their meaning): `train_precision`
(the `full_train` grammar), `optimizer` (JSON: `{"rule": "adamw"|"lion"|"sgd"|"adafactor"|"muon"|...,
...constants, "groups": [{"role": ..., "rule": ..., "lr_scale": ..., "weight_decay": ...}]}`), `schedule`
(JSON: `{"kind": "warmup_cosine"|"wsd"|"constant"|"linear"|"piecewise", "unit": "steps"|"tokens", ...}`),
`cards`/`job`/`sharding` (the `full_train` grammar), `expert_parallel` (the ranks the routed experts split over),
`budget` (`{"max_tokens", "max_seconds"}`, stopping
at a step boundary), `data.train` may name a token-shard manifest by digest as well as JSONL, `mixture`
(domain weights over a manifest's domains), `objectives` (auxiliary terms with weights), `validate_only`,
`checkpoint_at` (`{"steps": [...], "tokens": [...], "score"?: bool}`: keep the weights at each milestone, published
like the final checkpoint; the report lists them as `checkpoints: [{"step", "tokens", "flops", "digest",
"weights_sha256", "installed_as"?, "scored"?}]`), and the service actions `tokenize_corpus` (JSONL plus a base's
tokenizer, to a published token-shard manifest) and `score_text` (per-token log-probabilities of texts). All of it is
served (2026-12-23, Status); an orchestrator's contract test pins a real report of it.
The report gains `resolved` (every effective setting, defaults included, plus the optimizer's resolved
parameter groups), `updates` (`attempted`, `applied`, `skipped_nonfinite`), `tokens` (`forwarded`,
`loss`, `update`, `unique`, `epochs`, per-domain exposure), `work` (`flops` with `classification`
measured/calculated/estimated/unknown, phase seconds) and `hardware`; each step frame gains `work`
(`StepWork`) and `updates`.

## Finish for release

WP-05 optimizers and schedules (B-007..B-011, B-010)
- PT-B10 The Monarch parameterization itself (`P1 L P2 R` layers in a model) is architecture work; `monarch_muon` updates
  a factor such a layer stores.
- PT-B11 a LoRA or layer-streamed build of any family declares no roles (huginn's full build declares them since
  2026-12-23).
- PT-B08 the layer-streamed resident build (`weights=`) and gradient or parameter sharding run AdamW only and
  refuse a selected rule by name (optimizer-state sharding runs it with whole-tensor ownership since 2026-12-24, B-028) (the resident build's store tensors take the device AdamW, so a rule there would reach
  part of the model); a host optimizer state in a narrow format (it keeps f32) is refused likewise. Auxiliary
  heads under a host optimizer take their own AdamW (built, below); a matrix rule for the heads themselves is not
  offered.

WP-06 objectives and initialization (B-006, B-012..B-015, B-019)

WP-07 architecture (B-016..B-020)
- PT-B19 (rest, see Status) HiRes in the paged engine (the cached decode and the `transformers` export carry it since
  2026-12-24) and Ouro's memory in the serving engines (both are run options since 2026-12-23);
  loop forcing as a `full_train` option; HelixLoop transition blocks in Ouro's paged engine (the cached decode runs
  them) and a measured run showing what they buy.

WP-09 distributed (B-025..B-035, CPU part)
- PT-B23 (rest, see Status) expert parallelism beyond the CPU part (B-030): a multi-process job run with expert
  groups smaller than the job (the sub-group is formed over the job's group, tested in process only), expert weights
  and their optimizer state
  sharded instead of replicated (each rank still holds every expert and gathers its shard into banks every layer
  forward and backward), the expert-parallel exchange on the cards and across two nodes (not run here); a served
  end-to-end multi-server resize run (the record and the ranks' reshard are tested, two real servers are not).

WP-10 accounting (B-037..B-041)

- PT-B25 (rest, see Status) PipeTempo with the run's optimizer rules instead of its host AdamW, stages on separate
  cards or processes, a family whose stages share a tensor (ricursive with the value residual, a tied head), and a
  served end-to-end run (its door is tested; the SDK runs it).
- PT-B26 (rest) Nestor's device path (a WGSL kernel) and the larger families opting in; gpt2 runs it on the host.

## Needs a GPU run or hardware

Owner decision 2026-12-24: these stay here and run on GPU machines; this workstation runs only small CPU
tests. PreFira (B-008) is dropped from the specification: no publication of that name exists.

- Device kernels for Lion, SGD, Adafactor and the matrix rules (bf16 Newton-Schulz GEMM chains), their
  throughput, and matrix optimizers under parameter sharding across NCCL ranks (B-028).
- Native FP8 (Hopper) and NVFP4/MXFP4 (Blackwell) training GEMMs and their long-horizon qualification
  against the emulated reference (B-022, B-023); the P40 runs FP32 references only.
- B-023 long-horizon qualification of the emulated recipes (not run: no GPU tests on the development machine):
  `qwen3` `it::lowprec_validation::fp8_and_nvfp4_recipes_pass_the_long_horizon_validation` (ignored; run it with
  `--ignored` on a card): a 4-layer, 256-wide qwen3 (4 heads of 64, MLP 1024, 128 positions, 8 rows) over a
  4096-token skewed vocabulary (the top 2048 ids rare), 5000 AdamW steps at 1e-3, seeds 1 and 2, FP8
  (`fwd:e4m3/dgrad:e5m2+sr/wgrad:e5m2+sr`) and NVFP4+RHT16 each against f32. Acceptance (`long_horizon.json`): over the
  last 500 steps a loss gap at most 1% and a rare-token gap at most 3%, no step past 200 above 1.25 times the f32 loss
  or non-finite, weight bias at most 0.01, stagnation excess at most 0.01, on both seeds. A real-corpus qualification
  through `Pretrain` needs a trace from the run (per-step stagnation and watched weights), which `Pretrain` does not
  record yet.
- ReWY device kernels (a tensor-core form of the residual pullback) and end-to-end backward throughput (B-024).
- Packed-row varlen attention kernels; communication overlap with backward; multi-node pretraining,
  scaling efficiency and fabric qualification (B-029..B-036; `distributed-execution.md` C2, C7, C9).
- MFU against measured device peaks; muP learning-rate transfer across widths; long-horizon quantized
  pretraining runs.

