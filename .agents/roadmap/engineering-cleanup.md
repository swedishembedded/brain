<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# engineering-cleanup

Scope: parameters declared once across the RL objectives, the training-job API, the SDK and the CLI; training-loop lifecycle mechanics (schedule, clipping, optimizer step) implemented once; one max-batch policy for every served language model; the environment reads still left; the published training-records contract; and the test-binary layout.

## Status

Done: one table for the policy-gradient settings (EC-1) and one loss
configuration shared by online GRPO and the recorded-rollout objective
(EC-2). Every model-specific CLI verb is a served action of its model, run by
`brain <model> <action>` (`crates/invoke`) and per-model samples under
`samples/models/<arch>/`; the binary keeps only generic verbs
(`docs/concepts/architecture.md`). Device selection is an explicit parameter
(`--device`/`--backend`, `Placement`); `BRAIN_DEVICE` and `BRAIN_BACKEND` are
unread under `crates/*/src` (`scripts/gates/check-device-env-unread.sh`), test
binaries take `-- --device gpuN --backend cuda`, and the env-read allowlist
went from 725 reads to about 455. The Qwen3.5 Gated DeltaNet and GQA layer
backward is one implementation (`model::gdn_mixer::gdn_layer_bwd`,
`model::gqa_mixer::gqa_layer_bwd`) for the dense, MoE and layer-streamed
trainers, pinned by each crate's `tests/it/mixer_pins.rs`. The family's
shared pieces have one owner each: mixer kernel ids resolved by name at
construction (`HybridMixerIds`), projection names, shapes and mixer
parameters (`GdnProj`, `GqaProj`, `GdnWidths`, `GqaWidths`), the layer
schedule, the fresh and adapter-only inits, the mean mixer cost
(`model::gdn_mixer`), the GGUF GDN geometry (`gguf::GdnGeometry`), source
coverage (`PackedSource::check_covers`) and sampling (`qwen3vl::sample`),
pinned by `tests/it/family_pins.rs`. jscpd (100 tokens, size limits lifted)
between the two crates: 1129 duplicated lines in 60 clones before, 907 in
51 after.

Adapter mechanics (EC-8): the host-side weight deltas every adapter fold adds
are written once, in `model::adapter::delta` - the low-rank `scale * B A`
(`low_rank`, `low_rank_strided`: the host `lora::Pair`, the device adapter
files' LoRA and DoRA folds, `FoldedSource`, the bank's merged tables, the
third-party reader, and the kronos/minicpmv/timesfm3 folds) and the Kronecker
`scale * (W1 kron W2)` (`kronecker`: device and third-party LoKr), three and
two implementations before. `model::adapter` no longer imports `model::lora`
for them. Pinned bit for bit by `crates/model/tests/it/adapter_pins.rs` (the
deltas, the projection, a device file of every kind and a third-party file,
with the exact bytes each writer puts on disk). Every host-Pair family reads
its saved adapter through `adapter::pair_file::read` (wan read the header by
hand, without the family check).
The device adapter file (saved, read and folded by every LLM family) is one
module, `model::adapter::file` (it was `model::lora::device_adapter` beside a
second reader, `AdapterFile`): `AdapterFile` is the one reader of every kind,
`into_low_rank` the checked LoRA view every low-rank consumer takes, and
`fold_into`/`fold_adapter_into` the kind-general fold (a LoRA's stacked expert
pairs and full tensors included; DoRA, IA3 and LoKr fold through the same
call).
The host-side adapters of the diffusion and video models (flux2, ltxv video
and audio-video, s3dit, supir, wan) are one `model::adapter::host::HostAdapter`
each: it owns the seeded draw (`gaussian_init`; flux2 keeps its uniform one),
`W_eff = W + scale B A` over the model's weight struct, the projection and
Adam step, the fold, and the pair-file save/load (family tag, training flags,
step counter); a model keeps only its site list and field accessors.
`tests/it` of each pins the draw, two training steps, the folded weights and
the saved file's bytes, bit for bit before and after.
A device family saves its adapters by declaring `AdapterFamily` on its
config (the card's family tag and the adapter it was built with);
`save_model_adapter`, `fold_adapter_into` and `read_adapter` in
`model::adapter::file` serve qwen3, qwen35, qwen35moe and deepseek2, whose
per-crate `lora.rs` wrappers are gone.
Each configuration name means one thing: `adapter::device::LoraCfg` is a
device adapter's (targets, kind, rank, alpha), `lora::HostLoraCfg` a host
pair's (rank, alpha, the seed of its draw).

Training-loop lifecycle (EC-9): the warmup-then-cosine learning-rate curve
is `model::LrSchedule` for every trainer under `crates/`. textrec and the
YOLOv8 vision-dataset run (`TrainOptions::lr_schedule`), the decision
pipeline's Laya head with RLCD's calibration test (`rlcd::reinforce::cosine_lr`
is gone) and the MAD-compression bench each had a copy: five implementations
before (counting `model::LrSchedule`), one after; the samples keep three
(EC-11). The Laya and bench curves are bit-identical (30 720 and 54 000
checked steps). textrec's and YOLOv8's cosine phase now evaluates
`floor + c (peak - floor)` instead of `peak (f + (1 - f) c)`: at most 2 ulp
(2.3e-7 relative) apart, on 34% and 42% of 76 356 checked steps. Each
trainer's `tests/it` pin of a short run (losses and kept weights) stays inside
its 1e-5 tolerance (largest move 2.6e-8 relative); its bit digest was
re-pinned. Global-norm gradient clipping, early stopping, the saved-activation
policy and exact resume already had one owner each (`optim::grad_multiplier`,
`model::train::EarlyStop`, `model::saved`, `model::train` with
`optim::trainstate`).

Decisions that hold for what is left: no environment variables (a knob is a
parameter flowing along the call path); a knob only a host can set is a param
declared `.host_resolved()`; a checkpoint role is a `--<role> PATH` flag; a
pipeline over several models is one served action whose provider resolves
each component from the store.

## Not started (outside this release)

- **EC-10 Host AdamW copies.** `adamw::{Adam::update, Adam64,
  NamedMoments}` (a dependency-free layer-1 crate `optim` re-exports, so a
  light crate takes it without the device stack) is the AdamW every device
  kernel is gated against. `forecast::host_train::HostAdamW` (chronos2,
  fincast) steps through it: its pinned run's weights moved at most 5.2e-6
  relative (71 ulp), from the bias corrections (`powi` in f32 was up to 176
  ulp off the correctly rounded value) and from the decay's operation order
  (at most 1 ulp of the decayed weight). splat's f64 steps (the camera
  model in `isp.rs`, the environment and the camera refinement in `opt.rs`)
  are `adamw::Adam64`, bit-identical (`tests/it/s30_optimizer_pins.rs`);
  its device step takes its bias corrections from `adamw::Adam`, which moved
  that pinned fit by at most 2.8e-5 relative (438 ulp; 1.3e-7 absolute on
  the camera model). `modelopt::edit`'s target search steps through
  `Adam::update_slice`: its pinned nine-step edit moved at most 2.5e-6 of
  each factor's largest value, the bias corrections alone. Left:
  `sdk::embed_train::adamw_step` (f64). Safety net: a pinned short run
  before.
- **EC-11 Sample-local schedules and optimizers.** `samples/decision/rubiks`
  (one `lr_at`, two inline cosines) and `samples/learning/visualclick` (an
  AdamW) copy the curve and the step; a sample may link only the SDK facade,
  so they move once the SDK exposes the schedule and the optimizer step.

- **EC-4 The environment reads that are left.** Turn the remaining reads
  into parameters: `fly` (connectome and body-model reads, mostly in
  `examples`), `npu` (the OpenVINO export and runtime tests), `qwen3omnimoe`,
  `minimaxmusic3` (including `BRAIN_MINIMAXMUSIC3_DEPTH`), `zipdepth`,
  `cosyvoice`, `florence2`, `flux2`, the `cli` tests, the libtest
  `QWEN_TOKENIZER` reads in `catalog`, `data` and `sdk`, and the
  `BRAIN_TESTDATA` fallback in `brain_testutil::testdata` (about 30 libtest
  binaries). Developer kernel switches listed in `.agents/rules/testing.md`
  become parameters where a production path reads them. Platform conventions
  (`HOME`, `XDG_*`, `HF_TOKEN`, `HF_ENDPOINT`, `DBUS_SESSION_BUS_ADDRESS`,
  `NO_COLOR`) stay; `BRAIN_TRACE` stays until the book chapter that teaches it
  is revised. Safety net: the env-read gate, and each test that set a
  variable rewritten to pass the parameter.
- **EC-3 One max-batch policy.** An unset `--max-batch` is chosen three ways
  (Qwen3 from the cards' decode operating point, Qwen3.5 dense and MoE from
  static `MAX_BATCH_DEFAULTS`, LFM/Huginn/Ouro from fixed constants). Target:
  one `serve_defaults::plan_max_batch(cards, weight_dtype, fits)` with each
  resident supplying only `fits(batch)`.
- **EC-5 The training-records contract published by version**: the fixture
  tree's digest (`crates/data/tests/fixtures/training-records/v2/`) published
  with the contract version in `docs/reference/training-capabilities.md` and
  returned by `check_dataset`, so a producer can compare its copy.
- **EC-6 Loose integration-test binaries**: fold those that need no device of
  their own into `tests/it` (`crates/rl/tests` has 23, the SDK 18, `qwen35`
  11); `gpu-core` keeps one device per binary.
- **EC-7 The rest of the qwen35 / qwen35moe duplication.** The layer forwards
  share their mixer core but not their serving forms: the MoE crate lacks the
  dense crate's fused single-sequence decode, pooled multi-sequence rounds,
  verify rows and `storage_uninit` outputs, so its `layer_gdn_fwd_pre` and
  `layer_gqa_fwd_pre` are a smaller second wiring of the same layer; adopting
  the dense forms in MoE (a measured behaviour change) is what lets one forward
  serve both. What jscpd still reports is wiring over each crate's own types:
  `caps.rs` (generate actions), `serve.rs`, `vl.rs`, the `Model` trait impls,
  the step-by-step generate loop and `edit_seams.rs` call the crate's own
  `Qwen35`; the config dimension methods and the HF `config.json` key tables
  sit on two `Qwen35Config` structs; the rest is `Shardable` delegation and
  test fixtures. Sharing those needs one decoder trait or one config core over
  both crates. Safety net: the mixer and family pins and both crates' parity
  suites.
- Not now, by decision: the `Objective` trait (sound); splitting `ChatScanner`
  (`crates/data/src/qwen_chat.rs`) before a non-Qwen chat format arrives;
  moving `QwenServeConfig` out of `catalog`.
