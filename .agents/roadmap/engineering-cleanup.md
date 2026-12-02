<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# engineering-cleanup

Scope: parameters declared once across the RL objectives, the training-job API, the SDK and the CLI; one max-batch policy for every served language model; the environment reads still left; the published training-records contract; and the test-binary layout.

Audit of 2026-11-21 against brain 6d9a31d14 (read-only; every file and line below was read). Execution waits for the
safety nets each item names. Prefer deleting a declaration over adding a layer that keeps two in step.

## Order

EC-1 first (it also closes a resume-identity hazard; done). EC-2 after EC-1 (it changes the type EC-1 tabulates; done). EC-3
independently. EC-4 is incremental, by class. EC-5 and EC-6 any time.

## EC-1 One table for the policy-gradient settings (M, done 2026-11-24)

- **Problem (was).** `clip_eps_high` and every sibling were declared by hand in seven places: the config, the served
  param spec with its guard list, wire list and field-by-field layering (`trainjob`), the SDK's run identity and
  `settings_json`, and the CLI's `Args`, hand parser and struct literal. A field missed in one list was silently not
  settable over the API, not reported, or, worst, not part of the identity a resume is keyed by.
- **Done.** `rl::objective::pg_settings` (beside `PolicyGradientConfig`, re-exported as `brain::policy_gradient_settings`)
  holds one row per field: name (= field = wire param = settings key), served help and range or choices, CLI flag,
  identity and report encoding, and an off-default example. Generated from it: the served params, their implied
  defaults and the "policy gradient only" guard (`trainjob/src/request.rs`), the layering onto the config (a
  `PgSettingsPatch` of wire values, `trainjob/src/job.rs`), the SDK's identity and `settings_json`, and the CLI's
  parser and config (`cli/src/finetune_cli.rs`). `FIELDS` destructures the config without `..`, so a new field does not
  compile until listed, and the table's test then asks for its row. The aggregation and its constant
  (`loss_agg_length`) resolve through one `LossAgg::resolve` for both front ends.
- **Deviations from the target, by the user's constraints.** Flags keep their names (`--ratio-clip` for `clip_eps`,
  `--ratio-clip-high`); the table maps field to flag, renames wait for the major release. The identity is not the
  canonical JSON of the config: each existing row keeps its old encoding (`_bits`, the debug form of `loss_agg`,
  serde of `importance`, `numerics_gate`), so every run that could be started before resumes; a row added later is
  `WhenNotDefault` in the identity and the report (joins only off its default). There is no derived Option-per-field
  patch type (the workspace has no proc-macro crate): the patch is the table's own name-to-wire-value list, which is
  what both front ends read. Explicit exclusions, each with its reason in the row: `log_kl` from the identity and the
  report, `numerics` from the report and the served action, `kv_roundtrip` and `teacher_tokenizer` from the served
  action, `reference`, `temperature`, `teacher`, `advantage_bound`, `sequence_advantage_cap` and `log_kl` from the CLI
  (never offered there; a flag is one row's `Flag::Named`).
- **What proved it.** Pinned before the change on 41aec7d47 and unchanged after: the SHA-256 of the identity and the
  settings of the default, an every-field-off-default and the DAPO configuration
  (`sdk/src/finetune.rs` `the_policy_gradient_identity_and_settings_are_pinned`), and the blake3 of the served params
  `algorithm`..`advantage_norm` (`trainjob` `the_served_policy_gradient_params_are_pinned`). New: every field has one
  row and every omission a reason; every row round-trips its example through its own field and moves the identity and
  the report (`rl` `pg_settings` tests); every served setting's example reaches the resolved config and nothing else,
  and is refused for sft by name (`trainjob`); every named flag likewise (`cli`). The existing `request.rs` tests and
  `trainjob/tests/it/run.rs` pass unchanged.

## EC-2 Online GRPO and the recorded-rollout objective share one loss configuration (M, done 2026-11-24)

- **Problem (was).** `GrpoConfig` (with `GrpoOptions`) and `PolicyGradientConfig` configured the same loss with two
  types: online GRPO built its band without the dual clip and had no step guard, the guard that removed the damage of
  record-driven ratio spikes in the recorded-rollout path.
- **Done.** `rl::objective::pg_loss::PgLoss { clip_eps, clip_eps_high, dual_clip, kl_beta, log_kl, loss_agg,
  advantage_norm, advantage_floor, max_step_kl, max_step_grad_norm }` (re-exported as `brain::PgLoss`) is embedded as
  `loss` in both `GrpoConfig` and `PolicyGradientConfig`; its `band()`/`spec()` build the clip band (dual clip
  included) once, its `validate()` is both objectives' range check, and its `StepGuard` (with
  `MAX_CONSECUTIVE_GUARD_SKIPS`) and `gradient_scan` are the one step guard. What differs stays in the objectives:
  sampling (`GrpoOptions`: resampling, staleness, ratio basis, routing replay) against records (importance correction,
  behaviour source, reference, teacher, truncation, numerics gate, KV round trip). `Grpo` and
  `ExternalPolicyGradient` are not merged; the numerics gate stays the recorded-rollout objective's (online GRPO
  re-scores its own samples). The policy-gradient table's rows read `loss.*`; the identity pins hold.
- **Behaviour change, online GRPO only.** It gains the dual clip, the advantage floor and the step guards, each off by
  default (`PgLoss::ONLINE` keeps every default it had: clip-higher 0.28, token-sum, mean-centred, the KL logged), and
  reports `clipped_dual`, `steps_skipped_guard` and the metrics `grpo_clip_frac_dual`, `grpo_steps_skipped_guard`
  (resume cursors written before read them as zero). Its loss settings are now held to the recorded-rollout objective's
  ranges (`clip_eps` in (0, 1), `clip_eps_high` in [`clip_eps`, 10)); `BehaviourRefusal::InvalidNumeric` carries the
  reason. `rl::continual::StudyConfig` gains `grpo_loss`.
- **Breaking for SDK callers.** `PolicyGradientConfig`'s loss fields moved under `loss` (`PolicyGradientConfig { loss:
  PgLoss { kl_beta: 0.0, ..PgLoss::RECORDED }, ..Default::default() }`), and `GrpoConfig::{clip_eps, kl_beta}` and
  `GrpoOptions::{advantage, loss_agg, clip_eps_high, log_kl}` under `GrpoConfig::loss`. No wire, CLI or identity change.
- **What proved it.** Before and after: `rl` `conformance`, `grpo_fixes`, `it` (with `policy_gradient_stability`),
  the GRPO, DAPO, Dr. GRPO and RLOO gradchecks and `grpo_objective`; the EC-1 pins (identity, settings, served params).
  New spec tests in `grpo_fixes`: a token dual-clipped in online GRPO gives no gradient (7 signed tokens, 3 clipped
  high, the 4 punished ones dual-clipped, gradient L1 exactly 0, against 0 dual-clipped and a non-zero gradient
  without it), and a step over a KL or gradient-norm bound is skipped, logged and counted, bounds above it pass, and
  `MAX_CONSECUTIVE_GUARD_SKIPS` in a row abort. Both fail against the pre-EC-2 band and guard (checked by reverting
  the two lines).

## EC-3 One max-batch policy for every served language model (M, open)

- **Problem.** An unset `--max-batch` is chosen three ways:
  - Qwen3 (`crates/catalog/src/resident_llm.rs:782`, `planned_max_batch`) ranks from the cards' decode operating
    point (`serve_defaults::max_batch_ranking`, up to `MAX_OPERATING_BATCH`) through `given_or_chosen_ranked`;
  - the Qwen3.5 dense and MoE residents rank the static `MAX_BATCH_DEFAULTS` (64 down to 1) through
    `given_or_chosen` (`resident_qwen35.rs:694`, `resident_qwen35moe.rs:423`);
  - LFM, Huginn and Ouro use a fixed constant each (`DEFAULT_BATCH` 2, 4 and 8).
  The batching, prefix cache and admission are generic; the choice of the batch they run at is not.
- **Target.** One `serve_defaults::plan_max_batch(cards, weight_dtype, fits)`: the operating-point ranking for every
  resident, each resident supplying only `fits(batch)` from its own memory estimate. `MAX_BATCH_DEFAULTS`, the
  per-resident constants and one of the two `given_or_chosen*` helpers are deleted. Knowledge 539's open item (the
  27B's activation headroom estimate against its measured peak) decides how wide the hybrid models go; it is a fix to
  their `fits`, not to the policy.
- **Safety net.** Per resident, on the mock card table: the chosen batch is the widest of the ranking its estimate
  places, and an explicit `--max-batch` is kept; `check-serve-conformance` and `check-placement-accounting` pass; the
  apiserve edge test (`crates/apiserve/tests/it/edge.rs`) unchanged.

## EC-4 The environment reads that are left (M, incremental, open)

- **Problem.** `scripts/gates/env-reads.allow` lists 725 reads, 151 outside tests, benches and examples. By class:
  1. device selection: `BRAIN_DEVICE` and `BRAIN_BACKEND` in `gpu-core/src/devices.rs` and `catalog/src/resident_llm.rs`;
  2. test hooks compiled into production code: `capability` `BRAIN_TEST_HOST_*` (5), `cli/src/main.rs`
     `BRAIN_TEST_CONFIG_*` (4);
  3. behaviour toggles: `backend-wgpu` `BRAIN_GPU_*` and `BRAIN_WGPU_*` (7), `flux2` `BRAIN_FLUX2_I8_KEEP_F32` and
     `BRAIN_FLUX2_DUMP_LATENT`, `model::kv_tier::KvTier::from_env`, `QWEN_TOKENIZER` (catalog twice, SDK once);
  4. developer binaries reading weight paths (`npu` export tools, `flux2` bins, `qwen35` `import_profile`);
  5. platform conventions (`HOME`, `XDG_*`, `HF_TOKEN`, `HF_ENDPOINT`, `DBUS_SESSION_BUS_ADDRESS`, `NO_COLOR`): kept.
- **Target.** Classes 1 to 4 become explicit parameters: a `Device` argument (tests take theirs from
  `brain_testutil`), injected test seams under `cfg(test)`, typed options on the owning config (a toggle nobody needs
  is deleted), argv on the binaries. The allowlist shrinks with each class; class 5 stays listed with its reason.
- **Safety net.** The env-read gate itself; per class, the tests that set the variable today rewritten to pass the
  parameter, run on CPU and CUDA.
- **Progress (2026-11-28, class 1, the timeline models).**
  - Done: `horizon` builds every model on an explicit `horizon::placement::Placement`. It is a parameter of
    `Horizon::new`/`load`, `Saved::load`, `Ensemble::load`, `Loaded::load` and `TrainSpec::placement`, with the CPU
    as the default.
  - The SDK's `TimelineModel::load`/`TimelineEnsemble::load` load on the CPU, and `load_on` takes a placement.
  - A capability action, a served model and the generic trainer build on `Placement::Process`, the set the
    process's own `--device`/`--backend` published. A process nothing configured is refused by name; it never
    falls back to the environment.
  - The GPU parity test asks for a GPU by name and runs under `--ignored`.
- **Step 1 done (2026-11-28).**
  - `gpu_core::ambient_compute_set` with nothing published is now the CPU. It probes no card and reads no
    variable. `resolve_ambient_compute_set` and the `BRAIN_BACKEND` text parser are deleted, and so is the CLI's
    warning about the variables.
  - `scripts/gates/check-device-env-unread.sh` (renamed from `check-device-env-single-source.sh`) keeps both
    variables unread under `crates/*/src`. `gpu-core`'s `ambient_device` test runs a child with them set to GPU
    values and asserts the CPU.
  - On the horizon test path, the one caller that still probed the cards was `Horizon::build` →
    `StreamedStore::attach` → `memplan::Capacity::measured` → `devices::selected_device` (the device registry).
    It now measures the handle's own memory (`Capacity::measured_for`, `Gpu::card`).
  - With `CUDA_VISIBLE_DEVICES` empty and neither variable set, the whole `brain-horizon` suite passes. A one-shot
    instrumented run showed no call to the registry, `Inventory::probe`, `capacity::probe_gpus` or
    `visible_gpu_count`.
  - Consequence: until step 2, the GPU legs that steered a test binary through these variables fail loudly and do
    not run. This covers `parity-gate.sh` (Vulkan and CUDA), `perf-floor-gate.sh` (Vulkan and CUDA),
    `scripts/test/cuda-matrix.py` and `scripts/test/ripple-gpu.sh` off the CPU.
- **Steps 2 to 5 done (2026-11-28).**
  - The test harness names a test binary's device in `BRAIN_TEST_DEVICE`, in the `--device[:--backend]` grammar.
    `brain_testutil::device::device()` is its one reader; it passes the device to the library through
    `gpu_core::select_compute`.
  - Every integration test binary, and the unit tests of every crate above layer 2, take it when they load
    (`brain_testutil::configure_test_binary!()`).
  - Binaries that select their own device by `--device` keep their flags instead.
  - `select_compute` refuses a second, different compute set rather than returning a set the process does not run on.
  - `check-test-device-seam.sh` holds the variable to that one function, and brain-testutil to a dev-dependency.
  - The gates set it: `parity-gate.sh`, `perf-floor-gate.sh`, `forecast-parity-gate.sh`, `cuda-device.sh`,
    `cuda-matrix.py`, `ripple-gpu.sh`, and the Makefile CPU suite.
  - The perf gates pass `--device` to the brain binary (`FORECAST_PERF_DEVICE`, `QWEN_SERVING_PERF_DEVICE`); the train
    runs pass `--backend`.
  - `make test` runs on the CPU. No rule or note requires another backend; the Makefile had run it on Vulkan by
    default only through the environment. `make test/vulkan` and `make test/cuda` are the explicit GPU suites.
  - The tests that read `BRAIN_DEV_GPU`, `BRAIN_VAE_DEVICE`, `BRAIN_BACKEND` or `BRAIN_DEVICE` take the harness's
    device instead, 21 allowlisted reads fewer.
  - The gradcheck horizon cases take a placement from their test.
  - `Capacity::measured`, `selected_device` and the qwen3 LoRA and ricursive stage layouts probe no card in a process
    that runs on the CPU.
- **Validated with every card hidden** (`CUDA_VISIBLE_DEVICES=` and `VK_ICD_FILENAMES=/dev/null`).
  - Passing:
    - `parity-gate.sh`'s CPU legs (gradcheck, model FD suites, the qwen serve suite);
    - `perf-floor-gate.sh cpu`;
    - `forecast-parity-gate.sh`;
    - `BRAIN_TEST_DEVICE=cpu` on a crate's test binaries and unit tests.
  - Failing at load, naming `BRAIN_TEST_DEVICE` and the device:
    - the Vulkan and CUDA legs of `parity-gate.sh` and `perf-floor-gate.sh`;
    - `cuda-matrix.py`;
    - `BRAIN_TEST_DEVICE=vulkan` and `=gpu0:cuda` on a test binary.
  - Refusing the hidden cards: `ripple-gpu.sh cargo` with `DEVICE=gpu0`.
  - The NPU leg of `parity-gate.sh` fails on this aarch64 node (OpenVINO is x86 only), as before.
- **Needs a card to validate fully:**
  - `make test/parity`;
  - `make test/perf` (and `/vulkan`, `/cuda`);
  - `make test/cuda-matrix`;
  - `make test/vulkan` and `make test/cuda`;
  - `scripts/test/ripple-gpu.sh cargo` with `DEVICE=gpu0`;
  - `make test/gpu/ripple/...`;
  - `QWEN_SERVING_PERF_DEVICE=gpu0 scripts/gates/qwen-serving-perf-gate.sh` and the forecast perf gate on a GPU.
- **Leftovers closed (2026-11-28).**
  - The tests that measured device memory with nvidia-smi now read only the cards the harness named
    (`brain_testutil::device::{cards, driver_used_mib, driver_free_mib, driver_process_mib}`). The ones that need a
    card ask for it (`device::gpu()`).
  - The tests that set the dead `BRAIN_DEVICE=cpu` build in `gpu_core::backend_scope(Backend::Cpu)` instead. That
    removes nine allowlisted environment accesses. The env-writes allowlist does not list test code, so it was
    already two entries and did not shrink.
  - `horizon`'s recovery and lifecycle training tests run at fixed, reasoned seeds. Twelve runs, four at a time on
    the CPU, gave identical numbers and all passed.
  - The VAE encode over-estimate (1883 against 1192 MiB at 512x512) was not an estimator error. With the cards
    hidden, the footprint test had picked a card from nvidia-smi itself and built the CPU graph. That graph keeps
    about four buffers a level; the module's own note says it is a smaller graph than the GPU one, which the
    constants are calibrated on (5.8 to 6.0 a level). The test now runs only on a card the harness names.
- **The card run must check:** `BRAIN_TEST_DEVICE=gpu0:cuda cargo test --release -p brain-vae --test it footprint --
  --include-ignored`. The encode bracket from 512x512 to 1280x960 must hold `real <= pred <= 1.5 * real`.
- **Still to do:** test docs that still say `BRAIN_DEVICE=gpuN BRAIN_BACKEND=cuda` in prose (about 50 lines under
  `crates/*/tests`) should say `BRAIN_TEST_DEVICE=gpuN:cuda`.
- **Behaviour toggles in production code (class 3), done in part.** The allowlist went from 686 reads to 618; a retired
  name stays refused in a config file with its replacement (`RETIRED_VARIABLES`).
  - Options, set by the application before it builds a device: `--gpu-validation off|on|gpu`
    (`backend_api::set_gpu_validation`), `--checked-kernels` (the wgpu and Vulkan backends read the switch the CPU backend
    already read), `--no-cpu-fast-paths` (`backend_api::set_cpu_fast_paths`, `CpuBackend::with_options`), `--naive-gemm`
    (`select::set_naive_gemm`, read inside `model::block::pick_gemm`, so one switch covers every model),
    `VulkanBackend::set_serialized_dispatch`, `vision::set_conv_as_gemm`, `vae::blocks3d::set_fused_channel_norm`,
    `supir_bench full --allow-full-memory`, the `qwen35moe_decode_profile` flags (`--context`, `--batch`, `--prefill`,
    `--chunk`, `--grouped-min-rows`, `--tier`, `--kv`), and the splat fit's stage timings under `--kernel-profile`.
  - Memory ceilings: `memauth::limits()` is what was published, or no ceiling. A process with no CLI publishes
    `Limits` itself; the child-process tests do.
  - Deleted, each the losing arm of a finished comparison or a hook for an investigation that is over: OpenGL
    enumeration, performance memory hints, per-read staging, the wgpu and Vulkan serialisation overrides, the Winograd
    convolution, the tiled and naive fused convolutions, the GPT-2 non-pipelined GEMM, the Wan attention override, the
    VAE tap recorders and the 3D VAE pooling off-switch, the FLUX int8 keep-fp32 lists and the FLUX.2 latent dump, the
    Qwen3-Omni top-3 logit dumps, `KvTier::from_env`.
  - Left: `BRAIN_TRACE` (the textbook chapter on operations teaches the variable and its worked table; changing it is a
    book revision), and the MiniMax Music 3 `BRAIN_MINIMAXMUSIC3_DEPTH` checkpoint-directory reads (weight paths).

- **Paths and endpoints in production code (class 4), done in part.** The allowlist went from 618 reads to 555.
  - The models directory and the hub endpoint are parameters. `--brain-data-dir` and the new global `--hub-endpoint`
    publish into `brain_modelstore` (`publish_data_root`, `publish_hub_endpoint`); a library caller with a models
    directory of its own publishes it with `publish_models_dir`, the top of `default_root`'s ladder. `default_root`
    and `explicit_models_root` read only what was published, then `XDG_DATA_HOME` and `HOME`. `BRAIN_MODELS_DIR` and
    `BRAIN_HUB_ENDPOINT` are in `RETIRED_VARIABLES`. `HF_ENDPOINT` and `HF_TOKEN` stay (the hub ecosystem's own).
  - Developer binaries take arguments: `flux2_bench --baseline/--vae`, `flux2_latent --vae`,
    `zimage_bench --dit/--layers`, `mm3_bench --dit/--vocoder/--depth`, `qwen3vl_bench --weights`,
    `qwen35moe_decode_profile --gguf`, `import_profile SHARD`, `salesconv_embed ENCODER_DIR`.
  - Deleted: `SMOKE_STEPS` (FLUX.1 and FLUX.2 graph bisection hook), and `BRAIN_DEVICE`/`MOE_SKIP_GPU_TESTS` from the
    perf fingerprint's tracked flags (the first is no longer read, the second is a test gate).
  - Kept as platform conventions: `MUJOCO_DIR`/`MUJOCO_PATH` (MuJoCo's own install variables; `Lib::open` already
    takes an explicit root), the OpenVINO install variables, `LD_LIBRARY_PATH` and `VIRTUAL_ENV` in `openvino-rt`
    (the loader's and the Python environment's own; the crate takes an explicit library directory), the npu build
    script's cargo and OpenVINO variables, `RAYON_NUM_THREADS` and `DISPLAY` recorded by the perf fingerprint, and the
    config file's `BRAIN_*` publication mechanism in the CLI.
  - Most of the names the earlier list put here (`QWEN_TOKENIZER`, `BRAIN_*_WEIGHTS`, `FLORENCE2_DIR`,
    `BRAIN_QWEN3TTS_*`, `BRAIN_TIMESFM3`, the npu export tools, `BRAIN_GGUF_TESTFILE`, the GGUF variables) are read
    only inside `#[cfg(test)]` modules; they stay for the test-harness batch.
  - Still to do: the integration-test reads of `BRAIN_QWEN35_DIR`, `BRAIN_QWEN35_GGUF`, `BRAIN_FLUX2_*`,
    `BRAIN_WAN_*` and the other checkpoint variables, which move onto harness arguments with the rest of the tests.

- **Test reads: the harness, done in part (the mechanism and the first conversions).** The allowlist went from 555 reads
  to 546 (`BRAIN_TEST_DEVICE` twice, `chronos2` seven).
  - `brain_testutil::harness` is the one test harness (the old `gpu_core::card_tests` is deleted and its 47 binaries
    use `brain_testutil::card_tests!`). A `[[test]]` with `harness = false` takes every libtest option plus
    `--device/--backend`, `--input NAME=PATH`, `--param NAME=VALUE`, `--models-dir`, `--testdata`; the interface and the
    conversion recipe are in the testing rule ("Test binaries take their device and inputs as arguments").
  - `BRAIN_TEST_DEVICE` and `configure_test_binary!` are gone (335 call sites). Unit tests (`--lib`) run on the CPU;
    a test that needs a GPU is an integration test of a harness binary. The gates pass `-- --device`:
    `parity-gate.sh` (`--device gpuN`), `perf-floor-gate.sh` (`--device gpuN`), `cuda-device.sh`, `forecast-parity-gate.sh`,
    `ripple-gpu.sh`, the Makefile CPU suite; `make test/vulkan` and `make test/cuda` run every crate's harness binaries
    through `scripts/test/cuda-matrix.py`, which names the crates that have none.
  - Harness binaries so far: the `it` targets of `chronos2`, `gradcheck`, `flux2`, `gpu-core`, `model`, `s3dit`, `vae`,
    `wan`, `ricursive`, `dflash2`, `qwen3`, `qwen35` and the SDK (`brain`), the three FD targets of `brain-model`, and
    `gpu-core`'s `perf_floor`. `catalog`'s `it` uses `#[tokio::test]` and waits for a harness that runs async tests.
  - `check-test-device-seam.sh` now forbids the retired variable by name, keeps `brain-testutil` a dev-dependency, and
    refuses a bare `#[test]` inside a `harness = false` target (it would never run).
  - The exemplar is `chronos2`: `--input chronos2-weights=PATH`, `--input chronos2-checkpoint=PATH`,
    `--param context=N`, `--param horizon=N`.
  - Still to do, one crate group at a time, by the recipe: the test reads still on the allowlist (per-crate checkpoint paths, `QWEN_TOKENIZER`
    and the GGUF variables in `#[cfg(test)]` modules, which move into integration targets first), and the harness
    binaries' remaining `BRAIN_TESTDATA` fallback in `brain_testutil::testdata` (kept for libtest binaries until none
    reads it; `--testdata` is the harness form). Crates with no harness binary report `no-harness-binary` in
    `make test/cuda`.

- **Test reads, crate groups (second round).** The allowlist went from 546 reads to 455.
  - `qwen35`, `qwen35moe` (546 to 495): every real-checkpoint test takes `--input qwen35-dir`, `qwen35-gguf`,
    `qwen35moe-gguf`, `dflash2-gguf`, `qwen-tokenizer` or a `--param` sweep knob. The `qwen35moe` `it` target is on the
    harness; its fast-path parity test starts the reference child with `child_test` and passes the inputs as arguments.
    The unit tests that needed a real GGUF or tokenizer are integration tests (`gguf_config_real`,
    `real_tokenizer_chat`); the token-by-token replay diagnostic, which asserted nothing, is deleted.
  - Sharded tests (495 to 486): `--param shard-gpus=A,B` through `brain_testutil::card_list`; the `gpt2`, `deepseek2`
    and `toyautoencoder` `it` targets are on the harness.
  - `wan` (486 to 478): the loose parity and GGUF targets are on the harness; the ignored conversions write into a
    scratch directory removed on drop; the `WanGgufSource` tests build a GGUF for a small variant instead of the 5 GB
    manifest of the 1.3B variant.
  - `kronos` (478 to 455): every target on the harness; `forecast-parity-gate.sh` takes `--kronos-tokenizer` and
    `--kronos-decoder`.
  - Still to do: `fly` (the connectome and body-model reads, mostly in `examples`), `npu` (the OpenVINO export and
    runtime tests need an x86 runtime to validate), `qwen3omnimoe`, `minimaxmusic3`, `zipdepth`, `cosyvoice`, `florence2`,
    `flux2`, the `cli` tests, the libtest `QWEN_TOKENIZER` reads in `catalog`, `data` and `sdk` unit tests, and the
    `BRAIN_TESTDATA` fallback in `brain_testutil::testdata` (about 30 libtest binaries read it directly).

## EC-5 The training-records contract, published by version (S, open)

- **Problem.** `crates/data/tests/fixtures/training-records/v2/` is the contract a producer of training data copies
  and checks its records against. A copy is identical today, and nothing lets a producer check that it still is.
- **Target.** The fixture's tree digest published with the contract version (in `docs/reference/training-capabilities.md`
  and returned by the `check_dataset` action), so a producer's gate can compare its copy without reading brain's tree.
- **Safety net.** A test that recomputes the digest from the directory and compares it with the published one.

## EC-6 Loose integration-test binaries (S, open)

- **Problem.** Each `tests/*.rs` is its own test binary and link. `crates/rl/tests` has 23 beside `tests/it`, the SDK 18,
  `qwen35` 11.
- **Target.** Fold the ones that need no device of their own into `tests/it`. `gpu-core` (28) keeps separate binaries:
  the testing rule allows one device per test binary.
- **Safety net.** The same test names pass before and after (`cargo test -- --list` compared).

## Not now

- **The `Objective` trait and the objective family:** sound; their configuration was duplicated (EC-1, EC-2, done).
- **`ChatScanner` (`crates/data/src/qwen_chat.rs`, 2892 lines):** one scanner already serves every chat format and
  `toolcall::parse_tool_call` delegates to it. Splitting the file by responsibility (render, scan, split) is worth
  doing when a non-Qwen chat format arrives and gives the seam a second implementation, not before.
- **`QwenServeConfig` in `catalog`:** move it with the resident when `cli-to-served.md` moves the per-model surfaces.
