# brain - testing plan

The goal is to evaluate every architecture **reliably against the same input
data**, and to keep the from-scratch WGSL backprop provably correct without a
PyTorch oracle. Coverage is layered:

## 0. Test inputs: one PRNG, `data::rng::Lcg`

Tests never depend on `rand`. Deterministic filler comes from
**`data::rng::Lcg`** (`Lcg::new(seed)` → `signed()` `[-1,1)`, `unit()` `[0,1)`,
`scaled(a)` `[-a,a)`, plus the `vec*` bulk forms) - and from nowhere else.
`data::rng::Rng` (SplitMix64) is a *different* generator and belongs to the
on-disk dataset generators; its stream must not move.

The reason `Lcg` exists as a shared type rather than a per-file helper: a
copied helper elsewhere computed
`((*s >> 33) as f32 / (1u64 << 31) as f32) - 1.0`, and `u64 >> 33` keeps only
31 bits - so it returned `[-1, 0)` and no test that used it ever fed a
positive value to an activation kernel. Several files had independently
rediscovered and locally patched that; many more had not. `Lcg::signed`
shifts by 32 and straddles zero.

Consequence to remember when a fixture changes: goldens generated from this
stream move with it. `tools/goldens/vit_dump_gradcheck.py` replicates the Rust f32 op
order exactly and must be kept in step with `Lcg`.

## 1. Per-crate unit tests (`cargo test`)

Run with `make test` (or `cargo test`). On a machine with no GPU, set
`MOE_SKIP_GPU_TESTS=1`; a device-dependent test then calls
`brain_testutil::gpu_tests_skipped()`, which prints `SKIP: ...` naming the test
and is a hard failure under `BRAIN_REQUIRE_FIXTURES`. A test never reads that
variable itself, and never returns early on a bare `eprintln!("skipping")`: a
skip that cargo reports as a pass certifies nothing. Use `brain_testutil::skip`
(absent fixture), `skip_unavailable` (absent hardware) or
`#[ignore = "needs a GPU"]`. A test that opens a real GPU itself
(`Gpu::new_gpu`, `Gpu::new_wgpu`, `WgpuBackend::new`) first calls
`brain_testutil::gpu_unavailable(gpu_core::testgpu::missing_gpu())`, which skips
by name when the selection names no card (the CPU backend selected, or no
adapter visible) and under `MOE_SKIP_GPU_TESTS`: without it the test panics
inside the adapter request on a host with no GPU, which reads as a broken kernel.
`make check/test-skips` fails on a new silent skip and on a test-file function
that opens a GPU with no guard before the open (an `#[ignore]`d benchmark and a
`card_tests!` binary are exempt), and the legacy skips in
`scripts/gates/test-skips.allow` only shrink.

A test binary runs its tests side by side, so a test changes no process-wide
selection. One that needs a backend or a tile budget scopes it to its own
thread with `gpu_core::with_backend` or `model::block::with_tile_budget_words`;
`gpu_core::set_default_backend` is the CLI's. A test that needs one kernel
candidate pins it for its own thread with `gpu_core::pin_candidate` (a guard);
`gpu_core::force_candidate` and `clear_forced_candidates` are the CLI's, and a
test's clear once took the bf16 form from the gdn test running beside it.
A test opens only the cards the selection names (`--device`, see "Test binaries take their device and inputs as arguments"):
it counts and picks them with `gpu_core::testgpu::cards`, `stage_cards` (a
multi-card test) and `card` (one by index, refused when unselected), never
`devices::gpus()` or a card count, which name cards that belong to someone else
on a shared node; with the CPU backend selected there are none, and the test
skips by name. A test that spawns the `brain` binary (`crates/cli/tests`) is not
bound by that selection: the CLI reads no device variable and opens
every card it sees unless the test passes `--device`, so on a node whose cards
serve other work run that suite with the cards hidden (`CUDA_VISIBLE_DEVICES=""`
and a Vulkan ICD list that names none, e.g. `VK_ICD_FILENAMES=/nonexistent.json`). A fixture under the temporary directory is a
`brain_testutil::Scratch`, which removes it when the test ends or panics. A test that set the process
backend to the CPU once moved every device built after it in the binary onto
the CPU, and tests comparing two builds failed only in the full run.

### `testdata/` - fixture inputs and goldens, not a model store

Parity/import tests across many crates (`fastvlm`, `moondream`, `qwenvl`, `nemotron`,
`qwen-asr`, `sam2`, `zimage`, `vae`, `clip`, `scrfd`, `arcface`, `tts`, `codec`, `speaker`,
`vqgan`, `wm-genie`, `flux2`, `qwen`, `diffusion`, `npu`, `audio`, `kronos`, `chronos2`,
`wan`, `s3dit`, `ltxv`, `gemma4`) resolve their
fixtures through `brain_testutil::testdata(rel)` (one implementation, shared as a
dev-dependency, rather than a byte-identical function copy-pasted into every one of
those crates). It resolves to `$BRAIN_TESTDATA` if set, else the gitignored
`<repo>/testdata/`.

**`testdata/` holds test inputs and goldens ONLY** - dumped-golden tensors a test
compares against and small input media (audio clips, images). It must never hold a
`.git` directory, runnable code (upstream source, notebooks, docs), or a model
checkpoint: `scripts/data/fetch-testdata.sh`, the one thing that populates it,
unconditionally strips `.git` and `.cache/huggingface` from everything it mirrors,
plus an extra exclusion list for trees whose mirror is a whole upstream checkout
(a `.py`/`.ipynb`/`.md`/`.pdf`/`.mp4`/`.pt` exclusion for the vision-language tree
- none of its consuming crates' tests read any of those).

**Real upstream checkpoints (`fastvlm`, `moondream`, `qwenvl`, `nemotron`,
`qwen-asr`'s parity/import tests) live in the model store, not `testdata/`** - the
same `<models-dir>/<vendor>/<repo>/` tree `brain serve`'s auto-fetch (and
`crates/modelstore::execute`) writes and scans (see `docs/reference/models/naming.md`).
Tests resolve one with
`brain_testutil::model_dir("<vendor>/<repo>")`, which wraps
`brain_modelstore::default_root()` (`$XDG_DATA_HOME/brain/models`, else `$HOME/.local/share/brain/models`) - `None` when
unresolvable, which every call site turns into an empty path via `unwrap_or_default()`
so the existing `Path::new(&format!("{ckpt}/…")).exists()` skip check stays correct
either way.

Populate `testdata/` with `make testdata/fetch` (hard-links goldens and media from
a local mirror - `BRAIN_*_MIRROR` env vars, the ONE place a machine-specific path
may appear in this repo). It does **not** download or copy the
store's checkpoints: it reports each one present or absent and names the
`brain pull <vendor>/<repo>` that fetches it, because the model store is
usually on a different filesystem from any mirror, where the hard link fails and
a fallback copy would silently duplicate tens of gigabytes.
A test whose fixture is still absent **skips
itself**, and it does so through **`brain_testutil::skip(reason)`** - never a
bare `eprintln!` + early return, and never `panic!`. The helper exists because
cargo reports a skipped test as a PASS, so a skip that does not name itself is
indistinguishable from a comparison that ran; routing through it also lets
`BRAIN_REQUIRE_FIXTURES=1` (what `make test/parity/strict` sets) turn every
absent-fixture skip into a hard failure in a run whose purpose is to prove
parity. A skip for absent HARDWARE is the other helper,
**`brain_testutil::skip_unavailable(reason)`**, which no flag may turn fatal -
`BRAIN_REQUIRE_FIXTURES` asserts "the data is on this box" and has nothing to
say about a box with no discrete GPU, no NPU, no OpenVINO and no ffmpeg. A
third bucket is code that IS implemented and capability-gated but whose gated
branch this box's hardware never exercises (FP8 tensor cores, AMX,
AVX-512+VNNI): **`brain_testutil::skip_unvalidated_capability(cap, reason)`**
prints a prominent warning naming the capability and why it is unvalidated
here, states plainly that the result MAY FAIL on hardware that has it, and
appends a row to a machine-readable ledger (`make test/capability-report`
renders it) - modelled on how firmware/RTOS suites gate on a hardware test
harness rather than skip silently. Non-fatal by default like
`skip_unavailable`, but `BRAIN_REQUIRE_CAPABILITIES=<comma-separated caps>`
promotes a named capability's skip to a hard failure on the box that DOES have
it - see "Test-only environment variables" below. Which bucket a skip is in is
a judgement a reviewer must be able to check by reading the call, which is why
there are three functions and not one flag.

Verify a change here by removing `testdata/`, re-running `make testdata/fetch`,
and re-running the crates in the table above; a fixture that stopped resolving
shows up as a new skip, not a failure, which is itself the bug to look for.

## 2. Backprop correctness gate - numerical gradient check

`crates/gradcheck` is the backprop oracle: finite differences against the
analytic WGSL gradient, no PyTorch. Run it with `make test/gradcheck`, and after
any forward or backward math change.

- **Full backward plus a `gradcheck` entry point is the default for every new
  model.** Forward-only is an exception that names its constraint in the
  model's roadmap ledger, in the same change. The entry points are
  `grep 'pub fn check_' crates/gradcheck/src/`; one that is not wired into
  `crates/gradcheck/tests/` is not a gate.
- **The default directional check does not catch a partially wrong
  gradient.** It contracts a tensor onto random ±1 directions and keeps the
  best-agreeing one, so a folded or shared parameter accumulated over only some of its
  contributors can pass (knowledge #187). Use `gradcheck::elementwise_check`
  (per-entry central differences) for every folded or shared parameter.
- **`Builder::push_step` is not differentiable.** A stage emitted past the
  tape has no backward at all rather than an unchecked one (knowledge #55,
  #89); record it.
- **Forward is SSA-style**: each stage writes a fresh buffer that doubles as
  the backprop activation cache. Preserve that when adding stages.
- **One device per test binary**: tests take their device from
  `gpu_core::testgpu::dev(KERNELS)`, a shared weak pool, never a per-crate
  fixture (a device per model object deadlocks the driver under concurrency).

Imported models are additionally parity-gated stage by stage against dumped
goldens (`tools/goldens/*_dump_reference.py`); parity proves the forward,
never the backward.

## 2b. A training optimisation is held to the path it replaces

An optimisation of a training path (fewer rows, fewer passes, a lazier reference) lands with a step-parity test on the
fixed real records of `brain_testutil::step_parity`: one optimiser step from a fixed adapter state through the old and the
new path, comparing loss, per-token log-probabilities, every adapter gradient and the post-step weights. The band is the
old path run twice, floored at the agreement bound of the step's longest reduction (knowledge #532); the old path stays
runnable in the test. Examples: `qwen3` `step_parity`, `rl` `kto_step_parity`. A change that cannot meet the band is a
new arm, not an optimisation.

## 2c. A trainer's parameter order is its model's order

A `ParamStore` keeps registration order and a clipped step sums the gradient norm in it, so a role list built by
iterating a `HashMap` or `HashSet` (random seed per map) makes a run unrepeatable and a resume unequal to the run it
continues. Build role lists from the model's declared order (`param_list`, a manifest) or a `BTreeMap`, and sort names
before any host-side float reduction over a map. A trainer's test compares `store.params` with the declared names
(knowledge entry 655).

## 2a. Concurrency protocols are model-checked

A protocol between threads (a lock-guarded handoff, a reply that must be sent
exactly once, a reservation released on every path) is checked by exhaustive
exploration, not only by a test that happens to hit one interleaving. The model
lives beside the crate's integration tests as a state machine whose actions are
the code's critical sections, with a table mapping each action to the function
that performs it; the explorer visits every reachable state for small bounds,
checks the safety invariants in each, and checks the liveness conditions in
every state with no successor. It prints the shortest trace to a violation.
A change to the protocol changes the model in the same commit, and a model is
only trusted once a deliberate bug in it has been seen to fail.

- `crates/residency/tests/it/late_join_model.rs`: the dispatcher's late-job
  inbox and a running group (every job answered exactly once, none stranded,
  batch limit kept, a healthy group never errors a late job).
- `crates/residency/tests/it/supervisor_model.rs`: supervised device work on
  the lanes with the real circuit breaker (a device never runs two exclusive
  operations, every operation answered exactly once, every killed worker
  reaped, no work admitted while a breaker is open); each deliberate bug in
  it is checked to fail.
- `crates/residency/tests/it/host_exchange_model.rs`: a hosted model's jobs
  crossing the worker socket with progress, cancellation and a worker that
  may die (every job answered once, `cancelled` only when its caller asked
  and never for a job that ran to completion, no cancellation that reached
  the worker dropped); each deliberate bug in it is checked to fail.

## 3. Federated round-trip & integrity

- `split → merge` reconstructs a checkpoint **tensor-for-tensor** (identity).
- Overlay assembly replaces exactly the targeted expert (last-wins), leaving
  others byte-identical.
- Manifests carry per-file SHA-256 + a base-config hash; `verify` rejects any
  tampering or config mismatch.
- `make federated/demo` exercises the whole pipeline on a real trained MoE.

## 4. Same-input model comparison (the "which is best" answer)

`crates/eval` provides one metric set applied identically across models:
- **Validation perplexity** = `exp(mean next-token CE)` on the val split - the
  architecture-agnostic number.
- **Task exact-match** for `LHS=RHS` datasets (calculator/reverser/wordcalc):
  greedily decode the RHS on a **held-out tail** and check string equality - the
  honest "did it learn the rule" metric (separate from perplexity, per README §3).

`make bench` trains + evaluates the GPT baseline on the shared char datasets with
a fixed seed/splits so runs are comparable.

## 5. Integration (Makefile, CI-time)

`make gpt/<dataset>/data` -> `make gpt/<dataset>/train` -> `make gpt/<dataset>/eval` runs the
full data->train->eval path; `make federated/demo` runs the federated round-trip;
`make test/gradcheck` runs the correctness gate. All complete on tiny configs quickly
enough for CI.

## 6. End-to-end (`bats`, real sockets/processes)

Layered above the cargo test suites: full processes, real sockets, real signals.
Nothing here needs GPU or trained weights unless a suite says so; each one is
independently runnable and skips honestly (never fails) when its prerequisite
tooling or weights are absent.

| Suite | `make` target | What it proves |
|---|---|---|
| `tests/e2e/api_conformance.bats` | `test/e2e/api-conformance` | The OpenAI/Anthropic/OpenRouter HTTP dialects, over a real socket, against the deterministic `brain serve --mock` model - schema-validated against the vendored OpenAPI specs, plus the auth/DoS/error-hygiene security matrix. |
| `tests/e2e/shutdown.bats` | `test/e2e/shutdown` | `brain serve` actually exits on SIGINT/SIGTERM, for every surface combination (`--dbus` alone, `--dbus --openai` together, `--openai` alone) - each test starts and kills its own server. |
| `tests/e2e/samples.bats` + `tests/e2e/samples_manifest.bats` | `test/e2e/samples` | Every sample script under `samples/{shell,python}/` actually runs (against the mock, where the model it needs has a mock equivalent) or skips with a clear, honest reason - not silently. The completeness check (its own bats file, not gated behind the harness's own skip conditions) fails the suite if a tracked sample script is missing from `tests/e2e/samples/manifest.tsv`, so a newly-added, never-wired sample cannot rot the way examples used to before this suite existed. |
| `tests/e2e/ready.bats` | `test/e2e/ready` | `brain serve --ready-file PATH` appears only after **every** requested surface (HTTP dialects + D-Bus) has bound its listener, and never at all when one fails - and therefore strictly after `--api-keys-out` is written, so a script can wait on one file and then read the keys with no retry. Covers a full bind, a failed bind, a partial bind, and D-Bus alone / D-Bus+HTTP together. |
| `tests/e2e/claude_code.bats` | `test/e2e/claude-code` | The real `claude` CLI working end-to-end against `brain serve --anthropic` (the deterministic mock model (`brain serve --mock`), so it needs no weights and never hangs on a cold fetch). Skips cleanly unless `claude`/`jq`/`timeout` and a brain binary are present. |
| `tests/e2e/scheduler.bats` | `test/e2e/scheduler` | Heavy, opt-in (`BRAIN_E2E=1`): residency scheduler batching/eviction, and the generate→detect→annotate pipeline, against **real** z-image + yolo weights and a GPU. Not part of the fast lane - `tests/e2e/samples.bats` runs the same generate/detect sample against the mock instead. |

`make test/e2e` runs the four fast suites (api-conformance, shutdown, examples,
ready) in one shot; `make test/full` folds that into the release gate alongside the
cargo lanes. `claude-code` and `scheduler` stay separate targets - they need real
weights/a real `claude` install/a GPU, which the fast lane deliberately does not
require.

`make test/full` also runs **`make test/parity/strict`**, and that is the one member
of the release gate that can fail for want of DATA rather than for want of
correct code. Everything else in the list is green on a box with no fixtures at
all, because cargo reports a skipped test as a PASS - so the cargo lanes cannot,
by construction, tell "every reference comparison matched" apart from "no
reference comparison ran". `test/parity/strict` re-runs the fixture-gated parity
suites with `BRAIN_REQUIRE_FIXTURES=1`, which turns each absent-fixture skip
into a hard failure, so a green run is evidence the comparisons happened. Its
default suite list is what `make testdata/fetch` provisions; where a suite
genuinely cannot be provisioned, narrow the list visibly
(`make test/full PARITY_STRICT_SUITES="..."`) rather than dropping the target,
because a narrowed list still says which comparisons were certified.

**Server lifecycle discipline**, followed by every suite above that starts a
process: record `$!` into a file immediately, poll readiness (never a fixed
sleep), and `teardown_file` kills **only** that recorded PID - never `pkill`. The
D-Bus suites additionally spin up a **private** `dbus-daemon` per run
(`dbus-daemon --session --fork --print-address --print-pid=3`) so nothing here
ever touches the real session/system bus.

### Test binaries take their device and inputs as arguments

A libtest binary rejects every option it does not know, which is why a test's device and the location of a
checkpoint used to travel in variables. The answer is `brain_testutil::harness`: an integration test target with
`harness = false` whose root is `brain_testutil::main!();` and whose tests are marked `#[brain_testutil::test]`
(a `#[test]` there is never run; `check-test-device-seam.sh` refuses it). It accepts every libtest option
(filters, `--exact`, `--skip`, `--ignored`, `--include-ignored`, `--list`, `--test-threads`, `--nocapture`, `--format`,
joined `--opt=value` forms; `cargo test` and nextest work unchanged) and adds:

| Argument | Meaning |
| --- | --- |
| `--device D [--backend B]` | the compute the tests run on, in the CLI's grammar (`cpu`, `vulkan`, `gpu0`, `gpu:cuda`, `software`); none means the CPU. A device the host cannot give exits 2 and runs nothing |
| `--input NAME=PATH` | a named file or directory, read with `brain_testutil::input("name")`; `require_input` skips naming the flag when absent |
| `--param NAME=VALUE` | a named number or text, read with `brain_testutil::param("name", default)` |
| `--models-dir DIR` | the models directory the store resolves in; `brain_testutil::stored_model("vendor/repo")` skips naming the flag when the model is absent |
| `--testdata DIR` | the fixture tree `brain_testutil::testdata` resolves in |
| `--no-native-kernels`, `--profile-replays N` | the CLI's kernel flags |

Tests run side by side on `--test-threads` threads, output not captured. A target that lists its tests instead
(`brain_testutil::card_tests!(a, b; host: c; ignored: d)`) runs them one after another on the card named, and reports
a card test with no `--device` as ignored with the command line that would run it. Unit tests inside a crate
(`cargo test --lib`) stay on libtest and run on the CPU; a test that needs a GPU or a checkpoint is an integration test
of a harness binary. A test reads its device with `brain_testutil::device::device()` and demands a GPU with
`device::gpu()`. The gates pass the arguments after `--`: `cargo test -p brain-gradcheck --test it -- --device
gpu1 --backend cuda`; `make test/cuda` and `make test/vulkan` run every crate's harness binaries on a backend
(`scripts/test/cuda-matrix.py` reports the crates that have none).

**Converting a crate's tests, mechanically** (one crate or group at a time):

1. `scripts/test/convert-harness.py crates/<crate> <target>` for each integration target that reads an environment
   variable or needs a device (`--check` first). It adds the `[[test]]` entry with `harness = false`, rewrites
   `#[test]` to `#[brain_testutil::test]` across the target's files and puts `brain_testutil::main!();` in its root; it
   refuses `#[cfg(test)]` inside the target and a test attribute other than `#[test]` (`#[tokio::test]`), which
   need moving by hand first.
2. Replace each path variable read: a checkpoint or directory becomes `brain_testutil::require_input("<model>-<what>")`
   (name it after the variable: `QWEN35_GGUF` is `qwen35-gguf`), or `stored_model("vendor/repo")` where the model is
   the store's; a number becomes `brain_testutil::param("name", default)`. A helper that several files share lives
   once in the target's root. Remove the variable's rows from `scripts/gates/env-reads.allow` and fix the prose that
   named it (the flag to pass is `-- --input <name>=PATH`).
3. Tests keep using `brain_testutil::device` and the testgpu helpers: they read what the harness published.
4. Run `cargo test -p <crate> --test <target>` (CPU), `cargo clippy -p <crate> --all-targets -- -D warnings`, then
   `check-env-reads.sh`, `check-test-device-seam.sh`.

### Validating GPU kernels without a GPU (software Vulkan)

On a node whose cards belong to other jobs, the CPU JIT skips every
workgroup-barrier kernel by name. `--device software` (the CLI's flag, or a harness
binary's) builds on Mesa lavapipe through wgpu instead: no CUDA context,
no NVIDIA driver, no card index, and `DeviceCaps::workgroup_reductions` true.

```bash
source ~/project/shared/containers/lavapipe/env.sh   # lavapipe ICD, CUDA_VISIBLE_DEVICES=""
make test/one P=brain-ricursive T=it ARGS="--device software lsa --test-threads=1"
cargo test --profile fast -p brain-model --test moe_block_gradcheck -- --device software
```

Check the `adapter: llvmpipe ... (Cpu, Vulkan)` line. lavapipe caps one storage
binding at 128 MiB, so a test that binds a larger weight fails in
`create_bind_group`; that is its limit, not a kernel defect. No timing from it is
a GPU number. Outcomes: `.agents/roadmap/lsa.md`.

A characterization pin (`brain_testutil::pinned`, each model's
`tests/it/forward_pins.rs`) of a computation that runs on `--device` holds one
table and one kernel census per backend, so a run under `--device software`
guards the WGSL kernels against lavapipe's own bits, as a CPU run guards the CPU
backend's; a backend without a pin fails and prints the entry to paste (the
module doc of `crates/testutil/src/pinned.rs` has the contract).

## Test-only environment variables

These gate test fixtures, weight-required test paths, or benchmark knobs. None
of them are read by production serving code - they exist only so a test can
skip cleanly when its prerequisite isn't present, or so a benchmark can be
tuned from the environment instead of a recompile.

**Device / GPU selection for tests:** the device is an argument of the test binary, not a variable (the
section above); what remains here are the hardware probes.
- `BRAIN_NPU_DEVICE` - selects the NPU device for npu-crate tests.
- `BRAIN_KRONOS_TOKENIZER`, `BRAIN_KRONOS_DECODER` - the Kronos checkpoints the npu export tests and the cli skill evaluation read; the kronos crate's own tests take them as `--input kronos-tokenizer` and `--input kronos-decoder`.
- `BRAIN_OV_PROBE`, `BRAIN_NPU_AVAILABLE` - turn on the npu-crate tests that need an OpenVINO
  runtime. With no NPU, `BRAIN_NPU_DEVICE=CPU` runs every export's parity check on OpenVINO's CPU
  plugin; the `openvino` Python wheel carries a usable runtime (`libopenvino_c.so` is its
  versioned `libopenvino_c.so.<n>`, found through `LD_LIBRARY_PATH`).
- `MOE_SKIP_GPU_TESTS` - skips device-dependent tests on a machine with no GPU; read only by
  `brain_testutil::gpu_tests_skipped` (fatal under `BRAIN_REQUIRE_FIXTURES`).
- `--param shard-gpus=A,B` - the cards a pipeline/tensor-parallel sharding test places its stages on, in place of the first two the device selection names (`brain_testutil::card_list`).
- `backend_api::hardware::set_reclaim_ceiling` - overrides `backend_api::hardware::reclaim_ceiling`'s
  dropped-but-not-yet-reclaimed-memory threshold (bytes) so a test can cross it
  with megabyte buffers instead of the multi-gigabyte scale the real ceiling
  only becomes reachable at in production - see `gpu_core::Transient`'s own
  tests. Process-wide, so a test wanting a different ceiling sets it in a
  child process of its own.

**End-to-end (bats) inputs:**
- `BRAIN_LAVAPIPE_ENV` - the lavapipe environment file (`source`d before a `--device software` server starts) that
  `tests/e2e/ripple.bats` needs for its sparse-attention case; absent, that case skips by name.
  `tests/e2e/ripple.bats` also reads `testdata/ricursive/ripple-65b-partial/` (the published
  `chat_template.jinja`, and for the last case the two-layer partial checkpoint); the models it serves are built
  by `tools/goldens/ripple_serve_fixture.py`.
- `RIPPLE_DEVICE` / `RIPPLE_BACKEND` / `RIPPLE_PORT` - `tests/e2e/ripple.bats` runs every case on that `--device` (and
  `--backend cuda|vulkan` for a card) instead of its default split (cpu cases on the CPU backend, sparse-attention
  cases on `software`); a case that cannot hold on the device skips by name. Set by
  `make test/gpu/ripple/e2e DEVICE=gpu0 BACKEND=cuda`; the plan is `.agents/roadmap/ripple-gpu-validation.md`.

**Benchmark knobs:**
- `BRAIN_BENCH_REPS` - repetition count for a benchmark harness.

**Golden/fixture file paths:**
- `BRAIN_GGUF_TESTFILE` - path to a GGUF fixture for GGUF-reader tests. Also
  satisfied automatically by any `*.gguf` already in the model store, so the
  reader smoke does not need this set on a box that has fetched one.
- `BRAIN_INT8_TEST` - enables/points at an int8-specific test fixture.

**Host-resolved-param mechanism** (`crates/capability`'s own unit tests for
`ParamSpec::host_env` - stand-ins for a real `BRAIN_*_WEIGHTS`/`_DIR`, never
read by anything that ships): `BRAIN_TEST_HOST_WEIGHTS`,
`BRAIN_TEST_HOST_OVERRIDE`, `BRAIN_TEST_HOST_SERVED`, `BRAIN_TEST_HOST_EMPTY`, `BRAIN_TEST_HOST_UNSET`
(deliberately never set - it is what "this machine has not configured it"
looks like).

**Resolver-migration test fixture** (`crates/cli/src/resolve.rs`'s
`multi_role_fixture`, a hand-built `Arch` exercised through a seam that never
resolves from the live registry, so it can never go stale as real
architectures migrate onto the model-store resolver): `BRAIN_RESOLVETESTARCH_DIT`,
`BRAIN_RESOLVETESTARCH_VAE` - never read outside that one fixture.

**Model-weights-required test gates** (each enables a parity/import/training test
that needs a real checkpoint; unset means the test skips):
`BRAIN_EVA_CLIP`, `BRAIN_CONTROLNET`, `BRAIN_PULID`, `BRAIN_INSTANTID`,
`BRAIN_INSTANTID_CKPT`, `BRAIN_INSTANTID_CODE`, `BRAIN_T5ENCODER_XXL`, `BRAIN_ESRGAN`,
`BRAIN_CODEFORMER_WEIGHTS`, `BRAIN_VQGAN_WEIGHTS`, `BRAIN_QWEN3VL_WEIGHTS`, `BRAIN_QWEN3OMNIMOE_HF_DIR`,
`BRAIN_FLUX1_FULL`, `BRAIN_FLUX2_TRANSFORMER`, `BRAIN_FLUX2_DIT`, `BRAIN_FLUX2_VAE`, `BRAIN_FLUX2_BATCH_LADDER`,
`BRAIN_FLUX2_BATCH_PRECISION`, `BRAIN_FLUX2_BATCH_REPS`, `BRAIN_S3DIT_I8`,
`BRAIN_LFM25_230M`, `BRAIN_LFM25_350M`, `BRAIN_QWEN3_4B`,
`BRAIN_QWEN3OMNIMOE_IMPORT_OUT`,
`BRAIN_MOONDREAM3_CKPT`, `BRAIN_QWEN3VL_CKPT`, `BRAIN_FASTVLM_CKPT`,
`BRAIN_FASTVLM_WEIGHTS` (a second, narrower fixture var:
`crates/fastvlm/src/captioner.rs`'s own real-image test reads this one
directly, independent of `BRAIN_FASTVLM_CKPT`),
`BRAIN_LLAVA_WEIGHTS` (`crates/llava/src/captioner.rs`'s real-image test),
`BRAIN_QWEN3TTS_WEIGHTS` + `BRAIN_QWEN3TTS_CKPT` (`crates/runtime/src/tts.rs`'s
real-checkpoint synthesis test; `crates/mimi`'s stream parity reads the first),
`BRAIN_FASTVLM_TEST_IMG`, `BRAIN_VL_PARITY_OUT`, `BRAIN_REF_RECT`.
The `crates/wan` real-weight suites take `--input wan-dit`, `--input wan-vae` and `--input wan-gguf` (the GGUF falls
back to whatever `*.gguf` the model store holds for `city96/Wan2.1-T2V-14B-gguf`), and `--param wan-gguf-out=DIR` for
where the `#[ignore]`d full conversion leaves its ~53 GiB checkpoint (a scratch directory removed afterwards otherwise).
The real-weight `crates/ltxv` suites read no variable: every LTX-2.5 file comes
from the model store entry `Lightricks/LTX-2.5` (`ltxv::spec::store_paths` for a
whole generation, the file by name for a component parity suite, falling back
to `resources/ltxv/weights/<role>/<file>`).

**`fetch-testdata` mirror paths** (local-mirror source for `make testdata/fetch`;
the one place a machine-specific path may appear in this repo). Two kinds:

- `BRAIN_MODEL_MIRROR` - a populated **model store** (`<vendor>/<repo>` layout) to
  hard-link out of, for the handful of checkpoints whose tests read them from
  `testdata/` rather than the store (the antelopev2 ONNX pair, the Qwen3-TTS
  checkpoint, SDXL's CLIP tokenizer). It replaced the per-domain
  `BRAIN_SAM2_MIRROR` / `BRAIN_IDENTITY_MIRROR` / `BRAIN_UNET_MIRROR` roots, whose
  `<root>/<domain>/weights/…` layout predates the model store.
- `BRAIN_ASR_MIRROR`, `BRAIN_VL_MIRROR`, `BRAIN_TTS_MIRROR`, `BRAIN_GOLDEN_MIRROR` -
  dumped goldens and raw test media, which are not checkpoints, are not in the
  model store, and have no canonical address. Regenerated per box (the script
  names the `tools/goldens/*_dump_reference.py` for each), so a run that reports
  them absent is reporting the normal state, not a misconfiguration.

Plus `BRAIN_DIAMOND_REPO`, `BRAIN_GENIEREDUX_REPO`.

**Test/bench infrastructure:**
- `BRAIN_LOG_WEIGHTS` - verbose weight-loading logging in a test/bench run.
- `BRAIN_BIN` - path to the `brain` binary for e2e/bats suites.
- `BRAIN_TTS_SOCK` - socket path a TTS e2e test connects to.
- `BRAIN_TESTDATA` - overrides the `testdata/` resolution root (see §1).
- `BRAIN_REQUIRE_FIXTURES` - turns every `brain_testutil::skip` into a hard
  failure. Skipping an absent fixture is the right default, but cargo reports a
  skip as a PASS, so a green `cargo test -p <crate>` is on its own no evidence
  that a parity comparison happened at all. Set this in any run whose PURPOSE is
  to prove parity (`make test/parity/wan` is the worked example) and every comparison
  that did not really run turns the suite red. This was not hypothetical: the
  Wan suite reported `ok` while 7 of its 9 VAE stage comparisons and its real
  1.3B transformer comparison were all silently skipping, because their weights
  resolve from the environment.
- `BRAIN_REQUIRE_GOLDEN_SOURCE` - turns "this golden does not record which
  checkpoint produced it" into a hard failure. A golden dump is tensors plus a
  claim, and the claim only means anything together with the checkpoint that
  produced it; `tools/goldens/golden_source.py` writes that provenance and
  `brain_testutil::golden::Source` enforces it. A *mismatch* is always loud (it
  routes through `brain_testutil::skip`, so it is fatal under
  `BRAIN_REQUIRE_FIXTURES` too). This flag is about the weaker case: a dump from
  before the convention, which prints `UNVERIFIED GOLDEN SOURCE` and still runs.
  It is a ratchet, like the clippy one - switch it on per suite as each dumper
  is re-run, rather than taking every suite red at once.
- `BRAIN_CAPABILITY_LEDGER` - overrides where
  `brain_testutil::skip_unvalidated_capability` appends its ledger row (default
  `<repo>/out/capability-ledger.tsv`). Test isolation only, so parallel tests
  that exercise the gate itself don't interleave writes into the real ledger.
- `BRAIN_REQUIRE_CAPABILITIES` - comma-separated capability names
  (`fp8-tensor-core`, `avx512-vnni`, ...); any `cap` named here turns its
  matching `brain_testutil::skip_unvalidated_capability(cap, reason)` call into
  a hard failure instead of a loud, ledgered skip. The capability analogue of
  `BRAIN_REQUIRE_FIXTURES`, keyed by a list rather than one flag because a
  box's capabilities are graded (some present, some not), not a single
  present/absent fact the way "has a GPU" is. `make test/capability-report`
  renders the ledger.
- The model-store root tests resolve checkpoints under is `brain_modelstore::default_root()`; a test with a scratch
  store publishes it with `brain_modelstore::publish_models_dir`.
- `BRAIN_E2E` - enables the heavy, opt-in e2e suites (real weights + GPU).
- `BRAIN_SUPIR_ALLOW_FULL_MEMORY` - opts a SUPIR full-forward test (the
  `supir_bench full` subcommand takes `--allow-full-memory`) into recording the true combined
  trunk+adaptors+backbone graph, unmodified. Off by default because on a
  device without enough memory for that graph, recording it fails loudly
  (an out-of-memory error from the graphics backend) rather than degrading -
  the same reason flux2's `allow_non_commercial` gates a licence opt-in rather than
  silently switching behaviour. Set it only on a machine known to have
  enough device memory for the whole checkpoint.

**Production-namespaced but test-only in practice** (these look like serving
config but in this codebase only ever gate whole test suites):
`BRAIN_QWEN_TE_SHARD`, `BRAIN_VAE_DEVICE`, `BRAIN_VQGAN_DEVICE`,
`BRAIN_CODEFORMER_DEVICE`, `BRAIN_SDXL` (the
sdxl-base-1.0 directory the SDXL, CLIP and VAE parity suites load).

**Config-loader fixtures:** `BRAIN_TEST_CONFIG_FILLED`, `BRAIN_TEST_CONFIG_INHERITED`,
`BRAIN_TEST_CONFIG_NUMBER`, `BRAIN_TEST_CONFIG_BOOL` are read only by
`crates/cli/src/main.rs`'s own config-file tests, which write a config naming
them and assert that the loader exported each one into the process
environment with the right type. They configure nothing and no shipped code
path reads them - they are here because `make check/scripts` requires every
`BRAIN_*` variable read anywhere under `crates/` to be documented, and a
test fixture's variable is documented by saying it is one.

## Internal engine-tuning environment variables

Real production reads, but kernel-selection A/B switches and debug/benchmark
knobs for contributors doing kernel or performance work - not part of the
user-facing configuration surface in `docs/reference/configuration.md`. A user
should never need to set these; a contributor profiling or bisecting a kernel
regression will.

**Kernel-variant A/B switches** (force the naive/reference kernel instead of
the selector's normal choice, for isolating a regression to one variant):
`vision::set_conv_as_gemm` (the YOLO-style dense conv as im2col + GEMM or direct);
the selection switches are brain flags: `--naive-gemm` (every size-adaptive GEMM
picker, `model::block::pick_gemm`, stays on the naive kernel; in a test
`gpu_core::select::set_naive_gemm`), `--no-cpu-fast-paths` (the CPU backend keeps
every kernel on the shape-independent JIT; `backend_cpu::CpuBackend::with_options`
for one backend), `--checked-kernels`, `--gpu-validation off|on|gpu`, `--no-kernel-upgrade`, `--no-coop-ln`,
`--no-coop-gradnorm`, `--conv1d-gemm auto|off|force` (`off` pins the 1D
convolutions to the direct kernels, `force` to the GEMM lowering below its
`Cout` threshold - the only way a sweep can see the sub-threshold side),
`brain --no-flash-cross` (pins text cross-attention to the
materialized scores/softmax/apply trio instead of the fused flash kernel;
without it an A/B on a capable device compares the fused path against itself),
`ltxv::block::BlockExec` on an LTX-2.5 DiT session (`scratch_pool: false`
creates and destroys a block's temporaries per block instead of replaying
`gpu_core::scratch`'s arena, `pipelined: false` runs the block loop strictly
serially - the losing arms `crates/ltxv/tests/{scratch_pool,block_pipeline}.rs`
compare the shipped path against bit for bit).

**Profiling / roofline internals:**
`brain --roof-probe auto|off|on` (whether the roofline probe runs; `auto`
skips the CPU backend),
`model::block::set_tile_budget_words` / `with_tile_budget_words` (force the
tiled-matmul binding-size budget, process-wide or for one thread).

**Training-memory tradeoff:** `BRAIN_OFFLOAD_ADAM` (keep optimizer state in
host RAM instead of device memory).

**Conv-as-GEMM scratch budget:** `brain --conv-col-mib <MiB>` caps the im2col
scratch for every conv lowering - 1D (`gpu_core::conv`), 2D and 3D (`vae::blocks`,
`vae::blocks3d`).

**Per-model dev/debug knobs:** the developer binaries take their checkpoints and switches as arguments:
`mm3_bench --dit/--vocoder/--depth DIR` (the MiniMax Music 3 component directories; the depth decoder's real-weight
test reads `BRAIN_MINIMAXMUSIC3_DEPTH`), `zimage_bench --dit FILE [--layers N]` (the Z-Image DiT and an optional
layer truncation), `flux2_bench --baseline` (the pre-optimisation kernel set) and `--vae PATH`,
`qwen3vl_bench --weights DIR`, `qwen35moe_decode_profile --gguf FILE`,
`vae::blocks3d::set_fused_channel_norm` (select the composed permute/norm/permute
channel-norm form instead of the fused kernel - the losing arm of a bit-identical
A/B, kept reachable so the comparison can still be run),
`BRAIN_WAN_T5_FORCE_GPU` (run the umT5-XXL parity test on a GPU anyway - it
skips by default because 22.72 GB of fp32 weights exceed a 24 GB card).
`ltxv_bench decode` takes its
instruments as options: `--lf-subst dst=src` (overwrite latent frame `dst` with
`src` before decoding, to isolate a latent frame's temporal receptive field),
`--upsample` (run the store's x2 latent upscaler first, no refinement),
`--upsample-raw` (skip its un-normalize/statistics step) and `--pixel-dump
<path>` (write the decoded pixel frames).

**LTX-2.5 knobs** are request options, not variables: `GenOpts::runtime`
(`--resident-blocks`, `--two-stage`, `--vae-tiling`, `--text-precision`,
`--no-text-cache`, `--text-cache-max-bytes`, `--latent-dump`,
`--av-fp32-reference`) and `LongOpts` (`--max-window-tokens`). `--device gpu0` keeps a run's CFG pair on one card.

**CUDA memory and profiling knobs:** `brain --block-cache-mb <MiB>` (size of the
held-freed-block cache; `0` turns it off, unset sizes it from device memory
between 256 MiB and 4 GiB), `--no-mempool` (disables the stream-ordered pool the
held blocks come from), `--no-graphs` (no graph capture); `--no-gdn-fast` pins
Gated DeltaNet prefill to the portable kernels for A/B. The
`qwen35_gguf_prefill_profile` binary takes `--arena on|off|drain` (the scratch
arena A/B), `--no-kernel-table` (stop after the production rounds) and
`--stage-debug` (per step, the residual RMS leaving each card and the head's top
five tokens: separates a plumbing bug from a weights bug;
`Qwen35GgufInstance::set_stage_debug` in-process). The
`qwen35moe_decode_profile` binary takes `--prefill <tokens>`
(profile a cold prefill of that many tokens instead of decode),
`--context <tokens>` (the synthetic decode context),
`--batch <sequences>` (sequences decoded together),
`--chunk <tokens>` (its prefill round size),
`--grouped-min-rows <rows>` (the row count from which its expert
GEMMs group their slots), `--tier <spec>` (the weight tier policy) and
`--kv <name>` (the KV tier).

**Stage timings** (the FLUX.2 forward's host and device stages, the Nemotron ASR encode and decode) print under
`--kernel-profile`, beside its per-kernel tables.

**Ad-hoc dev benchmarks (needs a Python + HuggingFace Transformers
environment, unlike `brain perf`):** `tools/bench/bench_qwen_inference.py`
runs brain's CPU/GPU/NPU Qwen3 inference head-to-head against HF Transformers
on the same prompt.
