# Optimizer state, precision and checkpoints for full fine-tuning

Full fine-tuning keeps, per trainable parameter, a value, a gradient, optimizer
state (moments) and optionally a master copy. brain chooses each independently,
per parameter group, and accounts the physical bytes of every one.

## Precision per parameter

`paramstore::precision::ParamPrecision` has four independent fields: value
dtype (`F32`, `Bf16`), gradient dtype, optimizer-state format
(`F32`, `Bf16`, `Int8Block { block }`) and master policy (`None`, `Bf16`,
`F32`), plus a stochastic-rounding switch for low-precision re-encodes.
A `PrecisionPolicy` is an ordered list of matchers (name contains / suffix,
minimum size) over a default; `report` prints, per parameter, which rule
fired and the physical bytes. Nothing is chosen from hardware or memory
pressure silently; `optimizer_state_ladder` gives a memory planner the byte
cost of each candidate state format for a manifest.

## State formats

* `F32`, `Bf16`: plain.
* `Int8Block { block }`: 8-bit codes with one f32 scale (the block maximum) per
  block. First moments and momentum use sign plus a 7-bit square-root map,
  second moments an 8-bit fourth-root map that never decodes a positive value
  to zero. Cost is `1 + 4/block` bytes per element per slot.

Stochastic rounding matters for 8-bit state: an exponential moving average
with decay 0.999 changes a value by less than one code, and nearest rounding
freezes it. The randomness is a function of `(seed, step, tensor, slot,
element)`, so results do not depend on tiling or on resuming.

## Update rules and where they run

`optim::rule::Rule` is the single definition: `AdamW`, `Lion`, `SgdMomentum`.
It runs

* on the host, tile by tile, through `StreamedOptimizer` over an
  `OptimizerStateStorage` (memory or a file, bounded staging independent of the
  parameter count), used by `OffloadAdam`, by a generic trainer through
  `TrainState`, and by a model whose parameters and update live on the host
  (`model::hostopt::HostAdam`: nemotronasr's transducer and acoustic model,
  s3dit's Z-Image trainer), which `trainprec::apply_train_precision` reaches through
  `Model::set_host_optimizer` so `state=bf16`/`state=int8` hold its moments narrow; a
  model with neither a device optimizer state nor a host optimizer refuses any
  state but f32 by name (`hostopt::check_host_state_formats` is the per-model spec);
* on the device, fused decode-update-encode for AdamW with bf16 moments
  (`adamw_bf16.wgsl`, two moments to a word, stochastic rounding optional; qwen3 and
  qwen35) or with int8 moments
  (`adamw_q8.wgsl`, block 64; `adamw_q8_wg.wgsl`, the cooperative form the
  selection policy picks where the device has workgroup reductions), reached through `Optim` when a `ParamStore` is
  built with `new_with_policy_src`; the CUDA backend compiles the same source.
  Both are gated against the host reference.

Two further state forms run on the host streamed path:

* `StateFormat::Log8Block`: 8-bit codes on a logarithmic scale per block
  (constant relative step over ~16 octaves below the block maximum; 8 steps per
  octave signed, 16 non-negative), for heavy-tailed second moments. A positive
  second moment never decodes to zero.
* `Rule::Adafactor` (arXiv:1804.04235, no first moment): the second moment of a
  matrix is `rows + columns` floats (`TrainStateConfig::row_len` names the
  matrices; other tensors keep a plain second moment). It runs in three
  streamed passes over a tensor's gradient tiles, which are whole rows; the
  statistics live in host memory and are checkpointed beside the state
  (`factored.bin`).

Neither has a device kernel: a device-optimised parameter asking for them is
refused by name (`resolve_precisions`).

## Values in a quantized encoding, layer streaming, export

`optim::encoded::EncodedValues` stores a parameter's value in any encoding the
checkpoint codec registry can encode and decode (bf16, int8, NF4, GGUF block
formats, block-scaled FP8);
reading decodes a tile, writing re-encodes one. With an optimizer master copy
this is mixed-precision and quantization-aware training: the master accumulates
the updates, the stored value is its quantization, and the gradient taken at
the stored value is applied to the master (the straight-through estimator).
Without a master a low-precision value loses small updates, and the stochastic
rounding request is refused for encoded values rather than quietly rounded
to nearest.

A trainer that finishes one layer at a time calls `begin_step` once, then
`update_tensor` per tensor. `DeferredPublish` keeps the new values aside until
`publish`, so every gradient of a step is taken against one parameter version
(tied or shared weights make an in-place update wrong). The global clip needs
the whole gradient norm, so a layer-streamed trainer passes its own multiplier.

`export_values` streams values - from the live store, or from the masters
through `MasterView` - into any `TensorSink` in a chosen encoding, a tile at a
time.

## Wiring a trainer

A model supplies only a manifest of `(name, numel)`. A trainer creates a
`optim::trainstate::TrainState` from the manifest, a policy and a rule, and
implements `ParamTiles` (value and gradient tile access). `commit` writes
values, optimizer state, step, seed and the trainer's schedule scalars as one
atomic generation (temporary directory, fsync, rename, length and hash
verification on restore, the two newest valid generations kept); `restore`
returns the newest generation that verifies.

## Full fine-tune of a chat model

What a full fine-tune stores each trainable parameter as is ONE typed value,
`FitOpts::precision` (`model::TrainPrecision`; `ChatFullFineTune::train_precision`
in the SDK). It is parsed once from `state=int8:64,master=f32,sr=on,narrow=on,moments=host,activations=recompute`
(`TrainPrecision::parse`), carried to the model's builder, and part of the
identity a saved training state is resumed under. Nothing is read from the
calling thread (the old thread-scoped policy is gone); `OptimizerState` still
says where the moments live.

The builder resolves the precision parameter by parameter
(`TrainPrecision::resolve`) and returns an error naming the parameter for a
choice the trainer does not run: weights and gradients are f32 device buffers
with no master copy on this path, the device AdamW keeps f32, bf16 or int8
blocks of 64, and any state format (also log8) is held by the host optimizer.
`moments=host` asks for the host optimizer with any format; a format only it
runs implies it.
`activations=keep|recompute|bf16|fp8` says what the backward keeps of the
forward: every layer's intermediates, or only the residual between layers (f32,
or bf16/fp8) with each layer replayed before its backward. A narrow residual is
rounded as the forward writes it, so the backward replays exactly the input the
forward used (`model::saved::Residuals`). The fit loop hands the choice to the
model (`Model::set_saved_policy`):

- deepseek2, glmdsa, gpt2, lfm2 and horizon share one set of activation buffers
  across their layers, and qwen35moe (whose forward allocates its activations
  afresh) keeps none of them past the layer;
- spectrallm, ouro and huginn always rebuild each layer and refuse `keep`, as do
  nemotronasr and s3dit, whose backward reruns each layer from its f32 input
  (`model::saved::recompute_only`);
- qwen3 and qwen35 answer from what they were built with;
- toyautoencoder shares one pre-activation buffer between its encoder and
  decoder and rebuilds the encoder's;
- every model above that recomputes (huginn: its recurrence) also holds bf16 or
  fp8 residuals;
- a model that keeps every layer refuses any other choice by name.

Trainers outside `Model` take the same policy. arcface, yolov8, zipdepth,
florence2, sam1 and sam2 have `set_saved_policy`: arcface rebuilds each residual
block's `bn1 -> conv1 -> prelu` branch, yolov8 and zipdepth each normed conv
unit's intermediates, florence2 each BART layer from one set of intermediates per
tower, sam2 each two-way decoder layer and sam1 each ViT block (sharing one set
per block geometry).
The conv-block tape (`vae::blocks`: vqgan, rrdbnet, sdxlunet, controlnet, supir)
takes `vae::blocks::Activations` when its graph is recorded: under `Recompute`
every block is a segment whose freed intermediates are shared with later
segments and replayed before its adjoint (`Builder::set_activations`,
`Builder::segment`), bit for bit. Its reverse also holds activation gradients
only for the live frontier of the walk, whatever the policy.

A trainer that keeps its own per-block caches (the host DiT trainers of wan,
flux2, ltxv and minimaxh3, chronos2's and fincast's cores, the CosyVoice speech
LM, and minimaxmusic3's device DiT, vocoder and depth decoder) records its stack
as a `model::saved::BlockStack`: under `Recompute` it holds every block's input
and what a block's rebuild reads, and rebuilds each block's cache with its own
block forward as the backward reaches it, one cache alive at a time
(`check_block_recompute` is the per-trainer contract). The fine-tunes carry it
as `TrainOpts::saved`. qwen3vl's caption fine-tune trains the Qwen3
decoder, which always recomputes.

The remaining trainers share one set of layer intermediates and replay each
layer before its backward: modernbert (and its Laya head), decide's encoder,
kronos, timesfm3, clip's vision tower, deepseek2ocr's towers, diamond's UNet;
deepseekocr2's resampler is a `BlockStack`; minicpmv's vision tower and
qwen3tts's talker always recompute. `make check/saved-policy` fails any crate
that defines a backward without one of these mechanisms, unless
`scripts/gates/saved-policy.allow` gives the reason it needs none (a backward
that only gradient-checks a frozen component, or no layer stack).

Every training verb of the `brain` CLI takes `--activations keep|recompute`
(`crate::args::parse_activations`): `gpt2`, `glmdsa`, `lfm2`, `ouro`, `toymoe`,
`toypid`, `yolov8`, `zipdepth`, `qwen3` (train, finetune, `--lora`), `qwen35`,
`qwen3tts`, `deepseekvl`, `januspro`, `minicpmv`, `diamond`, `decide`,
`kronos finetune`, `timesfm3 finetune`, `federated train-expert`, `wan` and
`flux2`. Absent leaves the trainer's own default, so a trainer that only
recomputes is never forced onto `keep`; a choice the trainer cannot run is
refused by name before the first step and the command exits non-zero. Where a
verb also takes `--train-precision`, the flag and `activations=` spell the same
choice and naming different values is refused. `qwen35` maps the flag to
`--recompute` for `--mode lora`.

A built model only narrows what it keeps.

The memory planner decides the optimizer-state format before anything loads
(`TrainPrecision::plan` over `memplan::training_demands`): the requested format
when the run fits, a narrower one (bf16, then int8 blocks) only when the run
authorized `narrow=on` (the report of the decision is printed), otherwise a
refusal with the arithmetic.

`ChatFullFineTune` places the moments itself: beside the weights and gradients when the first selected card has
room for all of it (the update is then a device kernel), in host memory otherwise (`moments=host` forces it). On a
machine of several CPU/GPU modules the host half of a run (decoding the base, the host update, every transfer) runs on
the cores of the module the card is wired to and in that module's memory; the cores are read from the kernel
(`local_cpulist` of the card's PCI device), nothing is configured. `--kernel-profile` prints the placement decision,
the host core count and the time of each stage of a run.

Resume is exact wherever the state lives. The generic fit loop writes the
resume file (weights and moments of the device-optimised parameters, step, batch
generator, read through `Model::optimizer_parts` for any model with a store)
and commits the state kept off the device (the host optimizer of an offloaded
store, through `Optim::host_commit`, for every model; the master copies of a
resident build, through `Model::off_device_state`) as one `CheckpointDir`
generation keyed by the
applied-step count first; a resume restores exactly the generation its file
names and refuses (naming the generation) one that no longer verifies. The
stochastic rounding of the device state is keyed on the run's seed
(`Model::pin_rounding_seed`), so a resumed run replays the draws.

## Resident bf16 / FP8 full fine-tune

`model::resident_ft::ResidentFullFt` trains the linears of a model while they
live on the device in the encoding they are served in (bf16, or block-scaled
FP8 E4M3 with 2-D tile scales) as the same `ops::Weight` tiers the forward and
`dX` products already run. Per step the backward accumulates each tensor's `dW`
with `Ops::weight_grad` (fp32 or bf16 gradient buffer); `step` multiplies by
the clip and accumulation scale, updates the master (f32 or bf16) and the
moments (f32, bf16 or int8 blocks) off the device through `TrainState`, and
re-encodes the stored value in place (`ops::rewrite_tile`). `layered_step` is
the layer-at-a-time form: `update(i)` as each gradient completes, new values
held in a `DeferredPublish` and published together.

A master is required (a resident low-precision value loses sub-spacing
updates), and the planner refuses a configuration before loading
(`resident_ft::check_fits` over the weights, gradients, host-side master and
state and the caller's other demands). qwen3 and qwen35 wire it as
`train_full_resident` / `new_resident`. The vocabulary tables (the embedding
and an untied LM head, `ResidentRole::Table`) live in the same state in bf16,
whatever the linears' encoding, with their master and moments off the device;
the embedding gradient scatters over the distinct looked-up rows only
(`Ops::embedding_grad`). Only the norms train in fp32 on the device, and the
clip spans both groups. The step itself is one
generic function, `resident_ft::adamw_step`: a model supplies its backward and
its device optimizer through `ResidentBackward`, and the global gradient norm
is reduced on the device (`optim::gradnorm`: `gradnorm_part`, with a bf16 twin
for bf16 gradients), never read back to the host.

### Layer-streamed full fine-tune

When the weights do not all fit, `ResidentFtConfig::window` keeps only a window
of layers on the device. The stored value of every tensor then lives on the host
in its device encoding; a layer's tensors are copied into one of a bounded set of
device slots when the forward or the backward reaches it
(`ResidentFullFt::load_layer`), and the gradients of a layer go to one
gradient lane per tensor shape that the next layer reuses. The device holds
`window` layers of weights and one layer of gradients, whatever the depth, plus
the bf16 tables and their gradients, which stay resident for the whole step and
are updated once the backward is complete, by the step's final multiplier; the
planner prices exactly that (`resident_ft::demands`).

A layer is updated between the backward segments, as soon as its gradient is
complete (`begin_pass` / `finish_layer` / `end_pass`): nothing later in the
same step reads a finished layer's weights, so every gradient of a step is taken
against one parameter version. With `defer_publication` the new values of a
layer wait in a `DeferredPublish` store and reach the host copy together, so a
layer is never half updated. No gradient outlives its layer, which makes a
step one micro-batch (a second backward before the update is refused).

The global clip needs the whole gradient norm before any update. Two forms:
`ClipPass::TwoPass` (default) runs the backward twice, the first pass only
measuring the norm on the device, so the update applies the exact global
multiplier and the result equals the resident step bit for bit
(`model/tests/layer_streamed_ft.rs`, `qwen3/tests/layer_streamed_full_ft.rs`,
`qwen35/tests/layer_streamed_full_ft.rs`); `ClipPass::Running` runs it once and
clips each layer by the norm accumulated so far (the head first), which never
clips harder than the global clip and equals it when nothing clips. Without a
clip there is one pass.

### Layer streaming for any parameter-store model

A model whose own kernels read f32 weights from its `ParamStore` streams its
layers through the same state with `weights=f32`: the value is its own master
(`ResidentValue::F32`, no second copy), so the host holds each streamed tensor's
f32 value and moments and the device holds the window. `Model::set_resident`
converts a built model (`model::streamed::StreamedStore::convert`): every trained
`blocks.{l}.*` tensor moves into the state, the store's weight and gradient
entries become handles to the window's slots and lanes, and the model records
its passes again, so its kernels run unchanged. The model marks where its layers
begin and end in its passes (`model::segmented::SegmentedPass`), loads each layer before
its forward segment (`StreamedStore::forward`) and hands its backward to the
shared update (`StreamedStore::backward_events`, `resident_ft::adamw_step`). The
embeddings, the head and the final norm stay in the store under the model's
device optimizer, by the step's same multiplier. The state talks to the model's
own handle (`ops::StoreDevice`, which needs `copy_cols` and the gradient-norm
kernels), so its slot uploads are ordered with the model's recorded work.

`model::streamed::check_layer_streaming` is the contract: a one-layer window
gives the losses and values of the build holding every layer in the state, bit
for bit, with and without an active clip; both train what the plain f32 build
trains (the host and device AdamW round differently, so losses agree to 1e-5
and values to 1% of how far the plain build moved them); and the streamed build
holds fewer device bytes. `trainprec::check_exact_resume` holds a streamed run
to exact resume through the fit loop. gpt2, lfm2, horizon, spectrallm, ouro,
huginn, deepseek2, glmdsa and qwen35moe run both
(`<model>/tests/layer_streamed.rs`). A model whose passes interleave host work
(the routed experts of deepseek2 and glmdsa, built per pass) reports its layer edges through
`streamed::LayeredPass` (`moe::PassSeg::LayerBegin`/`LayerEnd`) instead of a
tape, and an eager model (qwen35moe) reports them as its forward and backward
run each layer. Whatever a model holds of the store's buffers outside its passes
(qwen35moe's `Ops` weights of the mixer linears) must be pointed at the window's
slots when it converts, and the accumulators a backward adds into are cleared by
the pass itself (`SegmentedPass::clear_on_submit`), since the update's measuring
pass runs it twice. A model that runs each layer in every step of its recurrence
(ouro, huginn's recurrent core) has a layer's gradient complete only after the
last visit: its backward
pass declares that it revisits layers (`streamed::LayeredPass::revisits`,
`RevisitingPass`), or names the layers it visits more than once
(`LayeredPass::visits`: inkling2's looped core, while its prelude and coda are
finished as their single visit ends); a revisited layer's gradient is carried on
the host between visits (`ResidentFullFt::carry_layer`), its next visit starts
from the carried sum, so the device accumulates exactly what a build holding
every layer would, and the layers are finished once the backward is complete
(`finish_carried`), through the same device norm and update as a single visit.
A model whose kernels read f32 weights can still keep a narrower stored value:
under `weights=bf16` with a window, `StreamedStore` gives every streamed tensor
an f32 slot (`ResidentSpec::read_as_f32`) that is rewritten from the bf16 host
copy as its layer loads, under an f32 master; without a window that request is
refused by name. A file-backed optimizer state (`ResidentFtConfig::state_dir`)
drops its pages from the page cache as it streams, so a state file several
times the process's memory is not charged to its memory cgroup. A chat full fine-tune (`finetune::fit_full`) takes `weights=f32`
through the family's plain build, whose fit loop streams it, when the family
declares `TrainPrecisionSupport::f32_streamed` (qwen35moe); qwen3 and qwen35
keep their own narrow resident state and refuse `weights=f32` by name. The conversion happens after the model is
built, so loading still needs the whole model on the device once; the window
bounds what training adds and what stays resident, unless the model builds its
layers straight into the window: `Model::new_resident` (called by the generic
fit paths when the run asks for `weights=f32`) lets a model list its per-layer
tensors as `paramstore::Role::Streamed`, which the store never allocates, and
`StreamedStore::attach` reads them from the checkpoint into the window's host
state, so they never all reach the device. `check_streamed_construction` holds
such a model to a construction peak below the plain build and to the bits of
the build streamed after construction. Every model with a layer-streamed full
fine-tune builds this way (gpt2, lfm2, spectrallm, deepseek2, glmdsa, qwen35moe,
horizon's set encoder, ouro, huginn, toymoe, toyseq2seq, toypid, inkling2's
expert banks).

The run asks for it with one model-agnostic value (the SDK's
`train_precision`, the CLI's `--train-precision`):
`state=int8,master=f32,weights=fp8,window=2,clip=two-pass`. A resident run (without a window) may also form its
linears' weight gradients in a low-rank basis, `projected=RANK` with `refresh=STEPS` (default 16): see
`ChatFullFineTune::projected_gradients`. A resident run's off-device master and moments live in
host memory unless `TrainPrecision::state_dir` (the CLI's `--optimizer-state-dir DIR`) names a directory for their
file. Every trainer
declares what it supports (`ChatTrainer::TRAIN_PRECISION`) and a request outside
it is refused by name before anything loads.

The same value names emulated low-precision GEMM numerics per layer:
`gemm=fwd:e4m3/dgrad:e5m2+sr/wgrad:nvfp4+sr+rht16` quantizes the operands of the
forward, input-gradient and weight-gradient products (formats `e4m3`, `e5m2`,
`mxfp4`, `nvfp4`; `+sr` rounds the gradient operand stochastically; `+had<n>` and
`+rht<n>` rotate both operands by a deterministic or randomized Hadamard
transform first), and `gemm@<name>=...` overrides it for the linears whose name
contains `<name>` (`gemm@lm_head=off`). The products stay f32 over decoded
operands: this is an emulation of FP8/FP4 training numerics, not native
low-precision arithmetic (`model::lowprec`). The qwen3 full fine-tune runs it on
its per-layer linears (attention q/k/v/o, MLP gate/up/down), staging each pass's
operands on the device before its f32 product; its embedding and LM head stay
f32, and a `gemm@` rule that asks otherwise for them is refused. Every
low-precision contraction axis must be whole blocks of its format (32 values,
16 for NVFP4), the tokens of a micro-batch for the weight gradient included.
The stochastic streams are keyed by the run seed, the linear and the optimizer
update, and two runs with one seed are bit-identical. The trainer's report
(`Model::emulated_gemm_report`) lists each linear's numerics and says "emulated". Every other trainer refuses
`gemm` by name, as does a resident (`weights=`) run.

The optimizer-state part of that value reaches every model through one generic
path. A model that keeps a `ParamStore` and the fused device `Optim` exposes them
(`Model::optimizer_state`), and the fit loop applies the run's precision before
the first step or resume (`trainprec::apply_train_precision`): each trainable
tensor gets f32, bf16 or int8-block moments as asked, the update graph is
recorded again, and a model whose build already holds that format is left as it
is. With `moments=host` (or a host-only format) every trainable tensor moves to
the host optimizer instead (`ParamStore::offload_all`): its device moment
buffers are released and `Optim::step` updates it from host memory, so the
device holds each weight and its gradient only. A data-parallel replica or a
pipeline stage, whose updates the trainer's own host optimizer runs, releases
its device moments the same way (`trainprec::release_device_moments`). A model that exposes no optimizer state, a format the device optimizer does
not run (log8, another int8 block size), or a moment kernel the model did not
register (`optim::MOMENT_KERNELS`, which `optim::with_moment_kernels` appends to
a kernel list) is refused by name, never trained in fp32 instead.

Resume is transactional: the model exposes `Model::off_device_state`, and the
generic fit loop commits it (`<state>.offdevice/`, one generation per optimizer
step, keyed by the applied-step count) before it writes the resume file, and
restores exactly that generation on resume. `Qwen::export_resident` streams the
masters into a safetensors file in a chosen encoding
(`checkpoint::packed::SafetensorsSink`), one tile of host staging; the
`PackedReader` and `DeviceWeightSink` reload it byte-identically.
