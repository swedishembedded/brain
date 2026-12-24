# Training as a served job

`brain serve --training` lets a client fine-tune a chat model's LoRA adapter on
the machine that serves it, without a training process of its own. The client
starts a job, follows its steps, and collects the adapter; brain schedules the
run on the same cards that serve inference, so one service owns the devices.

The job is the model `brain/train` with one action, `train`. It trains

- **supervised**: imitation of the supervised turns of `generic-messages-v2`
  chat records, with held-out scoring, a monitoring set, replay datasets and
  early stopping, exactly as `brain::ChatFineTune` does; or continued
  pretraining of the adapter on raw-text records (see below);
- **by policy gradient** (`objective: policy_gradient`): the clipped objective
  on rollout records that carry a `reward` and the `group` it is compared
  within (training-record contract version 2; the job computes each rollout's
  advantage by `advantage_norm`), or a `teacher_context` for self-distillation (a Qwen3.8 base; see `brain::ChatFineTune::policy_gradient`
  for the record format and the objective's settings), or another model's scores of the sampled answers for on-policy
  distillation from that model (`distill_teacher`, below);
- **by preference optimization** (`objective: preference`): `dataset` and
  `held_out` hold `generic-preference-v1` pairs (a prompt and the `chosen` and
  `rejected` candidates, each one assistant turn or a continuation of turns that
  starts and ends with one, such as a tool call, its result and the answer), as `brain::PreferenceFineTune` trains them, by the pair
  loss `loss`: `dpo` (default), `ipo`, `simpo` (with `gamma`) or `orpo`. The
  reference of `dpo` and `ipo` is the policy the run starts from (the base, or the
  `start_adapter` continued), frozen, so no second model is held; `simpo` and `orpo`
  read none;
- **by feedback** (`objective: feedback`, KTO): `dataset` holds `generic-feedback-v1` judged completions (a prompt, one
  `completion`, a candidate as in a preference pair, and `desirable`), as `brain::FeedbackFineTune` trains them, against the same frozen reference; a step's
  `grad_accum` examples estimate the reference point, and the result reports `desirable_examples`,
  `undesirable_examples` and each kind's mean log-ratio to the start (`desirable_logratio`, `undesirable_logratio`);
- **by distillation** (`objective: distill`): the adapter is trained toward a teacher's `top_k` (default 16) most likely
  next tokens at every supervised position of `generic-messages-v2` records, as `brain::DistillFineTune` does. The
  teacher is a policy of the same base: `teacher: base` (default), `start` (the base with the `start_adapter`, which
  the student continues too) or `adapter:<blake3 digest>` (an adapter in the artifact store, verified like a dataset).
  It scores every record once before the first step. The result names the teacher (`teacher`,
  `teacher_adapter_sha256`) and the student's cross-entropy to it before and after (`initial_loss`, `final_loss`). A
  teacher served elsewhere (another base) is not offered here: its top-K log-probabilities would have to ride a recorded
  trace, which `policy_trace` does not carry. Distillation from another model on the student's own samples is the
  policy gradient's `distill_teacher`.

## Full-parameter tuning and merging

Two more actions of `brain/train` produce a checkpoint instead of an adapter.

- **`full_train`** trains every weight of the base (fp32, the AdamW moments and master weights in host memory, the
  card holding the weights, their gradients and one step's activations; any architecture with a full-parameter
  trainer: Qwen3, Qwen3.5, Qwen3.5 MoE, Ripple, Ouro, Qwen4). `data` takes
  `train`, `replay` and `weighted_replay` only; held-out sets, a monitor and a starting adapter are refused by name.
  Params: `base`, `data`, `steps`, `lr`, `weight_decay`, `grad_accum`, `strict_updates`, `seed`, `max_block`,
  `thinking`, `arch`, `replay_share`, `train_precision` (`key=value,...`, e.g. `state=int8,sr=on`: what each
  trainable parameter, its gradient and its optimiser state are stored as; fp32 everywhere by default, and an unknown
  key or value is refused before anything loads), `install_as`, `resume_key`, `checkpoint_every` (below),
  `exit_entropy` (below), `head_skipping` (skip the LM-head chunks that hold no supervised token, a chat record's
  prompt rows, in the forward and the backward: the loss and gradients are the unskipped ones up to the order of the
  head's weight-gradient sum, each step frame's work states what was not computed, the report carries
  `"head_skipping": true`; qwen3 and Qwen3.5, refused by name for any other architecture), `validate_only`, and
  `cards`, `job` and `sharding` (below). Every setting the trainer
  would refuse without reading a weight (an architecture option, a `train_precision` the architecture does not run,
  an `exit_entropy` for a model without exit gates, an optimiser plan that does not hold, a sharding the precision
  cannot take, a run no sharding fits on the largest card) is refused at submission, a 400 or a bus error.
  `validate_only: true` makes those checks and answers `{"status": "valid", "arch", "steps", "grad_accum",
  "max_block", "lr", "weight_decay", "exit_entropy", "head_skipping", "train_precision", "cards", "sharding", "device_bytes",
  "footprint"}` (`device_bytes` is what each card is charged) without training: host work that takes no card. The
  dataset's records are checked by `check_dataset`.
- **`full_train` on several cards and servers** takes `cards` and `job` exactly as `train` does (below): one
  data-parallel rank per claimed card, the same `seed` on every rank, rank 0 streaming the steps and answering with
  the report of a one-card run, whose `parallel` object says how it was spread; a server of a job that does not
  hold rank 0 answers `{"status": "completed", "objective": "full_sft", "job", "ranks": [first, last]}`. A run on
  several cards or servers resumes on the cards and sharding it began on ([Resuming a job](#resuming-a-job)). `sharding` says what the ranks split among themselves:
  `replicated` (each holds the fp32 weights and gradients), `optimizer` (ZeRO-1: each also holds its slice of the
  f32 master copy and AdamW moments on the card), `gradients` (ZeRO-2: those and the reduced gradient slice, half
  the gradient traffic) or `parameters` (ZeRO-3: the weights too, gathered layer by layer; it needs a resident
  `train_precision` with bf16 gradients and a layer window, such as `weights=bf16,grad=bf16,window=2`, and is
  refused at submission otherwise). Every claimed card is charged one rank's footprint under that sharding.
  The optimizer and gradient stages take f32 AdamW state only (another `train_precision` than `moments=host` is
  refused) and keep every gradient in the model's own buffers, so they spare host memory and the update, not the
  card: only `parameters` makes a rank smaller than a replica. Unnamed, the run takes the **first of `replicated`,
  `gradients`, `parameters` whose rank fits the server's largest card** and whose precision admits it (`optimizer`
  is never chosen: it holds what `gradients` holds and moves twice the gradient traffic; one rank is always
  replicated); when none fits, the request is refused with what each needs and what the card holds. With a `job`,
  the plan's `sharding` is the run's, and a named one must equal it.
- **`edit`** writes associations into a chat model's weights by a constrained solve, with no training run
  ([Editing what a model knows](editing.md)): the associations (input blob `associations` or
  `associations_digest`), optionally the preserved text (`preserve`) and earlier second moments (`statistics`); the
  adapter and statistics are published by digest (or returned as blobs without a store) beside the report, the
  adapter is filed in the server's model store as an adapter of its base under `adapter_id` (default
  `<base>:local:edit-<digest of the associations>:latest`; the report's `adapter_id` names it, and a server start
  serves it as a model of its own), and with `install_as` the edit is folded in and the edited model installed in the model store. It takes one card for the
  edit build's f32 weights.
- **`merge`** folds a LoRA adapter into the weights it targets (`W + alpha/r B A`). The adapter is the input blob
  `adapter` or `adapter_digest` (exactly one); the work is host-side and takes no card. Host-side work (a merge,
  `init_model`, `check_dataset`, a `validate_only` check) runs in host memory whatever `--device` the server was
  given, a server of one card included.

A checkpoint is a directory and an artifact is one file, so a checkpoint leaves as a **manifest**: each file is
published to the artifact store by digest, and the manifest, `{"format": "brain-checkpoint-manifest-v1", "files":
[{"name", "digest", "bytes"}]}`, is published too. The result carries `checkpoint_digest` (the manifest's) and `files`.
`install_as` additionally installs the checkpoint in the server's model store as `local/<install_as>` (letters,
digits, `.`, `_`, `-`; a name that exists is refused), where a later job names it as its `base`. A server with no
artifact store can only install. The files of an installed checkpoint are as large as the model: the operator owns
the model store's disk.

An installed checkpoint is served by the running server at once, under `local/<install_as>`, with no restart: it is
listed in `GET /v1/models` when the job's result is ready and loaded on its first request within the server's memory
budget, evicting an idle model by the server's eviction policy when it needs the room. It is built, named,
licence-checked and sized exactly as the startup scan builds a model it finds; one that could never fit the devices
the server may use is not listed (as at startup) and the server's log says why. The result says which: `served`
(`true` once it is listed). A request may name only a model of the store, by `<vendor>/<repo>`: a name never resolves
to a path outside it.

Every checkpoint has a **manifest digest**: the digest of the manifest above, built over its files in name order. The
result carries `installed_manifest_digest` (the installed files' manifest digest; equal to `checkpoint_digest` when the
server published it), and `full_train` and `merge` also `base_manifest_digest`, the manifest digest of the base
directory they started from. A base that a job installed has the manifest digest that job reported, so a chain of
candidates is recorded by these digests alone. (`base_digest` is the `sha256:` of the base's weights file, the identity
an adapter's provenance names.)

`install_checkpoint` installs a checkpoint that was published and not installed (a release, or a job of another
server sharing the artifact store) by its `checkpoint_digest`, as `local/<install_as>`: every file the manifest lists
is copied out of the store verified against its digest, and the directory appears in the model store whole or not at
all. Installing the same checkpoint again under the same name is a no-op; another one under a taken name is refused. A
manifest naming a path outside the checkpoint is refused before anything is copied. Its result carries `installed_as`,
`checkpoint_digest`, `installed_manifest_digest`, `served` and `files`, and the model is served at once as above.

`export` writes a checkpoint as a quantized GGUF, the conversion `brain quantize` runs, and publishes the file to the
artifact store by digest (so a server needs `--artifact-store`). The checkpoint is a model of the model store
(`base`, such as a merge installed with `install_as`) or one published by its manifest digest (`checkpoint_digest`,
copied out of the store verified as `install_checkpoint` copies it), exactly one of the two; only safetensors weights
are read. Params: `tier` (default `Q8_0`; `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`,
`Q8_K`): every rank-2 tensor whose rows are whole blocks of the type is written at it and every other tensor as F32;
`keep` (comma-separated name patterns never quantized, at most 64 of 1 to 128 characters); `min_elems` (smaller
tensors are kept); `arch` (the GGUF's `general.architecture`; default the architecture the checkpoint's `config.json`
names, in its GGUF spelling, and a checkpoint that names none must be given one); `name` (`general.name`; default the
model id or the manifest digest). The conversion streams one tensor at a time in host memory (the job reserves its
largest tensor twice over) and takes no card. The result is `{"status": "completed", "objective": "export", "format":
"gguf", "tier", "architecture", "artifact_digest", "bytes", "tensors", "quantized", "kept", "quantized_params",
"source"}`; the file is the artifact `artifact_digest` names in the store ([What moves, and how](#what-moves-and-how)).

## A model from nothing

Two more checkpoint actions create a model and pretrain it, for any architecture that declares a from-scratch
initialization (`ouro`, `qwen3`, `qwen35`, `qwen35moe`; the SDK's `brain::from_scratch_architectures` lists them). The sequence is
`init_model`, then `pretrain`, then `full_train` on chat records, each installing its checkpoint for the next;
`tokenize_corpus` prepares a corpus once for every `pretrain` of a tokenizer, and `score_text` scores held-out texts
under any of the checkpoints.

**`init_model`** learns a byte-level BPE vocabulary on a text corpus, checks a chat template and writes a randomly
initialised checkpoint. It is host work and takes no card.

| param | meaning |
|---|---|
| `arch` | the architecture, a registry id that declares the capability (required) |
| `config` | the model's configuration, a JSON object in the architecture's `config.json` spelling, at most 64 KiB (required); `vocab_size` may be left out, and given must equal the tokenizer's. It also takes brain's research options: Ouro's `loop_arrangement` (`"repeat"` or `"mirror"`) and `loop_memory` (`"own"` or `"same_layer"`: every pass's attention also reads the keys and values of the same layer's earlier passes) and `loop_transition_rank` (a HelixLoop transition block of that encoder width at every pass's exit), qwen3's `hires_outer_width` (HiRes residual streams this wide around the `hidden_size`-wide sublayers) |
| `tokenizer` | `{"vocab_size": N, "special_tokens": [...], "eos_token": T, "bos_token"?: T, "pad_token"?: T, "split_digits"?: bool}` (required): the vocabulary is the 256 bytes, the merges learned on the corpus, then the special tokens in declared order; the special tokens are matched whole and never learned as pieces, and the eos/bos/pad tokens must be among them. `split_digits` (default off) makes every digit its own pre-token, so a number is read one token per digit and no merge holds a digit; the `tokenizer.json` declares the split (a `Digits` step before the byte-level one) |
| `chat_template` | the Jinja chat template; without one the model is a base model. It is refused unless it holds to the contract in [Ouro](../../reference/models/ouro.md#the-chat-template-a-from-scratch-model-meets) |
| `sampling` | a JSON object in `generation_config.json` spelling (`do_sample`, `temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty`): the sampling the model is served with when a request names none, written into its `generation_config.json` and carried by every checkpoint trained from it (`{"do_sample": false}` serves it greedily). Without it a chat model is served with the chat fallback (temperature 0.7, top-k 20, top-p 0.95). An unknown key or an out-of-range value is refused |
| `corpus_digest` or the blob `corpus` | the corpus the vocabulary is learned from, JSONL with one `{"text": ...}` document per line |
| `tokenizer_file_digest` or the blob `tokenizer_file` | an existing `tokenizer.json` (byte-level BPE) imported instead of learning one, byte for byte: its vocabulary size must be the `tokenizer` document's `vocab_size` and every declared special token one of its special tokens, keeping its id. Exactly one of a corpus and a tokenizer file is named |
| `init` | how the weights are drawn, `{"distribution"?: {"kind": "normal" \| "uniform"} \| {"kind": "truncated_normal", "cutoff": c}, "std"?: s, "residual_depth_factor"?: f \| null, "embedding_std"?: s \| null, "mup"?: {"base_width": w0, "width": w}}`; default the dense decoders' recipe (normal, std 0.02, residual output projections at `std / sqrt(2 L)`). Recorded in `init.json`; the report's `init` states the spec, generator and seed |
| `tokenizer_bytes` | the vocabulary is learned from at most this many bytes of the first documents (default 64 MiB) |
| `seed` | the initialization's seed (random when omitted; reported). The same request writes the same files |
| `install_as`, `resume_key` | as for `full_train` |

The checkpoint holds the weights (`model.brain.safetensors` for a brain-format family and for a qwen3 with HiRes
streams, which no `transformers` class reads; a `transformers` directory for any other qwen3), `tokenizer.json`, `tokenizer_config.json` (the template and the special tokens) and
`generation_config.json` (the eos id) and `init.json`, the record of the initialization (`brain.init/v1`: the spec,
the generator and seed, every parameter's role, distribution, standard deviation, bound and muP learning-rate scale,
the shared and the vocabulary-dependent parameters). The report adds `arch`, `seed`, `vocab_size`, `merges`, `params`, `config`,
`tokenizer_digest`, `tool_calls` (the template serves tool calls), `vocabulary` (`learned` or `imported`) and `init`.

**`pretrain`** trains every weight of a base on raw text: each document of the corpus is encoded with the base's own
tokenizer (special tokens matched whole, so conversations serialized in the model's template train its own tokens)
and followed by the separator token; the documents become a token corpus ([token corpus format](../../reference/token-corpus.md))
trained in windows of at most `block` tokens that never cross a document (every token after a document's first is a
target once per epoch), and a held-out corpus is scored every `eval_every` steps. A JSONL record is `{"text",
"domain"?, "metadata"?}`; its document is in the corpus domain it names (`text` when it names none). `data.train` may
instead be the `manifest_digest` of a token corpus `tokenize_corpus` published: the corpus's files are staged from the
artifact store, each verified against its digest, and a corpus encoded with another tokenizer than the base's is
refused. The report adds `corpus_revision`
(the corpus manifest's digest) and `exposure`: tokens `forwarded`, `loss`, `update` (in applied steps), `discarded`
(in skipped steps) and `unique`, and per domain the loss tokens, trainable tokens, effective `epochs` and the
delivered share. `data` is `{"train":
SRC, "held_out"?: SRC}` (the blobs are `dataset` and `held_out`); params `steps`, `batch` (rows per micro-batch,
default 8), `block` (tokens per row, default 256, at most the model's positions), `grad_accum`, `lr` (default
1e-3), `min_lr` (default a tenth of `lr`), `warmup` (default a twentieth of the run), `weight_decay` (default 0.1),
`grad_clip` (default 1), `eval_every` (needs `held_out`), `eval_batches` (default 8), `separator` (default
`<|endoftext|>`), `strict_updates`, `seed`, `arch`, `install_as`, `resume_key`, `checkpoint_every`, `exit_entropy`,
`objectives`, `teacher`, and the placement params of `full_train`: `train_precision`, `cards`, `job` and `sharding` (one data-parallel rank per
card, each training its own share of the drawn windows, with the same rules, refusals and per-card charge), and
`budget` (`{"max_tokens"?: N, "max_seconds"?: S}`: the run stops, completed and exported, after the step at which
the tokens its forward passes computed, over every rank, or the seconds in its training loop, by rank 0's clock,
reach the limit; counted over the whole run, a resumed run's earlier steps included; the report's `budget.stopped`
is `{limit, step, max, used, overshoot}`, null when no limit was reached), `pipeline_schedule` (`gpipe`, the
default, or `1f1b`: the order a pipelined model's stages run each step's micro-batches in, the same gradients either
way; an architecture whose trainer cuts no pipeline stages refuses `1f1b`), the research options `head_skipping`
(the LM head skips the chunks that hold no supervised token: the unskipped loss and gradients up to the order of the
head's weight-gradient sum; qwen3 and Qwen3.5), `loop_passes` (a looped model trains its first that-many loops only, the exit
distribution over them; the checkpoint keeps every loop; Ouro) and `mup` (a base `init_model` drew with `init.mup`
trains with the learning-rate scale its `init.json` records for each tensor, the hidden matrices, routers and head at
`base_width / width`, applied as optimizer role groups; refused for a base not initialized with muP, a tied embedding
or an `optimizer` that already groups those roles), each refused by name for an architecture that cannot run it and
part of the run's identity, `expert_parallel` (split a mixture-of-experts model's routed experts over that many ranks:
each computes its shard of every layer's experts for every rank's tokens, exchanged each forward and backward, the
dense tensors replicated; the step is the replicated run's within the reduction band. Above one it must divide the
run's ranks, `cards` or a job's world (consecutive ranks form an expert group), with a replicated `sharding`; refused for an architecture without routed
experts, anything but qwen35moe; part of the run's identity above one), `initial_moments` (`{"digest"}` or `{"blob": "initial_moments"}`: a
`brain-moments/1` file, as a growth's optimizer migration writes it, or a run's saved training state; a fresh run
starts its AdamW moments from it, on the device or in host memory where the run keeps them, every optimised
parameter at its size and no other name or the run fails naming the parameter (a training state saved by a run that
kept its moments in host memory holds none); a resumed run continues its own; refused beside `optimizer` or `mup`), `stages` (cut the model into exactly that many pipeline stages on this server; an
architecture whose trainer lays itself out refuses a count), `pipetempo` (`{"stage_lr": "unscaled" | "sqrt" |
"linear", "clip"?: norm}`: the experimental PipeTempo arm instead of the synchronous schedule, over two or more
`stages` whose tensors no two stages share: each step is a segment of `grad_accum` micro-batches in which every stage
updates its own weights on its own window of backwards, AdamW at `weight_decay`, the stage's rate `lr` times
`stage_lr`'s factor of its window, its window gradient clipped to `clip` on its own norm, with weight stashing and at
most one update of staleness; its updates are not the synchronous schedule's, so `resolved.pipeline_schedule` is null,
`resolved.pipetempo` names the arm with `experimental: true`, every step frame carries the segment under `pipetempo`
(each stage's window, version, updates, op counts, staleness and seconds) and the report lists them; a setting the arm
does not run is refused by name; part of the run's identity), and
`validate_only`, which answers with what the run would train with (`arch`, `separator`, `exit_entropy`,
`train_precision`, `cards`, `sharding`, `device_bytes`) without training. A precision or stage count the
architecture's trainer does not run is refused at submission. The report adds `parallel`, as `full_train`'s does.
For an architecture whose depth is chosen by exit gates (Ouro), `exit_entropy` is the weight `beta` of the
entropy-regularised objective of arXiv:2510.25741: the exit-weighted loss minus `beta` times the entropy of each
supervised position's exit distribution, which keeps training from collapsing the exit mass onto one pass. It
defaults to that recipe's weights, 0.1 for `pretrain` and 0.05 for `full_train`; 0 turns it off; any other weight
is refused for an architecture without exit gates. The report carries the weight used.

`objectives` adds auxiliary terms to the next-token loss: a JSON array of `{"term": T, "weight": w, "from"?: u,
"until"?: u}`, each active from optimizer update `from` (default 1) up to but not including `until` (default: the
whole run). The terms:

| `term` | loss at each valid position |
|---|---|
| `"z_loss"` | `lse(z)^2` of the final logits `z` |
| `"label_smoothing"` | the uniform-target cross-entropy less the label's: weight `e` turns the loss into the `e`-smoothed cross-entropy (`e` below 1) |
| `{"multi_token": {"offset": k}}` | cross-entropy of the token `k` positions ahead (`k` at least 2) from an auxiliary `d x d` head before the LM head |
| `{"intermediate_head": {"layer": l}}` | cross-entropy of the next token from the residual stream entering layer `l`, RMS-normalized, through an auxiliary head and the LM head |
| `{"distill": {"temperature"?: t, "top_k"?: k, "tail"?: "bucket" \| "renormalize"}}` | `t^2 KL(teacher || student)` over the full distribution, or over the teacher's top `k` tokens with the rest one more category (`bucket`, the default) or dropped and both renormalized (`renormalize`) |
| `{"hidden_align": {"layer": l, "teacher_layer": m, "loss"?: "mse" \| "cosine"}}` | MSE or `1 - cos` between a learned projection of the residual stream entering layer `l` and the teacher's entering its layer `m` |

A valid position is a supervised one (for `multi_token`, one whose token `k` ahead is in the row). Each term
averages over its valid positions. The auxiliary heads train with the run's optimizer settings (their gradient
clipped on its own norm), are dropped when their term's interval ends and are never written to the checkpoint; their weights and moments are part of the resume state, so a resumed run continues exactly.
`ensemble_teachers` (a JSON array of further `<vendor>/<repo>` teachers of the base's architecture and vocabulary,
at most 8 teachers in all) makes `distill` distil the mean of every teacher's distribution at its temperature,
`tau log(mean_m softmax(z_m / tau))` standing for the teacher's logits in each distillation form (a top-K form takes
the ensemble's top K); it needs `teacher` and a `distill` term, and is refused beside `hidden_align`, which aligns with
one teacher's residual stream. `distill` and `hidden_align` read `teacher`, a `<vendor>/<repo>` of the base's architecture (with the base's
vocabulary for `distill`), required exactly when such a term is given. A term the architecture's trainer cannot run
(qwen3 runs them all; Ouro runs `z_loss`, `label_smoothing`, `multi_token` and `intermediate_head`: a head term is the expectation over each position's exit distribution of the term on every pass's logits, its gradient reaching the exit gates, and `intermediate_head` reads the final pass; Qwen3.5 MoE runs `intermediate_head`, a layer-wise auxiliary loss on an MoE layer whose gradient reaches the routers and experts below it), a weight that is not positive, an empty interval or a layer, offset,
temperature or top-K out of range is refused by name before training. `loss` and `eval_loss` stay the next-token
loss; each step frame adds `terms`, one `{name, weight, loss, contribution, tokens, active, from, until}` per term
(`loss` unweighted, `contribution` its weighted part of the objective), and the report adds `objectives` (as given)
and `terms` (the last step's). The terms run on the host over the logits they form there, which costs
`rows x vocab x width` per step and term that reads logits: a reference for small models, not yet a large-vocabulary
path.

The step frame of an evaluating
step carries `eval_loss`; the report adds `evaluations` (`[{step, train_loss, eval_loss}]`),
`documents`, `held_out_documents`, `held_out_tokens`, `separator` and `separator_id`, and:

- `resolved`: every setting the run trained with, defaults included, each param by its own name (`base`, `arch`,
  `steps`, `batch`, `block`, `grad_accum`, `lr`, `min_lr`, `warmup`, `weight_decay`, `grad_clip`, `objectives`,
  `teacher`, `ensemble_teachers`, `utility`, `eval_every`, `eval_batches`, `separator`, `seed`, `exit_entropy`, `train_precision`, `cards`, `job`,
  `sharding`, `world_size`, `stages`, `strict_updates`, `checkpoint_every`, `budget`, `mixture` `{weights,
  exhaustion}`, `mixture_exhaustion`, `checkpoint_at`, `head_skipping`, `loop_passes`, `expert_parallel`, `initial_moments` (the document that named the file),
  `mup` `{base_width, width, lr_scale}`), `build` (what the base's configuration builds into the model: Ouro's `total_ut_steps`,
  `loop_arrangement` and `loop_memory`, qwen3's `hires_outer_width` and `attention_scale`), `optimizer` `{rule, lr, weight_decay, beta1, beta2, eps,
  grad_clip}` (a selected rule as `{spec, lr, weight_decay, grad_clip, groups}`, `groups` the parameter groups it
  resolved over the model's tensors: per group its rule, `lr_scale`, tensors and parameters) and `schedule` `{kind,
  unit, warmup, decay_steps, peak_lr, min_lr}`; `validate_only` answers the same document under `resolved`, with
  `seed` null when the request names none and no `groups` (they resolve when the model is built);
- `updates`: `{attempted, applied, skipped_nonfinite, declined, counted_from_step}` over the whole run, a resumed
  run's earlier steps included (a step whose loss or gradient is not finite is attempted and skipped, never applied);
- `tokens`: `{corpus, forwarded, loss, scope, counted_from_step}`: the training corpus's tokens, the tokens the
  forward passes computed and the positions that carried a loss, over the whole run; `scope` is `run`, or `rank` when
  a data-parallel rank counted only its own; a run resumed from a state written before these counts existed counts
  from `counted_from_step`;
- `work`: the phase seconds and token totals of the steps this job ran (`prepare_s`, `forward_s`, `backward_s`,
  `optimizer_s`, `step_s`, `useful_tokens`, `computed_tokens`, `padded_tokens`, `supervised_positions` and the rates),
  and `work.flops`: the floating-point work over the whole run of `forward`, `backward`, `optimizer`, `recompute`,
  `evaluation` and `diagnostics`, each `{flops, classification, basis}`. `classification` is `calculated` (the
  architecture's exact training pricing, every kernel covered), `estimated` (a stated rule, or pricing that leaves
  kernels uncovered; `coverage` says how much) or `unknown` (an architecture without a training pricer; `flops` is
  then null, never 0). `six_nd` compares the priced forward and backward with `6 x params x tokens.forwarded`;
- `hardware`: the backend, adapter, device capabilities, CPU, memory, OS and build the run ran on;
- `control`: the run-control settings in force (`lr_scale`, `stop_after`, `domain_weights`) and every update the run
  took with the step it took effect after (`history`, a refused update with its `refused` reason; updates that arrive
  before one boundary apply there together, as one record);
- `checkpoints`: the checkpoints kept at the run's milestones (`checkpoint_at`), each `{step, tokens, flops, digest,
  weights_sha256, installed_as?, served?, scored?}` (below).

`checkpoint_at` (a JSON document, `{"steps"?: [N], "tokens"?: [N], "score"?: bool}`, at most 64 milestones) keeps
the weights after the step that reaches each milestone: a step count between 1 and `steps`, or a token count (the
first step whose forwarded tokens, over every rank, reach it: `batch x block x grad_accum x ranks` a step). Each is
exported and published like the final checkpoint: `digest` is its manifest's in the artifact store, `tokens` and
`flops` (the training FLOPs spent to reach it, forward, backward, recompute and optimizer as `work.flops` prices
them; null where the architecture has no pricer) say what it cost, and with `install_as` it is installed as
`local/<install_as>-step-<step>`, a base a new `pretrain` starts from: a fork, its own run with its own identity,
never a resume of this one. With `score` (which needs `held_out`) each kept checkpoint scores the held-out texts as
`score_text` does, and `scored` is `{texts, domains: {<domain>: {texts, tokens, bytes, nll, bits_per_byte}},
digest}`, `digest` naming the per-text, per-token values (`brain.text-scores/v1`) in the artifact store. A resumable
run keeps its milestone checkpoints in its run record until its result is recorded, so a resumed run publishes the
ones an earlier attempt kept. A milestone outside the run, more than 64, an empty document or `score` without
`held_out` is refused at submission.

A running `pretrain` is steered by its owner through the job's `control` input: `POST /v1/jobs/{id}/control` (D-Bus
`Input(job, "control", ...)`), reaching only the caller's own job like every job route, with the body `{"if_version"?:
N, "lr_scale"?: f, "checkpoint_now"?: bool, "stop_after"?: N, "domain_weights"?: {"<domain>": w}}` (at most 16 KiB).
Each update is numbered (the answer is `{"version", "applies"}`) and applied at the next step boundary: `lr_scale`
multiplies the schedule's rate from then on, `checkpoint_now` writes the resume state after that step (a run with a
`resume_key`), `stop_after` ends the run, completed and exported, after that many steps (or at the next boundary
when it has taken them), and `domain_weights` redraw the run's `mixture` domains in these proportions from the next
draw (a domain left out is not drawn; the report's exposure states the new requested shares). With `if_version` the
update is sent only on top of that version, else `409` with the run's version in `detail`, so a controller never
overrides an update it did not see. A document the run cannot honour (an unknown field or domain, a value out of
range, `checkpoint_now` without a resume state, domain weights without a mixture) is `400`; a run that ended is
`410`. The settings in force ride the resume state, so a resumed run keeps them.

`mixture` (a JSON object `{"<domain>": weight, ...}`) draws the training documents from the corpus's domains at
these shares instead of shuffled epochs (smooth weighted round robin: within one document of the requested share at
every point of the run); a domain left out is not trained and every named one must be a domain of the corpus.
`mixture_exhaustion` says what a domain that has delivered every document once does: `repeat` (default: a fresh
shuffled epoch of it, counted in its `epochs`), `renormalize` (it is dropped and its weight shared among the others)
or `error` (the run stops naming it). The report's `exposure.domains` states each domain's `requested_share` and
`delivered_share`. A weight that is not finite or below 0, all weights 0, or a policy outside the three is refused at
submission, and a domain the corpus does not declare when the corpus is staged.

`utility` (a JSON document, `{"candidates": SRC, "target": SRC, "every": N, "sketch_dim"?: K}`, SRC a digest or
the blob `utility_candidates` / `utility_target`) measures, as the run trains, each candidate document's loss and the
estimated inner product of its gradient with the target corpus's (a `K`-row sketch, default 1024), as
`document_utility` does: before the first step, every `N` steps, and on the final weights when the cadence lands on
the end. The report's `utility` lists each measurement, `{step, documents: [{document, tokens, nll, utility}],
target_loss, target_grad_norm, sketch_dim, relative_error_bound, seed, rows, block, cost}`. It changes nothing the
run trains with. At most 256 candidate documents and 8 measurements a run; a probe outside them is refused.

**`tokenize_corpus`** encodes a JSONL corpus (`data` `{"train": SRC}`, the blob `dataset`) with a base's tokenizer
into a token corpus ([format](../../reference/token-corpus.md)): each document followed by the separator `pretrain`
uses (`separator`, default the vocabulary's document separator), in its record's domain, shards closed at
`shard_tokens` tokens (default 16 Mi). Every file of the corpus is published to the artifact store and listed in a
manifest; the report is `{manifest_digest, corpus_revision, tokenizer_digest, separator, documents, tokens, shards,
domains: {<domain>: {documents, tokens}}, files}`, and `manifest_digest` is what `pretrain` takes as `data.train`.
It is host work (no card); `resume_key` makes it idempotent, a completed key answering with its recorded result.

**`score_text`** gives the per-token log-probabilities (natural log) a base assigns texts, so models with different
tokenizers compare in bits per byte. `data` is `{"texts": SRC}` (the blob `texts`), JSONL `{"text", "domain"?}`, at
most 256 texts and 1 Mi tokens. Each text is preceded by the separator as context only, so every one of its tokens is
predicted; a text longer than `block` (default the smaller of 1024 and the model's positions) is scored in
consecutive windows, every token once, its context restarting at a window boundary. The report is `{arch,
base_digest, block, separator, texts: [{source, domain, tokens, bytes, nll}], domains: {<domain>: {texts, tokens,
bytes, nll, bits_per_byte}}}`, `source` the `sha256:` of the text's UTF-8 bytes; with `per_token`, each text's
`token_ids` and `token_logprobs` are in `scores.json` (`brain.text-scores/v1`), published and listed in `files` and
`scores_digest` (the output blob `scores` on a server without an artifact store). `rows` windows are scored a
forward, on the full-parameter build of an architecture whose trainer reads out per-token log-probabilities (the
qwen3 and qwen35 families today; another is refused by name).

**`probe`** takes one mechanistic probe pass over a base (`brain::MechanisticProbing`; the exact definitions are in
the `model::probes` documentation). `data` is `{"texts": SRC}` (the blob `texts`), JSONL `{"text", "domain"?}`, at
most 64 texts; each text, after the separator, gives its first `block` positions (default the smaller of 256 and the
model's positions, at most 1024) one row, `rows` rows a forward. `induction_rows` rows (default 4, at most 64) of the
induction set, a random sequence of distinct ordinary tokens repeated once, are drawn from `seed` (random when omitted,
reported). The report is `{arch, base_digest, reference_digest, block, rows, seed, texts, probe}`, where `probe` holds
`boundaries` (per residual boundary: `lens_loss`, the logit-lens loss; `activations` `{values, mean, std, kurtosis,
absmax, dead_fraction}`; `cka_previous`, linear CKA with the boundary before; `cka_reference`, against the same boundary
of `reference`, a model of the base's architecture probed on the same positions), `attention` (per layer, per head
`{entropy, previous_token, self_mass, first_token, mean_distance, induction}`, the layer's `induction_max` and its MLP
activations' statistics), `induction_score` (the largest head's), `gradients` (`{total, layers, other}`, the L2 norms
of the gradient of the mean probe-text loss; with `gradients`, default on), `spectra` (per linear `{name, rows, cols,
spectral_norm, frobenius, stable_rank, effective_rank, top}`; with `spectra`, default on), `experts` (per MoE layer
`{layer, tokens, router_entropy, load, load_max_share, inactive, grad_norm}`, empty for a dense model), `tokens` and
`cost` (`{forwards, backwards, capture_seconds, attention_seconds, gradient_seconds, spectra_seconds, seconds}`). CKA is
measured over the first `cka_tokens` real text positions (default 256, at most 1024; 0 for none). A value that could
not be measured is null, never 0. It runs on the full-parameter build of an architecture whose model offers probe
seams (qwen3 today; another is refused by name). `pretrain` takes the same passes as it trains with `probes`
(`{"every": N, "induction_rows"?: R}`, at most 8 passes, over the first 64 held-out texts and R induction rows); its
report's `probes` lists each `{step, probe}`, and a probed run trains the same weights as an unprobed one.

Every step frame (of every training action) carries `work` (that step's phase seconds, `useful_tokens`,
`computed_tokens`, `supervised_positions`, `device_peak_bytes`, null when the backend does not account for its
memory, and `flops`: a `pretrain` step's priced work, the forward and backward of its rows, a recomputed forward and
its optimizer update, summing over the steps to the report's; null for an architecture without a training pricer and
for the other actions) and `updates` (`{attempted, applied, skipped_nonfinite}` so far). A step whose micro-batches ran
through a pipeline's stages together adds `pipeline`: `{schedule, microbatches, wall_s, bubble_fraction, stages}`,
each stage's `layers`, `busy_s`, `idle_s` and its `forwards`, `recomputes` and `backwards`.

`optimizer` (a JSON document) selects the update rule instead of the default AdamW: `{"rule": NAME, ...constants,
"groups"?: [...], "diagnostics_every"?: N}`. The element-wise rules are `adamw` (`beta1` 0.9, `beta2` 0.999, `eps`
1e-8), `lion` (`beta1` 0.9, `beta2` 0.99), `sgd` (`momentum` required, `nesterov`) and `adafactor` (`decay` 0.8,
`eps` 1e-30, `clip_threshold` 1); the matrix rules are `muon` (momentum 0.95 with Nesterov, five quintic
Newton-Schulz iterations, `scale` `"shape_ratio"`, `{"match_rms": {"rms": R}}` or `"unit"`), `hyperball` (`eps`
required, `radius`), `muon_gs`, `samuon` (`momentum`, `gamma`, `warmup_steps`, `power_iters`, `lite` or `rank` and
`oversample`), `variance_adaptive_muon` (`variant` `{"noise_to_signal": {"gamma": G}}` or `"variance_scaled"`,
`beta`, `eps`, `scale`), `monarch_muon` (`blocks`, `momentum`, `scale`), `shampoo` (`epsilon`) and `soap`
(`beta1`, `beta2`, `eps`, `shampoo_beta`, `precondition_frequency`); every rule takes `weight_decay` (default 0).
Constants without a default must be given. Each group is `{"role", "rule"?, "lr_scale"?, "weight_decay"?}` for a
role `embedding`, `head`, `hidden_matrix`, `vector`, `bias`, `router`, `expert` or `tied` (an embedding that is
also the head, updated once); a matrix rule updates the hidden and expert matrices only, so every other role of the
model must be given a rule, for example `{"rule": "muon", "weight_decay": 0.1, "groups": [{"role": "tied", "rule":
"adamw"}, {"role": "vector", "rule": "adamw", "weight_decay": 0}]}`. The update runs on the host. A rule the run
cannot execute is refused before anything trains, never replaced: a matrix rule or groups for an architecture
whose manifest declares no roles (qwen3, ouro, qwen35 and qwen35moe declare theirs; qwen35moe's routers are
`router` and its routed experts' matrices `expert`), a run that shards its optimizer, a resident (`weights=`) build or
a non-default optimizer-state precision. Auxiliary objective heads (`multi_token`, `intermediate_head`,
`hidden_align`) are not model tensors: under a host optimizer they keep their own AdamW at the run's rate and the
spec's default weight decay, clipped on their own norm. With `diagnostics_every`, every N-th applied update measures per group the weight,
gradient, update and momentum norms, the update/weight ratio, non-finite gradients, and for matrices the effective
rank and orthogonality residual of the update.

`schedule` (a JSON document) replaces the warmup-cosine of `lr`, `min_lr` and `warmup`: `{"kind": KIND, "unit"?:
"steps"|"tokens", ...fields, "weight_decay"?: {"kind": ...}}`, a factor of `lr` (and of `weight_decay`) at each
applied update, counted in applied updates or in the tokens they were drawn over (rows × block × accumulation). The
kinds are `constant`; `linear` and `warmup_cosine` (`warmup`, `total`, `final_factor`); `wsd` (`warmup`, `stable`,
`decay`, `final_factor`, `decay_shape` `linear`|`cosine`|`sqrt`); `piecewise` (`points`, `[[position, factor],
...]`, linear between them); and `cyclic` (`warmup`, `period`, `low_factor`, `wave` `triangle`|`cosine`). A group's
`lr_scale` multiplies the scheduled rate. Both documents are part of a run's resume identity, and the report carries
them with every default written out (`optimizer`, `schedule`).

**`document_utility`** measures, for every candidate document, its loss under a base and the estimated inner
product of its gradient with the gradient of a target corpus, through a random sketch of `sketch_dim` rows (no
model-sized gradient is kept per document; each estimate's standard deviation is at most
`relative_error_bound * |g_d| |g_T|`, `relative_error_bound = sqrt(2 / sketch_dim)`). Nothing is trained or installed.
`data` is `{"train": SRC, "held_out": SRC}`: the candidates (JSONL `{"text"}` documents, 1 to 256 of them) and the
target (blobs `dataset` and `held_out`). Params `base`, `rows` (rows per measured batch, default 4, at most 64),
`block` (default 256), `sketch_dim` (default 1024, at most 65536), `seed`, `separator`, `arch`, `allow_cpu`. Each
document is followed by the separator and the documents are packed into rows; a document spanning rows reports the sum
of its parts. The report: `documents` (`[{document, tokens, nll, utility}]`, `document` the 0-based line), `target_loss`,
`target_grad_norm`, `sketch_dim`, `relative_error_bound`, `seed`, `rows`, `block` and `cost` (`forwards`, `backwards`,
`projected` values, `seconds`). The card it reserves is the full-parameter footprint of one batch, since each document
takes a backward. An architecture without per-token log-probabilities (ouro today) is refused by name.

## Speech fine-tuning

**`speech_sft`** fine-tunes a Qwen3-TTS checkpoint (Talker and code predictor) on recorded speech, with new languages
and named voices, and exports it in the upstream layout of its base: the base's `model.safetensors` names and dtypes
(BF16 for the released checkpoints), its tokenizer, `generation_config.json` and `speech_tokenizer/`, and a
`config.json` that names the trained languages and voices, so brain and the upstream `qwen-tts` package load it
unchanged. A checkpoint with named voices is a `custom_voice` checkpoint (see
[Qwen3-TTS](../../reference/models/qwen3tts.md#trained-checkpoints)).

The datasets are training shards (`brain-tts-shard-v1`, one file of tokenised transcripts, `[frames, 16]` codec codes,
x-vectors, voice and language per utterance; the `encode` action of a Qwen3-TTS model produces each utterance's
arrays). Params:

| param | meaning |
|---|---|
| `base` | the Qwen3-TTS base, `<vendor>/<repo>` in the model store (required) |
| `dataset_digest` or the blob `dataset` | the training shard (exactly one of the two) |
| `held_out_digest` or the blob `held_out` | a held-out shard (at most one), scored every `eval_every` steps |
| `languages` | JSON object naming every language the shards hold (required): `{"<name>": {"new": true, "init_from": ["english", ...]}}` for one the base lacks, its codec row starting at the mean of those (every base language when omitted; every new language of a run names the same `init_from`), or `{"<name>": {"new": false}}` for one of the base's. Names are 1 to 64 lowercase `[a-z0-9_-]`; at most 256, the document at most 64 KiB |
| `voices` | JSON object naming every voice the shards train (default `{}`): `{"<name>": {"new": true}}`, its row initialised from its speaker's x-vectors, or `{"new": false}` for one of the base's |
| `steps` or `epochs` | the run's length: optimiser steps, or passes over the training shard (exactly one) |
| `lr`, `weight_decay`, `warmup`, `schedule`, `grad_clip` | the optimiser: peak rate, AdamW decay, steps of linear warmup, `cosine` (to a tenth by the last step) or `constant` after it, the global gradient-norm clip |
| `batch_utterances`, `grad_accum` | utterances per micro-batch, micro-batches per optimiser step |
| `max_frames` | the most codec frames a record may hold: a longer one is refused by name, never cut; it sizes the build |
| `residual_weight` | the weight of the code predictor's loss beside the Talker's (upstream's 0.3) |
| `streaming_fraction` | the share of drawn records trained in the streaming text layout; the rest train non-streaming |
| `talker_lr_multiplier`, `code_predictor_lr_multiplier`, `codec_table_lr_multiplier`, `new_row_lr_multiplier` | the learning-rate multiplier of the Talker decoder and head, the code predictor, the codec rows the base trained, and the new languages' and voices' rows |
| `voice_outlier_fraction`, `free_row_fraction` | the share of a new voice's x-vectors left out of the centroid its row starts at, and the norm (as a share of the median named row's) below which a codec row is free for a new name |
| `eval_every`, `eval_batches` | score the held-out shard every this many steps, over this many micro-batches (0: every record) |
| `patience` | stop once the held-out loss has not improved for this many evaluations, and publish the checkpoint of the best evaluation (needs `eval_every`) |
| `keep_best` | publish the checkpoint of the evaluation with the lowest held-out loss rather than the last step's, still running every step (implied by `patience`; needs `eval_every`) |
| `length_bucket_steps` | micro-batches whose utterances are regrouped by length so each pads little (default 16; 1 draws them unsorted) |
| `seed` | the batch order and the layout draws (random when omitted; reported) |
| `gt_weight` | the weight of the ground-truth objective (`talker_ce + residual_weight * code_predictor_ce`) in the loss (default 1; 0 learns from the teacher alone) |
| `teacher` | distil from this frozen Qwen3-TTS checkpoint, `<vendor>/<repo>` in the model store (see below) |
| `talker_kd_weight` | the weight of the Talker's codebook-0 KL to the teacher, times the squared temperature (default 1; needs `teacher`) |
| `mtp_kd_weight` | the weight of the code predictor's residual-codebook KLs to the teacher, each a mean over the frames, summed over the codebooks, times the squared temperature (default 0.02, `residual_weight`'s 0.3 spread over 15 codebooks; needs `teacher`) |
| `hidden_kd_weight`, `hidden_kd_layers` | the weight of matching the Talker's residual stream to the teacher's through a learned linear projection per pair, and the pairs as a JSON list `[[student layer, teacher layer], ...]` (the stream entering the layer; the layer count names the stream after the last layer). Off by default; the projections are never exported |
| `kd_temperature` | the softmax temperature of both KLs (default 1) |
| `cards`, `job` | one data-parallel rank per card of this server, and this server's part of a job over several servers, as for `train` ([One job over several servers](#one-job-over-several-servers)) |
| `install_as`, `resume_key`, `checkpoint_every`, `allow_cpu` | as for `full_train` |
| `validate_only` | stage and check the shards (format, codebooks and x-vector width against the base, every language and voice named) and the names against the base, and answer `{"status": "valid", "records", "held_out_records", "languages", "voices", "device_bytes"}` without training: host work |

Every setting left out is the objective's own default, which `GET /v1/capabilities` lists as the param's
`implied_default`.

**Distillation.** With a `teacher`, every micro-batch is also run through the teacher, teacher forced on the same
histories, and the student learns its distributions: the loss is `gt_weight * (ground truth) + talker_kd_weight * T^2 *
KL(teacher || student)` over the Talker's supervised rows `+ mtp_kd_weight * T^2 * sum of the residual codebooks' KLs`
`+ hidden_kd_weight * the mapped pairs' mean squared errors`. The teacher is held frozen at bf16 beside the student on
every rank's card (no gradient, no optimizer state), so a run on several cards or servers distils exactly as it
trains. The student is the `base`: a checkpoint of the same upstream layout, which may be narrower, shallower or have a
trimmed text vocabulary, exported in its own shapes. Every student text token must be a token of the teacher's
tokenizer (`vocab.json` and the added tokens of `tokenizer_config.json`), its text specials the teacher's under that
map and its codec specials the same rows; the teacher must have every language and voice the shards train (at any
row). A record in the x-vector slot needs a teacher of the student's width. Each is refused by name before training.
The held-out score (`eval_loss`, what `patience` and `keep_best` select on) is then the distillation's terms alone,
the distance to the teacher; step frames and the report's `last_step` add `talker_kl`, `code_predictor_kl` and
`hidden_mse` (held out: `held_out_talker_kl`, ...), and the report names the `teacher`. A rank is charged the teacher's
parameters, its activations and the logits of both models beside its own.

The languages and voices named are exactly the shards' own. A language or voice the request calls new that the base already names, one it calls the base's that the base lacks,
an `init_from` that is not a base language, a shard language or voice the request does not name, and a shard of
another codebook count or x-vector width are refused by name. Each rank is charged four copies of the Talker's and the
code predictor's f32 weights, a workspace and the activations of a micro-batch of `batch_utterances` records of
`max_frames` frames on its card (`validate_only` answers it as `device_bytes`), so a batch the card cannot hold is
refused at the door. Step frames carry `step`, `steps`, `loss`
(`talker_ce + residual_weight * code_predictor_ce`), `talker_ce`, `code_predictor_ce`, `eos_accuracy` (end-of-speech
targets the Talker's greedy pick got right), `frames` and `frames_per_s`, `grad_norm`, `lr`, `seconds`, and after an
evaluation `eval_loss`, `held_out_talker_ce`, `held_out_code_predictor_ce` and `held_out_eos_accuracy`. The result is
the report (`objective: "speech_sft"`, `base`, `seed`, `initial_loss`, `final_loss`, `steps_completed`,
`evaluations`, `last_step` with the measurements above, `held_out_curve` (each evaluation's `step`, `train_loss` and
`held_out_loss`), `checkpoint` (`"last"`, or `"best"` when the run selected on held-out loss, with `best`: its `step`
and `held_out_loss`), `stopped_early`, `languages` and `voices` with the codec row of each,
`tts_model_type`, `trained_tensors`, and on several cards `parallel`: the group as `train` reports it), `checkpoint_digest` and `files`, and with `install_as` the installed id. Installed as
`local/<name>`, the checkpoint is served as a model of its own under that id at once (no restart):
`POST /v1/audio/speech` with `"model": "local/<name>"`, `"voice": "<voice>"` and `"language": "<language>"`.

## Vision models

Vision data moves as one `vision.shard/v1` file (`brain data vision pack DIR OUT`) published to the artifact store; every
action below names it, and every checkpoint, by digest.

| Action | What it does |
|---|---|
| `vision_pack` | checks a `vision.dataset/v1` directory, sent as a ustar archive by `archive_digest`, and packs it into one shard by digest, with its sample, split and object counts |
| `vision_merge` | merges shards (`sources`: `DIGEST`, `DIGEST:split[,split]` or `DIGEST:split[,split]:xN` to take a source's train records N times) into one shard `name` by digest |
| `recognizer_train` | trains a CTC text recognizer (`crnn`, `mixer`, `lcnet`) on the text lines of `dataset_digest`, from fresh weights, a `base` in the model store or a `start_digest` checkpoint; the params are `brain/textrec`'s `train` params |
| `detector_train` | trains a YOLOv8 detector on the boxes of `dataset_digest`; the params are `brain/yolov8`'s |
| `recognizer_eval` | reads the text lines of a `split` with `recognizer_digest`: exact-match accuracy, character error rate, and `readings.jsonl` (truth beside prediction) by digest |
| `vision_eval` | reads every image of a `split` with `detector_digest` then `recognizer_digest`: `predictions.jsonl` by digest, with per-stage latency |
| `vision_score` | scores `vision_eval`'s `predictions_digest` against a `split` of `dataset_digest` at an `iou`: detection recall and precision, mAP50, end-to-end recall, character error rates, per-region metrics, timing percentiles and every miss and misread, as a report by digest |
| `recognizer_edit` | edits the classifier of `recognizer_digest` so it reads the lines of `edit_split` of `dataset_digest` as labelled, keeping its readings of `preserve_split` (of `preserve_digest`, or the same shard) |

`recognizer_edit` is a repair, not training: each edited line's frames are aligned to its label on the current logits,
and the classifier's weight alone changes, by the least change (measured on the preserved lines' readout inputs) that
raises each frame's aligned class `margin` logits above the rest. `share` is how much of the median frame's change is
written; the rest is what keeping the preserved readings costs. The result reports both splits before and after,
`preserved_changed` (preserved lines now read differently) and the solve's `diagnostics`. Measure the edited
recognizer on lines neither split holds before relying on it.

## Resuming a job

`train` (every objective: `sft`, `policy_gradient`, `preference`, `feedback`, `distill`), `init_model`, `pretrain`, `full_train` and `speech_sft` take a
`resume_key` (1 to 128 letters, digits, `.`, `_`, `-`, not starting with a dot; needs an artifact store), and every
one but `init_model` a `checkpoint_every`. The key names one run:

- The run's **identity** is the blake3 digest of the action, every param (defaults filled) but `resume_key` and
  `checkpoint_every`, and the digests of the attached blobs. A key whose run has another identity is refused.
- The run keeps a record and its exact training state in the artifact store's directory, under
  `.runs/<blake3 of the key>/`: the record (status, seed, result) written atomically, the training state (weights,
  AdamW moments, schedule position, data order and generator) saved every `checkpoint_every` steps (default 25) and
  when the job is cancelled, itself written atomically. An omitted `seed` is drawn once and kept.
- **Submitting the same request again** after the job, or the server, died or was cancelled continues it from the
  last saved state, and it ends at the weights a run that was never stopped writes (for `train`, the adapter file
  byte for byte, so its `adapter_digest` is the uninterrupted run's; the policy gradient's start-of-run policy and
  DPO's reference stay the policy the run began from, not the one the state restored); the report's `resume` is
  `{"key", "state": "continued", "resumed_at": <step>}` (`"fresh"` for a first run, `"restarted"` for one that died
  before saving any state). Its step frames continue the step count.
- Submitting the request of a **completed** run answers with the result it recorded (`resume.state: "completed"`)
  without training, once every artifact it names is verified to be in the store (for `train`, the adapter, the
  training record and every kept evaluation; with `return_adapter` the adapter and the record come back as blobs,
  read from the store). An `install_as` the run made
  before dying is recognized as its own when its files are byte-identical.
- A run on several cards (`cards`) or servers (`job`) keeps each rank's state apart, in numbered generations every
  rank commits together (each rank its file, then rank 0's manifest once every rank's is durable), and resumes from
  the newest one every rank committed. It resumes only on the layout it began on: the same number of ranks, the same
  ranks on this server and the same `sharding`, since each rank's state is its own shard of the records (and of the
  optimizer); the same key on another layout is refused naming both (`its run began on 2 rank(s), ranks 0..2 on this
  server, sharding gradients, and this request asks 1 rank(s), ...`). A `pretrain` run on two or more of one server's
  cards that names its `sharding` (`replicated` or `optimizer`) is the exception: the same request with another
  count of two or more cards continues it as a deliberate reshard. The ranks read the newest generation the earlier
  layout committed as one logical state and continue it at the new world size (no step trained again; the report's
  `resume` is `continued` at that step), the run then keeps its state beside the earlier one's until its own layout
  has committed one, and the record holds the new layout. A layout that committed nothing hands on the state it was
  continuing (and with nothing committed anywhere the run is refused, never started over), and the same request on
  the cards that committed it resumes that state plainly.
- A key whose job is still running is refused, as is a record or a training state that cannot be read or that
  belongs to another run: nothing is silently restarted; submit under a new key. The training state is removed
  when the run completes; the record stays.

## Timeline models

`timeline_train` trains a timeline (survival) model, or an ensemble, on `timeline-v1` subjects: the params of the
model's own `train` action (see [Horizon](../../reference/models/horizon.md)) without `out` and `force`, the datasets
as the input blobs `dataset` and `held_out` or `dataset_digest` and `held_out_digest`, and `install_as`. The model
leaves like a full-parameter checkpoint (a manifest of per-file digests, `checkpoint_digest`); `install_as` installs
it as `local/<name>` with a manifest of family `horizon`, and the server then serves it as a model of its own.
`timeline_synthesize` draws the synthetic population with known hazards (`subjects`, `seed`, `shift_age`,
`shift_x1`) as the blob `subjects` and, with an artifact store, `dataset_digest`. `timeline_calibrate` calibrates a
timeline model of the store (`model`; an ensemble member by member) on `validation` (blob) or `validation_digest`
with the model's own `calibrate` params, into a copy installed as `local/<install_as>` and published like any
checkpoint; the model it was copied from, which may be serving, is never written.

## Raw-text records

A supervised `train` or `full_train` dataset may hold raw-text records instead of conversations: one JSON object a line,
`{"text": "..."}`, with an optional `metadata` object that is carried and never read, and no other field. A record is a document: the base's tokenizer encodes it exactly as `pretrain`
encodes a corpus document, a `<|endoftext|>` separator token follows it (the end of sequence the checkpoint's `tokenizer_config.json` declares, when the vocabulary has no `<|endoftext|>`), and every position is supervised. No chat
template is read, so a base whose template refuses a conversation without a user turn trains on raw text all the same.
A document is one example and is never cut: it has to fit the row (`max_block`, in tokens) or the run is refused by its
length. A dataset, with its replay and held-out files, holds one kind of record: a file that mixes conversations and
text, or a replay of the other kind, is refused naming the line or the file. `check_dataset` with `kind` `text` reads such a dataset as the trainer would. A client tells a server reads
raw text by the listing of `GET /v1/capabilities`: `brain/train`'s `check_dataset` offers `text` among the values of its
`kind` param.

## Checking a dataset first

`check_dataset` reads a dataset with the base's own tokenizer and chat template, as the trainer would, and reports
without training or claiming a card. Params: `base` (not for a `timeline` dataset), `kind` (`chat` for `generic-messages-v2` records, `text` for raw-text records, `preference`
for `generic-preference-v1` pairs, `feedback` for `generic-feedback-v1` judged completions, `timeline` for `timeline-v1` subjects, each line validated and no token counted), the dataset as the input blob `dataset` or as `dataset_digest` (exactly one),
`thinking` and `pack_answers` (rendered as a run with those settings would), `truncated` (`mask` default or `keep`: the
rules between rollout records read as a policy-gradient run with that setting would, a kept truncated rollout counting
in its group), `max_block`, `per_record` (with
`offset` and `limit`) to also list each record's token counts, or its refusal, one page at a time, and `render` (with
`per_record`; not for `timeline`) to also return each valid record of the page as the trainer trains on it. The result:

| field | meaning |
|---|---|
| `records`, `valid_records` | non-blank lines, and those that parse and encode |
| `examples` | what the valid records are trained as (a record of several answers can be several examples; a pair is two) |
| `tokens`, `supervised_tokens` | per example: `total`, `min`, `mean`, `p50`, `p90`, `p99`, `max`, in the base's tokens |
| `examples_without_supervision` | examples that would train on nothing |
| `over_max_block`, `over_max_block_lines` | examples longer than `max_block` (a run refuses them rather than cutting them) and the first lines holding one |
| `invalid_total`, `invalid` | records the trainer refuses, and the first 20 as `{line, error, rule, field}`: `rule` names the rule of the training-record contract (version 2) the record broke (`behavior_logprob_count`: `behavior_logprobs` does not hold one value per token of its answer; `behavior_top_count` and `behavior_top`: `behavior_top_ids` and `behavior_top_logprobs` (the sampler's top-K per token) do not number the answer's tokens, or are not one distribution's top-K (a ragged K, a repeated id, a value above 0, a mass above 1, one without the other or without `behavior_logprobs`); `behavior_support_count` and `behavior_support`: `behavior_support_offsets`, `behavior_support_ids` and `behavior_support_logprobs` (a cut sampler's support per token) do not number the answer's tokens, or are not a support (offsets that do not frame the ids or leave a token empty, a repeated id, more than 1024 ids, the sampled token outside its support, a value above 0 or below the token's `behavior_logprobs`, one without the others or without `behavior_logprobs`); `token_ids_mismatch`: `token_ids` neither are the tokens the template renders for the answer nor read back as that answer; `prompt_token_ids_mismatch`: `prompt_token_ids` are not the context the template renders before the answer; `missing_reward`: a rollout field, or a `group`, on a record with no `reward`, `teacher_context` or `teacher_logprobs`; `teacher_scores`: a teacher model's `teacher_logprobs` or `teacher_logprob` stated so no distillation estimator can use them (both forms, a score on some answers only, beside a `teacher_context`, or a per-answer score without `behavior_logprobs`, `reward` and `group`, or with a `rollout` key); `teacher_logprob_count`: `teacher_logprobs` does not hold one value per token of its answer; `missing_group`: a `reward` or `rollout` without a `group`; `advantage_removed`: version 1's precomputed `advantage`; `loss_weight`: a message's `loss_weight` that is not a finite number above 0, on a message that is not supervised, or on a rollout record, or its `loss_spans` stated so they cannot weigh its content (see the SDK reference); `champion_logprobs`: a message's `champion_logprobs` on anything but a supervised assistant answer, on a rollout record, beside a `loss_weight` or `loss_spans`, with a value above 0, or not one value per token the answer trains; `compaction`: a `"compaction": true` mark on a supervised message or a tool result, with nothing before it but system messages, followed by a tool result answering a call the summary replaced, or in a record with a `teacher_context` or images; and, between the records of the file, `rollout_mismatch`: two records of one `rollout` with different `reward` or `truncated`; `group_of_one`: a group with one rollout that was not truncated; `tokenizer_mismatch`: a `tokenizer_digest` that is not the base's own tokenizer's; `mixed_tokenizer_digest`: one other than an earlier record names, where the base's is not known; `baseline_trains`: a `baseline_only` record that trains something; `session_not_append_only`, with `pack_answers`: a session-merged record whose later answer's `prompt_token_ids` are not the session so far, or are missing beside its `behavior_logprobs`) and `field` the record field, as a JSON path (`messages[1].behavior_logprobs`); both are `null` for any other refusal. A record that breaks a rule of its own is refused for that. Example records of the contract, valid and refused, are in brain's source tree under `crates/data/tests/fixtures/training-records/v2` |
| `per_record`, `per_record_refused`, `per_record_next` | with `per_record` only, one page of the records (non-blank lines; `offset` counts valid and refused alike). `per_record` holds `[line, tokens, prompt, trained, examples]` for each valid record of the page: `prompt` and `trained` are the unsupervised and the supervised tokens of its longest example, counted in the base's tokenizer and chat template exactly as training encodes it (so `prompt + trained` is that example's length), `tokens` is what the training row has to hold (equal to `prompt + trained` unless a teacher's rendering is longer), `examples` how many examples the record is trained as. `per_record_refused` holds the refusals of the page as `{line, error, rule, field}` (as `invalid`, but not capped at 20; `error` at most 512 characters). `per_record_next` is the `offset` of the next page, `null` after the last. A page holds at most `limit` records, counts and refusals together (default 50000, at most 200000; a larger `limit` is refused as a bad request naming it), so the response is bounded whatever the dataset size; the whole file is read for every page, so the totals above are the same on each. |
| `per_record_rendered`, `render_bytes_at_most` | with `render` only, each valid record of the page rendered by the base's chat template and tokenizer with the code training encodes with: `{line, examples: [{segments: [{text, tokens, trained, weight?}]}]}`, one entry per example the record trains as (a preference pair's chosen candidate, then its rejected one). An example's `segments` are its tokens in order cut into maximal runs of one loss-mask value: `text` is the run decoded, `tokens` how many tokens it holds and `trained` whether they are supervised, so the runs expand to the per-token loss mask (`weight` is the run's loss weight where the record sets `loss_weight`). A page carries at most `render_bytes_at_most` bytes of renderings (4 MiB; text plus 48 per segment): it closes before the record that would take it past them, `per_record_next` naming that record, and a record larger than that alone fills its page with `examples` empty and `omitted_bytes` saying what its rendering would take. |

## Serving it

```
brain serve --models-dir /models --training --artifact-store /shared/artifacts \
    --openai 0.0.0.0:8788 --api-key-file /etc/brain/key --dbus \
    --tls-cert /etc/brain/tls/server.crt --tls-key /etc/brain/tls/server.key
```

A surface on an address other than loopback needs TLS (see
[Transport security](../serving/serving.md#transport-security)).

`--training` turns the workload on; it is off otherwise. `--artifact-store DIR`
names the directory bulk data moves through (below); it must exist.
`--train-job-secret FILE` and `--train-job-coordinator HOST:PORT` let the
server run ranks of a job spread over several servers ([below](#one-job-over-several-servers)). The base is
named by model id in `--models-dir`, as everywhere (`brain pull
Qwen/Qwen3.8-27B-FP8`).

### Storage quotas

The store and every job's private directory are bounded, so one caller cannot
fill the disk the other jobs share. Sizes are a byte count or `512M`, `8G`,
`8GiB`, `1T` (binary multiples).

| flag | default | bounds |
|---|---|---|
| `--artifact-max-bytes SIZE` | 64GiB | one published artifact |
| `--artifact-store-max-bytes SIZE` | 1TiB | the artifact store in total, concurrent publishes included |
| `--job-staging-max-bytes SIZE` | 128GiB | what one job keeps in its directory: staged datasets, checkpoints, temporaries |
| `--min-free-bytes SIZE` | 10GiB | free space on the work directory's and the store's filesystems below which new work is refused; `0` turns the floor off |

Each job's private directory is made under `--train-work-dir DIR` (an absolute
path; default `brain-train-<uid>` under the temporary directory): put it on a
disk with room for the largest dataset a job stages.

A publish claims its bytes against the store maximum as it copies and gives
them back on every way it can end, so a write that would pass a limit fails
with a clear error, leaves no partial artifact (publishing stays atomic) and
frees its claim. Staged inputs are charged as they are copied; what the trainer
writes is measured before anything is published, and the whole directory is
removed when the job ends however it ends. A publish needs room for its whole
size even when the artifact turns out to be one the store already holds. The
quota flags need `--training`. The free-space floor is read with `statvfs` on
Unix and is not enforced elsewhere.

## What moves, and how

No dataset or adapter travels through the API as a message body.

- **Over D-Bus** a dataset is an input file descriptor of `Subscribe` (named
  `dataset`, `held_out`, `held_out_text`, `monitor`, `adapter` for a starting
  adapter, `replay_0` .. `replay_7`) and the trained adapter comes back as an
  output descriptor when the call sets `return_adapter`.
- **Over HTTP, and across machines,** a dataset is named by the blake3 digest of
  its bytes. The client writes the file as `<DIR>/<64 lowercase hex digits>`
  (to a temporary name in the same directory, then rename, so a reader never
  sees half of it) and sends the digest. The server resolves the digest in the
  store it was started with, copies the file into the job's private directory
  while hashing it, and refuses it if it does not hash to its name. The trained
  adapter is published to the store the same way and its digest is in the
  result. A client never names a path; a digest is exactly 64 lowercase hex
  digits and cannot spell one.

## The request

`POST /v1/jobs` (HTTP) or `Subscribe` (D-Bus) with model `brain/train`, action
`train` and these params (ranges are in `GET /v1/capabilities`):

| param | meaning |
|---|---|
| `base` | the base model, `<vendor>/<repo>` in the model store (required) |
| `data` | a JSON document naming the datasets (required), below |
| `objective` | `sft` (default), `policy_gradient`, `preference`, `feedback` or `distill` |
| `steps`, `grad_accum`, `rank`, `alpha`, `lr`, `weight_decay`, `seed` | the optimiser's settings; what is not named is the trainer's own default, which `GET /v1/capabilities` lists as the param's `implied_default` |
| `champion_beta` | with `objective: sft` or `policy_gradient`, the weight of the KL-to-champion term on rehearsal tokens: the supervised answers whose records carry the champion's `champion_logprobs` (see the SDK reference) train by `beta * (e^u - u - 1)`, `u` the policy's log-probability less the champion's, instead of cross-entropy (implied default 1; 0 to 1000). Inert for a dataset without rehearsal answers; refused beside another objective |
| `micro_batch_rows` | `sft` and `policy_gradient`: records a micro-batch holds, each trained exactly as alone (a divisor of `grad_accum`; a stream's step is cut into micro-batches of this many of its records). Unset, the most that fit the card within a token budget; more rows keep the card busier on short records at the price of activation memory |
| `strict_updates` | abort at the first optimiser step whose loss or gradient is not finite (default off: such a step is skipped, the weights untouched, and the run aborts on the third in a row) |
| `max_block` | the longest training row in tokens (default 8192). The memory reserved for the run is sized to it and a longer record is refused by name |
| `cards` | how many of the server's cards the run trains on at once (default 1, at most the cards the server has). Each card runs one data-parallel rank holding the run's whole footprint and its own share of the records, all with the same `seed` (one is drawn for all of them when the request names none), and every step's gradients are reduced over the cards, so each step sees `cards` times the records of a one-card step. The result is the same document as on one card, from rank 0; the same request trains the same adapter, byte for byte, though not the adapter of a one-card run. Every objective but `feedback`, which is refused by name (see [why](#which-objectives-train-as-ranks)) |
| `job` | makes the run this server's part of one data-parallel job spread over several servers (below); every objective but `feedback`, with `seed` |
| `thinking`, `pack_answers` | how records are rendered |
| `base_format` | how the frozen base is held: `bf16`, `fp8`, `nf4`, ...; default the tier that fits the card |
| `eval_every`, `patience`, `replay_share`, `keep_evaluations` | monitoring and early stopping |
| `adapter_id` | the id on the adapter's card, an adapter model reference `<vendor>/<repo>:<owner>:<name>:<tag>` (any other id is refused before the run, since a server would not offer the adapter under it) |
| `return_adapter` | also return the adapter as an output blob (D-Bus) |
| `algorithm`, `clip_eps`, `kl_beta`, `reference`, `behaviour`, `loss_agg`, `loss_agg_length`, `truncated`, `advantage_floor`, `temperature`, `teacher`, `advantage_bound`, `sequence_advantage_cap`, `advantage_norm`, `estimator`, `centring_low`, `centring_high` | the policy-gradient objective's settings (only with `objective: policy_gradient`). Each one's `implied_default` in `GET /v1/capabilities` is what the trainer applies when it is omitted (`brain::PolicyGradientConfig::default()`); one without (`clip_eps_high`, `max_step_kl`, `max_step_grad_norm`, `advantage_bound`, `sequence_advantage_cap`) is off unless named, and `loss_agg_length` defaults to the request's `max_block` |
| `algorithm` | a named policy-gradient algorithm whose settings are the run's defaults: `grpo` (`z-score`, `seq-mean`, a symmetric clip band, the KL term), `dr-grpo` (`mean-centred`, `constant-length` over `max_block`, `kl_beta` 0), `dapo` (`z-score`, `clip_eps_high` 0.28, `token-sum`, `truncated: mask`, `kl_beta` 0) or `rloo` (`leave-one-out`, `token-sum`). Every setting named beside it overrides it (`dr-grpo` takes `loss_agg_length` alone). The result names the algorithm (`algorithm`) and every setting the run trained with (`policy_gradient.settings`) |
| (record) `policy_version`, `sampler` | on a rollout record: the oldest policy version behind it (an integer) and the sampling controls the decoder applied (`temperature`, `top_k`, `top_p`, `min_p`); kept per example in the prepared split, see the SDK reference |
| (record) `baseline_only` | a rollout record with `"baseline_only": true` (and its `reward` and `group`, no message `"train": true`) sets its group's baseline and is never trained; `check_dataset` counts it as a valid record of no example and refuses one that trains something by rule `baseline_trains` |
| `advantage_floor` | `none` (default) or `zero`: every advantage is clamped at zero after it is computed against its whole group, so a rollout under the group's baseline still sets the baseline but carries no policy gradient (a positive-only run; with `kl_beta` above 0 the KL term still reaches its tokens). No named algorithm sets it |
| `truncated` | what a rollout record marked `"truncated": true` does: `mask` (default; never drawn, scored or trained, and its reward takes no part in its group's advantages: DAPO's overlong filtering) or `keep` (trained like any rollout, the reward its collector gave it counted in its group) |
| `loss_agg`, `loss_agg_length` | how a step's token terms are divided: `seq-mean` (default; each sequence by its own token count, a batch of one sequence), `token-sum` (every token of a step by the step's token count) or `constant-length` (each sequence's sum by `loss_agg_length` tokens, default `max_block`, averaged over the sequences: Dr. GRPO, whose gradient is not rescaled by a sequence's length). `loss_agg_length` with another aggregation is refused |
| `advantage_norm` | how each group's rewards become the advantages of its rollouts: `mean-centred` (default, `r - mean`), `z-score` (`(r - mean) / (std + 1e-4)`) or `leave-one-out` (`r_i` less the mean of the others). The records the run trains on (the dataset and its replay sets together) are held to the contract's rules between records: a group of one, two records of one rollout that disagree, or two tokenizer digests fail the job naming the rule and the example |
| `behaviour` | where the importance ratio's behaviour log-probabilities come from. `recorded` (default): the sampler's own `behavior_logprobs`, on every supervised token of every record with a reward; a dataset missing any is refused. `start_of_run_proxy`: the start-of-run policy's where none was recorded, exact only if the rollouts were sampled from it; the training record states which was used |
| `beta`, `nll_weight`, `keep_reasoning` | the preference objective's settings (only with `objective: preference`; `beta` and `keep_reasoning` with `feedback` too): the loss temperature (default 0.1), the weight of the supervised likelihood of the chosen answer added to it (default 0) and whether the reasoning of each candidate is trained on |
| `distill_teacher` | with `objective: policy_gradient`, on-policy distillation from another model: `<vendor>/<repo>` in the server's model store, the teacher whose scores of the student's sampled answers the records carry (`teacher_logprobs` per token, `teacher_logprob` per answer; the `score` action of that model gives both). Only its tokenizer is read and compared with the base's: per-token scores train only when the two are identical and are refused otherwise; per-answer scores (each rollout's `log q(text) - log p(text)` against the leave-one-out mean of its group, added to its reward advantage) train with any teacher and are the higher-variance path. A teacher not in the store is refused at submission. The result's `policy_gradient.settings` name the comparison (`teacher_tokenizer`) and the estimator (`distill_estimator`) |
| `teacher`, `top_k` | with `objective: distill`, the teacher (`base`, `start` or `adapter:<blake3 digest>`) and the tokens it keeps per position (1 to 256, default 16); `teacher` is also the policy gradient's (`base` or `start`). A distillation refuses the policy-gradient and preference settings, a held-out, monitoring or replay set, and the monitoring settings by name |
| `loss`, `gamma` | the preference objective's pair loss (only with `objective: preference`): `dpo` (default), `ipo` (the per-token mean log-ratio margin regressed to `1 / (2 beta)`), `simpo` (length-normalised, reference-free, target margin `gamma`, default 0.5) or `orpo` (the chosen answer's likelihood plus `beta` times its odds ratio over the rejected one, reference-free); `gamma` with another loss is refused |
| `desirable_weight`, `undesirable_weight` | the feedback objective's weights of a desirable and of an undesirable example's term (default 1 each; only with `objective: feedback`) |
| `arch` | the base's architecture, only for a checkpoint directory with no `config.json` |
| `resume_key`, `checkpoint_every`, `allow_cpu` | as for `full_train` ([Resuming a job](#resuming-a-job)) |
| `validate_only` | check the request and answer without queuing a run (below) |

`data` is `{"train": SRC, "held_out"?: SRC, "held_out_text"?: SRC, "monitor"?:
SRC, "start_adapter"?: SRC, "replay"?: [SRC], "weighted_replay"?: [{SRC fields,
"share"}]}` where `SRC` is `{"digest": "<blake3>"}` or `{"blob": "<input
name>"}`. Unknown fields anywhere are refused, as is a blob that is named but
not attached or attached but not used.

A preference or feedback run takes only what it uses (a feedback run takes no `held_out` either): `held_out_text`, `monitor`, replay sets, `replay_share`,
`weight_decay`, `eval_every`, `patience`, `keep_evaluations`, `pack_answers`, `thinking: false` and the
policy-gradient settings are refused by name, never ignored. Each step holds both candidates of a pair,
so the memory reserved is sized to two `max_block` rows.

A request that could never run is a 400 (HTTP) or a bus error before anything
starts: an unknown base, a digest the store does not hold, a setting the
objective cannot use, a run that needs more than the largest card holds.

`validate_only: true` makes every check the run makes before its first step and
answers without training, publishing or taking a card (host work): the
settings against the base and its architecture's trainer and the memory the run
needs on a card of this server are checked at submission as for any run, and
then every dataset of `data` (`train`, `held_out`, `monitor` and the replay
sets) is staged and read as the trainer reads it. A dataset the run would refuse
is refused (HTTP 422) naming the dataset and the line of its first refused record
(or the first example longer than `max_block`); `check_dataset` lists every one. The
answer is `{"status": "valid", "objective", "algorithm", "base", "steps",
"grad_accum", "max_block", "rank" (of a fresh adapter; `null` when one is
continued or every weight trains), "cards", "base_tier", "device_bytes" (what
each card would be charged), "footprint", "datasets"}`, where `datasets` maps
each dataset read to `{"records", "examples", "max_tokens",
"supervised_tokens", "examples_without_supervision"}`. A stream has no dataset
to read: its answer has an empty `datasets`.

## Following a job

Over HTTP, `GET /v1/jobs/{id}/events` is a server-sent event stream: a `frame`
event for each thing the run reports, then one `done` event with the status
(`succeeded`, `failed` with the reason, `cancelled`). The last 4096 frames are
kept, so a client that connects late or reconnects with `Last-Event-ID` replays
what it missed. `GET /v1/jobs/{id}` and `.../result` work as for every job; the
status carries the run's `account` (the devices it ran on, `wall_secs`, and its
`phases_secs`, `waiting_for_card` among them), which a client that budgets device
time reads once the run has ended.
`DELETE /v1/jobs/{id}` cancels: the run stops at the next optimiser step.
Over D-Bus the frames are `progress` frames whose `event` is the same object,
and `Cancel(job)` cancels.

A run is detached from the client that started it: closing the event stream,
or the client exiting, does not stop it (it keeps its card and publishes its
adapter when it ends). A client that is interrupted and wants the run stopped
cancels it explicitly; one that lost the id finds it in `GET /v1/jobs` (HTTP)
or `Jobs()` (D-Bus), which list the caller's own jobs.

A frame is `{"type": "stage", "stage": ...}` while the datasets are staged and
the base is loaded, then one per optimiser step:

```
{"type": "step", "step": 7, "steps": 100, "loss": 1.82, "lr": 0.0003,
 "grad_norm": 0.41, "seconds": 93.2, "eval_loss": 1.95,
 "pg": {"loss": ..., "clip_fraction": ..., "kl": ..., "ratio_mean": ..., "ratio_min": ...,
        "ratio_max": ..., "mean_advantage": ..., "scoring_seconds": ...}}
```

`loss` is the step's training loss, the per-token mean over the step's records; on several cards it is over every
rank's records (what one card accumulating them would report), not the first rank's share. `eval_loss` is present on
a step that evaluated a held-out set. `pg` is present for a policy-gradient run, with the teacher-advantage statistics
(`token_advantage_mean`, `token_advantage_max`, `token_advantage_clip_fraction`)
when records carry a teacher context. `seconds` is the time since training
began. Step frames over D-Bus are droppable like every progress frame: a
subscriber that does not read them loses frames, never the result.

The result is `outputs` (the report: `objective`, `adapter_digest`, the scores before and
after, `held_out_repeats` and `held_out_text_repeats` (held-out examples that are also trained on), the monitoring curve, `selected_step`, the policy-gradient totals,
`base_tier` and why; for `preference`, `loss` (and `gamma`), `held_out_repeats` (held-out pairs that are also training pairs), `beta`, `nll_weight` and `train_score` and `held_out_score`, each
`{accuracy, mean_margin, pairs, skipped}`: the share of pairs the tuned policy prefers the chosen
answer on more than its reference does, and the mean margin in nats). The trainer's own training record, which holds every
step's statistics, is published to the artifact store beside the adapter
(`record_digest`), and returned as the blob `record` when the call sets
`return_adapter` or the server has no store.

Every chat fine-tune report but `feedback`'s, adapter or full (`objective` `full_sft`), and the
`report.json` `brain finetune --out` writes, has a `parallel` object that
records how the run was spread, as it ran. Fields that were not observed are
`null`:

| Field | Meaning |
|---|---|
| `world_size` | ranks in the whole group, across every server (1 for a run that is not data-parallel) |
| `ranks` | `[first, end)`: the ranks this server ran |
| `devices` | one `{rank, device, name}` per rank this server ran: `device` is `gpu<N>` or `cpu`, `name` is the card's name as its driver reports it |
| `collective` | what summed the gradients: `nccl` on the cards, or `host` through the host transport; `null` without a group |
| `transport` | how the ranks reached each other on the host side: `in_process` (threads of one server) or `tcp` (sealed TCP between processes or servers) |
| `network` | the network NCCL picked between nodes; always `null` for now, because NCCL does not report which transport a communicator chose |
| `sharding` | what the group sharded: `replicated`, `optimizer`, `gradients` or `parameters`; `null` without a group |

## Scheduling

The run is a workload of the serving executor, so it takes devices from serving
and gives them back:

- It needs the bytes of the frozen base at its tier, the activations of one
  `max_block` row and the adapter with its optimiser state. If a card has them
  free, the run takes the one with the most room.
- Otherwise it evicts the least valuable **idle** serving instances on the best
  candidate card, whole instances at a time. A replica evicted this way is
  rebuilt by the next request for it, on a card with room.
- It never takes memory from an instance a request is running on. While serving
  is busy on every card that could hold the run, the run waits, but not
  indefinitely: once it has waited `--train-max-wait-ms` (default 60000) the
  cards it could use are held for it. New requests then go to other cards (or
  wait), and the batches on the held cards take no new requests, so the first
  held card whose running requests finish goes to the run. The run therefore
  starts within that wait plus the longest request already running on a held
  card, under any request traffic. Should it still not start by the admission
  deadline (`--admit-deadline-ms`; a card another process filled, say) it is
  refused (HTTP 429, a bus `error` frame), the hold ends, and the client
  retries.
- A run holds the cards it asked for (`cards`, default one), and several runs
  use several cards. Each card must hold one rank's footprint (a `full_train`
  rank's under its sharding); a run that needs more than the largest card holds
  is refused at once, with what it needs, and so is one asking for more cards
  than the server has. A run on
  several cards takes them all at once: the cards with room, then cards that
  evicting idle instances frees, and nothing is evicted while the cards it
  needs cannot all be had (a card busy serving); it waits as a one-card run
  waits.
- When a run ends, by completion, failure or cancel, it gives its cards back at
  once, and its files are removed. On several cards a cancel stops every rank
  after the same step, and a rank that fails fails the run at once: the others
  stop in their current reduction (on the cards too) with its reason.

### One job over several servers

An orchestrator runs one training job over the cards of several servers (on
different machines) by sending each server the same `train` request with a
`job` document naming that server's part:

```json
{"plan": {"job": "run-17", "world_size": 8, "tp": 1, "pp": 1, "dp": 8,
          "coordinator": "10.0.0.1:29500", "handshake_timeout_ms": 600000, "op_timeout_ms": 600000},
 "first_rank": 4, "secret_sha256": "<64 hex digits>"}
```

- `plan` is the job plan every server gets unchanged (the `--job-plan` file of
  `brain finetune`): data-parallel only (`tp` and `pp` 1, `dp` the world size;
  `sharding` replicated for `train`, any for `full_train`), optionally `collectives` and `bucket_mib`. At most
  4096 ranks, timeouts at most a day, the document at most 4 KiB.
- The server runs ranks `first_rank` to `first_rank + cards - 1`, one per card
  it claims; the ranges of all servers cover the plan's ranks once.
- `secret_sha256` is the SHA-256 of the job secret's 32 bytes
  (`xxd -r -p secret | sha256sum`). The secret itself never travels over the
  API: each server is started with it, `--train-job-secret FILE` (the
  owner-only file `brain finetune --job-secret` reads; the orchestrator puts it
  on each machine out of band), and refuses a job whose digest is not its
  secret's. A server started without it refuses every `job`.
- The server holding rank 0 binds the plan's `coordinator`, which must be the
  address it was started with, `--train-job-coordinator HOST:PORT`; every other
  rank connects to it. Every connection proves the secret and is sealed, as for
  a launched job. A server without `--train-job-coordinator` runs only a job's
  other ranks.
- Every server's ranks join within the plan's `handshake_timeout_ms` (each
  server's run waits for its cards first, so leave room), or the job fails on
  every server and each gives its cards back. A rank that fails, or a server
  whose run is cancelled, fails the job: the ranks on that server stop at once,
  and the other servers' ranks within `op_timeout_ms`.
- The server holding rank 0 answers with the run's result and publishes the
  adapter as a one-server run does. Every other server answers
  `{"status": "completed", "objective", "job", "ranks": [first, last],
  "adapter_sha256"}` and publishes nothing; every rank holds the same adapter.
- `seed` is required (every rank must start from the same initialisation),
  and so is the same `data` on every server, each naming datasets its own store
  or the call holds.
- With a `resume_key` (sent to every server) each server keeps its own ranks'
  state in its own artifact store, every `checkpoint_every` steps, as one
  generation the ranks of every server commit together. After the job failed
  (a server died, or a run was cancelled, which fails the job on every
  server), sending every server its same request again resumes the job from
  the newest generation every rank committed, and it trains the adapter the
  uninterrupted job trains. A server whose part completed answers its
  recorded result without joining the job again; a server that completed
  while another did not record its completion leaves that one to fail at the
  handshake, and its key must then be replaced on every server.
- A `train`, `full_train` or `pretrain` run never lands on the CPU backend
  silently. On a server started on the CPU (`--device cpu`, `--backend cpu`) it
  trains there and says so in the server log. Where the CPU would only be the
  fallback (the server sees no card, or the placer finds none with room), the
  run is refused with the reason unless the request sets `allow_cpu: true`: a
  card trains orders of magnitude faster.

### Which objectives train as ranks

Data parallelism changes nothing in what a step optimises only when the objective
is a mean of terms that each depend on one record: every rank then computes the
gradient of its own records' terms, and their weighted sum over the group is the
gradient of the whole batch.

- `sft`, `policy_gradient` and `full_train` are such sums (a token's or a
  rollout's loss; a group's advantages are computed from the records' rewards
  before training) and train as ranks.
- `preference` (DPO, IPO, SimPO, ORPO: a loss per pair, the frozen reference
  being the starting policy every rank holds) and `distill` (a KL per token to
  the teacher) are such sums too, with each pair or record as the unit, and
  train as ranks: rank `r` of `N` trains the `n`-th pair or record drawn when
  `n % N == r`, so a step of `N` ranks trains what one card accumulating `N`
  pairs or records (`grad_accum`) trains. Every rank scores the frozen
  reference of every pair, or has the teacher score every record, before the
  first step: that pass takes as long on `N` cards as on one.
- `speech_sft` is such a sum (each utterance's teacher-forced losses) and trains as ranks: rank `r` of `N` trains
  the `n`-th record drawn when `n % N == r` (within each length bucket), and rank 0 scores the held-out shard for
  every rank. On several cards a run with a patience or `keep_best` holds the best evaluation's parameters on every
  rank, in host memory (about 6.5 GB for the 1.7B). The server of rank 0 publishes the checkpoint; every other server
  answers `{"status": "completed", "objective": "speech_sft", "job", "ranks": [first, last], "steps_completed"}`.
- `feedback` (KTO) is not: its reference point is a KL estimate over the step's
  batch, from mismatched pairs of that batch, so a rank holding a shard would
  estimate a different reference point and optimise a different objective unless
  the estimate itself were summed over the group first. It is refused by name.

## Refitting while sampling (asynchronous rollouts)

A learning loop that keeps sampling while it trains publishes each trained
adapter to a running server (`brain serve --serve-adapters DIR`, see
[Serving LoRA adapters](../serving/serving.md#the-adapter-bank)) and samples
from the adapter's model id. The server tags every sample with the policy
version that drew it, so the trainer can decide what is too stale to train on:

- The adapter's `version` (in `GET /v1/models` and in the `adapter` object of
  every reply and of a `policy_trace`) is 1 for the first release of its card
  id and +1 for each later release with different weights. A sequence runs on
  the release it started on and never spans a refit, so every token of a reply
  carries the one version it names.
- The loop keeps the mapping from its own optimiser step to the version it
  published; a sample whose version is more than the loop's staleness bound
  behind the version it trains is masked or dropped. Nothing on the server
  interprets the bound.
- A refit never reads what an earlier release cached: each release has its own
  prefix-cache namespace, so the first request after a refit recomputes its
  prompt and later ones share it.
- Several adapters are served at once, each under its own id, in the same
  batches; a version is per adapter id. The rank cap (`--adapter-rank-cap`,
  default 32) is fixed when the server starts, so an adapter above it cannot be
  hot-loaded.

## Training while serving: a streaming job

`brain/train` with `objective: policy_gradient` and a `stream` document instead of `data` trains on rollout groups
an orchestrator sends while the job runs, and serves each new adapter version from the same process. Any architecture
whose trainer declares the policy gradient takes it. The server must serve the base with an adapter bank
(`--adapter-slots`, `--serve-adapters` or another adapter flag), and the job is started over HTTP or D-Bus, the
surfaces that deliver its input.

```
POST /v1/jobs
{"model": "brain/train", "action": "train", "params": {
   "base": "Qwen/Qwen3-4B", "objective": "policy_gradient", "loss_agg": "token-sum", "max_block": 4096,
   "resume_key": "run-7", "checkpoint_every": 4,
   "stream": "{\"publish_adapter\": \"Qwen/Qwen3-4B:lab:policy:v1\", \"publish_every\": 1,
               \"step_tokens\": 16384, \"queue_tokens\": 65536, \"max_staleness\": 2}"}}
```

| `stream` field | Meaning |
|---|---|
| `publish_adapter` | the adapter id every version is served under (`<vendor>/<repo>:<owner>:<name>:<tag>`); exactly one of this and `publish_weights` |
| `publish_every` | steps between publications; the final adapter is published when the job ends |
| `step_tokens` | policy tokens (supervised tokens of rollouts) one optimiser step trains: a step takes whole groups, in arrival order, until it holds at least this many |
| `queue_tokens` | policy tokens the queue holds, at least `step_tokens` |
| `max_staleness` | optional: a group whose oldest record's `policy_version` is more than this many versions behind the last published one is dropped, not trained |
| `max_steps` | optional: the job ends after this many steps and the learning rate decays over them; unset, the job runs until `finish` and keeps its peak rate after a warmup of at most 10 steps |
| `top_k` | with `estimator: score-centred` (required then, refused otherwise): the sampler top-K every record carries (`behavior_top_ids`, `behavior_top_logprobs`), at most 256 |
| `support` | optional, 1 to 1024: the widest sampler support a record may carry per token (`behavior_support_*`, from a policy trace with `support`); the trainer renormalises its log-probabilities over each token's support. Records with supports are refused without it, and so is one wider than it |
| `start_adapter` | optional: `{"digest": ...}` or `{"blob": "adapter"}`, the adapter the run continues |

The estimator and its settings are the request's policy-gradient params, as for a dataset: the clipped surrogate,
or `score-centred` over the records' sampler top-K. A step is normalised over
its own records, however many micro-batches hold them: `token-sum` (every policy token of the step alike),
`constant-length` (each record's sum over `loss_agg_length`, averaged over the step's records) or `seq-mean` (each
record's own per-token mean, averaged over the step's records); `behaviour` is `recorded` (every policy token
carries the sampler's `behavior_logprobs`); importance correction, teacher contexts, images, `cards`, `job`,
`grad_accum` above 1, evaluations and `adapter_id` are refused.

**Sessions.** A record per model call makes an agent episode of many calls weigh by its calls: every aggregation
counts a record as one sequence, and each call re-sends the context the earlier calls built. With `pack_answers: true`
an episode can instead be sent as one session-merged record: the whole session, every sampled answer `"train": true`
with its `token_ids`, `prompt_token_ids` and `behavior_logprobs`. It trains as one sequence whose loss covers the
sampled tokens only, so the shared context is forwarded once; under `token-sum` its gradient is exactly that of its
per-call records, and under `seq-mean` every episode of a step weighs alike whatever its number of calls. The record is
refused with rule `session_not_append_only` (naming the answer) unless every later answer's `prompt_token_ids` are the
session so far (the earlier requests, the answers' sampled ids and the turns between): a session whose template
renders an earlier answer otherwise than it was sampled, or whose history was compacted, is sent as one record per
call instead.

**Records.** `POST /v1/jobs/{id}/records[?epoch=N]` (D-Bus `Input(job, "records", query, fd)`) takes a JSONL body
of training-record contract v2 rollout records; a request's records form complete groups (every record of a group key
is in the one request). They are checked as a dataset is, the base's tokenizer digest included, and each group's
advantages are computed when it arrives. The answer:

```
200 {"accepted": ["g1"], "duplicates": ["g0"], "zero_advantage": 0, "queued_groups": 3, "queued_tokens": 9120,
     "allowance": 56416, "epoch": 2, "version": 5}
```

A group key the run already took (queued, trained or dropped) is a `duplicate`: re-sending is idempotent. A group
whose rewards are all equal is accepted, counted in `zero_advantage`, and trains nothing. A full queue answers
`429` with `Retry-After` and `"detail": {"allowance", "queued_tokens", "offered_tokens", "epoch"}`: nothing of the
request is queued. It is never `429` while the queue holds less than `step_tokens`. A record the contract refuses is
`400` naming it; `?epoch=N` naming another epoch than the run's, or records after `finish`, is `409` with
`"detail": {"epoch"}`; a job that has ended is `410`, and an id the server does not know (it restarted) is `404`.
Records sent before the job is ready (it is loading the base, or a resumed run is restoring its state) wait for it;
a job that has not answered within two minutes is `503` with `Retry-After` (retry the same request).

**Finish.** `POST /v1/jobs/{id}/finish` (D-Bus `Input(job, "finish", "{}", empty fd)`) answers
`{"finishing": true, "queued_groups", "queued_tokens", "epoch"}`; the job trains what is queued, publishes the final
adapter to the bank and the artifact store, and ends with the result a dataset run reports. `DELETE` cancels as for
every job: the run writes its state and stops.

**Versions of their own.** `stream.retain_versions` N (0 to 16; absent serves none) also serves each published
version under an id of its own, `<publish_adapter>-v<version>`, with its version and lineage, so a client that
started an episode on a version stays on it after newer ones are published; the N newest stay served and each
`published` frame names its `version_id` and, its adapter kept in the artifact store too, its `artifact_digest` (a
later job can start from it). `POST /v1/jobs/{id}/hold` with `{"version": N, "held": true}` keeps version N served
past the retention while the client refers to it (an evaluation anchor), `"held": false` lets it go; holding a version
no longer served is `409`.

**Every weight, versions as models.** A stream with `publish_weights` (`<vendor>/<repo>:<owner>:<name>:<tag>`, the form of
`publish_adapter`, in place of it) trains every weight of `base` (`train_precision` as for `full_train`, e.g.
`weights=bf16,projected=RANK`; no `rank`, `alpha`, `adapter_id`, `base_format` or `return_adapter`, and no
`start_adapter`: a run that continues a checkpoint names it as its `base`, or a version served here with
`start_weights`, below). `kl_beta` must be 0: a run over the base's
own weights has no frozen reference. The server must serve a Qwen3 base that `publish_weights` names (`<vendor>/<repo>`
is its id). The weights the run starts from are served at once as version 1, and every `publish_every` steps the
weights it holds are served as the next version, a model of its own named `<publish_weights>-v<N>`, as an adapter's versions are (`<publish_adapter>-v<N>`), in the tier the run
trains them in. `/v1/models` lists it with its `adapter` record (`version`, `digest` of the weights, `lineage`), and
every reply it decodes carries the same record and `policy_version`. A request begun on a version finishes on it while
newer versions are published (its model is withdrawn only after its last accepted request), and a version has its own
KV pool and prefix cache, so no cached block is read by another version. `retain_versions` (1 to 16, default 2) is how
many versions are served: older ones are withdrawn, their requests finish, and their instance and files go with the
last. Each version costs the weights it holds, beside the base and the run's own copy. `POST /v1/jobs/{id}/hold` works as for an adapter: `{"version": N, "held": true}` keeps version N served past
`retain_versions` (held versions do not count toward it) until `"held": false` lets it go and it is withdrawn once
older than the retained ones; holding a version no longer served is `409`. The same weights offered again
(a resumed run starts by offering the weights it continues from) are the version already served, not a new one. The
job leaves its checkpoint (`checkpoint_digest`, `weights_sha256`) as `full_train` does.

`start_weights` (`{"version": "<version id>"}`) starts the run from the weights of a version this server serves,
held or retained, instead of from the base: the rollback to an anchor. The run's first version, under its own
`publish_weights` id, is those weights (the same-weights rule applies within one id, so a rollback under a new id
starts at version 1). The job is refused when the id is not a served version of whole weights, and an adapter stream
refuses the field (it takes `start_adapter`). The run reads the version's files for as long as it needs them, even if
the version is withdrawn meanwhile.

**A stored version on another server.** Any server that serves the same base with `--training` and reaches the
artifact store serves a stored version too, so evaluations need not share the learner's server: `serve_adapter`
(`POST /v1/run` or a job, model `brain/train`) with `{"adapter_digest": "<artifact_digest>", "id":
"<vendor>/<repo>:<owner>:<name>:<tag>", "version": N}` fetches the file, verifies it against the served bases and
serves it under `id` as policy version N (the file does not carry it), answering `{"id", "adapter_digest", "version"}`;
it stays served beside any others until `withdraw_adapter` with `{"id": ...}` takes it off (requests already accepted
finish). An `id` already served, an artifact the store does not hold, or an adapter whose base this server does not
serve is refused; the adapter bank's capacity bounds how many are served at once.

**Events.** Beside the `step` frames, whose `pg` object also carries `staleness_mean`, `staleness_max`,
`policy_tokens`, `learner_wait_seconds` (the time the learner waited for the step's records), `queue_groups`,
`queue_tokens`, `time_in_queue_seconds` (the step's groups' mean) and `dropped_stale`, the job reports:

```
{"type": "stream", "run": "my-run", "epoch": 2, "tokenizer_digest": "sha256:...", "publish_adapter": "...", "version": 5, "step_tokens": 16384, "queue_tokens": 65536, "max_staleness": 2}
{"type": "applied", "step": 7, "groups": ["g1", "g2"]}                 (+ "skipped": why, when a guard skipped the update)
{"type": "published", "version": 6, "digest": "sha256:...", "step": 7,
 "lineage": {"run": "my-run", "epoch": 2, "update": 7, "base_digest": "sha256:...", "adapter_digest": "sha256:..."}}
{"type": "dropped", "reason": "stale", "groups": ["g0"]}
{"type": "committed", "step": 8, "groups": ["g1", "g2", "g0"]}
```

`applied` follows the step whose optimiser update holds the groups' gradient; `committed` follows the write of a
training state that holds it (every `checkpoint_every` steps of a `resume_key` run, a cancel, and the job's
completion); a version is `published` once a request for `publish_adapter` is routed to it, and staleness is measured
against it. `version` counts the releases this server offered under the id; `lineage` names the weights for good: the
run (`resume_key`, or `job:<hex>` drawn for a run without one, as the `stream` frame says), the job of it (`epoch`), the
optimiser update (`update`, the step), the base and the file. The adapter's card records it, so every reply the
version decodes names it under `brain.adapter.lineage` (and `policy_trace.policy.adapter.lineage`), on this server or
any other that serves the file.

**Resuming.** Started again with the same `resume_key`, the run continues from its last saved state at the next
epoch (the `stream` frame and every answer carry it). The queue is not kept: the client re-sends every group it has
no `committed` receipt for, and the run answers the committed ones as duplicates. A client that names the epoch it
believes in (`?epoch=N`) learns at its next call that another job took the run over.

## Security

The surface is behind the server's key like every route and takes no parameter
that names a file: the work directory, the model store and the artifact store
are the operator's. The artifact store is the one place a client can put bytes
the server will read, and it reads a file only by a digest it has verified. Run
the store on a directory only the clients you trust can write to. See
[`docs/guides/serving/security.md`](../serving/security.md).
