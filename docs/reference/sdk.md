# The Rust SDK

The `brain` crate (package `brain`, not `brain-sdk` - see its own doc
comment for why) is a small, embeddable library over brain's model backends:
no CLI process, no capability-dispatch server, nothing to run alongside your
application. Add it to `Cargo.toml` and call it directly.

```toml
[dependencies]
brain = { version = "1", features = ["image"] }
```

## Text-to-image

```rust
let pipe = brain::ImagePipeline::from_pretrained("black-forest-labs/FLUX.2-klein-9B")?;
pipe.generate("a whale submarine")?.save("out.png")?;
```

`from_pretrained` resolves the model id the same way `brain flux2 text2image`
does - a local model directory or a `<vendor>/<repo>` hub reference, fetching
only what's missing - and returns a pipeline that's ready to call: no second
initialization step. The returned `Image` is one normalized type regardless
of which backend actually generated it, with an obvious `.save()` that picks
the file format from the extension (`.png`, `.jpg`/`.jpeg`, `.ppm`).

Common options layer on as a builder, without changing the simple call above:

```rust
let image = pipe
    .generate_with("a whale submarine", brain::ImageGenerationOptions::new().steps(30).seed(7))?;
```

A caller that needs progress reporting or the ability to cancel a
long-running generation from another thread uses the full-control entry
point both calls above delegate to:

```rust
let cancel = capability::CancelToken::default();
let image = pipe.generate_with_progress(
    "a whale submarine",
    brain::ImageGenerationOptions::new(),
    &cancel,
    &mut |step, total, message| println!("{step}/{total}: {message}"),
)?;
```

## Cancellation

Every long-running call has one form that takes the caller's
`brain::CancelToken` (`CancelToken::armed()`; a `default()` token never
fires), and its shorter forms call that one with an unarmed token:

| Pipeline | Cancellable form | Polled |
|---|---|---|
| `ImagePipeline` | `generate_with_progress(prompt, opts, &cancel, on_progress)` | per denoise step |
| `VideoPipeline` | `generate_with_progress(prompt, opts, &cancel, on_progress)` | per denoise step |
| `TextGenerationPipeline` | `generate_stream(prompt, opts, &cancel, on_piece)` | per prefill chunk and per token |
| `ChatPipeline` | `generate_stream(&request, &cancel, on_delta)` | per prefill chunk and per token |
| `VisionLanguagePipeline` | `ask_stream(images, prompt, opts, &cancel, on_piece)` | per token |
| `TtsPipeline` | `speak_with`, `clone_voice_with`, `design_with` (last argument `&cancel`) | per codec frame; CosyVoice per speech token and flow step |
| `ResidentTts` | `speak_stream(text, opts, &cancel, on_audio)` | per codec frame |
| `ChatFineTune`, `ChatFullFineTune`, preference fine-tunes | `run_with(&cancel, on_progress)` | per optimizer step |

A token that has fired before the call returns `Error::Cancelled` with
nothing run. One that fires mid-call is noticed at the next poll, never
inside a device call: a streaming text call that has already handed over
text returns that partial text with `finish_reason` `"cancelled"` (never
`"stop"`), and every other call, a text call cancelled before its first
token included, returns `Error::Cancelled`. Either way what the call held is
released and the pipeline stays usable. The served models follow the same
rule, and every action in a model's manifest says that it observes
cancellation (`"cancellable": true` in `brain caps --json`, D-Bus
`Manifests()` and `GET /v1/capabilities`).

## Embodied simulation

`brain::Creature` runs a connectome driving a physics body - a different
shape from `ImagePipeline` on purpose, since it has state that survives a
call and is stepped in a loop rather than generated once:

```rust
let mut fly = brain::Creature::fruit_fly()
    .connectome("resources/connectome")
    .body("flybody/floor.xml")
    .build()?;
fly.drive(1.5);
for _ in 0..500 {
    fly.step()?;
}
println!("{:?} after one second", fly.position());
```

`brain::View` opens a window onto a running `Creature` for interactive use;
see `samples/fly/interactive` in the repository for a complete, runnable
example with keyboard control.

## Time-series forecasting

```rust
let pipe = brain::ForecastPipeline::from_pretrained("NeoQuasar/Kronos-base")?;
let series: Vec<f32> = vec![100.0, 101.2, 99.8, 102.5];
let forecast = pipe.forecast(&series, 24)?;
println!("{} steps ahead, {} target(s)", forecast.horizon, forecast.targets.len());
```

Covers kronos and timesfm3 today; `pipe.capabilities()` reports what the
resolved model actually supports (context/horizon limits, native
representation, covariate handling), and `pipe.forecast_with(&panel, &spec)`
is the full-control entry point for a multi-item, multi-variate `Panel` or
for requesting samples/a distribution instead of quantiles.

## Text generation

```rust
let pipe = brain::TextGenerationPipeline::from_pretrained("/models/qwen3-4b-q8_0.gguf")?;
let out = pipe.generate("Explain DMA in one sentence.")?;
println!("{}", out.text);
```

Takes a local checkpoint path or a `<vendor>/<repo>` hub id through the same
call - a string naming a real file or directory on disk is always the local
path. Any Qwen3, Qwen2 or Llama checkpoint loads as downloaded: a Hugging Face
directory, a GGUF or a brain `.safetensors` file. A directory reads the
`tokenizer.json`, chat template and `generation_config.json` beside its
weights, and a `.gguf` carries its own tokenizer; a brain-format
`.safetensors` file needs one named explicitly:

```rust
let pipe = brain::TextGenerationPipeline::builder("/models/qwen3-4b.safetensors")
    .tokenizer("/models/qwen3-4b/tokenizer.json")
    .load()?;
```

Generation stops on the checkpoint's own end tokens, and chat requests render
through its own template. The linears load at the floating precision the
checkpoint stores them in (a bf16 Hugging Face release bf16, an fp32 file
fp32); a checkpoint of 6B parameters or more loads with int8 linears only
when the largest card cannot hold those weights plus 8 GiB - the rule
`brain serve` uses. `.precision("fp32")`, `"bf16"`, `"f16"` or `"int8"`
chooses explicitly, and `pipe.precision()` reports what was built.

`pipe.generate_with(prompt, brain::TextGenerationOptions::new().max_new_tokens(256).temperature(0.7))`
layers on the common knobs; the result's `prompt_tokens`/`completion_tokens`/
`finish_reason` mirror what the served `/v1/chat/completions` endpoint
reports, since both run through the same chat-templating and sampling code.
`pipe.generate_stream(prompt, opts, &cancel, &mut |piece| ..)` hands each
piece of the completion over as it is produced and stops when `cancel`
fires: see [Cancellation](#cancellation).

### Chat with tools

`brain::ChatPipeline` is the multi-turn half of the same surface: a
conversation, tool schemas and sampling knobs in; the visible answer, the
reasoning, typed tool calls, a finish reason and token counts out.

```rust
use brain::{ChatMessage, ChatPipeline, ChatRequest};

let chat = ChatPipeline::from_pretrained("unsloth/Qwen3-4B-GGUF")?;
let reply = chat.generate(&ChatRequest::new(vec![ChatMessage::user("Explain DMA in one sentence.")]))?;
println!("{}", reply.text);
```

Every loader knob - tokenizer, a LoRA adapter, context capacity, device - is
`TextGenerationPipeline::builder`'s; a chat pipeline is the model that
builder loaded.

A program that is not the brain CLI chooses how the hardware is driven
(`wgpu`, `vulkan`, `cuda` or `cpu`) with `brain::select_backend("cuda")`,
called before it builds a pipeline: it is the CLI's `--backend` flag for your own program, which should
take the value from its own flag. Without it brain uses the backend its hardware probe prefers,
which on a CUDA host is not CUDA. Ask `Gpu::kind()` what a run executed on;
the `adapter:` line names the card either way. Tools, streaming and
cancellation:

```rust
use brain::chat::{ChatDelta, ToolChoice, ToolSchema};
use brain::{CancelToken, ChatMessage, ChatPipeline, ChatRequest, TextGenerationPipeline};

let chat = ChatPipeline::from(
    TextGenerationPipeline::builder("/models/qwen3-4b.safetensors")
        .tokenizer("/models/qwen3-4b/tokenizer.json")
        .adapter("/adapters/support.safetensors")
        .capacity(16384)
        .load()?,
);
let request = ChatRequest::new(vec![ChatMessage::user("Weather in Paris?")])
    .tools(vec![ToolSchema::new("get_weather", "Current weather", serde_json::json!({"type": "object", "properties": {"city": {"type": "string"}}}))])
    .tool_choice(ToolChoice::Auto)
    .thinking(false)
    .max_tokens(512);
let cancel = CancelToken::armed();
let reply = chat.generate_stream(&request, &cancel, |delta| {
    if let ChatDelta::Text(text) = delta {
        print!("{text}");
    }
})?;
for call in &reply.tool_calls {
    println!("{} {} {}", call.id, call.name, call.arguments);
}
```

- A tool's result goes back as `ChatMessage::tool(call_id, content)`, after
  the assistant turn that made the call
  (`ChatMessage::assistant("").with_tool_calls(calls)`).
- `reply.finish_reason` is `Stop`, `StopSequence`, `Length`, `ToolCalls`,
  `ToolChoiceUnmet` (a `Required`/`Named` tool choice the model did not
  honour) or `Cancelled` (the token fired; the reply is partial).
- `reply.usage.prompt_tokens`/`completion_tokens` are `Option<u32>`: a count
  that was not measured is `None`, never `0`.
- `max_tokens` is an upper bound, and so is the context: a budget bigger than
  what the prompt leaves generates until the context is full and reports
  `Length`. A prompt that fills the context alone is an error.
- Cancellation is noticed between prefill chunks (512 prompt tokens by
  default, `ChatPipeline::prefill_chunk`) and after every token.
- `chat.identity()` names what was loaded by content: the base weights file
  and, when one is attached, the adapter - each with its card id and a
  `sha256:` digest of the file.
- The builder's `.adapter(path)` folds the adapter into an fp32 base at
  load, which is exact and leaves decode as fast as the base. On an int8
  base, where a fold would round the adapter away, the adapter runs beside
  the base instead. `chat.attach_adapter(path)` switches to another adapter
  from the next turn on, beside the base, and `chat.detach_adapter()`
  returns to exactly the base. Neither reloads the model; taking out a
  folded adapter re-reads only the linears it changed. A file that is not a
  LoRA adapter for this base is refused, and the pipeline keeps what it had.
  `TextGenerationPipeline` has the same two methods.
- `request.render_prompt()` and `request.parse_reply(raw)` need no model:
  the prompt the request renders to, and a recorded completion parsed the way
  a generation's own is.
- `brain::ChatTokenizer` turns that prompt into token ids and ids back into
  text, for a loop that trains or scores on ids and must feed the model the
  tokens serving would: `ChatTokenizer::from_model_dir(dir)?.prompt_ids(&request)?`
  is the rendered prompt tokenized by the checkpoint's own tokenizer, and
  `.decode(&ids)` reads a generation back. There is no second template to drift
  from the first.

A pipeline runs one generation at a time (it is `Send`, not `Sync`): give it
its own thread, or share it behind a `Mutex`.

### Fine-tuning a chat model

`brain::ChatFineTune` (the `study` feature) trains a LoRA adapter on a chat
dataset - `generic-messages-v2` JSONL, one conversation per line, `train`
per message marking what is supervised - and exports the adapter plus a
training record; a dataset may instead be raw-text `{"text": ...}` records, each a document followed by the
separator token with every position supervised and no chat template read (one kind of record to a dataset, a document
within the row). `brain::score_chat` is the held-out measurement: mean
per-token cross-entropy over the supervised positions of held-out records,
for the base alone or with an adapter folded in exactly as serving folds it.
`brain::score_tokens` is the per-token form: the log-probability of each
target token under the base, optionally with an adapter applied, with every
logit first multiplied by a scale (`1/T` scores under the distribution a
sampler at temperature `T` drew from; `1.0` is the plain model). With no
adapter it is the frozen reference of a preference or policy-gradient
objective (the same base, adapter disabled); `brain::IGNORE_TARGET` masks a
position, which scores `0.0`.

```rust
let logprobs = brain::score_tokens(base, Some(adapter.as_path()), &tokens, &targets, 1.0 / 0.7, &device)?;
```

`brain::score_tokens_qwen35` is the same per-position readout for the
Qwen3.8-27B (`qwen35`) trainer, from ITS own forward and with the token ids as
well as the log-probability: one `brain::TokenScore` (`position`, `logprob`,
`argmax`) per supervised position of each record. It takes a JSONL file of
records, either chat records (rendered through the base's own tokenizer and
chat template, as `ChatFineTune` renders them) or `{"ids", "mask"}` token
records scored exactly as written - the form to use when the training run
rendered a record differently from its JSON. With no adapter the base is
scored as it is; with one, its rank and scale are read from the adapter's own
card, and `tuning` supplies the adapter method and whether the scale is
rsLoRA's. It is the in-process half of a train-serve agreement measurement: the
served half is `qwen35_gguf_score <Q8_0.gguf> <records.jsonl>` in
`crates/qwen35`, which emits the same positions, log-probabilities and argmax
ids from the served engine (optionally with an adapter in its bank) as one
JSONL object per record.

`brain::emit_held_out_records` produces the records both sides score: the
held-out split of a chat dataset (whole `metadata.group`s, the run's own 10%
rule, deterministic in file order), written as the ids and mask the trainer
encodes - one `{"ids":[...],"mask":[...]}` line per record - with a manifest
beside it naming the dataset's digest, the rule and the counts. The split is
the one a fine-tune reports its held-out score on, so the emitted positions
match that score's own count; the served and in-process sides of a
train-serve comparison then score exactly the same tokens.
`crates/sdk/examples/emit_held_out_records.rs` is the command-line form.

On `qwen35` a message's `content` may also be a list of parts, `{"type": "text"}` and `{"type": "image_url",
"image_url": {"url": "data:image/png;base64,..."}}`, when the base carries a vision tower: the images are read as
serving reads them, with a frozen tower, and a record the base cannot read is refused by line instead of trained as
text ([Qwen3.8-27B: fine-tuning on conversations with images](models/qwen35.md#fine-tuning-on-conversations-with-images)).
`validate_chat_dataset_for` checks such a file against the base, and `ChatDatasetSummary` counts its images.

`train` may mark any message, not only an assistant answer. A record whose supervised messages are tool results (or
user turns) trains a model to predict them: the conversation through the last supervised message is rendered once
through the base's template, and exactly each supervised message's content, where the template places it, is the
target; its framing (the role header, a `<tool_response>` wrapper), everything before it and the earlier assistant
turns (rendered as middle turns) are context, and nothing after the last supervised content is kept. Such a record may
not also supervise an assistant answer (split it in two) and may not be a rollout; a template that does not place a
supervised content unchanged and exactly once is refused, naming the message. A message may also carry
`"loss_weight"` (only with `"train": true`, a finite number above 0, default 1.0): its supervised tokens weigh that
much in the loss, which is `sum(w * CE)` over the supervised tokens divided by their count, the plain loss's
denominator, so `0.3` gives the message 0.3 of the gradient it would otherwise get, beside answers at 1.0 in the same
dataset. The monitoring loss that early stopping reads is weighted the same way; the held-out scores stay the plain
cross-entropy. A dataset without weights (or with weights of 1.0 only) trains exactly as before, and one with weights
on an architecture without token objectives is refused before the first step with `Error::Unsupported`'s
capability. A weight on an unsupervised message, out of range, or on a rollout record is refused by rule
`loss_weight`, naming the field.

A supervised message may also weigh stretches of its own content: `"loss_spans": [{"start", "end", "weight"}]`,
offsets counting the characters (Unicode scalar values, a Python `str` index) of its string `content`, sorted,
non-empty and disjoint. A span of weight 0 is context: its tokens stay in the sequence for the model to read and leave
the loss and its denominator, as a truncated or compacted part of a trajectory should. Any other weight (a finite
number above 0) scales its tokens as `loss_weight` scales a message's; the rest of the message, and the template's
framing of it, keeps the message's weight. Every encoding (the whole conversation, each answer as asked, packed
answers, observations in place, the no-think rendering) finds the content where the template renders it and encodes
the stretches between span boundaries separately, so no token straddles a boundary: put boundaries where the text
breaks anyway (a word, a line) to train on the tokens inference sees. Refused by rule `loss_weight`, naming
`messages[i].loss_spans` or the span: spans on an unsupervised message, an empty list, offsets past the content, a
weight below 0, spans out of order or overlapping, a content given as a list of parts, a rollout record, a template
that does not render the content verbatim, and a family whose own chat encoding replaces the template.

A supervised assistant answer may also rehearse what the champion (the released model a run must not regress from)
already does: `"champion_logprobs": [<number>, ...]` gives the champion's log-probability of each token the answer
trains, as the template renders it after its prompt (its end-of-turn marker and what the template writes after it
included; the `score` action of the champion gives them, and the served training API's `render` shows the tokens).
Those tokens train by the KL-to-champion term `beta * (e^u - u - 1)`, `u` the policy's log-probability less the
champion's, instead of cross-entropy: zero where the two agree, and in expectation over the champion's tokens
`beta * KL(champion || policy)`. `beta` is the run's `champion_beta` (`ChatFineTune::champion_beta`,
`ChatFullFineTune::champion_beta`, `brain finetune --champion-beta`; default 1), and the same term trains the rehearsal
answers of a policy-gradient run's imitation records. Each step reports `champion_kl`. A record with such an answer
is trained answer by answer as asked (or packed). Refused by rule `champion_logprobs`, naming the field: on a message
that is not a supervised assistant answer, on a rollout record, beside `loss_weight` or `loss_spans`, a value above 0,
or not one value per token the answer trains.

One record may hold a whole trajectory whose context an agent runtime compacted: the summary it put in place of the
conversation so far is an unsupervised message marked `"compaction": true`. Each answer is trained in the context its
model was given: an answer before the compaction after the whole history, an answer after it after the leading system
messages, the summary and what followed it, never the conversation the summary replaced
(`ChatSample::compacted_views`; a context that supervises nothing is dropped). A rollout's per-answer data stays with
its answer and every context is the same rollout. Refused by rule `compaction`, naming the field: the mark on a
supervised message or a tool result, with nothing before it but system messages, a tool result after it answering a
call the summary replaced, or a record with a `teacher_context` or images.

The three fine-tuners (`ChatFineTune`, `ChatFullFineTune`,
`PreferenceFineTune`) take `.arch("qwen3")` or `.arch("qwen35")`, the
architecture's `brain_arch` id. `ChatFineTune` on `qwen35`, the Qwen3.8-27B
architecture: `.base_format("nf4")` (QLoRA), `"bf16"` or `"fp8"` (also on `PreferenceFineTune`) hold the frozen base
on one card (`.nf4_base(true)` and `.bf16_base(true)` are the earlier spelling), and the adapter it writes is served by `brain serve` beside the
base. Held-out scoring (`held_out`, `held_out_text`), `keep_evaluations`, the
monitor curve, replay, `continue_from`, cancel and exact resume work as on
`qwen3`; `qwen3` also holds an int8 base, and `.base_format` refuses a format the
architecture does not hold, naming the formats it does. `ChatFullFineTune` and
`PreferenceFineTune` run on any architecture that implements
`model::finetune::ChatTrainer` (`qwen3` and `qwen35`): a `qwen35` full
fine-tune writes its brain-format weights as the checkpoint's
`model.safetensors` and a `qwen35` DPO run does not score preference pairs yet
(`train_score` is `None`). The `chat_finetune`
example runs it from the command line. An architecture that lacks what the run needs (a chat fine-tuner, or the
token objectives DPO and GRPO are built on) is refused before any file is
read, with `brain::Error::Unsupported` naming the architecture and the
missing capability.

```rust
let outcome = brain::ChatFineTune::from_pretrained("/models/qwen3-0.6b/model.brain.safetensors")
    .dataset("train.jsonl")
    .held_out("held_out.jsonl")
    .replay("earlier.jsonl")
    .out_dir("runs/support-1")
    .rank(8)
    .steps(200)
    .run()?;
println!("{:?} -> {:?}", outcome.base_score, outcome.tuned_score);
let chat = brain::ChatPipeline::from(
    brain::TextGenerationPipeline::builder("/models/qwen3-0.6b/model.brain.safetensors")
        .tokenizer("/models/qwen3-0.6b/tokenizer.json")
        .adapter(outcome.adapter.as_ref().unwrap().to_str().unwrap())
        .load()?,
);
```

- The tokenizer (`tokenizer.json`) and chat template are read from the base
  checkpoint's directory, and every dataset is checked against them
  (`validate_chat_dataset_for`) before a device is claimed.
- A conversation whose supervised turns call tools (assistant turn with
  `tool_calls`, the tool results between them, a final answer) trains as is,
  in thinking and no-think mode alike: each supervised turn becomes one
  example, its prompt being what the template renders for the conversation
  before it (with the generation prompt) and its completion the turn as the
  template then writes it, which is what serving produces and parses. Qwen3's
  template renders an empty reasoning block on the last assistant turn only,
  so one rendering of the whole conversation cannot be masked by message; that
  is why the examples are cut per turn. A record of plain answers is encoded
  exactly as before.
- `.replay(path)` mixes every record of another dataset into training; call
  it once per file. The mix is exactly the union of the files.
- `.continue_from(adapter)` trains an existing adapter further at its own
  rank and alpha; its digest is recorded as the new adapter's parent
  (`trained_from` on the outcome and on the adapter card's training
  provenance).
- `.rank`, `.alpha`, `.steps`, `.lr`, `.seed`, `.max_block` (the longest
  training row; a longer record is refused, not truncated) and `.device`
  are the knobs.
- `.grad_accum(n)` is the records one optimiser step averages. `.micro_batch_rows(r)` is how many of them a
  micro-batch holds (`r` divides `n`): the records are trained `r` at a time, one per row of the trainer's batch, so
  the model's matrix products see their tokens together instead of one record's, and each record trains exactly as
  alone (a row attends only to itself; rows shorter than the longest of their micro-batch are masked, and the step's
  loss, gradient and statistics are normalised over the same records, up to the order fp32 sums are taken in).
  Unset, a run on a card holds the most records that fit it within a token budget and still cut the step into
  whole micro-batches, and a run on no card trains one record at a time. The padding a micro-batch pays for is
  `step_work.padded_tokens`; `.footprint(block, card)` counts the rows' activations. `step_work.eliminated` is the
  work a model's passes left out because it could not change the result (`head_rows`, `forward_flops`,
  `backward_flops`: the LM-head chunks whose rows are all unsupervised, on a model with head skipping enabled,
  `Model::enable_head_skipping`), priced from the GEMMs not dispatched; zero otherwise.
- `.monitor(path)` is a set of records scored during training, every
  `.eval_every(n)` steps (one deterministic pass over every record each
  time), never trained on; without one the held-out set is monitored. The
  evaluations are the run's curve (`outcome.curve`: step, the mean training
  loss since the previous evaluation, the monitoring loss). With
  `.patience(k)` the run stops once the monitoring loss has not improved for
  `k` evaluations, and with either `.patience(k)` or `.keep_best(true)` the
  adapter exported is the evaluation's with the lowest monitoring loss, not
  the last step's; `outcome.selected_step` and `outcome.selection` say which
  and why, as do the training record and the adapter card's hyperparameters.
- `outcome.parallel` (a `brain::ParallelReport`, also under `parallel` in
  `outcome.report()`) records how the run was spread, as it ran: the group's
  `world_size`, the `ranks` this process ran, the `devices` each one trained
  on, the `collective` that summed the gradients (`nccl` or `host`), the host
  `transport` (`in_process` or `tcp`), NCCL's `network` (`null` for now: NCCL
  does not report it) and the `sharding`. `ChatFullFineTuneOutcome` carries the
  same, and its `report()` is what the served job returns for a full fine-tune.
  A selection made on the held-out set biases the held-out score it is then
  measured by, so a caller that decides anything on that score gives the run
  a monitoring set of its own.
- A held-out set may repeat training records (to measure fit): it is scored
  as given, and `outcome.held_out_repeats` (`held_out_text_repeats` for
  `.held_out_text`, and the same keys in the training record) counts its
  examples whose tokens and supervision are those of a training row, `None`
  without the set.
- `run_with(&cancel, |progress| ..)` reports every optimizer step and stops
  at the next step boundary once the `CancelToken` fires. A cancelled run
  exports nothing and leaves its training state in the out directory
  (`outcome.resume_state`); running the same fine-tune again continues it
  and ends at the same adapter, bit for bit, an uninterrupted run produces -
  its monitoring curve and best adapter so far included. `.checkpoint_every(n)`
  also saves that state every `n` steps, and `.resume_state(path)` keeps it
  at `path` instead of the out directory (`PreferenceFineTune` takes both
  too). A state from a run with different data, options or starting point
  is refused.
- The outcome's losses and scores are `Option`s: a value that was not
  measured (no held-out set, a cancelled run) is `None`.
- The adapter card records the digest of the base it was trained against
  (`base_digest` in its training provenance), so `brain serve --adapter`
  refuses to fold it into any other base. `outcome.base_digest` is that
  same digest, so a caller binding the adapter to its base need not hash the
  base again; `outcome.adapter_digest` is the digest `brain serve` prints
  for the adapter it serves.
- `samples/study/chat` is the worked example: train, score, resume a
  cancelled run, chat with the adapter.

### Consolidating into the weights: full fine-tuning and merging

`brain::ChatFullFineTune` (the `study` feature) trains every weight of a
Qwen3 chat model on the same datasets, replay files and shares
`ChatFineTune` takes, and `brain::merge_adapter` folds a LoRA adapter into
the weights it targets (`W + alpha/r * B A`); `brain::merge_adapter_from`
does the same with a model reference resolved in a given models directory.
Each writes a checkpoint
directory - one fp32 `model.safetensors`, `config.json` and the base's
tokenizer files - that is a base like any other: an adapter can be trained
on it, `brain serve` serves it, and it can be fine-tuned again.

```rust
let outcome = brain::ChatFullFineTune::from_pretrained("/models/qwen3-0.6b/model.brain.safetensors")
    .dataset("train.jsonl")
    .out_dir("runs/consolidate-1")
    .steps(200)
    .lr(1e-5)
    .run()?;
let next_base = outcome.checkpoint.unwrap(); // a base for the next fine-tune
let merged = brain::merge_adapter("/models/qwen3-0.6b", adapter, std::path::Path::new("runs/merged"), &mut || true)?;
```

- Every weight trains in fp32; the AdamW moments and the master weights
  live in system RAM, the weights and gradients on the card. A model needs
  twice its fp32 size on the card for the pair (about 4.4 GiB for 0.6B, 61
  GiB for 8B, which fits no two 24 GiB cards): merging, which runs on the
  host, is the way to fold an adapter in at any size.
- The default learning rate is 1e-5, two orders below a LoRA's.
- A cancelled run (`run_with`) writes no checkpoint and cannot be resumed:
  the optimizer state is three times the model.
- `projected_gradients(rank)` forms the seven linears' weight gradients of a
  Qwen3 layer in a basis of `rank` input directions: each holds a
  `[rows, rank]` gradient instead of `[rows, width]` and AdamW runs in the
  basis, so the dense gradients and most of the moments are never held. The
  bases are fitted to the model's own activations at the first step (the
  query, key and value projections share one, the gate and up projections
  another) and refit every `projection_refresh(steps)` optimizer steps
  (default 16), carrying each weight's first moment into the new basis; the
  embedding table and the norms stay dense, and the rank is capped at the
  width each linear contracts over. The bases sit beside resident weights, so
  `train_precision` must name them, and a batch must hold at least
  `2 * (rank + 4)` activation rows. The same request is
  `projected=RANK,refresh=STEPS` in the text form of `train_precision`
  (`brain finetune --train-precision`, the served job's `train_precision`).
  An architecture whose trainer forms dense gradients refuses it by name;
  `weights_sha256` of a resumed run equals the uninterrupted run's, and the
  run's report names the representation:
  `"gradient": {"representation": "projected", "rank": 64, "refresh_every": 16}`
  (`{"representation": "dense"}` otherwise).

```rust
let outcome = brain::ChatFullFineTune::from_pretrained("/models/qwen3-0.6b")
    .dataset("train.jsonl")
    .out_dir("runs/projected")
    .train_precision(brain::TrainPrecision::parse("weights=bf16").expect("a valid precision"))
    .projected_gradients(64)
    .projection_refresh(32)
    .run()?;
```

### Pretraining objectives and document utility

`brain::Pretrain` (the `study` feature) takes auxiliary objective terms beside the next-token loss:
`.objectives(brain::ObjectiveSpec::parse(json)?)` with the JSON array the served `pretrain` action's `objectives`
takes (z-loss, label smoothing, multi-token prediction, an intermediate-layer head, full or top-K distillation and
hidden-state alignment, each with a weight and an interval of updates; see
[served training](../guides/training/served-training.md)), and `.teacher(base)` for the distillation and alignment
terms. A term the architecture's trainer cannot run is refused by name before training (today qwen3 runs them all).
The step loss stays the next-token loss; `FineTuneProgress::terms` and `PretrainOutcome::terms` carry each term's
`TermReport` (`name`, `weight`, unweighted `loss`, `contribution`, valid `tokens`, `active`, `from`, `until`).

`brain::DocumentUtility` measures, for every document of a JSONL corpus, its loss under a checkpoint and the
estimated inner product of its gradient with the gradient of a target corpus, through a random sketch of
`sketch_dim` rows (no model-sized gradient is kept per document; each estimate's standard deviation is at most
`relative_error_bound * |g_d| |g_T|`, `sqrt(2 / sketch_dim)`). The report carries the per-document `DocumentScore`s,
the target loss and the measurement's cost (forwards, backwards, projected values, seconds). Any architecture with a
full-parameter trainer and per-token log-probabilities runs it; no weight changes. The served `document_utility` action
calls it. `Pretrain::utility_probe(candidates, target, every, sketch_dim)` takes the same measurement while the run
trains: before the first step, every `every` steps and on the final weights when the cadence lands on the end, each in
`PretrainOutcome::utility` as `(steps completed, DocumentUtilityReport)`; it changes nothing the run trains.

A run under emulated low-precision GEMMs (`train_precision` `gemm=`, qwen3) reports each linear's numerics in
`ChatFullFineTuneOutcome::emulated_gemm` (and the report's `emulated_gemm` lines), every low-precision line saying
"emulated"; `PretrainOutcome::emulated_gemm` carries the same for a pretraining run's `train_precision`.

```rust,ignore
let report = brain::DocumentUtility::from_pretrained("local/my-base")
    .corpus("candidates.jsonl")
    .target("target.jsonl")
    .rows(4).block(256).sketch_dim(1024).seed(7)
    .run()?;
for d in &report.documents {
    println!("document {}: {:.3} nats/token, utility {:.4}", d.document, d.nll / f64::from(d.tokens), d.utility);
}
```

### Research options of a pretraining run

The research components a model's build takes are options of an ordinary `brain::Pretrain` run, each stated in
`PretrainOutcome::resolved` (and `Pretrain::check`): `head_skipping` (`.head_skipping(true)`: the LM head skips the
chunks that hold no supervised token, qwen3 and Qwen3.5; `ChatFullFineTune::head_skipping` takes it too), `loop_passes` (`.loop_passes(k)`: a looped model trains its first `k`
loops only, Ouro), `mup` (`.mup(true)`: a muP-initialized base trains with the learning-rate scales its `init.json`
recorded, as optimizer role groups) and `build`, what the base's configuration builds into the model (Ouro's
`loop_arrangement` and `loop_memory`, qwen3's `hires_outer_width` and `attention_scale`). Those last come from the
from-scratch configuration (`ModelInit::config`, `ModelInit::init`): `"loop_memory": "same_layer"` gives Ouro's
passes cross-loop KV memory, `"hires_outer_width": N` gives qwen3 HiRes residual streams (written as a brain
checkpoint, which no `transformers` class reads) and `InitSpec::mup` muP's initialization and attention scale. An
architecture that cannot run an option is refused by name before anything is read; `head_skipping`, `loop_passes`
and `mup` are part of the run's resume identity, the build options through the base's digest.

`Pretrain::initial_moments(path)` starts a fresh run's AdamW moments from a `brain-moments/1` file (what
`OptimizerMigration::migrate_file` writes for a grown model from its parent's state) or a run's saved training state
instead of zeros, wherever the run's optimizer holds them (the device, or host memory for the default full-parameter
build); every optimised parameter must be there at its size, a resumed run ignores it, and a selected optimizer or
`mup` is refused by name. A training state carries moments only for a run that kept them on the device (one that kept
them in host memory holds none, and is refused naming the first parameter it lacks). `resolved.initial_moments`
states the file.

`Pretrain::pipetempo(stage_lr, clip)` trains with the experimental PipeTempo arm (arXiv:2612.17260) over two or more
`stages` whose tensors no two stages share: every step is a segment of stage-local updates with weight stashing,
reported as the arm's (`FineTuneProgress::tempo`, `PretrainOutcome::tempo`, `resolved.pipetempo`), never as a
synchronous schedule; a run stopped at a segment boundary resumes exactly from its state.

A resumable data-parallel run restarts at another world size through `DataParallel::reshard_from(previous_state,
previous_world, previous_plan)` on every rank of the new group (its own resume state path): the ranks read the
previous run's newest committed generation as one logical state and continue it, no step applied again.

```rust,ignore
let ranks = brain::DataParallel::in_process(3)?
    .into_iter()
    .map(|rank| rank.reshard_from("runs/two-ranks.state", 2, None))
    .collect::<brain::Result<Vec<_>>>()?;
```

`Pretrain::expert_parallel(degree)` splits a mixture-of-experts model's routed experts over `degree` ranks of the
run's data-parallel group (qwen35moe): rank `i` computes expert shard `i` of every layer for every rank's tokens,
exchanged in an all-to-all each forward and backward, while the dense tensors stay replicated and reduce over the
group as before. The step equals the replicated group's within the reduction band (the expert GEMMs sum in another
order). The degree must divide the group's size: its consecutive ranks form an expert group (world 4 split 2 ways is
two expert groups, ranks 0-1 and 2-3), every expert group exchanges its rows in the same all-to-all of the group, and
each expert's gradient reduces with the dense tensors over every rank. The experts must split evenly over the degree
and the state be replicated; it is
stated in `resolved.expert_parallel` and, above one, part of the resume identity. An architecture without routed
experts, a run that is no rank, a sharded state and a utility probe or probe passes are refused by name.

### Exporting a checkpoint as a quantized GGUF

`brain::GgufExport` (the `study` feature) writes a checkpoint (a directory of
safetensors, a safetensors file or a GGUF) as a quantized GGUF: the
conversion `brain quantize` and the served `export` job run. Every rank-2
tensor whose rows are whole blocks of the tier (`brain::QuantTier`, `Q8_0` by
default) is quantized and every other one written as F32; `keep` names
patterns never quantized and `min_elems` keeps small tensors. The output's
`general.architecture` is the one named, else the source's own, else the
architecture the checkpoint's `config.json` names in its GGUF spelling.

```rust
let exported = brain::GgufExport::from_checkpoint("runs/merged")
    .tier(brain::QuantTier::Q4K)
    .keep(&["embed_tokens"])
    .write(std::path::Path::new("merged-Q4_K.gguf"), &mut |_| true)?;
println!("{} tensors, {} quantized", exported.report.rows.len(), exported.report.quantized());
```

The conversion streams one tensor at a time; the callback hears each tensor
as it is written and stops the export (no file is left) by answering `false`.
`plan()` answers what would be written without writing.

### Preference (DPO) fine-tuning a chat model

`brain::PreferenceFineTune` (also `study`) is the DPO counterpart of
`ChatFineTune`: given pairs of a preferred and a dispreferred answer to the
same prompt, it trains a LoRA adapter so the model prefers the `chosen`
answer over the `rejected` one relative to a frozen reference.

```rust
let outcome = brain::PreferenceFineTune::from_pretrained("/models/qwen3-0.6b/model.brain.safetensors")
    .dataset("pairs.jsonl")
    .held_out("held_out_pairs.jsonl")
    .out_dir("runs/prefs-1")
    .beta(0.1)
    .steps(200)
    .run()?;
println!("{:?}", outcome.held_out_score);
```

The dataset is **`generic-preference-v1`** JSONL, one pair per line:

```json
{"prompt": [{"role": "system", "content": "Answer briefly."},
            {"role": "user", "content": "What is the capital of France?"}],
 "chosen": {"role": "assistant", "content": "Paris."},
 "rejected": {"role": "assistant", "content": "I am not sure."},
 "tools": [],
 "metadata": {"source": "review-queue"}}
```

- `prompt` (required, non-empty) is a conversation in the
  `generic-messages-v2` message shape - `role`, `content`, optional
  `tool_calls`, `tool_call_id` and, on an assistant turn, `reasoning_content` (rendered as the turn's think block) - **without `train`**: supervision follows
  from position, so the prompt is never supervised and a candidate's
  assistant turns always are. It must not end in an assistant turn.
- `chosen` and `rejected` (required) are each one assistant message of the
  same shape, or a continuation: a non-empty array of such messages that
  starts and ends with an assistant turn (a tool call, its `tool` result, the
  answer that reads it). A continuation's assistant turns are supervised and
  its other turns are context. Assistant turns may carry `tool_calls` exactly
  as `generic-messages-v2` writes them (`function.arguments` a JSON-encoded
  string).

```json
{"prompt": [{"role": "user", "content": "Weather in Paris?"}],
 "chosen": [{"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
             "function": {"name": "weather", "arguments": "{\"city\": \"Paris\"}"}}]},
            {"role": "tool", "content": "18C, sunny", "tool_call_id": "c1"},
            {"role": "assistant", "content": "18C and sunny."}],
 "rejected": {"role": "assistant", "content": "I cannot check the weather."}}
```
- `tools` (optional) is the tool schema array the chat template's preamble
  renders; `metadata` (optional) is an object carried for the producer and
  never read.
- Refused, by line and field: an unknown or mistyped field, a candidate that
  is not an assistant turn, an empty continuation or one that starts or ends
  with another turn, `chosen` identical to `rejected` (the same turns in
  order), a tool call id
  used twice in the conversation (a candidate must not reuse the prompt's id),
  a tool result answering no earlier unanswered call, and arguments that are
  not valid JSON.
  `brain::validate_preference_dataset_for(path, model_dir, max_block)` also
  renders both candidates through the base's own tokenizer and chat template
  and refuses a pair that does not render, whose candidates render to the
  same tokens, or that is longer than `max_block`; the fine-tune runs the
  same check before a device is claimed. `validate_preference_dataset(path)`
  is the parse-only check.

The objective is standard DPO: per pair, `-log sigmoid(beta * ((log
pi(chosen) - log ref(chosen)) - (log pi(rejected) - log ref(rejected))))`,
each log-probability summed over that candidate's assistant-turn tokens
only (every assistant turn of a continuation). The reference is the model the run starts from - the base, or the base
plus the `.continue_from(adapter)` adapter - frozen: its log-probabilities are
computed once per pair before the first step and cached, so no second model
copy is held while training, and the first step's margin is exactly zero
(the initial loss is `ln 2`). `beta` defaults to `brain::DEFAULT_DPO_BETA`
(0.1). Each optimizer step trains one pair, both candidates in one forward.

`.loss(brain::PairLoss)` chooses the pair loss (default `Dpo`), each with `d = log pi - log ref` and `l` a candidate's
summed log-probability, `|y|` its token count:

| loss | per pair | reference |
|---|---|---|
| `Dpo` | `-log sigmoid(beta * (dc - dr))` | scored |
| `Ipo` | `(dc / \|c\| - dr / \|r\| - 1 / (2 beta))^2` | scored |
| `SimPo { gamma }` | `-log sigmoid(beta * (lc / \|c\| - lr / \|r\|) - gamma)` | none |
| `Orpo` | `-lc / \|c\| - beta * log sigmoid(o(c) - o(r))`, `o(y) = m - log(1 - e^m)`, `m = l / \|y\|` | none |

A reference-free loss scores no reference before training (the outcome's scores still measure against the starting
policy), and refuses `beta_ablation`, a control of the DPO loss alone. `outcome.loss` and the record's `loss` name it.

- `.continue_from`, `.rank`, `.alpha`, `.steps`, `.lr`, `.seed`,
  `.max_block`, `.checkpoint_every`, `.cycle`, `.device` and
  `run_with(&cancel, |progress| ..)` behave as they do on `ChatFineTune`,
  including exact resume: a cancelled run leaves its state, and running the
  same fine-tune again ends at the same adapter, byte for byte. A state from
  a different `beta` is refused like any other different run.
- The adapter card's training provenance has regime `"dpo"`, the base's
  digest, and in its hyperparameters `beta` and the reference
  (`reference.base_digest`, `reference.adapter_digest` - the continued
  adapter, or null). `training.json` beside it records the same, plus the
  scores. `outcome.base_digest` is the base's digest, as on
  `ChatFineTuneOutcome`.
- `brain::score_preference(base, adapter, pairs)` scores base plus `adapter`
  against the base alone: `mean_margin` is the mean of `(log pi(chosen) -
  log ref(chosen)) - (log pi(rejected) - log ref(rejected))` in nats (without
  `beta`), and `accuracy` the fraction of pairs where it is positive. The
  outcome's `train_score` and `held_out_score` are the same measurement
  against the run's own reference. Unmeasured values are `None`.
  `outcome.held_out_repeats` (and `held_out_repeats` in the record) counts
  the held-out pairs that are also training pairs, both answers alike.

### Feedback (KTO) fine-tuning a chat model

`brain::FeedbackFineTune` (also `study`) trains a LoRA adapter on completions judged one at a time, desirable or not,
with no second completion to compare each with (KTO).

```rust
let outcome = brain::FeedbackFineTune::from_pretrained("Qwen/Qwen3-4B")
    .dataset("feedback.jsonl")
    .out_dir("runs/feedback-1")
    .beta(0.1)
    .grad_accum(8)
    .steps(200)
    .run()?;
println!("{:?} {:?}", outcome.desirable_logratio, outcome.undesirable_logratio);
```

The dataset is **`generic-feedback-v1`** JSONL, one judged completion per line:

```json
{"prompt": [{"role": "user", "content": "What is the capital of France?"}],
 "completion": {"role": "assistant", "content": "Paris."},
 "desirable": true,
 "tools": [],
 "metadata": {"source": "thumbs"}}
```

`prompt`, `tools` and `metadata` are as in `generic-preference-v1`; `completion` is a candidate as there (one assistant
message, or a continuation whose assistant turns are supervised and whose other turns are context) and `desirable` a
boolean. Refused by line and field: an unknown or mistyped field, a missing or non-boolean `desirable`, an empty prompt
or one that ends in an assistant turn, a completion that is not an assistant turn or a continuation of one, and a
dataset of fewer than two examples. A mismatched pair (below) is an example's prompt followed by the next example's
whole completion.

The objective: with `r = log pi(completion | prompt) - log ref(completion | prompt)` (summed over the completion's
tokens, the reference the model the run starts from, frozen and scored once, when a step first draws the example) and `z` the step's estimate of
`KL(pi || ref)` (the mean log-ratio over the step's examples of each one's prompt followed by the next example's
completion, at least 0, held fixed), a desirable example costs `desirable_weight * (1 - sigmoid(beta * (r - z)))` and an
undesirable one `undesirable_weight * (1 - sigmoid(beta * (z - r)))`. Defaults: `beta` 0.1, both weights 1
(`brain::DEFAULT_KTO_*`). The reference point is estimated over the `grad_accum` examples of a step, so a step should
hold several. The first loss is half the weight of each example (`1 - sigmoid(0)`). `desirable_logratio` and
`undesirable_logratio` are the mean `r` of each kind over the examples the run drew, after the run; KTO pushes the first above the reference point and
the second below it. Resume, provenance (regime `"feedback"`), `continue_from`, `base_format` and `placed` are as for
`PreferenceFineTune`. `dataset_report::check_dataset` takes `DatasetKind::Feedback`, and `DatasetKind::Text` for raw-text records.

### Distilling a policy into an adapter

`brain::DistillFineTune` (also `study`) trains a LoRA adapter toward a teacher's top-K next-token distributions at the
supervised positions of `generic-messages-v2` records (`rl::objective::distill::DistillTopK`, forward KL to the
renormalised top-K). The teacher is a policy of the same base: `DistillTeacher::Base`, `Start` (the base with the
`.continue_from` adapter) or `Adapter(path)`; it scores every record once before the first step, at fp32.

```rust
let outcome = brain::DistillFineTune::from_pretrained("Qwen/Qwen3-4B")
    .dataset("prompts.jsonl")
    .teacher(brain::DistillTeacher::Adapter("adapters/specialist.safetensors".into()))
    .top_k(16)
    .out_dir("runs/distill-1")
    .steps(200)
    .run()?;
```

`initial_loss` and `final_loss` are the student's mean cross-entropy against the teacher's top-K per scored position
(the KL plus the teacher's entropy, a constant of the run); `teacher_adapter` is the teacher adapter's digest. Resume,
`base_format`, `placed` and provenance (regime `"distill"`, the teacher in its hyperparameters) are as for
`PreferenceFineTune`. A student continued from an adapter and taught by the base moves back toward the base.

### Policy-gradient fine-tuning on collected rollouts

`ChatFineTune::policy_gradient(config)` (the `study` feature; every architecture whose trainer declares `ChatTrainer::POLICY_GRADIENT`: `qwen3`, `qwen35`, `ricursive`) trains the LoRA adapter with the clipped
policy-gradient objective of GRPO/PPO on rollouts an orchestrator collected outside brain, instead of imitating every
record. Each model call of an agent is one chat record whose trained assistant turn is the action; the orchestrator
scores the rollout with an independent verifier and writes its reward, and the group of rollouts it is compared with,
on every record of that rollout (training-record contract version 2). The run turns each group's rewards into the
advantages of its rollouts (`PgLoss::advantage_norm`, in `PolicyGradientConfig::loss`). A record whose rollout's advantage is negative
lowers the probability of its action, a positive one raises it.

```json
{"reward": 0.0, "group": "task-17/v3", "rollout": "attempt-2", "messages": [
  {"role": "system", "content": "...", "train": false},
  {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}, {"type": "text", "text": "Which part is this?"}], "train": false},
  {"role": "assistant", "content": "A 40 mm dowel pin.", "train": true, "behavior_logprobs": [-0.11, -0.52, -1.9, -0.03, -0.4, -0.07, -0.01]}]}
```

- `"reward"` and `"group"` (record, optional, together): a finite number, the verifier's reward for the rollout the
  record is one call of, and a key (1 to 512 bytes, no control characters) naming the rollouts it is compared with
  (the attempts at one prompt by one policy). A record without them is an imitation example (plain cross-entropy), so
  rollouts and supervised records mix. When the run opens, the rewards of each group become its rollouts' advantages
  by `advantage_norm`: `MeanCentered` (the default, `r - mean`), `ZScore` (`(r - mean) / (std + 1e-4)`, population
  standard deviation) or `LeaveOneOut` (`r_i - (sum_{j != i} r_j) / (G - 1)`, RLOO; at a fixed group size `G / (G - 1)`
  times the centred value). A group whose rewards are all equal teaches nothing (every advantage 0). The advantage is
  the weight of every supervised token of the record.
- `"rollout"` (record, optional, with `"group"`): which rollout of its group the record is one call of. The records of
  one rollout carry the same reward and `truncated`, and the rollout counts once in its group however many calls it
  made; without it the record is a rollout of its own. A group needs at least two rollouts that were not truncated.
- `"baseline_only"` (record, optional, with `"reward"` and `"group"`): `true` for a rollout of the group the run sets
  the baseline with but never trains on (another policy's attempt, a reference answer). Its reward counts among its
  group's, and towards the group's two rollouts; no message of it is `"train": true` and it carries no
  `behavior_logprobs`, `token_ids`, `teacher_context` or `truncated` (rule `baseline_trains`). A prepared split keeps
  its outcome in `<split>.rollouts.json` (`baselines`), not as an example.
- `"tokenizer_digest"` (record, optional): `sha256:<hex>`, the tokenizer the sampler encoded the rollout with, as a
  `policy_trace` names it; it must be the trained base's own `tokenizer.json` digest (refused by rule
  `tokenizer_mismatch`, naming both, before a device is claimed).
- `"policy_version"` (record, optional, a rollout record only): a non-negative integer, the oldest policy version among
  the requests behind the record (a float or a negative number is refused naming the field). A prepared split keeps it
  per example (`policy_version` in `<split>.rollouts.json`).
- `"sampler"` (record, optional, a rollout record only): `{"temperature": <number>, "top_k": <integer>, "top_p":
  <number>, "min_p": <number>}`, each optional, the sampling controls the decoder applied: `temperature` finite and
  above 0, `top_k` at least 1, `top_p` in (0, 1], `min_p` in [0, 1), nothing else. A prepared split keeps it per
  example (`sampler`; `SamplerDecl::truncates()` is true when `top_k` is set, `top_p` is below 1 or `min_p` is above
  0), so a trainer can refuse an objective that needs the untruncated distribution on data a truncating sampler drew.
- Version 1's precomputed `"advantage"` is refused, naming the field and its replacement (`reward` and `group`).
- `"behavior_logprobs"` (supervised assistant message, optional, needs a `"reward"`): the log-probability the sampler
  gave each token of the answer, one per token of the answer as the chat template renders it after its prompt: the
  answer's text and the end-of-turn marker that closes it (the generation prompt is context, not sampled, and so is the
  whitespace the template writes after the marker, such as the newline after Qwen's `<|im_end|>`: a policy-gradient
  record never supervises a token the sampler did not choose). Values are
  finite and at most 0. A count that does not match the answer's tokens is refused naming the file, the record and both
  counts. Value `k` is the natural log of the probability of answer token `k` given the prompt and answer tokens
  before it, under the model's full, untruncated distribution `softmax(logits / temperature)` at the sampling
  temperature: give that temperature as `PolicyGradientConfig::temperature`. It is not the figure a sampler reports for
  a token drawn after top-k, top-p or min-p (renormalised over what survived, so at or above the policy's), nor the `0`
  a greedy sampler reports; a served reply's `policy_trace` (`generation_log_probs`, the stop token included) is in
  this convention. Figures in the convention give a first step whose importance ratio is one at every token of a
  rollout sampled from the run's starting policy; a first-step ratio far from one names the figures (in a toy model, one draw,
  log-probabilities shifted by one token read ratios 0.75 to 1.17, a temperature the trainer was not told 0.95 to 1.08,
  a greedy sampler's zeros 0.03 to 0.04).
- `"behavior_top_ids"` and `"behavior_top_logprobs"` (supervised assistant message, optional, together, beside
  `"behavior_logprobs"`, which they require): the sampler's `K` most likely tokens at each step, `[[<id>, ...K], ...]`,
  and their log-probabilities `[[<number>, ...K], ...]`, one inner list per token, as many as `behavior_logprobs` holds
  (otherwise rule `behavior_top_count`, naming `messages[i].behavior_top_ids`). `K` is at least 1 and the same for the
  whole record; the ids of one token are distinct; the values are finite and at most 0 and, as whole-row
  log-probabilities of the sampler's distribution at its temperature, the probabilities of one token sum to at most 1
  (rule `behavior_top`, naming the field). The sampled token need not be among them. A `baseline_only` record carries
  none (`baseline_trains`) and a record without a reward or teacher neither (`missing_reward`). The dataset check does
  not know the vocabulary, so an id outside it is refused by the trainer. A prepared split keeps them as
  `<split>.btk.bin` (header-free `u32` ids, `[tokens * K]`, `u32::MAX` where none was recorded) and `<split>.btl.bin`
  (`f32`, `[tokens * K]`, NaN where none), aligned with `<split>.blp.bin`, and `K` as `behavior_top_k` in
  `<split>.rollouts.json`; the examples of one split share one `K` (a split that mixes them is refused naming the
  example); `data::chat_rollout::read_behavior_top` reads them.
- `"behavior_support_offsets"`, `"behavior_support_ids"` and `"behavior_support_logprobs"` (supervised assistant
  message, optional, all three together, beside `"behavior_logprobs"`, which they require): the support a cut sampler
  (`top_k`, `top_p`, `min_p`) drew each token from and the token's log-probability within it, so the trainer can
  renormalise its own log-probabilities over the same support (a policy trace asked with `support` carries them as
  `generation_support_offsets`, `generation_support_ids` and `generation_sampler_log_probs`). Token `t`'s support is
  `behavior_support_ids[offsets[t]..offsets[t + 1]]`: the offsets are one more than `behavior_logprobs` holds values
  (otherwise rule `behavior_support_count`), start at 0, rise at every token and end at the number of ids; a token's ids
  are distinct, at most 1024, and hold the token itself where the message carries `token_ids`; each log-probability is
  finite, at most 0 and at least the token's `behavior_logprobs` value (rule `behavior_support`, naming the field). A
  `baseline_only` record carries none. The trainer refuses an id past the vocabulary and a trained token outside its
  support. A prepared split keeps them as `<split>.bso.bin` (`u64` offsets, `[tokens + 1]`, an empty range at a token
  without one), `<split>.bsi.bin` (`u32` ids) and `<split>.bsl.bin` (`f32` per token, NaN where none), and the widest
  support as `behavior_support_max` in `<split>.rollouts.json`; `data::chat_rollout::read_behavior_support` reads them.
  A policy-gradient run trains such a token on its log-probability renormalised over its support (the support's ids
  are extra targets of the LM head, one forward and one backward): the clipped surrogate's ratio is the policy's
  probability within the support over the sampler's, which is one at the step that sampled it; the KL term stays on
  the whole row. A model whose LM head takes no extra targets refuses such records by capability, and so does an
  importance correction. Records from a truncating sampler without supports are still trained by the clipped
  surrogate, against the whole-row figure, whose ratio starts at the support's mass instead of one: the run warns and
  counts them (`sequences_cut_without_support` in its statistics).
- `"token_ids"` (supervised assistant message, optional, beside `"behavior_logprobs"`): the ids the sampler generated
  for the answer, end-of-turn marker included. The trainer trains these ids, never the ids the answer's text renders
  to again (a model writes a call's arguments, its whitespace, its think block its own way; the parsed message renders
  the template's way), and `"behavior_logprobs"` holds one value per id. The ids are admitted when the template renders
  the answer to exactly them, or when they read back by the template's reply format (its think block and
  `<tool_call>` or `<function=` calls) as the same answer: the same reasoning and content up to the whitespace around
  them, the same calls with arguments equal as JSON values. Otherwise the record is refused (`token_ids_mismatch`),
  naming the first position that differs: the ids do not belong to the message.
- `"prompt_token_ids"` (supervised assistant message, optional, beside `"token_ids"`): the ids the sampler was given
  before the answer (a served reply's `policy_trace` prompt). The context the trainer renders before the answer must
  encode to exactly these, or the record is refused (`prompt_token_ids_mismatch`, naming the first position that
  differs): an importance ratio is exact only in the context the behaviour log-probabilities were taken in.
- `"teacher_context"` (record, optional): `{"at": <index>, "messages": [{"role": "system"|"user", "content": "..."}]}`,
  the privileged messages of on-policy self-distillation (see below). `at` is the index of the record's message they are
  inserted before, at or before the first supervised message. Unknown fields, a missing `at`, no messages, an empty
  text, an `assistant`/`tool` role, an `at` past the first answer and a record that holds images are refused naming
  the field. A record may carry a teacher context instead of a reward (the scalar part is then 0) or with one.
- `"teacher_logprobs"` or `"teacher_logprob"` (supervised assistant message, optional, on every supervised answer of
  the record or none, one form per record, never beside a `"teacher_context"`): another model's scores of the sampled
  answer, for on-policy distillation from that model (see below). `"teacher_logprobs"` is one log-probability per token
  of the answer, counted as `"behavior_logprobs"` are (refused otherwise, rule `teacher_logprob_count`): the `score`
  action's per-token reply for a token record of the sampled `prompt_token_ids` and `token_ids`. `"teacher_logprob"`
  is the teacher's log-probability of the answer's text in the teacher's own chat template and tokenization: the
  `score` action's `logprob` of the answer for the same chat record. The per-answer form needs `"behavior_logprobs"` on
  the answer, a `"reward"` and `"group"` (0 on every rollout when no verifier is used) and no `"rollout"` key (the
  record is the whole rollout). Any other use is refused by rule `teacher_scores`, naming the field.
- `"truncated"` (record, optional, needs a `"reward"` or a `"teacher_context"`): `true` when the rollout did not
  reach an outcome (the token budget cut it, a step timed out), so its reward says nothing about its actions. Under
  `PolicyGradientConfig::truncated` `TruncatedRollouts::Mask` (the default) a policy gradient never draws, scores or
  trains on such a record (`stats.sequences_truncated` counts them) and its reward takes no part in its group's
  advantages; a dataset of nothing else is refused. Under `TruncatedRollouts::Keep` it trains like any rollout, the
  reward its collector gave it (a penalty, say) counted in its group. Tokens of an observation (a tool's output, a user turn) are never supervised: only a message with
  `"train": true` is action.
- Images and tool turns: records carry them exactly as in supervised fine-tuning (an image in a context turn, never in
  a supervised one); they train through the same vision path.

```rust
use brain::{AdvantageFloor, AdvantageNorm, BehaviourSource, ChatFineTune, ImportanceCorrection, LossAgg, PgLoss, PolicyGradientConfig, ReferencePolicy, TruncatedRollouts};

let outcome = ChatFineTune::from_pretrained("Qwen/Qwen3.8-27B-FP8")
    .arch("qwen35")
    .base_format("bf16")
    .dataset("rollouts.jsonl")
    .continue_from("adapters/round-3.safetensors") // optional: continue an adapter, else a fresh one
    .out_dir("runs/round-4")
    .steps(40)
    .grad_accum(8)
    .policy_gradient(PolicyGradientConfig {
        // The loss, the one online GRPO (`GrpoConfig::loss`) trains too.
        loss: PgLoss {
            clip_eps: 0.2,                         // ratio clipped to [0.8, 1.2]
            clip_eps_high: Some(0.28),             // widen the upper edge to 1.28 ("clip-higher"); None: symmetric
            dual_clip: Some(3.0),                  // a negative advantage's term bounded at 3|A|, no gradient past it
            kl_beta: 0.02,                         // k3 KL to the reference; 0 for none
            log_kl: true,                          // report the KL even when kl_beta is 0
            loss_agg: LossAgg::SeqMean,            // per-sequence token mean (GRPO), TokenSum, or ConstantLength(n) (Dr. GRPO)
            advantage_norm: AdvantageNorm::MeanCentered, // or ZScore, LeaveOneOut: how a group's rewards become advantages
            advantage_floor: AdvantageFloor::None, // or Zero: clamp at 0 after the group's baseline (successes alone train)
            max_step_kl: Some(0.1),                // skip (and log) a step whose KL to the reference is over this
            max_step_grad_norm: Some(5.0),         // skip (and log) a step whose gradient norm is over this
        },
        importance: ImportanceCorrection::Truncate { cap: 2.0 }, // engine-vs-trainer correction; None for none
        reference: ReferencePolicy::Base,      // the base, or StartOfRun: the adapter this run began from
        behaviour: BehaviourSource::Recorded,  // the sampler's recorded log-probs (exact), or StartOfRunProxy
        temperature: 1.0,                      // the temperature the collector sampled with
        teacher: ReferencePolicy::Base,        // self-distillation: Base, or StartOfRun, scores the privileged view
        advantage_bound: Some(5.0),            // clip each token's teacher advantage to [-5, 5]; None for none
        sequence_advantage_cap: Some(50.0),    // cap a sequence's summed |A_t| by scaling it down; None for none
        truncated: TruncatedRollouts::Mask,    // or Keep: a truncated rollout trains, its reward counted in its group
        ..Default::default()
    })
    .run()?;
for step in &outcome.policy_gradient.unwrap().stats.steps {
    println!("{} loss {:.4} clip {:.3} kl {:?} ratio {:.3}..{:.3}", step.step, step.loss, step.clip_fraction, step.kl, step.ratio_min, step.ratio_max);
}
```

A named algorithm is a configuration to start from: `PolicyGradientAlgorithm::{Grpo, DrGrpo, Dapo, Rloo}.config(max_block)`
returns `PolicyGradientConfig::default()` with what defines the algorithm set (GRPO: `ZScore`, `SeqMean`, a symmetric
band; Dr. GRPO: `MeanCentered`, `ConstantLength(max_block)`, `kl_beta` 0; DAPO: `ZScore`, `clip_eps_high: Some(0.28)`,
`TokenSum`, `TruncatedRollouts::Mask`, `kl_beta` 0; RLOO: `LeaveOneOut`, `TokenSum`); change any field of it before
passing it to `policy_gradient`. `PolicyGradientOutcome::settings_json` is every setting a run trained with, in wire form.

The loss of a supervised token with advantage `A`, behaviour log-probability `old`, current log-probability `new` and
reference `ref` is `-min(r A, clip(r, 1 - eps, 1 + eps) A) + beta * (e^u - u - 1)` with `r = exp(new - old)` and
`u = ref - new`; a token clipped on the side its advantage pushes toward has no gradient. The objective, the per-token
weight and the KL estimator are the ones `rl::objective::grpo::Grpo` trains through (`rl::objective::pg_batch`), so a
brain-sampled GRPO run and an external-rollout run cannot drift apart.

- **Self-distillation with privileged information.** A record with a `"teacher_context"` is a rollout of the student
  that a teacher, the same frozen model shown the extra messages, scores token by token. Brain renders both
  conversations with the model's own chat template (the teacher's is the student's with the messages inserted), checks
  that the two supervise exactly the same assistant tokens (a template that renders the answer differently once the
  messages are there is refused), and, the first time a step draws the record, measures `log q_teacher(y_t | privileged
  context, y_<t)` with the policy `teacher` names (the adapter disabled, or the adapter the run started from; one
  forward over the teacher rendering). Every supervised token then carries the per-token reverse-KL advantage
  `A_t = log q_teacher - old_t` (added to the record's scalar advantage), trained through the same clipped step and
  `pg_batch::backward_weighted` as any advantage: failed attempts get dense credit on the student's own distribution.
  Guards against collapse, all named: `advantage_bound` clips each `A_t` to `[-c, c]`; `sequence_advantage_cap` scales a
  sequence's advantages down together when their summed magnitude exceeds it, so a few pivot tokens cannot dominate a
  step; the k3 KL (`kl_beta`) stays. A teacher rendering longer than the training row, or supervising a different
  number of tokens than the student, is refused by example. Each step reports the mean, the largest magnitude and the
  clipped fraction of the token advantages next to the KL and ratio. This is the sampled-token estimator (one teacher
  log-probability per sampled token), not the full-distribution reverse KL.
- **On-policy distillation from a teacher model** (`ChatFineTune::distill_teacher(teacher)`, a model reference or
  checkpoint directory; `rl::objective::onpolicy_distill`). The student samples, another model scores the samples
  (the orchestrator calls its `score` action), and the student is trained toward the reverse KL
  `KL(student || teacher)` on its own samples. Which estimator is exact is decided by comparing the two tokenizers
  (`brain::TokenizerIdentity::check(student_dir, teacher_dir)`: model settings, vocabulary, merges, normalizer,
  pre-tokenizer, added tokens), never by a setting; `brain::DistillEstimator::for_tokenizers` names the one to use.
  With identical tokenizers, records carry `"teacher_logprobs"` and every sampled token gets the per-token reward
  `A_t = log q_teacher(y_t) - old_t`, trained exactly as a teacher context's (same guards, same statistics). With
  different tokenizers, records carry `"teacher_logprob"`, and each rollout's `log q(text) - log p(text)` (the
  student's from its `behavior_logprobs`) against the leave-one-out mean of its group is added to its reward advantage:
  the sequence-level REINFORCE estimator, unbiased for the reverse KL of whole completions and **higher variance** (one
  number credits every token alike), so it wants more samples per prompt. Per-token scores with a teacher that was not
  compared, or whose tokenizer differs, are refused with the typed `brain::DistillRefusal` before the run starts.
  Qwen3-4B and Qwen3.8-27B do not share a tokenizer, so distilling the 4B from the 27B takes the sequence-level path.
  The outcome's settings name the comparison (`teacher_tokenizer`) and the estimator (`distill_estimator`); the
  statistics count `sequences_with_teacher_logprobs` and `sequences_with_teacher_logprob`.
- **Behaviour policy** (`PolicyGradientConfig::behaviour`). `BehaviourSource::Recorded` (the default, the exact mode): the
  recorded `behavior_logprobs`, required on every supervised token of every record with a reward; a dataset missing
  any is refused before the run, naming how many tokens lack one. `BehaviourSource::StartOfRunProxy`, asked for by name:
  where none was recorded the importance ratio is taken against the adapter the run **started from** (a fresh adapter:
  the base), measured by one forward pass over each record the first time a step draws it, under a frozen copy of the
  start adapter (the adapters switched off for a fresh adapter), never under the adapter as it has since been trained:
  the first optimiser step is the plain on-policy estimator `-A * log p` (ratio 1), and the clip bounds how far later
  steps and epochs move a token from where the run began. It is a proxy for the true behaviour policy and exact only when
  the rollouts were sampled from the adapter being continued. The mode used is part of the run's identity and is
  reported (`behaviour`, `tokens_recorded_behavior`, `tokens_start_of_run_behavior`) in the outcome, the training
  record and the adapter card. A dataset with no rollout sidecar, or sidecars without it, is refused rather than
  trained as imitation.
- **Stability** (`clip_eps_high`, `importance`, `max_step_kl`, `max_step_grad_norm`; CLI `--ratio-clip-high`,
  `--importance`, `--max-step-kl`, `--max-step-grad-norm`). *Clip-higher*: the ratio band is `[1 - clip_eps, 1 +
  clip_eps_high]`, so a low-probability token that turns out well keeps gaining mass; the clip fraction is reported per
  edge (`clip_fraction_high`, `clip_fraction_low`). *Importance correction*: with `Truncate { cap }` (TIS) the ratio is
  taken against the trainer's own start-of-run log-probability (one at step 0) and each token's policy term is scaled by
  `min(pi_trainer / pi_rollout, cap)`, the engine's gap to the trainer; `Mask { cap }` (MIS) drops tokens whose weight
  leaves `[1/cap, cap]`; it needs the recorded behaviour log-probabilities and one extra forward per record on first
  draw. *KL*: a step's `kl` is the mean over its policy tokens of `ratio * k3`, the k3 estimator weighted by the
  importance ratio, because the tokens were drawn by the behaviour policy and not by the policy being trained: it
  estimates `KL(pi || ref)` however far the policy has moved (on-policy the weight is one). The loss's KL term
  (`kl_beta`) is the plain k3. *Step guard*: a step whose mean KL to the reference, or whose gradient norm (averaged over the step's
  micro-batches, before the optimiser's clip), is over its bound is not applied: it is logged with the values, counted
  (`steps_skipped_guard`, `skipped` on the step) and the run goes on; 8 skipped steps in a row end it. Each step also
  reports `entropy_estimate` (the mean `-log p` of the sampled tokens, an entropy estimate while the rollouts are
  on-policy), `mean_response_tokens`, `grad_norm` and the importance weight statistics.
- **Estimator** (`PgLoss::estimator`: `Estimator::ClippedSurrogate`, the default, or `Estimator::ScoreCentred`;
  `centring_low` / `centring_high`, default 0.5 / 5.0; CLI `--estimator score-centred`, `--centring-low`,
  `--centring-high`; served `estimator`, `centring_low`, `centring_high`). The score-centred estimator ("Score Centering
  Stabilizes Off-policy RL", the default of TRL's `AsyncGRPOTrainer`) trains each token with
  `-A (f(r) log pi(a) - sum_j residual_j log pi(v_j))`: the importance ratio masked to `f(r) = r` inside
  `[centring_low, centring_high]` (0 outside), centred by the sampler's expected score over its top-K ids `v_j` and one
  bucket for the rest of the vocabulary, in the same LM-head backward. The clip band takes no part. It needs records
  that carry the sampler's top-K on every answer (`behavior_top_ids`, `behavior_top_logprobs`, from a policy trace with
  `top_log_probs`) and `behavior_logprobs` (behaviour `recorded`), and refuses, naming the cause, records without a
  top-K, a record whose `sampler` truncated its distribution (`top_k`, `top_p < 1`, `min_p > 0`) unless it carries the
  support of every supervised token (`behavior_support_*`: the estimator then centres over the support, as TRL's does
  with `sampling_mask`), an importance
  correction, a top-K id past the model's vocabulary, and a model whose LM head takes no extra targets. Online GRPO
  (in-process rollouts record no top-K) refuses it. Each step reports `sampler_mass` (the mean listed mass of the
  sampler) and `centred_masked_fraction` (the share of tokens whose ratio left the band). A run at the default
  estimator keeps the run identity and settings it had.
- **Numerics gate** (`PolicyGradientConfig::numerics: Some(NumericsBounds { .. })`; CLI `brain finetune BASE --dataset
  RECORDS --lora RANK --policy-gradient --numerics-gate [--gate-max-mean-gap X] [--gate-max-gap X] [--gate-max-mismatch-kl X]
  [--gate-min-sequence-ess X] [--gate-max-grad-norm X] --steps N`). Run it before an RL arm on records collected through a
  serving endpoint with `policy_trace` (see the HTTP reference): no optimiser step is taken, the run draws records as a
  training run would (raise `steps` until it covers them) and reports, in `stats.numerics` and as JSON on the CLI, the gap
  between the recorded behaviour log-probabilities and the trainer's own on the same tokens (mean absolute, largest, mean,
  and where the largest sat), the k3 mismatch KL, the step-0 ratio (mean, smallest, largest, share outside the clip band),
  the effective sample size per token and per sequence, and the gradient norms of the batches (largest, median, how many were
  not finite). It needs `behaviour: Recorded` and no importance correction. The CLI exits 3 when a bound that was given is
  broken, naming it on stderr; a non-finite gradient or no measured token fails whatever the bounds. Set the bounds before
  the run, from the clip band and the policy's tolerance (a mean gap of 0.02 or a sequence ESS under 0.5 means the band is
  spent on the engine before the first update).
- **Serve/train gap of every run.** A run that is not a gate reports the same gap statistics, without bounds, in
  `stats.serve_train_gap` (`report.json`, and one line on the CLI): each policy record's recorded behaviour
  log-probabilities against the trainer's under the start-of-run weights, each record once. Without a start-of-run
  scoring (no importance correction and every token recorded) only the records drawn before the first update are
  measured.
- **Reference policy.** `Base` (the adapter disabled) or `StartOfRun` (the adapter being continued); the same for a
  fresh adapter. Measured by a forward pass over each record the first time a step draws it (a second pass when a
  continued adapter is compared with the base).
- **Cost.** Nothing happens before the first step. A record a step draws for the first time costs one extra forward
  pass (two with a continued adapter and the base as reference, one more with a teacher context) when behaviour
  log-probabilities are missing or a KL is wanted; what was measured is kept in a file next to the prepared split
  for the rest of the run, so a record drawn again costs nothing extra and a record no step draws is never scored. A run
  of 60 steps over 5890 records scores at most the records those steps draw. Every step then runs one forward and one
  backward per micro-batch as in supervised training. Holding the start adapter costs one host copy of the adapter
  tensors (none for a fresh adapter), and the prepared directory must be writable for the score file.
- **Reported.** `outcome.policy_gradient` holds the settings and, per optimiser step, the mean advantage-weighted loss,
  the clip fraction, the mean KL to the reference, the ratio mean / min / max, the mean advantage, the imitation
  tokens and the seconds spent scoring the records the step drew for the first time; `training.json` has the same, and the adapter card's provenance (`regime: "policy_gradient_lora"`) the
  settings and the means.
- **Refused before a device is claimed.** Records with a reward without `.policy_gradient(..)` (supervised
  training would silently ignore it); `.policy_gradient(..)` without any record carrying one; records that break a rule
  of the contract between records, over the dataset and its replay sets together (`group_of_one`, `rollout_mismatch`,
  `mixed_tokenizer_digest`, named with the example and set); an invalid setting; an
  architecture whose trainer does not declare the policy gradient; `eval_every`, `patience`, `keep_best`, `held_out` and `held_out_text` (a run has no
  monitoring loss to select on: score the exported adapter with `score_tokens_qwen35`); a held-out or monitoring set
  that carries rewards.
- `.continue_from`, `.grad_accum`, `.micro_batch_rows`, `.strict_updates`, `.steps`, `.lr`, `.rank`, `.base_format`, `.activations`, `.checkpoint_every` and
  `run_with(&cancel, ..)` behave as on supervised `ChatFineTune`; an interrupted run resumes from its state (a state
  from other policy-gradient settings is refused like any other different run).

### Policy gradient over the base's own weights

`ChatFullFineTune::policy_gradient(config)` (the `study` feature; every architecture `ChatFineTune::policy_gradient`
takes) trains every weight of the base with the same objective, the same records and the same streamed feed as the
adapter's run, and writes the same checkpoint directory a full fine-tune does.

```rust
let ft = brain::ChatFullFineTune::from_pretrained("/models/qwen3.5-0.8b")
    .dataset("rollouts.jsonl")                  // or .rollout_stream(&stream), below
    .out_dir("runs/rl-1")
    .steps(100)
    .lr(1e-6)
    .resume_state("runs/rl-1.state")            // an interrupted run continues bit for bit
    .policy_gradient(brain::PolicyGradientConfig {
        loss: brain::PgLoss { kl_beta: 0.0, log_kl: false, ..brain::PgLoss::ONLINE },
        ..Default::default()                    // behaviour: recorded
    });
let outcome = ft.run()?;
let stats = outcome.policy_gradient.unwrap().stats; // as on ChatFineTuneOutcome
```

- **Streamed.** `ft.open_rollout_stream(RolloutStreamSpec { step_tokens, queue_tokens, max_staleness, top_k, support }, keep_going, lease)`
  returns the `RolloutStream` of `ChatFineTune::open_rollout_stream` (`ingest`, `finish`, the queue and staleness rules
  are the same), and `ft.rollout_stream(&stream)` trains from it instead of `.dataset(..)`; `.max_block(..)` names the
  training row and `.steps(OPEN_ENDED_STREAM_STEPS)` an open-ended run.
- **No frozen reference.** An adapter freezes the policy a run started from by switching itself off; the base's own
  weights, once a step has moved them, are gone. A reference policy (`kl_beta` above 0, or `log_kl`), the
  `start_of_run_proxy` behaviour and a teacher context are refused by name before a device is claimed, never scored
  under the weights being trained.
- **Resume.** A `resume_state` holds the weights, the AdamW moments, the schedule, the batch order and, for a stream,
  the keys of the groups already trained; a run stopped at a step boundary and run again writes the weights an
  uninterrupted run writes.
- **Reported.** `outcome.report()` has `objective: "full_policy_gradient"` and the policy-gradient statistics as an
  adapter run's does. No adapter is published while the run goes on: a full-weight version is not an adapter.

## Text embedding

```rust
let pipe = brain::EmbeddingPipeline::from_pretrained("stabilityai/stable-diffusion-xl-base-1.0")?;
let v = pipe.embed("a whale submarine")?;
println!("{} dims", v.len());
```

One type, three backbones, dispatched from `model_id`: CLIP's text towers
(CLIP-L by default; `.builder(id).tower("openclip_bigg")` for the larger
one, behind the `vision` Cargo feature), the Qwen3 decoder used the way
Qwen3-Embedding is meant to be - last-token pooled, L2-normalized, a real
32768-token context (behind the `text` or `text-only` Cargo feature) - and
LFM2.5-Encoder, a bidirectional encoder with its own long-context YaRN
scaling (also `text` or `text-only`). Neither feature is named `embedding` - every backbone already has a
registered architecture domain in this workspace (CLIP's `Vision`, Qwen3's
and LFM2's `Text`).

A literal local checkpoint path resolves to Qwen3 or LFM2 by the
checkpoint's own `ModelCard.family` (CLIP's own resolution reads a released
directory, never a bare file, so it is never in this decision at all); a
hub id tries Qwen3's resolver first (the pre-existing default), falling
back to LFM2's only when Qwen3 reports the model genuinely missing:

```rust
let pipe = brain::EmbeddingPipeline::builder("/models/qwen3-embedding-0.6b.safetensors")
    .tokenizer("/models/qwen3-embedding-0.6b/tokenizer.json")
    .capacity(32768)
    .load()?;
let query = pipe.embed_with(
    "what does the report say about Q3 revenue",
    brain::EmbeddingOptions::new().instruction("Given a query, retrieve relevant passages"),
)?;
let passage = pipe.embed("Q3 revenue rose 12% year over year...")?;
println!("{:.3}", query.cosine_similarity(&passage));
```

`pipe.embed_batch(&["a", "b", "c"])` runs one batched forward on the CLIP
backbone; Qwen3's decode-only build and LFM2's exact-length bidirectional
build both have no batched forward, so each loops one call per string
instead - see `EmbeddingPipeline::embed_batch_with`'s own doc.
`EmbeddingOptions::dimensions(n)` truncates AND renormalizes by default,
deliberately differing from the `/v1/embeddings` HTTP endpoint, which does
not re-project after truncating. `EmbeddingOptions::instruction` is a
Qwen3-Embedding-only option, refused (not silently ignored) on the CLIP or
LFM2 backbones.

LFM2 is bidirectional: its graph is rebuilt at the EXACT request length
whenever that length changes (unmasked padding corrupts bidirectional
attention), so `.capacity(n)` bounds the longest request it will build for
rather than reserving a fixed KV cache the way Qwen3's does. Quality at a
real long context is unvalidated extrapolation past LFM2.5's native
8192-token training extent - see `.agents/roadmap/lfm2.md`.

### Contrastive fine-tuning over frozen embeddings

`brain::EmbeddingTrainer` (also `text`) trains a small linear refinement on
top of embeddings a pipeline already produced - a symmetric (CLIP-style)
InfoNCE objective over `(anchor, positive)` pairs, entirely on the host
(the batch is a few dozen vectors, nowhere near where GPU dispatch pays for
itself). It does NOT fine-tune the backbone itself - cache the pipeline's
embeddings once and train against the cache:

```rust
let anchors: Vec<brain::Embedding> = pipe.embed_batch(&queries)?;
let positives: Vec<brain::Embedding> = pipe.embed_batch(&matching_passages)?;
let mut trainer = brain::EmbeddingTrainer::new(anchors[0].dim(), 42);
for _ in 0..steps {
    let loss = trainer.step(&anchors, &positives, 0.05);
}
let refined = trainer.project(&pipe.embed("a new query")?);
```

### Full-encoder contrastive fine-tuning (LFM2.5-Encoder only)

`brain::EncoderFineTuner` (also `text`) trains the SAME InfoNCE objective,
but re-runs a live LFM2.5-Encoder's own forward and backward every step
instead of a frozen-embedding cache - it is training the checkpoint's own
weights, driving `lfm2::model::Lfm`'s seeded backward pass. Qwen3 has no
seeded backward pass built, so this surface is LFM2-only. Because LFM2's
bidirectional attention has no padding mask, every text in a training batch
must tokenize to at least a fixed `seq_len` (shorter is refused, not padded):

```rust
let mut tuner = brain::EncoderFineTuner::open(
    "/models/lfm2-encoder.safetensors", "/models/lfm2-encoder/tokenizer.json",
    queries.len(), 32,
)?;
for _ in 0..steps {
    let loss = tuner.step(&queries, &matching_passages, 3e-5)?;
}
tuner.save("/models/lfm2-encoder-finetuned.safetensors");
```

`samples/text/encoder-finetune` runs this end to end, reporting recall@1
before and after against `EmbeddingPipeline`.

## Vision-language

```rust
let pipe = brain::VisionLanguagePipeline::from_pretrained("Qwen/Qwen3-VL-4B-Instruct")?;
let out = pipe.ask(&brain::Image::open("lighthouse.png")?, "What is in this image?")?;
println!("{}", out.text);
```

The id names a Qwen3-VL checkpoint in either release layout, the same ones
`brain serve` serves: a Hugging Face directory (`Qwen/Qwen3-VL-4B-Instruct`)
or a llama.cpp GGUF release, the language half beside its `mmproj-*.gguf`
vision tower (`unsloth/Qwen3-VL-4B-Instruct-GGUF`). A GGUF with no projector
beside it is never loaded: resolution names the missing projector, because a
decoder without its vision tower answers about an image it never saw.
`ask_multi` takes 1 to 8 images; `.builder(id).precision("int8")` stores the
decoder at the lossy int8 tier, and `.max_pixels(n)`/`.ctx(n)` size the
resident for larger images or longer conversations.

## Speech-to-text

```rust
let pipe = brain::TranscribePipeline::from_pretrained("Qwen/Qwen3-ASR-1.7B")?;
let out = pipe.transcribe_wav(&std::fs::read("clip.wav")?)?;
println!("{}", out.text);
```

`transcribe_wav` accepts any WAV file (channel count/sample rate handled
automatically); `transcribe(samples)` takes already-16 kHz mono f32 PCM
directly. `out.truncated` is `Some((available_secs, window_secs))` when the
clip exceeded this pipeline's fixed decode window (`.builder(id).window_secs(60.0)`
to widen it) - audio past the window is dropped, and this field says so
rather than returning a silently partial transcript.

## Features

Name the surfaces you use and you get their dependencies and nothing else:

| feature | adds |
| --- | --- |
| `image` | `ImagePipeline`, `Image` - text-to-image and image editing |
| `creature` | `Creature`, `View` - a connectome running a body, and a window onto it |
| `forecast` | `ForecastPipeline` - time-series forecasting |
| `text` | `TextGenerationPipeline` - text generation, from a local checkpoint path or a hub id; `ChatPipeline` - multi-turn chat with tool calling, streaming and cancellation; also the Qwen3/LFM2.5-Encoder backbones of `EmbeddingPipeline` (32768-token context), `EmbeddingTrainer` (contrastive fine-tuning over frozen embeddings), and `EncoderFineTuner` (full-encoder contrastive fine-tuning, LFM2 only) |
| `text-only` | everything `text` adds except the Qwen3.5 and Qwen3.5-MoE generation backends, whose crates carry the Qwen3-VL vision stack: ten fewer crates for an application that embeds or decodes with Qwen3, Ripple or LFM2.5-Encoder; a Qwen3.5 checkpoint is refused by name |
| `study` | `ChatFineTune`, `score_chat`, `score_tokens`, `score_tokens_qwen35` (per-position log-probability and argmax from the 27B trainer's own forward, for train-serve agreement), `emit_held_out_records` (a dataset's held-out split as the ids and masks the trainer encodes) - LoRA fine-tuning of a Qwen3 chat model and its held-out score; `ChatFullFineTune`, `merge_adapter` - full-parameter fine-tuning into a checkpoint directory, and folding an adapter into the weights; `GgufExport` - a checkpoint written as a quantized GGUF; `PreferenceFineTune`, `score_preference` - its DPO counterpart; `DocumentStudy` - teaching a model documents behind a gate; `promote` - the promotion gate and its paired sign test (`promote::stats::sign_test`) for deciding whether a trained model replaces the one before |
| `vision` | `EmbeddingPipeline` - CLIP text embedding (named for CLIP's registered domain, not the capability) |
| `multimodal` | `VisionLanguagePipeline` - Qwen3-VL, images and text in, text out, from a Hugging Face directory or a GGUF release |
| `audio` | `ResidentTts` - Qwen3-TTS loaded once for many short pieces, on the device when there is one (the host otherwise), with chunks handed out as the utterance grows (the first after 8 frames, 0.64 s of speech) and cancellation; `TranscribePipeline` - speech-to-text (qwen3-asr, offline; or nemotron-asr, one-shot): the checkpoint asked for selects the model; `TranscribePipeline::features` - Qwen3-ASR's encoder features of a clip of any length; with `study`, `SpeechIngress` (teach a language model to listen by training a projector alone, the model and its adapter frozen), `SpeechProjector` (the trained projector on the host) and `ChatPipeline::generate_with_rows` (answer a prompt in which a run of positions is embedding rows) | <!-- perf-number: arithmetic from the audio frame rate (8 frames), not a timing result -->
| `full` | every surface; this is the default |

## Errors

Every fallible call returns `brain::Error`, one enum covering every failure
this crate can produce - an unresolvable model id, an ambiguous or missing
role, a license gate, a missing required builder argument, and a catch-all
for anything else the underlying backend reports. Match on the specific
variants your application needs to react to differently; format the rest
with `{err}` for a human-readable message.

## Resource safety

This is a library, not a server: it has no request queue, admission control,
or concurrency limit of its own. A built pipeline holds real, multi-gigabyte
GPU/host memory for as long as it lives. An application that accepts
requests from an untrusted network and drives this SDK underneath needs its
own admission and backpressure layer in front of it - the same way brain's
own HTTP and D-Bus surfaces provide one in front of everything else in this
workspace.

Swedish Embedded AB implements client-embeddable model inference for its
clients - turning an internal research pipeline into a small, stable library
surface a product can link directly. If your team needs an SDK facade over
its own model stack, you can procure our services at
**info@swedishembedded.com**.
