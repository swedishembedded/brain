# Pipeline parallelism (multi-GPU model sharding)

Split a model's **layers** across several GPUs so a model whose weights
exceed a single card's memory fits across the pool. Each GPU holds and
computes only its own contiguous range of layers ("stage"); data flows
through the stages in order on the forward pass and back in reverse order on
the backward pass.

## Why this works cheaply

In brain's transformer models, the only thing that crosses a layer boundary
is the residual stream — everything else (attention scores, intermediate
activations, per-layer weights) stays local to the layer that produced it.
That means cutting the model into contiguous layer ranges has two nice
properties:

- each GPU only needs to allocate weights and activations for **its own
  layers** (plus the input embedding on the first stage, and the output head
  on the last stage);
- the only cross-GPU traffic is one residual tensor per stage boundary per
  pass — a small, fixed-size transfer, regardless of how big the model's
  hidden layers are.

Because the residual has the same size at every layer, the transfer cost is
identical no matter where you make the cut. So deciding where to place the
stage boundaries is purely a **load-balancing** problem — put roughly equal
work on each GPU — not a problem of minimizing what crosses each boundary.

## Automatic placement

Stage boundaries are chosen automatically to balance per-stage cost (parameter
count) across the available GPUs, exactly minimizing the maximum load on any
one stage. Because the first and last stages also carry the embedding and
output-head weights, they're given fewer transformer layers than the middle
stages, which balances memory across cards and lets a bigger model fit.

## Micro-batching (overlapping the stages)

Run naively, a pipeline has only one stage doing real work at a time — the
rest are idle waiting for data to arrive. Splitting a batch into
micro-batches and pipelining them (a GPipe-style schedule) fixes that: while
one stage is working on micro-batch *k*, the next stage works on
micro-batch *k-1*, so all stages overlap. This equals running the
micro-batches sequentially and accumulating their gradients up to the order
of the accumulation: pipelining changes only the schedule, not the update.

Two synchronous schedules are available (`Pipeline::set_schedule`):

- **GPipe** (the default): every forward of the step, then every backward in
  reverse. A stage keeps the input of every micro-batch of the step.
- **1F1B**: stage *i* of *S* runs *S - 1 - i* warm-up forwards, then one
  forward and one backward in turn, then drains. A stage keeps the inputs of
  at most *S - i* micro-batches, whatever the step's micro-batch count.

Both recompute a stage's forward before its backward (activations are not
kept), except where the backward directly follows the same micro-batch's
forward. Every pipelined step reports, per stage, its busy seconds, its idle
seconds (the step's wall time less the busy time), and its forward,
recomputed-forward and backward counts (`Pipeline::last_step`); the same
schedule laid out under the step's measured op costs gives the idle time the
schedule itself causes (`PipelineStepReport::modelled`). With equal op costs
both schedules idle a fraction *(S - 1) / (m + S - 1)* of the stage-time for
*m* micro-batches.

## PipeTempo (an experiment)

`model::pipetempo::TempoTrainer` is a separate arm after PipeTempo
(arXiv:2612.17260): it keeps the 1F1B order but never stops the pipeline to
update. Stage *s* of *S* (1-based) averages its own window of
*max(1, S - s)* backwards and updates its own weights when the window
completes; a micro-batch's backward runs against the weights its forward
read (the stage keeps at most one old version), so every backward is at most
one local update stale. Each segment of micro-batches reports per stage its
updates, its staleness (largest and mean), the weight versions it held, its
useful seconds against recomputation, weight swaps and updates, and the
modelled concurrent timeline. A segment drains at its end, so a checkpoint
taken there holds every stage's weights, moments, version, window position
and partial window gradient from the same moment, and a resumed run
continues bit for bit. Its updates are not the synchronous ones: it is an
optimisation experiment, never a numerically equivalent schedule. A tied
embedding (one tensor on two stages) is refused.

## Which models support it

Pipeline sharding is a small per-architecture integration, not something
generic across every model (splitting a model's execution graph at
arbitrary points is inherently architecture-specific). Implemented and
tested today for:

- GPT
- Qwen3
- Qwen3.5-35B-A3B

Both bit-exact forward/backward parity against the equivalent single-GPU
model and the automatic load-balanced placement are validated for each of
these. Not yet supported: pipeline sharding for brain's other trainable
architectures (GLM-5.2, the Sparse MoE Transformer, and the rest) — extending
it to a new model is a small, well-scoped integration, not a redesign.

## Streamed models: sharding without residency

The pipeline above keeps every stage's weights **resident** on its card. Some
models are too large for even one stage to be resident - a 33B diffusion
transformer at fp32 is ~132 GB, and no single card holds a useful fraction of
it. Those models *stream*: one layer's weights are uploaded, run, and
overwritten by the next layer's, so the live weight footprint is one layer
rather than one stage.

Streaming and sharding are not alternatives; they compose. Each card streams
its **own** contiguous layer range, one layer at a time, and the same
automatic, cost-balanced placement decides which range goes where. What this
buys on an *N*-card box is the use of every card, each card's endpoint weights
and per-step upload traffic cut to its own share, and headroom for larger
inputs - not a smaller per-layer footprint, which is set by the largest single
layer and is the same however many cards there are.

Correctness is unchanged: only the residual crosses a stage boundary, staged
through host memory as f32, which is lossless - a split run computes
bit-identical outputs to a single-card one. Speed is unchanged too for a model
with one sample in flight (a guidance-distilled diffusion model, for instance):
the stages run in sequence, so sharding here adds capacity and utilisation, not
throughput.

Implemented and tested today for MiniMax-H3's joint video+audio DiT
(`crates/minimaxh3`).

## Composes with data parallelism

Pipeline parallelism and data parallelism combine: shard a large model across
a group of GPUs, then replicate that whole group data-parallel across more
GPUs. See [Data parallelism](data-parallel.md).

## Current scope

Pipeline sharding is a real, tested mechanism today. What's not yet in place
is a single command-line flag that launches a multi-GPU pipeline-sharded run
directly — as with data parallelism, driving it today means writing to
brain's training entry points yourself.

## What to expect

**Correctness is bit-exact**: a sharded run reproduces the single-GPU
model's forward loss and gradients exactly.

**Speed**: sharding alone doesn't speed anything up — it only adds capacity,
since only one stage is doing useful work at a time in the naive schedule.
Micro-batching recovers overlap between stages, and the achievable speedup
from that grows with how many stages and how many micro-batches you run.
There is no fixed number to cite here - it depends on your interconnect, GPU
count, and pipeline depth. See [Performance](../execution/performance.md) for
how to profile and measure your own configuration rather than trust a number
measured on different hardware.
