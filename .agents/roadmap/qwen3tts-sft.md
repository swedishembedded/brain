<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# qwen3tts-sft - roadmap

Scope: Multi-speaker full fine-tuning of Qwen3-TTS (Talker + code predictor) on recorded speech, new languages and named voices, exported as an upstream-layout checkpoint.

## Status

The first target is a Swedish 1.7B checkpoint with named voices, trained from a
corpus of open Swedish speech, that loads unchanged in brain and in the
upstream `qwen-tts` package (`Qwen3TTSModel.from_pretrained`, transformers
4.57.3 `AutoModel` after its registration). The recipe that builds the corpus
and drives the run lives with the application that releases the model; this
ledger is the engine work it needs.

## Finish for release

- [ ] Open: `parallel.devices` is empty for a speech run (the SDK records a
  rank's device only for its own trainers).

## Not started (outside this release)

- `prepare`: utterance manifest (wav, transcript, speaker, voice, language) to
  shards, codes from the codec encoder and x-vectors from the speaker encoder
  on the device, batched.
- Shard assembly from `encode` outputs: the caller writes `brain-tts-shard-v1`
  itself today.
- The in-context clone in the non-streaming layout (refused today), and
  training the text projection (frozen in this release).
- Open (throughput): a frame budget per micro-batch (short buckets now hold as
  few utterances as long ones, so a short step pays the fixed step cost for
  few frames), bf16 weights and activations, overlapping the gradient sum with
  the backward, fused element-wise kernels (gradient-norm partials per tensor,
  SiLU-mul, RMSNorm), and scoring the held-out shard on every rank (rank 0
  scores it alone while the others wait).
- Open (resume at scale): a resumable run writes every rank's full state
  (weights and both moments, about 31 GB a rank for the 1.7B) every
  `checkpoint_every` steps; eight ranks write about 245 GB a generation.
  Replicated ranks need one copy of the parameters and moments and each rank's
  stream position only.
- A release installed by a running server is served from the server's next
  start (no job registers a model live).
- Collecting a published artifact over the API: a remote client without the
  artifact directory cannot fetch a checkpoint's files by digest. Needs a
  streamed, size-bounded read (a capability blob is held in memory, a 1.8 GB
  `model.safetensors` included), so it is a transport change, not an action.
