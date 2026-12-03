<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# qwen3tts - roadmap

Scope: Qwen3-TTS synthesis stack (`crates/qwen3tts`, `mimi`, `ecapatdnn`).

## Status

Qwen3-TTS voice synthesis stack (Talker + MTP + Mimi-style codec + ECAPA
speaker encoder): speaker-free synthesis, voice cloning (x-vector and
in-context), instruct-style voice design, NPU/CPU/GPU backends, and LoRA
fine-tuning. Parity against the reference is verified.

## Finish for release

- [ ] `--in ref_audio=FILE` on the command line resamples a reference to 16
  kHz (`invoke`'s shared audio loader); HTTP and D-Bus keep its rate.

## Needs a GPU run or hardware

- **Cheap, but NOT measurable on this box**: the `windowed`
  codec-during-generation path (`generate_codes_kv_streaming`, interleaves
  codec decode with Talker generation) already exists but is opt-in
  (`BRAIN_QWEN3TTS_CODEC=windowed`) -- the default `npu-stream`/`cpu-stream`
  paths generate the ENTIRE code sequence before streaming the codec decode.
  `brain qwen3tts serve` (the only entry point that exercises any of
  `npu-stream`/`cpu-stream`/`windowed` -- `synth`/`clone`/`design` don't run
  through `serve::TtsEngine` at all) needs the OpenVINO runtime regardless of
  target device (`NpuDevice::Cpu` still dlopens `libopenvino.so`, it just
  targets OpenVINO's CPU plugin instead of NPU silicon). Checked on this box:
  `libopenvino.so` itself is entirely absent (only two leftover
  NPU-compiler-loader shim libraries are registered in `ldconfig`, no Python
  `openvino` module either) -- `brain qwen3tts serve --design-... ` hangs past
  40s with zero output even with `BRAIN_QWEN3TTS_NPU_DEVICE=cpu`. This isn't
  the NPU-firmware gap tracked elsewhere ([[brain-npu-container-blocked]]) --
  it's one level more basic, the runtime library is missing outright. Measure
  `windowed`'s real time-to-first-audio vs default on a box with a real
  OpenVINO install, then make it the default if it wins (or expose it as a
  documented, tested `--stream-codec` flag either way).

## Not started (outside this release)

- Retire `gen.rs`: rollouts and scoring still run on it (loaded on the first
  rollout), and `set_talker_weights` reaches it but not the served decoder;
  the shared engine needs a weight-update entry point first.
- cb0 on the device: suppression, `min_new` EOS gating and the once-per-token
  repetition penalty as device logit processors (a per-slot count buffer and
  bias row, generic for text serving's penalties too), then the keyed draw;
  the feedback row summed on the device.
- One sync per frame and multi-frame windows: the Talker hidden stays on the
  device for the code predictor, the Talker step and the chain one recording.
- A cheaper codec decode per clip: at 64 streams the per-clip decode on the
  decode thread is 61 % of the wall time. A worker thread on its own handle
  fences against the decoders, and a batched decode of the clips that finish
  together is slower (knowledge 580); the per-clip cost is its own kernels
  (im2col and the conv products), so an implicit-GEMM conv is next.
- A fine-tune from a speaker's own recordings: no command builds the Talker's
  training data from WAVs and transcripts (`data::gen_tts` is a synthetic
  smoke), `sft::run_finetune` trains a plain causal LM over a flat stream
  rather than the Talker's prompt (speaker row, text projection, summed
  codebook rows), the code predictor is not trained, and
  `synth`/`clone`/`design` load no adapter.
- Emotion: no model in brain recognises emotion or measures prosody, so "the
  take sounds as instructed" cannot be gated; only timbre (`sim`) and a
  recogniser's word error rate are measured.
- CosyVoice's instruction mode (the reference's `inference_instruct2`) and its
  inline tags are not served: its one action clones zero-shot.
- Stored custom voices (OpenAI's `/audio/voices` with consent recordings,
  `voice: {"id"}`): refused today; a reference travels with each request.
- Streaming over HTTP (`stream_format`): the resident engine streams codec
  chunks to D-Bus, the HTTP route answers the whole clip.
- **Hard, lower priority**: true incremental TEXT streaming (extend the input
  token-by-token while acoustic decode is already running, the "dual-track"
  architecture Qwen's own README claims ~97ms TTFA for). Note: Qwen's own
  official Python wrapper does not fully expose this either
  (`non_streaming_mode=False` is documented as simulating streaming input, not
  true streaming) -- brain is behind the model's *architectural* ceiling here
  but not dramatically behind the normal upstream API. Sequence this after
  Phase 2 (batching benefits more requests than streaming latency does for
  most serving workloads).
- From-scratch codec/speaker-encoder training: `mimi::recon` ("Track C")
  exists but isn't wired to a CLI/spec path -- lowest priority, largest scope,
  only pursue if a concrete need shows up.
- The MTP code predictor has NO equivalent parity or gradcheck test at all
  (`tests/mtp.rs` is a forward smoke test only, checkpoint-gated, no golden
  comparison). **Checked this session and found the real reason it's missing,
  not just an oversight**: `MtpModel` has no backward pass at all (`mtp.rs`'s
  own module doc: "an inference forward (no backward) -- the Talker decoder
  carries the gradient-checked block coverage"). The Talker's gradcheck test
  (`tests/talker.rs`) works because `TalkerModel::new_trainable` exists with a
  full forward+backward+`gradcheck::CheckModel` implementation; mirroring it
  for MTP needs an equivalent `MtpModel::new_trainable` FIRST (a real,
  separate prerequisite - implementing MTP backward through `model::block`'s
  shared builders - not just writing the test file once that exists). Left
  open, correctly scoped as "add MTP backward, then the gradcheck test" rather
  than attempted as a quick mirror.
- The narrow-row half of that swap is still open: at the per-head QK-norm
  widths (`head_dim` 64/128) the cooperative backward kernel is a
  wash-to-loss, because its redundant 64-partial fold costs more than the
  reduction it folds once a row is narrower than the workgroup. The block
  norms carry the win today; a `d`-aware variant (fewer lanes per row, several
  rows per workgroup) would close the rest - tracked in
  `kernel-performance.md`
- A fused single-inference MTP graph
